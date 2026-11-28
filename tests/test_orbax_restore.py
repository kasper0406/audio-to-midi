import os
import subprocess
import sys
import types
from pathlib import Path

# Allow importing model/infer without the compiled Rust extension installed
if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import equinox as eqx
import jax
import jax.experimental.mesh_utils as mesh_utils
import jax.numpy as jnp
import orbax.checkpoint as ocp
from jax.sharding import Mesh, NamedSharding, PartitionSpec

import infer
from model import OutputSequenceGenerator, model_config


def _tiny_config():
    cfg = dict(model_config)
    cfg.update(
        dims=[4],
        depths=[1],
        num_transformer_layers=1,
        num_transformer_heads=2,
        attention_size=8,
        compressed_attention_q_size=8,
        compressed_attention_kv_size=8,
        transformer_dropout_rate=0.0,
        sdd_rate=0.0,
    )
    return cfg


def test_make_sharded_restore_target_sets_sharding_and_preserves_none():
    mesh = Mesh(mesh_utils.create_device_mesh((len(jax.devices()),)), axis_names=("_",))
    target_sharding = NamedSharding(mesh, PartitionSpec())

    tree = {
        "w": jnp.ones((2, 3), dtype=jnp.float32),
        "b": jnp.zeros((3,), dtype=jnp.bfloat16),
        "none_leaf": None,
    }
    abstract = infer.make_sharded_restore_target(tree, target_sharding)

    assert isinstance(abstract["w"], jax.ShapeDtypeStruct)
    assert abstract["w"].shape == (2, 3)
    assert abstract["w"].dtype == jnp.float32
    assert abstract["w"].sharding == target_sharding

    assert isinstance(abstract["b"], jax.ShapeDtypeStruct)
    assert abstract["b"].shape == (3,)
    assert abstract["b"].dtype == jnp.bfloat16
    assert abstract["b"].sharding == target_sharding

    assert abstract["none_leaf"] is None


def test_load_newest_checkpoint_roundtrip_single_and_ensemble(tmp_path, monkeypatch):
    tiny_cfg = _tiny_config()
    monkeypatch.setattr(infer, "model_config", tiny_cfg)
    monkeypatch.setattr(infer, "get_model_metadata", lambda: {"model": tiny_cfg})

    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ensemble(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(tiny_cfg, k)

    keys = jax.random.split(jax.random.PRNGKey(7), 2)
    ensemble, state = make_ensemble(keys)

    mgr = ocp.CheckpointManager(
        tmp_path,
        item_names=("params", "state"),
        metadata={"model": tiny_cfg},
    )
    mgr.save(
        1,
        args=ocp.args.Composite(
            params=ocp.args.StandardSave(eqx.filter(ensemble, eqx.is_inexact_array)),
            state=ocp.args.StandardSave(state),
        ),
    )
    mgr.wait_until_finished()

    # Restore member 1
    restored_single, _ = infer.load_newest_checkpoint(
        tmp_path, ensemble_size=2, ensemble_select=1, model_replication=False
    )
    orig_leaves = jax.tree_util.tree_leaves(eqx.filter(ensemble, eqx.is_inexact_array))
    restored_leaves = jax.tree_util.tree_leaves(eqx.filter(restored_single, eqx.is_inexact_array))
    assert len(orig_leaves) == len(restored_leaves)
    for orig, rest in zip(orig_leaves, restored_leaves):
        assert jnp.array_equal(orig[1], rest)

    # Restore full ensemble (ensemble_select=None)
    restored_ens, _ = infer.load_newest_checkpoint(
        tmp_path, ensemble_size=2, ensemble_select=None, model_replication=True
    )
    restored_ens_leaves = jax.tree_util.tree_leaves(eqx.filter(restored_ens, eqx.is_inexact_array))
    for orig, rest in zip(orig_leaves, restored_ens_leaves):
        assert jnp.array_equal(orig, rest)


def test_cross_device_count_and_sharding_restore(tmp_path):
    """Save a checkpoint sharded across 2 devices, then restore on 1 device and on 4 devices."""
    repo_root = str(Path(__file__).resolve().parent.parent)
    ckpt_dir = tmp_path / "ckpt"
    ref_npz = tmp_path / "ref.npz"

    save_script = f"""
import sys, types
from pathlib import Path
_stub = types.ModuleType("modelutil"); _stub.DatasetTransfromSettings = object; sys.modules["modelutil"] = _stub
import equinox as eqx, jax, jax.numpy as jnp, numpy as np, orbax.checkpoint as ocp
import jax.experimental.mesh_utils as mesh_utils
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from model import OutputSequenceGenerator, model_config

assert len(jax.devices()) == 2
cfg = dict(model_config, dims=[4], depths=[1], num_transformer_layers=1, num_transformer_heads=2,
           attention_size=8, compressed_attention_q_size=8, compressed_attention_kv_size=8,
           transformer_dropout_rate=0.0, sdd_rate=0.0)
@eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
def make_ens(k):
    return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)
ensemble, state = make_ens(jax.random.split(jax.random.PRNGKey(42), 2))

mesh = Mesh(mesh_utils.create_device_mesh((2,)), axis_names=("_",))
sharded_across_2 = NamedSharding(mesh, PartitionSpec("_"))
params = jax.device_put(eqx.filter(ensemble, eqx.is_inexact_array), sharded_across_2)

mgr = ocp.CheckpointManager(Path({str(ckpt_dir)!r}), item_names=("params", "state"), metadata={{"model": cfg}})
mgr.save(5, args=ocp.args.Composite(params=ocp.args.StandardSave(params), state=ocp.args.StandardSave(state)))
mgr.wait_until_finished()

leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(params)]
np.savez({str(ref_npz)!r}, *leaves)
"""

    restore_script_template = """
import sys, types
from pathlib import Path
_stub = types.ModuleType("modelutil"); _stub.DatasetTransfromSettings = object; sys.modules["modelutil"] = _stub
import equinox as eqx, jax, jax.numpy as jnp, numpy as np
import infer
from model import model_config

expected_devices = {expected_devices}
assert len(jax.devices()) == expected_devices, len(jax.devices())
cfg = dict(model_config, dims=[4], depths=[1], num_transformer_layers=1, num_transformer_heads=2,
           attention_size=8, compressed_attention_q_size=8, compressed_attention_kv_size=8,
           transformer_dropout_rate=0.0, sdd_rate=0.0)
infer.model_config = cfg
infer.get_model_metadata = lambda: {{"model": cfg}}

restored, _ = infer.load_newest_checkpoint(
    Path({ckpt_dir!r}), ensemble_size=2, ensemble_select=None, model_replication=True
)
restored_leaves = jax.tree_util.tree_leaves(eqx.filter(restored, eqx.is_inexact_array))
ref = np.load({ref_npz!r})
assert len(restored_leaves) == len(ref.files)
for idx, leaf in enumerate(restored_leaves):
    assert np.array_equal(np.asarray(leaf), ref[f"arr_{{idx}}"])
    assert len(leaf.sharding.device_set) == expected_devices

restored_single, _ = infer.load_newest_checkpoint(
    Path({ckpt_dir!r}), ensemble_size=2, ensemble_select=0, model_replication=False
)
single_leaves = jax.tree_util.tree_leaves(eqx.filter(restored_single, eqx.is_inexact_array))
for idx, leaf in enumerate(single_leaves):
    assert np.array_equal(np.asarray(leaf), ref[f"arr_{{idx}}"][0])
    assert len(leaf.sharding.device_set) == 1
"""

    base_env = dict(os.environ)
    base_env["PYTHONPATH"] = repo_root
    base_env.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")

    # Save sharded on 2 virtual devices
    env_2 = dict(base_env, XLA_FLAGS="--xla_force_host_platform_device_count=2")
    subprocess.run([sys.executable, "-c", save_script], env=env_2, check=True)

    # Restore on 1 device (2 -> 1, sharded -> replicated)
    env_1 = dict(base_env, XLA_FLAGS="--xla_force_host_platform_device_count=1")
    subprocess.run(
        [
            sys.executable,
            "-c",
            restore_script_template.format(
                expected_devices=1, ckpt_dir=str(ckpt_dir), ref_npz=str(ref_npz)
            ),
        ],
        env=env_1,
        check=True,
    )

    # Restore on 4 devices (2 -> 4, sharded -> replicated across 4)
    env_4 = dict(base_env, XLA_FLAGS="--xla_force_host_platform_device_count=4")
    subprocess.run(
        [
            sys.executable,
            "-c",
            restore_script_template.format(
                expected_devices=4, ckpt_dir=str(ckpt_dir), ref_npz=str(ref_npz)
            ),
        ],
        env=env_4,
        check=True,
    )
