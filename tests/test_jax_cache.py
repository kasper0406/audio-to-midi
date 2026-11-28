import os
import subprocess
import sys
import types
from pathlib import Path

if "modelutil" not in sys.modules:
    _stub = types.ModuleType("modelutil")
    _stub.DatasetTransfromSettings = object
    sys.modules["modelutil"] = _stub

import train as train_module


def test_configure_jax_compilation_cache_disabled_on_empty_or_none():
    assert train_module.configure_jax_compilation_cache(None) is None
    assert train_module.configure_jax_compilation_cache("") is None
    assert train_module.configure_jax_compilation_cache("   ") is None


def test_configure_jax_compilation_cache_writes_entries_in_fresh_process(tmp_path):
    """Configuring the persistent cache in a fresh process must populate disk cache entries."""
    repo_root = str(Path(__file__).resolve().parent.parent)
    cache_dir = tmp_path / "custom_jax_cache"

    script = f"""
import sys, types
from pathlib import Path
_stub = types.ModuleType("modelutil"); _stub.DatasetTransfromSettings = object; sys.modules["modelutil"] = _stub
import jax, jax.numpy as jnp
from train import configure_jax_compilation_cache

jax.threefry_partitionable(True)
resolved = configure_jax_compilation_cache({str(cache_dir)!r})
assert resolved == Path({str(cache_dir)!r}).resolve()
assert jax.config.jax_compilation_cache_dir == str(resolved)
assert jax.config.jax_persistent_cache_min_entry_size_bytes == -1
assert jax.config.jax_persistent_cache_min_compile_time_secs == 0
assert jax.config.jax_persistent_cache_enable_xla_caches == "xla_gpu_per_fusion_autotune_cache_dir"

fn = jax.jit(lambda x: x * 2.0 + 1.0)
out = fn(jnp.ones((8,), dtype=jnp.float32))
out.block_until_ready()
entries = list(resolved.iterdir())
assert len(entries) > 0, f"Expected persistent cache entries in {{resolved}}"
"""

    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


def test_train_cli_exposes_jax_cache_dir_flag_and_env_var(tmp_path):
    repo_root = str(Path(__file__).resolve().parent.parent)
    env_cache = str(tmp_path / "env_cache")

    script = """
import sys, types
_stub = types.ModuleType("modelutil"); _stub.DatasetTransfromSettings = object; sys.modules["modelutil"] = _stub
import train
sys.argv = ["train.py", "--help"]
try:
    train.main()
except SystemExit as e:
    assert e.code == 0
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root
    env["JAX_COMPILATION_CACHE_DIR"] = env_cache
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
    assert "--jax-cache-dir" in proc.stdout
    assert "JAX_COMPILATION_CACHE_DIR" in proc.stdout
