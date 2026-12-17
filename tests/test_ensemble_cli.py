"""Tests for native M>=2 stacked ensemble CLI support, averaging parity, export handling, and shared helpers."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pytest

import audio_to_midi as a2m_module
import checkpointing as checkpointing_module
import eval_metrics as eval_metrics_module
import evaluate as evaluate_module
import export as export_module
import infer as infer_module
import optim_utils as optim_utils_module
import train as train_module
import train_cli as train_cli_module
from labels import PACKED_HEAD_DIM, PACKED_HEAD_WITH_KEY_RELEASE_DIM
from model import OutputSequenceGenerator, get_model_metadata, model_config

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))


def _tiny_cfg(finger_release_head: bool = True) -> dict:
    return {
        **model_config,
        "stem": "dft-harmonic",
        "backbone": "dual-axis",
        "stem_mono": False,
        "dual_axis_dim": 16,
        "dual_axis_heads": 2,
        "num_dual_axis_layers": 1,
        "dual_axis_ffn_expansion": 2.0,
        "dft_hop_length": 40,
        "finger_release_head": finger_release_head,
    }


def _save_stacked_checkpoint(
    ckpt_dir: Path,
    *,
    ensemble_size: int,
    cfg: dict,
    step: int = 10,
) -> Path:
    @eqx.filter_vmap(out_axes=(eqx.if_array(0), eqx.if_array(0)))
    def make_ens(k):
        return eqx.nn.make_with_state(OutputSequenceGenerator)(cfg, k)

    keys = jnp.stack([jax.random.PRNGKey(100 + i) for i in range(ensemble_size)])
    model_ens, state_ens = make_ens(keys)
    # Give distinct onset head biases per member so M=2 averaging is unmistakably distinct from M=1
    biases = jnp.stack(
        [
            jnp.full_like(model_ens.decoder.onset_head.bias[0], -1.5 + 3.0 * float(i))
            for i in range(ensemble_size)
        ],
        axis=0,
    )
    model_ens = eqx.tree_at(lambda m: m.decoder.onset_head.bias, model_ens, biases)
    params = eqx.filter(model_ens, eqx.is_inexact_array)
    ema_params = checkpointing_module.init_ema_params(model_ens)

    mgr = ocp.CheckpointManager(
        ckpt_dir,
        item_names=("params", "state", "ema_params", "ema_state"),
        options=ocp.CheckpointManagerOptions(max_to_keep=2, save_interval_steps=1),
        metadata=get_model_metadata(cfg),
    )
    save_args = {
        "params": ocp.args.StandardSave(params),
        "ema_params": ocp.args.StandardSave(ema_params),
        "ema_state": ocp.args.JsonSave({"ema_step": [step] * ensemble_size}),
    }
    if jax.tree.leaves(state_ens):
        save_args["state"] = ocp.args.StandardSave(state_ens)
    mgr.save(step, args=ocp.args.Composite(**save_args))
    mgr.wait_until_finished()
    mgr.close()
    return ckpt_dir


def test_m1_checkpoint_zero_overhead_and_exact_parity(tmp_path: Path):
    cfg = _tiny_cfg(finger_release_head=True)
    ckpt_dir = _save_stacked_checkpoint(tmp_path / "ckpt_m1", ensemble_size=1, cfg=cfg)

    direct_model, direct_state = infer_module.load_newest_checkpoint(
        ckpt_dir, model_replication=False
    )
    loaded_model, loaded_state = infer_module.load_checkpoint_for_inference(
        ckpt_dir, ensemble_mode="all", model_replication=False
    )

    # Zero overhead for M=1: plain OutputSequenceGenerator, NOT wrapped in EnsembleModel
    assert isinstance(loaded_model, OutputSequenceGenerator)
    assert not isinstance(loaded_model, infer_module.EnsembleModel)
    assert infer_module.get_ensemble_size(loaded_model) == 1

    rng = np.random.default_rng(7)
    windows = rng.standard_normal((2, 2, 400)).astype(np.float32) * 0.2

    p_direct, s_direct, dpf_direct = infer_module.predict_and_stitch(
        direct_model, direct_state, windows, window_duration=0.25, overlap=0.05, batch_size=2
    )
    p_loaded, s_loaded, dpf_loaded = infer_module.predict_and_stitch(
        loaded_model, loaded_state, windows, window_duration=0.25, overlap=0.05, batch_size=2
    )
    assert dpf_direct == dpf_loaded
    np.testing.assert_array_equal(p_direct, p_loaded)
    np.testing.assert_array_equal(s_direct, s_loaded)


def test_m2_ensemble_mode_all_exact_probability_averaging_and_member_selection(
    tmp_path: Path, capsys
):
    cfg = _tiny_cfg(finger_release_head=True)
    ckpt_dir = _save_stacked_checkpoint(tmp_path / "ckpt_m2", ensemble_size=2, cfg=cfg)

    # 1. Default load_newest_checkpoint emits a loud stderr warning on M=2
    m0_warn, _ = infer_module.load_newest_checkpoint(ckpt_dir, model_replication=False)
    stderr_warn = capsys.readouterr().err
    assert "WARNING" in stderr_warn and "M=2" in stderr_warn

    # Explicit ensemble_select=0 silences the warning
    m0, s0 = infer_module.load_newest_checkpoint(
        ckpt_dir, ensemble_select=0, model_replication=False
    )
    m1, s1 = infer_module.load_newest_checkpoint(
        ckpt_dir, ensemble_select=1, model_replication=False
    )
    assert capsys.readouterr().err == ""

    # 2. load_checkpoint_for_inference(ensemble_mode="all") returns EnsembleModel(M=2) + EnsembleState
    ens_model, ens_state = infer_module.load_checkpoint_for_inference(
        ckpt_dir, ensemble_mode="all", model_replication=False
    )
    assert isinstance(ens_model, infer_module.EnsembleModel)
    assert isinstance(ens_state, infer_module.EnsembleState)
    assert infer_module.get_ensemble_size(ens_model) == 2
    assert len(ens_state) == 2
    assert infer_module.model_has_finger_release_head(ens_model) is True
    infer_module.require_finger_release_head(ens_model)

    # Wrapped loader forwarding kwargs must NOT silently downgrade ensemble_mode="all" to member 0
    wrapper_calls = []

    def wrapped_loader(path, **kwargs):
        wrapper_calls.append(kwargs)
        return infer_module.load_newest_checkpoint(path, **kwargs)

    ens_wrapped, ens_wrapped_state = infer_module.load_checkpoint_for_inference(
        ckpt_dir, ensemble_mode="all", model_replication=False, loader=wrapped_loader
    )
    assert isinstance(ens_wrapped, infer_module.EnsembleModel)
    assert isinstance(ens_wrapped_state, infer_module.EnsembleState)
    assert wrapper_calls == [{"ensemble_select": None, "model_replication": False, "config": None, "use_ema": None}]

    # 3. load_checkpoint_for_inference(ensemble_mode="member", ensemble_member=1) returns plain member 1
    sel_m1, sel_s1 = infer_module.load_checkpoint_for_inference(
        ckpt_dir, ensemble_mode="member", ensemble_member=1, model_replication=False
    )
    assert isinstance(sel_m1, OutputSequenceGenerator)
    assert infer_module.get_ensemble_size(sel_m1) == 1

    # Out-of-range member fails loudly
    with pytest.raises(IndexError, match="out of range"):
        infer_module.load_checkpoint_for_inference(
            ckpt_dir, ensemble_mode="member", ensemble_member=2, model_replication=False
        )

    rng = np.random.default_rng(19)
    windows = rng.standard_normal((3, 2, 400)).astype(np.float32) * 0.2

    # Direct _predict_window_batch on EnsembleModel returns (None, averaged_probs)
    rope_freqs = infer_module.get_cached_rope_freqs(
        infer_module.get_model_attention_size(ens_model),
        infer_module.get_model_rope_length(ens_model, window_samples=400),
    )
    ens_logits, ens_batch_probs = infer_module._predict_window_batch(
        ens_model, ens_state, windows[:2], rope_freqs
    )
    assert ens_logits is None
    assert ens_batch_probs.frame.dtype == jnp.float32

    # 4. Exact 0.5 * (p0 + p1) probability averaging in infer.predict_and_stitch (core 355 & finger-release 531)
    p0, _st0, _ = infer_module.predict_and_stitch(
        m0, s0, windows, window_duration=0.25, overlap=0.05, batch_size=2, verbose=False
    )
    p1, _st1, _ = infer_module.predict_and_stitch(
        m1, s1, windows, window_duration=0.25, overlap=0.05, batch_size=2, verbose=False
    )
    p_sel1, _, _ = infer_module.predict_and_stitch(
        sel_m1, sel_s1, windows, window_duration=0.25, overlap=0.05, batch_size=2, verbose=False
    )
    p_ens, st_ens, dpf_ens = infer_module.predict_and_stitch(
        ens_model, ens_state, windows, window_duration=0.25, overlap=0.05, batch_size=2, verbose=False
    )
    assert p_ens.shape[-1] == PACKED_HEAD_DIM
    assert not np.allclose(p0, p1), "Distinct ensemble members should produce distinct probabilities"
    np.testing.assert_array_equal(p_sel1, p1)
    np.testing.assert_allclose(p_ens, 0.5 * (p0 + p1), rtol=0.0, atol=1e-6)

    # Finger-release (531 channels) also averages all 7 heads
    p0_fr, _, _ = infer_module.predict_and_stitch(
        m0, s0, windows, window_duration=0.25, overlap=0.05, batch_size=2, include_finger_release=True, verbose=False
    )
    p1_fr, _, _ = infer_module.predict_and_stitch(
        m1, s1, windows, window_duration=0.25, overlap=0.05, batch_size=2, include_finger_release=True, verbose=False
    )
    p_ens_fr, _, _ = infer_module.predict_and_stitch(
        ens_model, ens_state, windows, window_duration=0.25, overlap=0.05, batch_size=2, include_finger_release=True, verbose=False
    )
    assert p_ens_fr.shape[-1] == PACKED_HEAD_WITH_KEY_RELEASE_DIM
    np.testing.assert_allclose(p_ens_fr, 0.5 * (p0_fr + p1_fr), rtol=0.0, atol=1e-6)

    # 5. evaluate.predict_and_stitch & evaluate.PackedWindowPredictor match infer.predict_and_stitch!
    p_eval, st_eval, dpf_eval = evaluate_module.predict_and_stitch(
        ens_model, ens_state, windows, window_duration=0.25, overlap=0.05, batch_size=2
    )
    assert dpf_eval == dpf_ens
    np.testing.assert_allclose(p_eval, p_ens, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(st_eval, st_ens, rtol=0.0, atol=1e-6)

    # PackedWindowPredictor with prepared EnsembleModel (BF16 on CPU via allow_cpu_bf16=True -> FP32 output)
    ens_prep, eff_prec = infer_module.prepare_model_for_eval(ens_model, "fp32")
    assert eff_prec == "fp32"
    assert isinstance(ens_prep, infer_module.EnsembleModel)
    audio_clip = rng.standard_normal((2, 900)).astype(np.float32) * 0.2
    packer = evaluate_module.PackedWindowPredictor(
        ens_prep, ens_state, sample_rate=1600, window_duration=0.25, overlap=0.05, batch_size=2
    )
    completed = packer.push("clip0", audio_clip) + packer.flush()
    assert len(completed) == 1
    _item, packed_stitched, packed_dpf, valid_s = completed[0]
    ref_stitched, ref_dpf, ref_valid = evaluate_module.predict_stitched_audio_array(
        ens_prep, ens_state, audio_clip, sample_rate=1600, window_duration=0.25, overlap=0.05, batch_size=2
    )
    assert valid_s == ref_valid == 900
    assert packed_dpf == ref_dpf
    np.testing.assert_allclose(packed_stitched, ref_stitched, rtol=0.0, atol=1e-6)


def test_export_cli_warns_on_m2_without_ensemble_member_and_supports_explicit_member(
    tmp_path: Path, monkeypatch, capsys
):
    cfg = _tiny_cfg(finger_release_head=True)
    ckpt_dir = _save_stacked_checkpoint(tmp_path / "ckpt_m2_export", ensemble_size=2, cfg=cfg)
    exported_biases: list[float] = []

    class _FakeCoreML:
        input_description = "samples"

        def predict(self, _inputs):
            return {"frame": np.zeros((10, 88), dtype=np.float32)}

    def fake_export_to_coreml(model, state, **kwargs):
        exported_biases.append(float(np.mean(np.asarray(model.decoder.onset_head.bias))))
        return _FakeCoreML()

    monkeypatch.setattr(export_module, "DURATION", 0.05)
    monkeypatch.setattr(export_module, "export_model_to_coreml", fake_export_to_coreml)

    prev_prng_impl = jax.config.jax_default_prng_impl
    try:
        # 1. Omitting --ensemble-member on M=2 emits a loud Core ML warning and exports member 0 (bias ~ -1.5)
        export_module.main(["--checkpoint", str(ckpt_dir), "--no-plot"])
        err_default = capsys.readouterr().err
        assert "WARNING" in err_default and "M=2" in err_default and "--ensemble-member" in err_default
        assert exported_biases[-1] == pytest.approx(-1.5, abs=1e-2)

        # 2. Explicit --ensemble-member 1 stays silent and exports member 1 (bias ~ +1.5)
        export_module.main(["--checkpoint", str(ckpt_dir), "--ensemble-member", "1", "--no-plot"])
        err_explicit = capsys.readouterr().err
        assert err_explicit == ""
        assert exported_biases[-1] == pytest.approx(1.5, abs=1e-2)

        # 3. Negative --ensemble-member rejected cleanly
        with pytest.raises(SystemExit):
            export_module.main(["--checkpoint", str(ckpt_dir), "--ensemble-member", "-1", "--no-plot"])
    finally:
        jax.config.update("jax_default_prng_impl", prev_prng_impl)


def test_ensemble_cli_arg_parsing_across_all_clis():
    import eval_phone_mic as phone_mic_mod
    import eval_phone_noise as phone_noise_mod

    # infer.py
    p_infer = infer_module.build_arg_parser()
    a_def = p_infer.parse_args(["in.wav"])
    assert eval_metrics_module.resolve_ensemble_cli_args(a_def, p_infer) == ("all", None)
    a_mem_impl = p_infer.parse_args(["in.wav", "--ensemble-member", "1"])
    assert eval_metrics_module.resolve_ensemble_cli_args(a_mem_impl, p_infer) == ("member", 1)
    a_mem_def = p_infer.parse_args(["in.wav", "--ensemble-mode", "member"])
    assert eval_metrics_module.resolve_ensemble_cli_args(a_mem_def, p_infer) == ("member", 0)
    with pytest.raises(SystemExit):
        bad = p_infer.parse_args(["in.wav", "--ensemble-mode", "all", "--ensemble-member", "1"])
        eval_metrics_module.resolve_ensemble_cli_args(bad, p_infer)
    with pytest.raises(SystemExit):
        bad_neg = p_infer.parse_args(["in.wav", "--ensemble-member", "-1"])
        eval_metrics_module.resolve_ensemble_cli_args(bad_neg, p_infer)

    # evaluate.py
    ev_def = evaluate_module.parse_args(["dataset_dir"])
    assert ev_def.ensemble_mode == "all" and ev_def.ensemble_member is None
    ev_m1 = evaluate_module.parse_args(["dataset_dir", "--ensemble-member", "1"])
    assert ev_m1.ensemble_mode == "member" and ev_m1.ensemble_member == 1
    with pytest.raises(SystemExit):
        evaluate_module.parse_args(["dataset_dir", "--ensemble-mode", "all", "--ensemble-member", "0"])

    # audio_to_midi.py
    p_a2m = a2m_module.build_arg_parser()
    a2m_args = p_a2m.parse_args(["in.wav", "--checkpoint", "ckpt_dir", "--ensemble-mode", "member", "--ensemble-member", "1"])
    assert eval_metrics_module.resolve_ensemble_cli_args(a2m_args, p_a2m) == ("member", 1)
    assert a2m_args.checkpoint == Path("ckpt_dir")
    with pytest.raises(SystemExit):
        a2m_module.main(["val_dir", "--validation", "--ensemble-member", "1"])
    with pytest.raises(SystemExit):
        a2m_module.main(["val_dir", "--validation", "--ensemble-mode", "member"])

    # scripts/eval_phone_mic.py & scripts/eval_phone_noise.py
    p_mic = phone_mic_mod.build_arg_parser()
    mic_args = p_mic.parse_args(["--maestro-dir", "m"])
    assert eval_metrics_module.resolve_ensemble_cli_args(mic_args, p_mic) == ("all", None)

    p_noise = phone_noise_mod.build_arg_parser()
    noise_args = p_noise.parse_args(["--maestro-dir", "m", "--distractor-dir", "d", "--ensemble-member", "1"])
    assert eval_metrics_module.resolve_ensemble_cli_args(noise_args, p_noise) == ("member", 1)


def test_shared_slice_audio_windows_and_train_reexports():
    # Edge cases: empty (2, 0), short clip (< 1 window), exact multi-window with overlap
    empty_win, dur = eval_metrics_module.slice_audio_windows(
        np.zeros((2, 0), dtype=np.float32), sample_rate=1600, window_duration=1.0, overlap=0.25
    )
    assert empty_win.shape == (1, 2, 1600) and dur == 1.0

    short_audio = np.ones((2, 500), dtype=np.float32)
    short_win, _ = eval_metrics_module.slice_audio_windows(
        short_audio, sample_rate=1600, window_duration=1.0, overlap=0.25
    )
    assert short_win.shape == (1, 2, 1600)
    assert np.all(short_win[0, :, :500] == 1.0)
    assert np.all(short_win[0, :, 500:] == 0.0)

    mono_1d = np.arange(10, dtype=np.float32)
    coerced = eval_metrics_module.coerce_stereo_audio_array(mono_1d)
    assert coerced.shape == (2, 10)
    np.testing.assert_array_equal(coerced[0], mono_1d)
    np.testing.assert_array_equal(coerced[1], mono_1d)

    # Verify extracted modules are re-exported identically on train
    assert train_module.setup_optimizers is optim_utils_module.setup_optimizers
    assert train_module.build_muon_dimension_numbers is optim_utils_module.build_muon_dimension_numbers
    assert train_module.resolve_training_model_config is checkpointing_module.resolve_training_model_config
    assert train_module.restore_training_checkpoint is checkpointing_module.restore_training_checkpoint
    assert train_module.parse_args is train_cli_module.parse_args
    assert train_module.build_arg_parser is train_cli_module.build_arg_parser
    assert train_module.configure_jax_compilation_cache is infer_module.configure_jax_compilation_cache
