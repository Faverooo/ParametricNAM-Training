import json
import subprocess

import numpy as np
import pytest
import torch

from export_pnam import captured_dial_pairs, export, validate_dial_mapping
from nam_param.dataset import ParametricNAMDataset, _write_wav_mono_f32_pcm24
from nam_param.variants import build_a1_parametric_variant
from run_training import main, stage_dataset


@pytest.mark.parametrize("shared_reference", [False, True])
@pytest.mark.parametrize("target_name", ["loopback.wav", "LOOPBACK.WAV"])
def test_capture_inputs_survive_staging_and_pair_with_their_targets(tmp_path, shared_reference, target_name):
    source = tmp_path / "capture"
    staged = tmp_path / "staged"
    source.mkdir()
    staged.mkdir()
    reference_name = "input.wav" if shared_reference else "reference.wav"
    reference_folder = tmp_path if shared_reference else source
    reference = reference_folder / reference_name
    _write_wav_mono_f32_pcm24(reference, np.full(10000, 0.1, dtype=np.float32), 48000)
    for filename, amplitude in {
        "input-a.wav": 0.2,
        "input-b.wav": 0.3,
        target_name: 0.4,
        "target-b.wav": 0.5,
    }.items():
        _write_wav_mono_f32_pcm24(source / filename, np.full(10000, amplitude, dtype=np.float32), 48000)
    manifest = source / "manifest.json"
    manifest.write_text(json.dumps({
        **({} if shared_reference else {"x": reference_name}),
        "sample_rate": 48000,
        "knob_names": ["gain"],
        "train": [{"x": "input-a.wav", "y": target_name, "g": [0.2]}],
        "test": [{"x": "input-b.wav", "y": "target-b.wav", "g": [0.8]}],
    }))

    document = stage_dataset(manifest, staged)
    take = document["train"][0]
    assert take["x"].casefold() != take["y"].casefold()
    assert (staged / "input.wav").read_bytes() == reference.read_bytes()
    training = ParametricNAMDataset(staged, segment_samples=512, receptive_field=1)
    x, y, _ = training[0]
    assert np.allclose(x, 0.2) and np.allclose(y, 0.4)

    test = ParametricNAMDataset(staged, split="full", load_full=True)
    x, y, _ = test[0]
    assert np.allclose(x, 0.3) and np.allclose(y, 0.5)


def test_train_with_numbered_takes_and_silent_targets(tmp_path):
    from train_param import main as train

    audio = np.full(10000, 0.2, dtype=np.float32)
    _write_wav_mono_f32_pcm24(tmp_path / "input.wav", audio)
    _write_wav_mono_f32_pcm24(tmp_path / "take1.wav", np.zeros_like(audio))
    _write_wav_mono_f32_pcm24(tmp_path / "take2.wav", audio)
    _write_wav_mono_f32_pcm24(tmp_path / "take3.wav", audio, 44100)
    (tmp_path / "manifest.json").write_text(json.dumps({
        "sample_rate": 48000,
        "knob_names": ["gain"],
        "train": [{"y": "take1.wav", "g": [0]}, {"y": "take2.wav", "g": [1]}],
        "test": [{"y": "take3.wav", "g": [0.5]}],
    }))
    out = tmp_path / "model"
    args = [
        "--dataset", str(tmp_path), "--out", str(out), "--steps", "1", "--device", "cpu",
        "--variant", "film_linear", "--channels", "2,1", "--batch-size", "2",
        "--segment-samples", "1000", "--loss", "esr_dual", "--energy-floor-db", "30",
    ]
    with pytest.raises(ValueError, match="take3.wav sr 44100"):
        train(args)
    assert not (out / "best.pt").exists()
    assert not (out / "train_state.pt").exists()

    _write_wav_mono_f32_pcm24(tmp_path / "take3.wav", audio)
    report = train(args)
    assert report["steps_this_run"] == 1
    assert np.isfinite(report["mean_val_esr_floored"])
    assert (out / "best.pt").is_file()


def test_wrapper_retries_repaired_dataset_in_same_output(tmp_path, monkeypatch, capsys):
    audio = np.full(10000, 0.2, dtype=np.float32)
    _write_wav_mono_f32_pcm24(tmp_path / "input.wav", audio)
    _write_wav_mono_f32_pcm24(tmp_path / "train.wav", audio)
    holdout = tmp_path / "holdout.wav"
    _write_wav_mono_f32_pcm24(holdout, audio, 44100)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "sample_rate": 48000, "knob_names": ["gain"],
        "train": [{"y": "train.wav", "g": [0]}],
        "test": [{"y": "holdout.wav", "g": [1]}],
    }))
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"amplifier": "Test amp", "controls": [
        {"id": "gain", "label": "Gain", "min": 0, "max": 10, "default": 5, "model_min": 0, "model_max": 1},
    ]}))
    output = tmp_path / "run"
    monkeypatch.setattr("sys.argv", [
        "run_training.py", "--manifest", str(manifest), "--profile", str(profile), "--out", str(output),
        "--device", "cpu", "--steps", "1", "--batch-size", "1",
    ])
    with pytest.raises(subprocess.CalledProcessError):
        main()
    assert not (output / "train_state.pt").exists()
    run_config = output / "run_config.json"
    failed_config = run_config.read_bytes()

    _write_wav_mono_f32_pcm24(holdout, audio)
    main()
    accepted_config = run_config.read_bytes()
    assert accepted_config != failed_config
    assert (output / "model.pnam").is_file()
    assert (output / "train_state.pt").is_file()

    _write_wav_mono_f32_pcm24(holdout, audio * 0.5)
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    assert "belongs to a different configuration or manifest" in capsys.readouterr().err
    assert run_config.read_bytes() == accepted_config


def test_incomplete_profile_is_rejected_before_training_or_export(tmp_path, monkeypatch, capsys):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({
        "amplifier": "Test amp",
        "controls": [{"id": "gain", "label": "Gain", "min": 0, "max": 10, "default": 5, "model_max": 1}],
    }))
    output = tmp_path / "run"
    missing = tmp_path / "missing"
    monkeypatch.setattr("sys.argv", [
        "run_training.py", "--profile", str(profile), "--manifest", str(missing), "--out", str(output),
    ])
    with pytest.raises(SystemExit) as failure:
        main()
    assert failure.value.code == 2
    assert "model_min" in capsys.readouterr().err
    assert not output.exists()

    model = tmp_path / "model.pnam"
    with pytest.raises(ValueError, match="model_min"):
        export(missing, profile, model)
    assert not model.exists()


def test_profile_mapping_must_match_captured_dials(tmp_path):
    profile = {"amplifier": "Test amp", "controls": [
        {"id": "gain", "label": "Gain", "min": 2, "max": 10, "default": 6, "model_min": 0.2, "model_max": 1.0},
    ]}
    pairs = captured_dial_pairs({"train": [{"knobs_dial": [10], "g": [1.0]}]})
    validate_dial_mapping(profile, pairs)
    profile["controls"][0]["model_max"] = 2
    with pytest.raises(ValueError, match="mapping for control gain"):
        validate_dial_mapping(profile, pairs)

    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile))
    checkpoint = tmp_path / "best.pt"
    torch.save({"config": {
        "format": "parametric_nam_a1", "variant": "film_linear", "knob_names": ["gain"],
        "metadata": {"captured_dial_pairs": pairs},
    }}, checkpoint)
    output = tmp_path / "model.pnam"
    with pytest.raises(ValueError, match="mapping for control gain"):
        export(checkpoint, profile_path, output)
    assert not output.exists()


def test_failed_export_preserves_previous_model(tmp_path, monkeypatch):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"amplifier": "Test amp", "controls": [
        {"id": "gain", "label": "Gain", "min": 0, "max": 10, "default": 5, "model_min": 0, "model_max": 1},
    ]}))
    checkpoint = tmp_path / "best.pt"
    build_a1_parametric_variant(
        variant="film_linear", knob_dim=1, knob_names=["gain"], channels=(2, 1),
    ).export_parametric(checkpoint)
    output = tmp_path / "model.pnam"
    export(checkpoint, profile, output)
    original = output.read_bytes()
    files = set(tmp_path.iterdir())

    def partial_write(document, file, **kwargs):
        file.write('{"format": ')
        raise OSError("simulated write failure")

    monkeypatch.setattr("export_pnam.json.dump", partial_write)
    with pytest.raises(OSError, match="simulated write failure"):
        export(checkpoint, profile, output)
    assert output.read_bytes() == original
    assert set(tmp_path.iterdir()) == files
