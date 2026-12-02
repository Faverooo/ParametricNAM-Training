"""Convert a ParametricNAM film_linear checkpoint and control profile to PNAM v1."""

import argparse
import json
import math
from pathlib import Path
import struct
import tempfile

import numpy as np
import torch


def _profile_float(control, key):
    value = control.get(key)
    if type(value) in (int, float):
        try:
            rounded = struct.unpack("f", struct.pack("f", value))[0]
            if math.isfinite(rounded):
                return rounded
        except (OverflowError, struct.error):
            pass
    raise ValueError(f"Control {control['id']} requires a finite float32 {key}")


def load_profile(path: Path) -> dict:
    profile = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or not isinstance(profile.get("amplifier"), str) or not profile["amplifier"].strip():
        raise ValueError("Profile requires an amplifier name")
    controls = profile.get("controls")
    if not isinstance(controls, list) or not 1 <= len(controls) <= 8:
        raise ValueError("Profile requires one to eight controls")
    ids = set()
    for control in controls:
        if not isinstance(control, dict) or any(
            not isinstance(control.get(key), str) or not control[key].strip()
            for key in ("id", "label")
        ):
            raise ValueError("Each profile control requires an ID and label")
        if control["id"] in ids:
            raise ValueError(f"Duplicate profile control ID: {control['id']}")
        ids.add(control["id"])
        minimum, maximum, default, model_min, model_max = (
            _profile_float(control, key) for key in ("min", "max", "default", "model_min", "model_max")
        )
        if (not minimum <= default <= maximum or minimum >= maximum
                or maximum - minimum > float(np.finfo(np.float32).max) or model_min >= model_max):
            raise ValueError(f"Invalid range or default for control {control['id']}")
        if "capture_step" in control and _profile_float(control, "capture_step") <= 0:
            raise ValueError(f"Control {control['id']} requires a positive capture_step")
    return profile


def captured_dial_pairs(manifest):
    return [
        (entry["knobs_dial"], entry["g"])
        for split in ("train", "test")
        for entry in manifest.get(split) or []
        if "knobs_dial" in entry
    ]


def validate_dial_mapping(profile, dial_pairs):
    controls = profile["controls"]
    for dials, model_values in dial_pairs:
        if (not isinstance(dials, (list, tuple)) or not isinstance(model_values, (list, tuple))
                or len(dials) != len(controls) or len(model_values) != len(controls)):
            raise ValueError("Captured dial and model values must match the profile control order")
        for control, dial, model_value in zip(controls, dials, model_values):
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in (dial, model_value)):
                raise ValueError(f"Invalid recorded dial or model value for control {control['id']}")
            lower, upper = control["min"], control["max"]
            model_min, model_max = control["model_min"], control["model_max"]
            expected = model_min + (model_max - model_min) * ((dial - lower) / (upper - lower))
            if not lower <= dial <= upper or not math.isclose(expected, model_value, rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError(f"Profile mapping for control {control['id']} disagrees with the recording at dial {dial}")


def suggested_output_trim(peak: float, target_dbfs: float = -0.5) -> float:
    if not math.isfinite(peak) or peak < 0 or not math.isfinite(target_dbfs) or target_dbfs > 0:
        raise ValueError("Invalid peak or target level")
    if peak < 0.001:
        return 0.0
    return max(-24.0, min(24.0, target_dbfs - 20.0 * math.log10(peak)))


def export(checkpoint_path: Path, profile_path: Path, output_path: Path, *,
           output_trim_db: float | None = None, dial_pairs=()) -> None:
    profile = load_profile(profile_path)
    numpy_scalars = [(np._core.multiarray.scalar, "numpy._core.multiarray.scalar"),
                     (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
                     np.dtype, type(np.dtype("float32")), type(np.dtype("float64"))]
    with torch.serialization.safe_globals(numpy_scalars):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["format"] != "parametric_nam_a1" or config["variant"] != "film_linear":
        raise ValueError("Expected a ParametricNAM A1 film_linear checkpoint")

    controls = profile["controls"]
    if [control["id"] for control in controls] != config["knob_names"]:
        raise ValueError("Control IDs must match the checkpoint order")
    validate_dial_mapping(profile, config.get("metadata", {}).get("captured_dial_pairs", ()))
    validate_dial_mapping(profile, dial_pairs)

    state = checkpoint["state_dict"]
    films = []
    for index in range(config["n_knob_layers"]):
        prefix = f"knob_projections.{index}."
        scale = state[prefix + "scale.weight"]
        shift = state[prefix + "shift.weight"]
        bias = state.get(prefix + "shift.bias", torch.zeros(scale.shape[0]))
        films.append({"scale": scale.tolist(), "shift": shift.tolist(), "bias": bias.tolist()})

    base = dict(checkpoint["base_nam"], sample_rate=config["sample_rate"])
    document = {
        "format": "pnam",
        "version": 1,
        "amplifier": profile["amplifier"],
        "controls": controls,
        "base_nam": base,
        "film_linear": films,
    }
    if output_trim_db is not None:
        if not math.isfinite(output_trim_db) or not -24.0 <= output_trim_db <= 24.0:
            raise ValueError("Output trim must be between -24 and 24 dB")
        document["output_trim_db"] = output_trim_db
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(document, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            file.write("\n")
        temporary.replace(output_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--output-trim-db", type=float)
    parser.add_argument("--manifest", type=Path, help="Check captured dial values when exporting an older checkpoint")
    args = parser.parse_args()
    dial_pairs = captured_dial_pairs(json.loads(args.manifest.read_text(encoding="utf-8"))) if args.manifest else ()
    export(args.checkpoint, args.profile, args.output, output_trim_db=args.output_trim_db, dial_pairs=dial_pairs)
