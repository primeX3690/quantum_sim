"""
hardware_presets.py
--------------------
Single source of truth for the VERIFIED hardware calibration presets.

The numbers live in ``hardware_presets.json`` (next to this file) and are used
exactly as written: the Kraus noise model (kraus.py), the pulse noise model
(pulse_noise.py), the density-matrix helpers (hardware_profiles.py), the REST
API, the dashboard, the benchmark/report generators and the C++ (Eigen) noise
backend all read these same values -- nothing is re-typed anywhere else.

    from quantum_core._impl.noise_channel.hardware_presets import get_preset, preset_names
    p = get_preset("ibm_fez")      # dict: t1_us, t2_us, gate_time_1q_ns, ...

How the numbers enter the physics (see kraus.NoiseModel.from_profile):
    * T1/T2 relaxation over every gate duration t:  population decays as
      exp(-t/T1), coherence as exp(-t/T2)     (kraus.thermal_relaxation)
    * depolarizing channel whose AVERAGE GATE INFIDELITY equals error_1q /
      error_2q                                (kraus.depolarizing_from_gate_error)
    * symmetric readout bit flip with probability readout_error per qubit

Honest scope: the values are MEDIAN / datasheet figures, i.e. one number per
device. A real chip has per-qubit and per-pair spread; for that use
NoiseModel.from_calibration() with a full calibration dump. ``connectivity`` is
metadata -- circuits are not routed to the coupling map by the simulator.
"""
import json
import math
import os

CALIBRATION_STATEMENT = ("Noise presets calibrated from official public hardware datasheets "
                         "and IBM Quantum backend telemetry.")

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hardware_presets.json")
_REQUIRED = ("t1_us", "t2_us", "gate_time_1q_ns", "gate_time_2q_ns",
             "error_1q", "error_2q", "readout_error", "connectivity", "source")
_cache = None


def validate_preset(name, p):
    """Raise ValueError if a preset is missing fields or is unphysical."""
    missing = [k for k in _REQUIRED if k not in p]
    if missing:
        raise ValueError(f"preset '{name}' is missing fields: {missing}")
    for k in ("t1_us", "t2_us", "gate_time_1q_ns", "gate_time_2q_ns"):
        if not (isinstance(p[k], (int, float)) and math.isfinite(p[k]) and p[k] > 0):
            raise ValueError(f"preset '{name}': {k} must be a positive finite number, got {p[k]!r}")
    if p["t2_us"] > 2 * p["t1_us"] * (1 + 1e-9):
        raise ValueError(f"preset '{name}': unphysical, T2={p['t2_us']} > 2*T1={2 * p['t1_us']}")
    for k in ("error_1q", "error_2q", "readout_error"):
        if not (isinstance(p[k], (int, float)) and 0.0 <= p[k] < 1.0):
            raise ValueError(f"preset '{name}': {k} must be in [0, 1), got {p[k]!r}")
    return True


def load_presets(path=None, reload=False):
    """Return {name: preset dict} (validated). Cached after the first call."""
    global _cache
    if _cache is not None and not reload and path is None:
        return _cache
    with open(path or _PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    presets = raw["presets"]
    for name, p in presets.items():
        validate_preset(name, p)
    if path is None:
        _cache = presets
    return presets


def preset_names():
    return list(load_presets())


def get_preset(name):
    presets = load_presets()
    if name not in presets:
        raise ValueError(f"unknown hardware preset '{name}'. Options: {sorted(presets)}")
    return dict(presets[name])


def statement():
    return CALIBRATION_STATEMENT
