"""
calibration_noise.py -- hardware-calibration noise with explicit T1/T2 damping and ZZ crosstalk.

Sources of numbers
    noise_channel/hardware_presets.json        verified median datasheet / telemetry figures (used exactly as written)
    noise_channel/cached_ibm_calibration.json  per-qubit T1 / T2 / 1q error / readout (reference values unless refreshed)
ZZ crosstalk is NOT part of either file (neither publishes it).  It is therefore an explicit, user-supplied input:
    zz_khz = number (all coupled pairs) | {(a, b): kHz}      -- or None / 0 for no crosstalk
`TYPICAL_FIXED_FREQ_ZZ_KHZ` is only an ILLUSTRATIVE order of magnitude for fixed-frequency transmons; it is never applied
unless you pass it, and every report states which value was used.

Physics (units in the code comments of native_cpp/qcore_noise.hpp):
    amplitude damping   gamma  = 1 - exp(-t/T1)
    pure dephasing      lambda = 1 - exp(-2t/Tphi),  1/Tphi = 1/T2 - 1/(2 T1)
    ZZ crosstalk        U = exp(-i phi/4 Z (x) Z),   phi = 2 pi xi t   (conditional phase shift of one qubit when the
                        other toggles |0> <-> |1>), applied for every coupled pair during every scheduled layer
                        (always-on coupling, no echo / dynamical decoupling assumed).

    from noise_channel.calibration_noise import device_from_preset, CrosstalkNoiseModel
    dev = device_from_preset("ibm_fez", n_qubits=4, zz_khz=30.0)        # linear chain coupling
    model = CrosstalkNoiseModel.from_device(dev)
    run_noisy_kraus(circuit, model, shots=4000)
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np

from noise_channel import kraus as K
from noise_channel.hardware_presets import load_presets

HERE = os.path.dirname(os.path.abspath(__file__))
TYPICAL_FIXED_FREQ_ZZ_KHZ = 50.0       # illustrative only (fixed-frequency transmon scale: tens of kHz)


# ------------------------------------------------------------------------------------------------------------
# channels (C++ kernels when built, identical NumPy otherwise)
# ------------------------------------------------------------------------------------------------------------
def _cpp():
    try:
        from core_engine import cpp_backend as cb
        if cb.available() and cb.has("damping"):
            return cb._mod
    except Exception:
        pass
    return None


def damping_parameters(t1_us, t2_us, t_ns):
    """(gamma, lambda) for idling `t_ns` with the given T1/T2 (microseconds)."""
    t, t1, t2 = t_ns / 1000.0, float(t1_us), float(t2_us)
    if t < 0:
        raise ValueError("duration must be >= 0")
    if t2 > 2 * t1 * (1 + 1e-9):
        raise ValueError("unphysical: T2 > 2*T1")
    cb = _cpp()
    if cb is not None:
        g, l = cb.damping_parameters(t1, t2, t)
        return float(g), float(l)
    gamma = 0.0 if np.isinf(t1) else -np.expm1(-t / t1)
    inv_tphi = (0.0 if np.isinf(t2) else 1.0 / t2) - (0.0 if np.isinf(t1) else 1.0 / (2 * t1))
    lam = 0.0 if inv_tphi <= 0 else -np.expm1(-2.0 * t * inv_tphi)
    return float(gamma), float(lam)


def t1t2_damping_kraus(t1_us, t2_us, t_ns):
    """Kraus operators of the idle channel: amplitude damping followed by pure dephasing."""
    cb = _cpp()
    if cb is not None:
        return [np.asarray(k) for k in cb.t1t2_damping_kraus(float(t1_us), float(t2_us), t_ns / 1000.0)]
    g, l = damping_parameters(t1_us, t2_us, t_ns)
    return K.compose(K.amplitude_damping(g), K.phase_damping(l))


def zz_unitary(phi):
    """4x4 exp(-i phi/4 Z(x)Z) (basis |q_a q_b>)."""
    zz = np.array([1.0, -1.0, -1.0, 1.0])
    return np.diag(np.exp(-1j * phi / 4.0 * zz))


def zz_phase(xi_khz, t_ns):
    """phi = 2 pi xi t."""
    return 2.0 * np.pi * (xi_khz * 1e3) * (t_ns * 1e-9)


# ------------------------------------------------------------------------------------------------------------
@dataclass
class CalibratedDevice:
    name: str
    n_qubits: int
    t1_us: list
    t2_us: list
    err_1q: list
    err_2q: float
    readout: list
    t_1q_ns: float
    t_2q_ns: float
    coupling: list = field(default_factory=list)       # [(a, b), ...]
    zz_khz: dict = field(default_factory=dict)         # {(a, b): kHz}
    source: str = ""
    zz_source: str = "none"

    def describe(self):
        return {"name": self.name, "n_qubits": self.n_qubits, "T1_us": self.t1_us, "T2_us": self.t2_us,
                "err_1q": self.err_1q, "err_2q": self.err_2q, "readout": self.readout,
                "t_1q_ns": self.t_1q_ns, "t_2q_ns": self.t_2q_ns, "coupling": self.coupling,
                "zz_khz": {f"{a}-{b}": v for (a, b), v in self.zz_khz.items()}, "source": self.source,
                "zz_source": self.zz_source}


def _chain(n):
    return [(i, i + 1) for i in range(n - 1)]


def _zz_map(coupling, zz_khz):
    if zz_khz is None:
        return {}, "none"
    if isinstance(zz_khz, dict):
        out = {tuple(sorted(k)): float(v) for k, v in zz_khz.items()}
        for k in out:
            if k not in {tuple(sorted(c)) for c in coupling}:
                raise ValueError(f"ZZ value given for uncoupled pair {k}")
        return out, "user-supplied per pair"
    v = float(zz_khz)
    if v < 0:
        raise ValueError("zz_khz must be >= 0")
    return ({tuple(sorted(c)): v for c in coupling} if v else {}), ("user-supplied uniform value" if v else "none")


def device_from_preset(name, n_qubits, coupling=None, zz_khz=None):
    """Uniform device built from one verified preset in hardware_presets.json (median figures, used as written)."""
    presets = load_presets()
    name = K.PRESET_ALIASES.get(name, name)
    if name not in presets:
        raise ValueError(f"unknown preset '{name}'. Options: {sorted(presets)}")
    p = presets[name]
    coupling = _chain(n_qubits) if coupling is None else [tuple(c) for c in coupling]
    zz, zsrc = _zz_map(coupling, zz_khz)
    return CalibratedDevice(name, n_qubits, [p["t1_us"]] * n_qubits, [p["t2_us"]] * n_qubits,
                            [p["error_1q"]] * n_qubits, p["error_2q"], [p["readout_error"]] * n_qubits,
                            p["gate_time_1q_ns"], p["gate_time_2q_ns"], coupling, zz, p["source"], zsrc)


def device_from_ibm_cache(path=None, coupling=None, zz_khz=None, t_1q_ns=50.0, t_2q_ns=400.0):
    """Per-qubit device from cached_ibm_calibration.json (or a live dump in the same schema)."""
    path = path or os.path.join(HERE, "cached_ibm_calibration.json")
    with open(path, encoding="utf-8") as f:
        cal = json.load(f)
    qs = sorted(cal["qubits"], key=lambda q: q["index"])
    n = len(qs)
    err2 = cal.get("two_qubit_gate_error_ecr_typical", 7e-3)
    if isinstance(err2, dict):
        err2 = next((v for v in err2.values() if isinstance(v, (int, float))), 7e-3)
    coupling = _chain(n) if coupling is None else [tuple(c) for c in coupling]
    zz, zsrc = _zz_map(coupling, zz_khz)
    return CalibratedDevice(str(cal.get("backend_name", "ibm-cache")), n, [q["T1_us"] for q in qs],
                            [min(q["T2_us"], 2 * q["T1_us"]) for q in qs],
                            [q["single_qubit_gate_error"] for q in qs], float(err2),
                            [q["readout_error"] for q in qs], t_1q_ns, t_2q_ns, coupling, zz,
                            "cached_ibm_calibration.json" + (" (" + str(cal["fetched_at"]) + ")" if cal.get("fetched_at") else
                                                              " (cached reference values, not a live pull)"), zsrc)


# ------------------------------------------------------------------------------------------------------------
class CrosstalkNoiseModel(K.NoiseModel):
    """NoiseModel + always-on ZZ crosstalk. Plugs into run_noisy_kraus (density-matrix and trajectory methods)."""

    def __init__(self, name="custom"):
        super().__init__(name)
        self.zz = {}                        # {(a, b): kHz}

    @classmethod
    def from_device(cls, dev, engine="auto"):
        m = cls(dev.name)
        m.engine = engine
        if len(set(dev.t1_us)) == 1 and len(set(dev.err_1q)) == 1 and len(set(dev.readout)) == 1:
            m.set_relaxation(dev.t1_us[0], dev.t2_us[0])
            m.set_readout_error(dev.readout[0])
        else:
            for i in range(dev.n_qubits):
                m.set_relaxation(dev.t1_us[i], dev.t2_us[i], qubit=i)
                m.set_readout_error(dev.readout[i], qubit=i)
        m.add_gate_error(K.depolarizing_from_gate_error(float(np.mean(dev.err_1q)), 1, engine=engine),
                         gates=["h", "x", "y", "sx", "rx", "ry", "u3"])
        m.add_gate_error(K.depolarizing_from_gate_error(float(dev.err_2q), 2, engine=engine),
                         gates=["cnot", "cz", "swap", "cphase", "iswap"])
        m.set_durations(dev.t_1q_ns, dev.t_2q_ns)
        m.zz = dict(dev.zz_khz)
        m.device = dev
        return m

    def compile_circuit(self, circuit):
        from noise_channel.dynamic_noise import compile_dynamic
        return compile_dynamic(self, circuit)       # same scheduling as NoiseModel.compile_circuit + ZZ layers
