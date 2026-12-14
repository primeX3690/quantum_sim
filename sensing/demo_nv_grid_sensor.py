"""
demo_nv_grid_sensor.py -- simulated NV-diamond current sensor on a 50 Hz power conductor.

    python -m sensing.demo_nv_grid_sensor                 # writes reports/sensing/
    python -m sensing.demo_nv_grid_sensor --seed 3 --no-plots

Chain: conductor current -> Biot-Savart field -> NV resonances (full spin-1 Hamiltonian with misalignment and
temperature drift) -> Ramsey photon counts (finite pulses, T2*, 14N hyperfine, shot noise, laser noise)
-> Bayesian decoder with feed-forward microwave tracking -> current waveform, harmonics, fault, temperature.

The decoder does NOT get the truth parameters: it assumes aligned axes, a different T2*, no pulse-amplitude
error, and learns geometry from a noisy calibration against a reference current.
Everything here is SIMULATED; it is a design study, not a measurement.
"""
import argparse
import json
import os
from dataclasses import dataclass, asdict
import numpy as np
from sensing import protocols, sensors
from sensing.sensors import GAMMA_E, DD_DT, D_ZFS_300K, A14_PAR
from sensing import signal_processor as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    # conductor
    f_line: float = 50.0
    i_rms: float = 400.0
    harmonics: tuple = ((3, 0.04, 0.6), (5, 0.03, -1.1), (7, 0.02, 2.0))   # order, relative amplitude, phase
    distance_m: float = 0.08
    fault_time: float = 0.12
    clear_time: float = 0.20              # breaker opens at the first current zero after this time
    fault_multiple: float = 4.0
    fault_dc_tau: float = 0.045
    duration: float = 0.30
    # sensor
    bias_field_t: float = 15e-3
    misalignment_rad: float = np.deg2rad(1.5)
    rabi_hz: float = 20e6
    amp_error: float = 0.03               # unknown to the decoder
    t2_star_true: float = 0.9e-6
    t2_star_assumed: float = 1.0e-6       # datasheet-style first guess, replaced by the calibration fit
    amp_error_assumed: float = 0.0        # likewise
    lock_chi2: float = 12.0               # reduced chi^2 above which a sample is rejected
    photons_bright: float = 1.0e7         # detected photons per shot (ensemble)
    contrast: float = 0.015
    laser_noise: float = 5e-5             # residual common-mode intensity noise after referencing
    temp_drift_k: float = 0.5
    fault_heating_k: float = 2.0
    # timing
    sample_period: float = 200e-6
    shots_per_setting: int = 6
    taus: tuple = (30e-9, 120e-9, 463e-9)


HYPERFINE = (A14_PAR, 0.0, -A14_PAR)


def current_waveform(cfg, t):
    """Line current [A]: load current with harmonics, asymmetrical fault (with decaying DC), then breaker open."""
    t = np.asarray(t, float)
    w = 2 * np.pi * cfg.f_line
    peak = np.sqrt(2) * cfg.i_rms
    load = peak * np.cos(w * t)
    for order, amp, phase in cfg.harmonics:
        load = load + peak * amp * np.cos(order * w * t + phase)

    def fault(tt):
        a = w * cfg.fault_time
        return cfg.fault_multiple * peak * (np.cos(w * tt) - np.cos(a) * np.exp(-(tt - cfg.fault_time) / cfg.fault_dc_tau))

    out = np.where(t < cfg.fault_time, load, load + fault(t))
    # current interruption at the first zero crossing after clear_time
    probe = np.arange(cfg.clear_time, cfg.clear_time + 2.0 / cfg.f_line, 1e-6)
    ldp = peak * np.cos(w * probe)
    for order, amp, phase in cfg.harmonics:
        ldp = ldp + peak * amp * np.cos(order * w * probe + phase)
    y = ldp + fault(probe)
    cross = np.nonzero(np.sign(y[1:]) != np.sign(y[:-1]))[0]
    t_open = probe[cross[0] + 1] if cross.size else np.inf
    return np.where(t >= t_open, 0.0, out)


def temperature(cfg, t):
    heating = cfg.fault_heating_k * np.clip((t - cfg.fault_time) / (cfg.clear_time - cfg.fault_time), 0, 1)
    return 300.0 + cfg.temp_drift_k * t / cfg.duration + heating


def nv_resonances(cfg, b_axis, temp):
    """Exact (f_minus, f_plus) for arrays of field and temperature: batched 3x3 diagonalisation."""
    Sx, _, Sz = sensors.spin_matrices(1)
    b = np.atleast_1d(np.asarray(b_axis, float))
    D = D_ZFS_300K + DD_DT * (np.broadcast_to(temp, b.shape) - 300.0)
    th = cfg.misalignment_rad
    H = (D[:, None, None] * (Sz @ Sz) + GAMMA_E * b[:, None, None] * (np.cos(th) * Sz + np.sin(th) * Sx))
    e = np.linalg.eigvalsh(H)                       # for gamma*B < D the lowest state is ms = 0 like
    return e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]


class Sensor:
    """Simulated hardware: given microwave frequencies and shot times, returns photon counts."""

    def __init__(self, cfg, rng, current_fn):
        self.cfg, self.rng, self.current = cfg, rng, current_fn

    def field(self, t):
        return self.cfg.bias_field_t + sensors.wire_field(self.current(t), self.cfg.distance_m)

    def resonances(self, t):
        return nv_resonances(self.cfg, self.field(t), temperature(self.cfg, t))

    def ramsey_counts(self, t_shots, transition, mw_freqs, tau, phase, gain):
        c = self.cfg
        f = self.resonances(t_shots)[transition]
        p = protocols.ramsey_probability(f - mw_freqs, tau, c.rabi_hz, phase, c.amp_error,
                                         t2_star=c.t2_star_true, offsets_hz=HYPERFINE)
        mean = c.photons_bright * (1 - c.contrast * p) * gain
        return float(self.rng.poisson(mean).sum())

    def sweep_counts(self, t_shots, mw_freqs, rabi_hz, gain):
        c = self.cfg
        f = self.resonances(t_shots)[0]
        p = np.zeros_like(f)
        for off in HYPERFINE:
            p += protocols.pulsed_odmr_probability(f + off - mw_freqs, rabi_hz, 0.5 / rabi_hz, c.amp_error) / 3
        return self.rng.poisson(c.photons_bright * (1 - c.contrast * p) * gain).astype(float)


class Decoder:
    """Everything the instrument's firmware may know."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.photons = sp.PhotonModel(cfg.photons_bright, cfg.photons_bright * (1 - cfg.contrast))
        self.settings = [(tau, ph) for tau in cfg.taus for ph in (0.0, np.pi / 2)]
        self.est = sp.BayesianFieldEstimator(
            np.linspace(-15e6, 15e6, 3001),
            lambda d, s: protocols.ramsey_probability(d, s[0], cfg.rabi_hz, s[1], cfg.amp_error_assumed,
                                                      t2_star=cfg.t2_star_assumed, offsets_hz=HYPERFINE),
            self.photons)

    def measure(self, sensor, t0, predict_f, gain):
        """One tracked sample: both transitions, all settings, interleaved shots. predict_f(t) -> (f-, f+)."""
        c = self.cfg
        M, ns = c.shots_per_setting, len(self.settings)
        # Palindromic interleave: the 2*ns (transition, setting) slots run forwards, then backwards, ... so every
        # setting has the SAME mean time (the middle of the sample). A field that ramps inside the sample then
        # cannot turn into a setting-dependent phase bias.
        total = 2 * ns * M
        times = t0 + (np.arange(total) + 0.5) * c.sample_period / total
        order = np.concatenate([np.arange(2 * ns) if m % 2 == 0 else np.arange(2 * ns)[::-1] for m in range(M)])
        out = []
        for tr in (0, 1):
            self.est.reset()
            for k, (tau, ph) in enumerate(self.settings):
                ts = times[order == tr + 2 * k]
                counts = sensor.ramsey_counts(ts, tr, predict_f(ts)[tr], tau, ph, gain)
                self.est.update((tau, ph), counts, M)
            delta, std = self.est.mean(), self.est.std()
            fisher = sp.fisher_information(self.est.model, delta, self.settings, M, self.photons, step=2e3)
            out.append({"delta": delta, "std": std, "crb": sp.cramer_rao_std(fisher),
                        "chi2": self.est.reduced_chi2(), "edge": abs(self.est.map()) > 14e6})
        return out

    def acquire(self, sensor, t0, freqs, gain):
        """Wide-band pulsed-ODMR sweep of the f- transition; returns (resonance, time at which it was seen)."""
        c = self.cfg
        rabi = 10e6
        times = t0 + (np.arange(freqs.size) + 0.5) * c.sample_period / freqs.size
        counts = sensor.sweep_counts(times, freqs, rabi, gain)
        grid = np.arange(freqs[0], freqs[-1], 0.25e6)
        model = np.zeros((grid.size, freqs.size))
        for off in HYPERFINE:
            model += protocols.pulsed_odmr_probability(grid[:, None] + off - freqs[None, :], rabi, 0.5 / rabi) / 3
        model = self.photons.mean(model)
        res = float(grid[np.argmin(np.sum((counts - model) ** 2 / model, axis=1))])
        return res, float(np.interp(res, freqs, times))


def calibrate_pulses(cfg, seed):
    """Fit T2* and the pulse-amplitude error from Ramsey counts at known microwave detunings (zero current)."""
    rng = np.random.default_rng(seed + 500)
    quiet = Config(**{**asdict(cfg), "temp_drift_k": 0.0, "fault_time": 10.0, "clear_time": 11.0})
    sensor = Sensor(quiet, rng, lambda t: np.zeros(np.shape(t)))
    f_res = sensor.resonances(np.zeros(1))[0][0]          # located beforehand by CW-ODMR
    photons = sp.PhotonModel(cfg.photons_bright, cfg.photons_bright * (1 - cfg.contrast))
    offsets = np.arange(-2e6, 2.01e6, 0.25e6)
    taus = (30e-9, 120e-9, 250e-9, 463e-9, 700e-9)
    shots = 400
    data = [(off, tau, ph, sensor.ramsey_counts(np.zeros(shots), 0, np.full(shots, f_res - off), tau, ph, 1.0))
            for off in offsets for tau in taus for ph in (0.0, np.pi / 2)]
    best = None
    for t2 in np.arange(0.6e-6, 1.41e-6, 0.02e-6):
        for err in np.arange(-0.06, 0.0601, 0.005):
            chi = 0.0
            for off, tau, ph, counts in data:
                mu = photons.mean(protocols.ramsey_probability(off, tau, cfg.rabi_hz, ph, err, t2_star=t2,
                                                               offsets_hz=HYPERFINE), shots)
                chi += (counts - mu) ** 2 / mu
            if best is None or chi < best[0]:
                best = (float(chi), float(t2), float(err))
    return {"t2_star_s": best[1], "amp_error": best[2], "reduced_chi2": best[0] / (len(data) - 2)}


def calibrate(cfg, seed):
    """Measure bias field, zero-field splitting and the field-per-ampere factor with a known DC current."""
    rng = np.random.default_rng(seed + 1000)
    ref_current = np.sqrt(2) * cfg.i_rms
    readings = {}
    cold = Config(**{**asdict(cfg), "temp_drift_k": 0.0, "fault_time": 10.0, "clear_time": 11.0})
    for amps in (0.0, ref_current, -ref_current):
        sensor = Sensor(cold, rng, lambda t, a=amps: np.full(np.shape(t), a))
        dec = Decoder(cold)
        fm, fp = nv_resonances(cold, sensor.field(np.zeros(1)), 300.0)     # coarse start, as after a sweep
        start = np.array([round(fm[0] / 1e6) * 1e6, round(fp[0] / 1e6) * 1e6])
        vals = []
        for i in range(100):
            r = dec.measure(sensor, i * cold.sample_period,
                            lambda ts: (np.full(ts.shape, start[0]), np.full(ts.shape, start[1])), 1.0)
            vals.append([start[0] + r[0]["delta"], start[1] + r[1]["delta"]])
        f_minus, f_plus = np.mean(vals, axis=0)
        readings[amps] = ((f_plus - f_minus) / (2 * GAMMA_E), 0.5 * (f_plus + f_minus))
    return {"bias_t": readings[0.0][0], "zfs_hz": readings[0.0][1],
            "tesla_per_amp": (readings[ref_current][0] - readings[-ref_current][0]) / (2 * ref_current)}


def run(cfg=None, seed=1):
    cfg = cfg or Config()
    rng = np.random.default_rng(seed)
    pulses = calibrate_pulses(cfg, seed)
    cfg = Config(**{**asdict(cfg), "t2_star_assumed": pulses["t2_star_s"], "amp_error_assumed": pulses["amp_error"]})
    cal = calibrate(cfg, seed)
    cal["pulse_fit"] = pulses
    n = int(round(cfg.duration / cfg.sample_period))
    t_mid = (np.arange(n) + 0.5) * cfg.sample_period
    fine_t = np.arange(0, cfg.duration, 2e-6)
    fine_i = current_waveform(cfg, fine_t)
    sensor = Sensor(cfg, rng, lambda t: np.interp(t, fine_t, fine_i))
    dec = Decoder(cfg)
    D_track = sp.ScalarKalman(cal["zfs_hz"], (100e3) ** 2, (1.5e3) ** 2)

    b_hat = np.full(n, np.nan)          # total axial field estimate
    sig = np.full(n, np.nan)
    crb = np.full(n, np.nan)
    d_hat = np.full(n, np.nan)
    state = np.array(["tracking"] * n, dtype=object)
    history = []                         # (time, total field) used by the feed-forward predictor
    acquiring = 0
    events = []
    i_max = 8.0 * np.sqrt(2) * cfg.i_rms * 1.25
    b_span = abs(sensors.wire_field(i_max, cfg.distance_m))
    sweep = np.arange(D_ZFS_300K - GAMMA_E * (cfg.bias_field_t + b_span),
                      D_ZFS_300K - GAMMA_E * max(cfg.bias_field_t - b_span, 1e-3), 8e6)

    def predictor():
        pts = history[-3:]
        order = min(len(pts) - 1, 2 if len(history) >= 5 else 1)
        if order <= 0:
            b0 = pts[-1][1] if pts else cal["bias_t"]
            coef, t_ref = np.array([b0]), 0.0
        else:
            t_ref = pts[-1][0]
            coef = np.polyfit([p[0] - t_ref for p in pts[-(order + 1):]], [p[1] for p in pts[-(order + 1):]], order)

        def f(ts):
            b = np.polyval(coef, ts - t_ref)
            return D_track.x - GAMMA_E * b, D_track.x + GAMMA_E * b
        return f

    # power-on: assume zero current until the first lock check says otherwise
    for i in range(n):
        t0 = i * cfg.sample_period
        gain = 1.0 + cfg.laser_noise * rng.standard_normal()
        if acquiring:
            res, seen = dec.acquire(sensor, t0, sweep, gain)
            history.append((seen, (D_track.x - res) / GAMMA_E))
            acquiring -= 1
            state[i] = "acquiring"
            continue
        pred = predictor()
        r = dec.measure(sensor, t0, pred, gain)
        if max(r[0]["chi2"], r[1]["chi2"]) > cfg.lock_chi2 or r[0]["edge"] or r[1]["edge"]:
            state[i] = "lock_lost"
            events.append({"sample": i, "time_s": t0 + cfg.sample_period,
                           "chi2": max(r[0]["chi2"], r[1]["chi2"])})
            history.clear()
            acquiring = 2
            continue
        tm = np.array([t_mid[i]])
        fm, fp = pred(tm)
        f_minus, f_plus = fm[0] + r[0]["delta"], fp[0] + r[1]["delta"]
        b_hat[i] = (f_plus - f_minus) / (2 * GAMMA_E)
        sig[i] = np.hypot(r[0]["std"], r[1]["std"]) / (2 * GAMMA_E)
        crb[i] = np.hypot(r[0]["crb"], r[1]["crb"]) / (2 * GAMMA_E)
        d_hat[i] = D_track.update(0.5 * (f_plus + f_minus), (r[0]["std"] ** 2 + r[1]["std"] ** 2) / 4)
        history.append((t_mid[i], b_hat[i]))

    valid = np.isfinite(b_hat)
    i_hat = (b_hat - cal["bias_t"]) / cal["tesla_per_amp"]
    i_true = current_waveform(cfg, t_mid)
    err = i_hat - i_true
    pre = valid & (t_mid > 0.02) & (t_mid < cfg.fault_time)

    # harmonics over five whole cycles before the fault
    win = (t_mid >= 0.02) & (t_mid < 0.02 + 5 / cfg.f_line)
    filled = np.interp(t_mid[win], t_mid[valid], i_hat[valid])
    spec = 2 * np.abs(np.fft.rfft(filled)) / win.sum()
    freqs = np.fft.rfftfreq(win.sum(), cfg.sample_period)
    amp = lambda h: float(spec[np.argmin(np.abs(freqs - h * cfg.f_line))])
    true_h = {1: 1.0, **{o: a for o, a, _ in cfg.harmonics}}
    harmonics = {str(h): {"measured_a": amp(h), "true_a": np.sqrt(2) * cfg.i_rms * true_h[h]} for h in true_h}
    thd = np.sqrt(sum(amp(h) ** 2 for h, _, _ in cfg.harmonics)) / amp(1)
    thd_true = np.sqrt(sum(a ** 2 for _, a, _ in cfg.harmonics))

    b_err = (err * cal["tesla_per_amp"])[pre]
    eta = float(np.mean(sig[pre]) * np.sqrt(cfg.sample_period))
    eta_crb = float(np.mean(crb[pre]) * np.sqrt(cfg.sample_period))
    detect = [e for e in events if e["time_s"] >= cfg.fault_time]
    fault_window = valid & (t_mid >= cfg.fault_time) & (t_mid < cfg.clear_time)
    metrics = {
        "seed": seed, "samples": n, "valid_samples": int(valid.sum()),
        "sample_rate_hz": 1 / cfg.sample_period,
        "load_current_rms_error_a": float(np.sqrt(np.mean(err[pre] ** 2))),
        "fault_current_rms_error_a": float(np.sqrt(np.mean(err[fault_window] ** 2))) if fault_window.any() else None,
        "true_fault_peak_a": float(np.max(np.abs(i_true[fault_window]))) if fault_window.any() else None,
        "measured_fault_peak_a": float(np.max(np.abs(i_hat[fault_window]))) if fault_window.any() else None,
        "fault_detection_latency_ms": 1e3 * (detect[0]["time_s"] - cfg.fault_time) if detect else None,
        "lock_loss_events": events,
        "false_alarms_before_fault": sum(1.5 * cfg.sample_period < e["time_s"] < cfg.fault_time for e in events),
        "thd_measured": float(thd), "thd_true": float(thd_true), "harmonics": harmonics,
        "field_rms_error_nt": float(np.sqrt(np.mean(b_err ** 2)) * 1e9),
        "posterior_std_nt": float(np.mean(sig[pre]) * 1e9),
        "cramer_rao_std_nt": float(np.mean(crb[pre]) * 1e9),
        "rms_error_over_crb": float(np.sqrt(np.mean(b_err ** 2)) / np.mean(crb[pre])),
        "sensitivity_posterior_nt_rthz": eta * 1e9,
        "sensitivity_crb_nt_rthz": eta_crb * 1e9,
        "spin_projection_limit_pt_rthz_1e12_spins": float(
            sp.spin_projection_limit(cfg.taus[-1], 2.3e-6, cfg.t2_star_true, 1e12) * 1e12),
        "temperature_end_true_k": float(temperature(cfg, t_mid[valid][-1])),
        "temperature_end_measured_k": float(300 + (np.mean(d_hat[valid][-100:]) - cal["zfs_hz"]) / DD_DT),
        "calibration": cal,
    }
    trace = {"t": t_mid, "current_true": i_true, "current_est": i_hat, "sigma_a": sig / cal["tesla_per_amp"],
             "state": state}
    return metrics, trace


def write_report(metrics, trace, out_dir, plots=True):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "nv_grid_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2, default=float)
    with open(os.path.join(out_dir, "nv_grid_trace.csv"), "w") as fh:
        fh.write("time_s,current_true_a,current_estimate_a,sigma_a,state\n")
        for row in zip(trace["t"], trace["current_true"], trace["current_est"], trace["sigma_a"], trace["state"]):
            fh.write("{:.6f},{:.4f},{:.4f},{:.5f},{}\n".format(*row))
    m = metrics
    lines = [
        "# NV-diamond grid current sensor: SIMULATION report", "",
        "All numbers come from a software model (seed %d). No hardware was measured." % m["seed"], "",
        "| Quantity | Value |", "|---|---|",
        f"| Sample rate | {m['sample_rate_hz']:.0f} S/s ({m['valid_samples']}/{m['samples']} samples valid) |",
        f"| Load current RMS error | {m['load_current_rms_error_a']:.4f} A |",
        f"| Fault current RMS error | {m['fault_current_rms_error_a']:.3f} A |",
        f"| Fault peak, true / measured | {m['true_fault_peak_a']:.0f} A / {m['measured_fault_peak_a']:.0f} A |",
        f"| Fault detection latency | {m['fault_detection_latency_ms']:.2f} ms |",
        f"| False alarms before the fault | {m['false_alarms_before_fault']} |",
        f"| THD, true / measured | {100 * m['thd_true']:.3f} % / {100 * m['thd_measured']:.3f} % |",
        f"| Field RMS error | {m['field_rms_error_nt']:.1f} nT |",
        f"| Cramer-Rao bound (per sample) | {m['cramer_rao_std_nt']:.1f} nT |",
        f"| RMS error / CRB | {m['rms_error_over_crb']:.2f} |",
        f"| Sensitivity from CRB | {m['sensitivity_crb_nt_rthz']:.3f} nT/sqrt(Hz) |",
        f"| Temperature at end, true / measured | {m['temperature_end_true_k']:.2f} K / {m['temperature_end_measured_k']:.2f} K |",
        "", "## Limits of this model", "",
        "* The conductor is a single infinite straight wire; neighbouring phases and external fields are not modelled.",
        "* Photon rate, contrast and T2* are assumed values for a good NV ensemble, not a measured device.",
        "* Microwave frequency is updated per shot and a wide-band sweep is available: this needs AWG/FPGA hardware.",
        "* After a lock loss the sensor is blind for the detection sample plus two acquisition sweeps.",
        "* Each sample is an average over its 200 us window, which slightly attenuates the higher harmonics.",
        "* The first sample after power-on is used to find the resonance (not counted as a false alarm).",
        "* Insulation, optics, diamond mounting, EMC and certification are not addressed.",
    ]
    with open(os.path.join(out_dir, "nv_grid_report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    if not plots:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    t = trace["t"] * 1e3
    ax[0].plot(t, trace["current_true"], lw=2, alpha=0.5, label="true current")
    ax[0].plot(t, trace["current_est"], lw=0.8, label="NV estimate (simulated)")
    ax[0].set_ylabel("current [A]")
    ax[0].legend(loc="upper left")
    ax[1].plot(t, trace["current_est"] - trace["current_true"], lw=0.8)
    ax[1].set_ylabel("error [A]")
    ax[1].set_xlabel("time [ms]")
    lim = 5 * max(metrics["load_current_rms_error_a"], 1e-3)
    ax[1].set_ylim(-4 * lim, 4 * lim)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "nv_grid_waveform.png"), dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Simulated NV-diamond current / fault sensor")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--duration", type=float, default=0.30)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "sensing"))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    metrics, trace = run(Config(duration=a.duration), a.seed)
    write_report(metrics, trace, a.out, not a.no_plots)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("harmonics", "calibration")},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
