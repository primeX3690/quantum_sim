"""qsim - command line for the from-scratch simulator.

    qsim run circuit.qasm --noise ionq_aria --shots 2048 --json
    qsim sense --sensor nv_diamond --protocol ramsey --field-nt 50
    qsim bench --qubits 24
    qsim validate
    qsim qkd-net --nodes 25 --topology mesh --loss-db 26 --eavesdropper none
    qsim qkd-link --preset chandipur_trial
    qsim verticals --suite all --profile quick
    qsim qmemory --platform nv_diamond
    qsim repeater --src Delhi --dst Mumbai --memory trapped_ion_cavity_projected
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from public_api.quantum_core import __version__  # noqa: E402

NOISE_CHOICES = ("ideal", "ibm_fez", "ibm_marrakesh", "ibm_sherbrooke", "ionq_aria", "ionq_forte",
                 "ionq_forte_enterprise", "qpiai_indus_25q", "noisy_nisq")


def _log(msg):
    print(f"[qsim] {msg}", file=sys.stderr)


def _dump(obj):
    print(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _use_numpy_only():
    os.environ["QCORE_CPP"] = "0"
    os.environ["QCORE_NATIVE"] = "0"


def cmd_run(a):
    if a.backend == "numpy":
        _use_numpy_only()
    from public_api.quantum_core.runner import run_qasm_text
    if a.file == "-":
        text = sys.stdin.read()
    else:
        with open(a.file, "r", encoding="utf-8-sig") as f:
            text = f.read()
    t0 = time.perf_counter()
    res = run_qasm_text(text, shots=a.shots, noise=a.noise, backend=a.backend, seed=a.seed,
                        auto_mps=a.auto_mps, max_bond_dim=a.max_bond_dim, log=_log)
    res = {"file": a.file, **res, "seconds": round(time.perf_counter() - t0, 4)}
    if a.json:
        _dump(res)
        return 0
    print(f"qubits={res['qubits']} shots={res['shots']} noise={res['noise']} backend={res['backend']} "
          f"({res['seconds']} s)")
    items = list(res["counts"].items())
    for bits, c in items[:32]:
        print(f"  {bits}  {c:>7}  {c / res['shots']:.4f}")
    if len(items) > 32:
        print(f"  ... {len(items) - 32} more outcomes (use --json)")
    return 0


def cmd_sense(a):
    from public_api.quantum_core.sense import run_sense
    res = run_sense(a.sensor, a.protocol, field_nt=a.field_nt, field_v_per_m=a.field_v_per_m,
                    shots=a.shots, seed=a.seed)
    if a.json:
        _dump(res)
    else:
        for k, v in res.items():
            print(f"{k:>28}: {v:.6g}" if isinstance(v, float) else f"{k:>28}: {v}")
    return 0


def cmd_bench(a):
    """Random layered circuit: gate execution plus 1024-shot sampling."""
    if a.backend == "numpy":
        _use_numpy_only()
    import numpy as np
    from core_engine import cpp_backend, kernels
    from core_engine.circuit import QuantumCircuit
    from public_api.quantum_core.runner import choose_backend
    from validation.make_validation_report import _cpu_model
    n = a.qubits
    if n < 2:
        raise ValueError("--qubits must be >= 2")
    if a.backend == "cpp" and not cpp_backend.available():
        raise RuntimeError("C++ core not available: " + cpp_backend.info()["status"])
    engine, why = choose_backend(n, a.backend, a.auto_mps)
    if engine == "auto":
        engine = "statevector"
    if why:
        _log(why)
    rng = np.random.default_rng(1)
    qc = QuantumCircuit(n)
    for layer in range(a.depth):
        for q in range(n):
            qc.ry(q, float(rng.uniform(0, 3.14)))
        for q in range(layer % 2, n - 1, 2):
            qc.cnot(q, q + 1)
    t0 = time.perf_counter()
    res = qc.run(shots=1024, backend=engine, seed=1, max_bond_dim=64 if engine == "mps" else None)
    seconds = time.perf_counter() - t0
    out = {"qubits": n, "depth": a.depth, "gates": len(qc.ops), "backend": engine, "seconds": round(seconds, 4),
           "cpp_core": cpp_backend.info()["status"], "c_kernels": kernels.info() if hasattr(kernels, "info") else None,
           "cpu": _cpu_model(), "logical_cores": os.cpu_count()}
    for k in ("truncation_error", "estimated_fidelity", "max_bond_dim_used"):
        if k in res:
            out[k] = res[k]
    _dump(out)
    return 0


def cmd_validate(a):
    from validation import make_validation_report as mvr
    argv = ["--out", os.path.abspath(a.out)]
    for flag in ("quick", "skip_tests", "skip_perf"):
        if getattr(a, flag):
            argv.append("--" + flag.replace("_", "-"))
    return mvr.dossier_main(argv)


def cmd_verticals(a):
    from verticals import run_demo
    argv = ["--suite", a.suite, "--profile", a.profile, "--out", a.out, "--seed", str(a.seed)]
    if a.no_qaoa:
        argv.append("--no-qaoa")
    return run_demo.main(argv)


def cmd_qmemory(a):
    from core_engine.quantum_memory import QuantumMemory, platform_table
    if a.list:
        _dump({"platforms": platform_table()})
        return 0
    _dump(QuantumMemory(a.platform).simulate(None, a.mode))
    return 0


def cmd_repeater(a):
    from algorithms import quantum_internet_router as QI
    if a.satellite:
        res = QI.satellite_ground_scenario(a.src, a.dst, altitude_km=a.altitude_km, mc_trials=a.trials)
    else:
        res = QI.evaluate_route(QI.india_backbone(), a.src, a.dst, a.memory, mc_trials=a.trials)
    res.pop("monte_carlo", None)
    _dump(res)
    return 0


def cmd_qkd_net(a):
    from algorithms.qkd_network_sim import run_scenario
    res = run_scenario(nodes=a.nodes, topology=a.topology, loss_db=a.loss_db, eavesdropper=a.eavesdropper,
                       src=a.src, dst=a.dst, routing=a.routing, bits=a.key_bits, multipath=a.multipath,
                       cut=a.cut_link, compromise=a.compromise_node, topology_file=a.topology_file, seed=a.seed)
    final = res.get("after_fault", res["baseline"])
    if a.json:
        _dump(res)
        return 0 if final["ok"] else 1
    print(f"QKD network: {res['nodes']} nodes, {res['links']} links, topology={res['topology']}, "
          f"routing={res['routing']}, eavesdropper={res['eavesdropper']}")
    for label in ("baseline", "after_fault"):
        r = res.get(label)
        if r is None:
            continue
        print(f"\n[{label}]")
        if not r["ok"]:
            print(f"  FAILED: {r['reason']}")
            continue
        for p in r["paths"]:
            print(f"  route : {' -> '.join(p['path'])}  ({p['hops']} hops, {p['total_distance_km']:.0f} km)")
            print(f"  rate  : {p['e2e_key_rate_kbps']:.3f} kbps   latency: {p['latency_ms']:.3f} ms   "
                  f"max link QBER: {p['max_link_qber_percent']:.2f}%")
        print(f"  key   : {r['bits']} bits delivered, match={r['keys_match']}")
    if "attack_analysis" in res:
        x = res["attack_analysis"]
        print(f"\nEve on {res['attacked_link']}: QBER {x['clean_qber_percent']:.2f}% -> {x['qber_percent']:.2f}%, "
              f"detected={x['key_aborted']}")
    print("\nevents:")
    for e in res["events"]:
        print(f"  t={e['time_s']:>7.2f}s  {e['event']}")
    low = sorted(res["buffers"], key=lambda r: r["buffer_bits"])[:5]
    print("\nlowest KMS buffers: " + ", ".join(f"{r['link']}={r['buffer_bits']}b({r['status']})" for r in low))
    return 0 if final["ok"] else 1


def cmd_qkd_link(a):
    from algorithms import qkd_channel as QC, qkd_suite
    chosen = [x is not None for x in (a.preset, a.fiber_km, a.fso_km, a.loss_db)]
    if sum(chosen) != 1:
        raise ValueError("give exactly one of --preset, --fiber-km, --fso-km, --loss-db")
    if a.preset:
        res = qkd_suite.run_preset(a.preset, reconciliation=a.reconciliation, seed=a.seed)
    else:
        if a.fiber_km is not None:
            ch = QC.fiber_channel(a.fiber_km)
        elif a.loss_db is not None:
            ch = QC.channel_from_loss(a.loss_db)
        else:
            ch = QC.fso_channel(a.fso_km, weather=a.weather, daytime=a.daytime, altitude_km=a.altitude_km)
        res = {**QC.link_budget(ch), **ch.info}
        if a.eavesdropper != "none":
            res["attack_analysis"] = QC.evaluate_attack(ch, a.eavesdropper)
    if a.json:
        _dump(res)
    else:
        for k, v in res.items():
            print(f"{k:>30}: {v:.6g}" if isinstance(v, float) else f"{k:>30}: {v}")
    return 0


def build_parser():
    p = argparse.ArgumentParser(prog="qsim", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"qsim {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def memory_flags(s):
        s.add_argument("--auto-mps", dest="auto_mps", action="store_true", default=True,
                       help="route large circuits to MPS (default: on)")
        s.add_argument("--no-auto-mps", dest="auto_mps", action="store_false")

    r = sub.add_parser("run", help="run an OpenQASM 2.0/3.0 file ('-' = stdin)")
    r.add_argument("file")
    r.add_argument("--noise", default="ideal", choices=NOISE_CHOICES)
    r.add_argument("--shots", type=int, default=1024)
    r.add_argument("--backend", default="auto", choices=("auto", "cpp", "numpy", "statevector", "mps"))
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--max-bond-dim", type=int, default=None)
    r.add_argument("--json", action="store_true")
    memory_flags(r)
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("sense", help="simulated quantum sensing experiment")
    s.add_argument("--sensor", required=True, choices=("nv_diamond", "rydberg_rf"))
    s.add_argument("--protocol", required=True, choices=("odmr", "ramsey", "hahn_echo", "cpmg"))
    s.add_argument("--field-nt", type=float, default=None, help="magnetic field, nT (nv_diamond; default 50)")
    s.add_argument("--field-v-per-m", type=float, default=None, help="RF E-field, V/m (rydberg_rf; default 0.05)")
    s.add_argument("--shots", type=int, default=10_000_000_000,
                   help="total centre-shots (ensemble size x repetitions)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_sense)

    b = sub.add_parser("bench", help="time a random circuit on this machine")
    b.add_argument("--qubits", type=int, default=20)
    b.add_argument("--depth", type=int, default=10)
    b.add_argument("--backend", default="auto", choices=("auto", "cpp", "numpy", "statevector", "mps"))
    memory_flags(b)
    b.set_defaults(fn=cmd_bench)

    v = sub.add_parser("validate", help="write VALIDATION_DOSSIER.md / .json")
    v.add_argument("--out", default=".", help="output folder (default: current directory)")
    v.add_argument("--quick", action="store_true")
    v.add_argument("--skip-tests", action="store_true")
    v.add_argument("--skip-perf", action="store_true")
    v.set_defaults(fn=cmd_validate)

    n = sub.add_parser("qkd-net", help="multi-hop trusted-node QKD network simulation")
    n.add_argument("--nodes", type=int, default=25)
    n.add_argument("--topology", default="mesh", choices=("chain", "mesh", "border", "custom"))
    n.add_argument("--topology-file", default=None, help="JSON link list for --topology custom")
    n.add_argument("--loss-db", type=float, default=None, help="optical loss of EACH link (default: 40 km fiber)")
    n.add_argument("--eavesdropper", default="none", choices=("none", "intercept_resend", "pns", "beam_splitting"))
    n.add_argument("--src", default=None)
    n.add_argument("--dst", default=None)
    n.add_argument("--routing", default="widest", choices=("widest", "shortest"))
    n.add_argument("--key-bits", type=int, default=256)
    n.add_argument("--multipath", type=int, default=1, help="XOR-share over K node-disjoint routes")
    n.add_argument("--cut-link", nargs=2, metavar=("A", "B"), default=None)
    n.add_argument("--compromise-node", default=None)
    n.add_argument("--seed", type=int, default=0)
    n.add_argument("--json", action="store_true")
    n.set_defaults(fn=cmd_qkd_net)

    vt = sub.add_parser("verticals", help="banking + bio-pharma solution packs (JSON + Markdown proof reports)")
    vt.add_argument("--suite", default="all", choices=("all", "banking", "biopharma"))
    vt.add_argument("--profile", default="quick", choices=("quick", "standard"))
    vt.add_argument("--out", default="reports/verticals")
    vt.add_argument("--seed", type=int, default=0)
    vt.add_argument("--no-qaoa", action="store_true")
    vt.set_defaults(fn=cmd_verticals)

    qm = sub.add_parser("qmemory", help="quantum memory decay curves (NV / ion / atom cavity / rare-earth AFC)")
    qm.add_argument("--platform", default="nv_diamond")
    qm.add_argument("--mode", default="echo", choices=("echo", "free"))
    qm.add_argument("--list", action="store_true")
    qm.set_defaults(fn=cmd_qmemory)

    rp = sub.add_parser("repeater", help="quantum-repeater route / satellite link evaluation vs the PLOB bound")
    rp.add_argument("--src", default="Delhi")
    rp.add_argument("--dst", default="Mumbai")
    rp.add_argument("--memory", default="trapped_ion_cavity_projected")
    rp.add_argument("--satellite", action="store_true")
    rp.add_argument("--altitude-km", type=float, default=500.0)
    rp.add_argument("--trials", type=int, default=60)
    rp.set_defaults(fn=cmd_repeater)

    k = sub.add_parser("qkd-link", help="single link budget, attack analysis or benchmark preset")
    k.add_argument("--preset", default=None, choices=("chandipur_trial",))
    k.add_argument("--fiber-km", type=float, default=None)
    k.add_argument("--fso-km", type=float, default=None)
    k.add_argument("--loss-db", type=float, default=None)
    k.add_argument("--weather", default="clear", choices=("clear", "haze", "rain", "fog"))
    k.add_argument("--daytime", action="store_true")
    k.add_argument("--altitude-km", type=float, default=0.0)
    k.add_argument("--eavesdropper", default="none", choices=("none", "intercept_resend", "pns", "beam_splitting"))
    k.add_argument("--reconciliation", default="cascade", choices=("cascade", "ldpc"))
    k.add_argument("--seed", type=int, default=7)
    k.add_argument("--json", action="store_true")
    k.set_defaults(fn=cmd_qkd_link)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except (ValueError, RuntimeError, OSError, MemoryError) as e:
        print(f"qsim: error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
