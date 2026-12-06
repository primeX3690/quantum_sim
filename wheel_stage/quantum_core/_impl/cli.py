"""
cli.py -- command line front-end for the from-scratch quantum engine.

  python cli.py run circuit.txt --shots 2000            # text or .json circuit
  python cli.py run circuit.json --backend mps --draw
  python cli.py shor 21
  python cli.py qec --p 0.05 --trials 500
  python cli.py mps-demo --qubits 100
  python cli.py noisy circuit.txt --profile superconducting
"""
import argparse
import json
import sys
import os

pass  # (path hack removed in the wheel)
from quantum_core._impl.core_engine.circuit import QuantumCircuit


def _load_circuit(path):
    text = open(path, encoding="utf-8").read()
    if path.endswith(".json"):
        return QuantumCircuit.from_json(text)
    return QuantumCircuit.from_text(text)


def _print_counts(counts, limit=16):
    total = sum(counts.values())
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:limit]:
        print(f"  {k}  {v:6d}  {v / total:6.1%}")
    if len(counts) > limit:
        print(f"  ... {len(counts) - limit} more outcomes")


def cmd_run(a):
    qc = _load_circuit(a.file)
    if a.optimize:
        from quantum_core._impl.core_engine.optimizer import optimize_circuit
        qc, stats = optimize_circuit(qc)
        print(f"optimized: {stats['gates_before']} -> {stats['gates_after']} gates, "
              f"depth {stats['depth_before']} -> {stats['depth_after']}")
    print(qc)
    if a.draw:
        print(qc.draw())
    res = qc.run(shots=a.shots, backend=a.backend, seed=a.seed)
    print(f"backend: {res['backend']}")
    _print_counts(res["counts"])
    if res["backend"] == "mps":
        print(f"max bond dim: {res['max_bond_dim_used']}, "
              f"memory: {res['mps_memory_bytes'] / 1024:.1f} KiB")


def cmd_noisy(a):
    from quantum_core._impl.noise_channel.pulse_noise import PulseNoiseModel
    qc = _load_circuit(a.file)
    model = PulseNoiseModel.from_profile(a.profile)
    res = qc.run(shots=a.shots, seed=a.seed, noise=model, noise_method=a.method,
                 trajectories=a.trajectories, backend=a.backend)
    print(qc)
    print(f"noise model: {a.profile}  (avg 1q gate fidelity "
          f"{res['noise_summary']['fidelity_1q']:.5f})   engine: {res['backend']}")
    err = res.get("fidelity_stderr")
    print(f"fidelity vs ideal state: {res['fidelity_vs_ideal']:.4f}"
          + (f" +/- {err:.4f}" if err else ""))
    _print_counts(res["counts"])


def cmd_info(a):
    from quantum_core._impl.core_engine import kernels
    from quantum_core._impl.core_engine.circuit import dense_limit
    import numpy as np
    i = kernels.info()
    print(f"kernel backend : {i['backend']}  ({i['status']})")
    print(f"threads        : {i['threads']}")
    print(f"free RAM       : {kernels.available_memory_bytes() / 1e9:.1f} GB")
    print(f"max dense qubits now: {dense_limit()} (double) / {dense_limit(np.complex64)} (single)")


def cmd_bench(a):
    import time
    import numpy as np
    from quantum_core._impl.core_engine import kernels
    from quantum_core._impl.core_engine.custom_gates import gate_H, gate_CNOT
    print("kernel backend:", kernels.info()["status"])
    n = a.qubits
    s = np.zeros(2 ** n, dtype=np.complex128)
    s[0] = 1
    print(f"{n} qubits ({s.nbytes / 2**20:.0f} MiB), ms per gate, best of 3")
    for label, native in (("numpy", False), ("native", True)):
        if native and kernels.info()["backend"] != "native":
            print(f"  {label:7s}: (not available: {kernels.info()['status']})")
            continue
        for gname, fn in (("H", lambda: kernels.apply_1q(s, gate_H(), n // 2, n, use_native=native)),
                          ("CNOT", lambda: kernels.apply_2q(s, gate_CNOT(), 1, n - 2, n, use_native=native))):
            best = 1e9
            for _ in range(3):
                t = time.time()
                fn()
                best = min(best, time.time() - t)
            print(f"  {label:7s} {gname:5s}: {best * 1000:8.1f} ms")
    if kernels.info()["backend"] == "native":
        original = kernels.info()["threads"]
        for th in (1, 2, 4, 8):
            kernels.set_threads(th)
            best = 1e9
            for _ in range(3):
                t = time.time()
                kernels.apply_1q(s, gate_H(), n // 2, n, use_native=True)
                best = min(best, time.time() - t)
            print(f"  native H with {th} thread(s): {best * 1000:8.1f} ms")
        kernels.set_threads(original)


def cmd_optimize(a):
    qc = _load_circuit(a.file)
    from quantum_core._impl.core_engine.optimizer import optimize_circuit
    opt, stats = optimize_circuit(qc)
    print(f"gates: {stats['gates_before']} -> {stats['gates_after']}  "
          f"(removed {stats['gates_removed']}, {stats['rounds']} rounds)")
    print(f"depth: {stats['depth_before']} -> {stats['depth_after']}")
    if a.draw:
        print("\nbefore:"); print(qc.draw())
        print("\nafter:"); print(opt.draw())
    if a.out:
        open(a.out, "w").write(opt.to_json(indent=2) if a.out.endswith(".json") else
                               "\n".join(f"{n} " + " ".join(map(str, q)) +
                                         (" " + " ".join(map(str, p)) if p else "")
                                         for n, q, p in opt.ops))
        print("written:", a.out)


def cmd_qkd(a):
    from quantum_core._impl.algorithms.qkd_bb84 import simulate_bb84
    r = simulate_bb84(num_qubits=a.qubits, eavesdropper=a.eve, seed=a.seed)
    print(f"qubits sent: {r['qubits_sent']}   sifted: {r['sifted_key_length']}   "
          f"sample checked: {r['sample_size']}")
    print(f"QBER: {r['qber']:.4f}  (threshold {r['qber_threshold']})   "
          f"eavesdropper present: {r['eavesdropper_present']}  "
          f"-> DETECTED: {r['eavesdropper_detected']}")
    if not r["eavesdropper_detected"]:
        print(f"final key length: {r['final_key_length']}  "
              f"Alice/Bob agree: {r['key_match_rate']}")
        print("key (first 32 bits):", "".join(map(str, r["final_key_alice"][:32])))


def cmd_teleport(a):
    from quantum_core._impl.algorithms.quantum_networking import teleport
    r = teleport(a.theta, a.phi, seed=a.seed)
    print(f"message: theta={a.theta:.3f} phi={a.phi:.3f}")
    print(f"Alice's classical bits sent to Bob: m0={r['alice_measured_m0']}, "
          f"m1={r['alice_measured_m1']}")
    print(f"Bob applies: X={r['bob_correction_applied']['X']}, "
          f"Z={r['bob_correction_applied']['Z']}")
    print(f"fidelity of Bob's qubit vs the original message: "
          f"{r['fidelity_vs_original']:.6f}")


def cmd_qml(a):
    from quantum_core._impl.algorithms.qml_classifier import train_classifier, XOR_X, XOR_Y, make_circle_dataset
    if a.dataset == "xor":
        X, y = XOR_X, XOR_Y
    else:
        X, y = make_circle_dataset(n=a.points, seed=a.seed)
    r = train_classifier(X=X, y=y, layers=a.layers, restarts=a.restarts,
                         iters=a.iters, seed=a.seed)
    print(f"dataset: {a.dataset} ({len(X)} points)   layers: {a.layers}")
    print(f"final training loss: {r['final_loss']:.4f}   accuracy: {r['accuracy']:.2%}")
    print("predictions:", r["predictions"])
    print("labels:     ", r["labels"])


def cmd_shor(a):
    from quantum_core._impl.algorithms.shor import find_factors_via_shor
    r = find_factors_via_shor(a.N, a=a.a)
    print("Result:", r)


def cmd_qec(a):
    from quantum_core._impl.algorithms.error_correction import monte_carlo_logical_error
    for code in ("bit", "phase"):
        r = monte_carlo_logical_error(a.p, trials=a.trials, code=code, seed=a.seed)
        print(f"{code}-flip code: physical p={a.p}  logical error="
              f"{r['logical_error_rate']:.4f}  (theory {r['theory']:.4f})")


def cmd_mps(a):
    import time
    from quantum_core._impl.core_engine.mps_engine import MPSState
    t0 = time.time()
    m = MPSState(a.qubits)
    m.h(0)
    for i in range(a.qubits - 1):
        m.cnot(i, i + 1)
    print(f"GHZ on {a.qubits} qubits in {time.time() - t0:.2f}s, "
          f"{m.memory_bytes() / 1024:.1f} KiB "
          f"(a dense vector would need {(2 ** a.qubits) * 16 / 1e9:.3g} GB)")
    _print_counts(m.sample(200, seed=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a circuit file")
    r.add_argument("file")
    r.add_argument("--shots", type=int, default=1024)
    r.add_argument("--backend", default="auto", choices=["auto", "statevector", "mps"])
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--draw", action="store_true")
    r.add_argument("--optimize", action="store_true", help="run the peephole optimizer first")
    r.set_defaults(fn=cmd_run)

    n = sub.add_parser("noisy", help="run with pulse-derived hardware noise")
    n.add_argument("file")
    n.add_argument("--profile", default="superconducting",
                   choices=["ideal", "superconducting", "noisy_nisq"])
    n.add_argument("--shots", type=int, default=1024)
    n.add_argument("--seed", type=int, default=None)
    n.add_argument("--method", default="auto", choices=["auto", "density", "trajectory"])
    n.add_argument("--trajectories", type=int, default=None)
    n.add_argument("--backend", default="auto", choices=["auto", "statevector", "mps"])
    n.set_defaults(fn=cmd_noisy)

    sub.add_parser("info", help="kernel backend, threads, RAM and qubit limits").set_defaults(fn=cmd_info)
    b = sub.add_parser("bench", help="benchmark gate kernels (numpy vs native, thread scaling)")
    b.add_argument("--qubits", type=int, default=22)
    b.set_defaults(fn=cmd_bench)

    s = sub.add_parser("shor", help="factor N with simulated Shor")
    s.add_argument("N", type=int)
    s.add_argument("--a", type=int, default=2)
    s.set_defaults(fn=cmd_shor)

    q = sub.add_parser("qec", help="syndrome-based error-correction Monte Carlo")
    q.add_argument("--p", type=float, default=0.05)
    q.add_argument("--trials", type=int, default=500)
    q.add_argument("--seed", type=int, default=0)
    q.set_defaults(fn=cmd_qec)

    m = sub.add_parser("mps-demo", help="GHZ on many qubits via MPS")
    m.add_argument("--qubits", type=int, default=100)
    m.set_defaults(fn=cmd_mps)

    o = sub.add_parser("optimize", help="peephole-optimize a circuit file")
    o.add_argument("file")
    o.add_argument("--draw", action="store_true")
    o.add_argument("--out", default=None, help="write the optimized circuit here (.txt or .json)")
    o.set_defaults(fn=cmd_optimize)

    k = sub.add_parser("qkd", help="BB84 quantum key distribution (with optional eavesdropper)")
    k.add_argument("--qubits", type=int, default=400)
    k.add_argument("--eve", action="store_true", help="simulate an intercept-resend eavesdropper")
    k.add_argument("--seed", type=int, default=None)
    k.set_defaults(fn=cmd_qkd)

    t = sub.add_parser("teleport", help="teleport a single-qubit state (theta, phi)")
    t.add_argument("--theta", type=float, default=1.0)
    t.add_argument("--phi", type=float, default=0.5)
    t.add_argument("--seed", type=int, default=None)
    t.set_defaults(fn=cmd_teleport)

    q = sub.add_parser("qml", help="train the toy variational quantum classifier")
    q.add_argument("--dataset", default="xor", choices=["xor", "circle"])
    q.add_argument("--points", type=int, default=16)
    q.add_argument("--layers", type=int, default=1)
    q.add_argument("--restarts", type=int, default=6)
    q.add_argument("--iters", type=int, default=150)
    q.add_argument("--seed", type=int, default=0)
    q.set_defaults(fn=cmd_qml)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
