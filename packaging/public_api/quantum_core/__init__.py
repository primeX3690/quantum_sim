"""quantum_core -- public API of the my_quantum_core simulator (thin, readable wrapper).

Everything below delegates to compiled binary modules (Cython + C++17/Eigen/OpenMP) in ``quantum_core._impl``.
Only this small layer ships as Python source; the engine itself is distributed as machine code.

    import quantum_core as qc
    qc.info()                                     # version, C++ backend status, threads
    qc.run_qasm(qasm_text, shots=1000, noise="ibm_fez")
    qc.ghz_mps(100)                               # 100-qubit GHZ on the MPS engine
    qc.bb84(5000, eavesdropper=True, seed=1)      # QKD with a real intercept-resend attack
    qc.noisy_ghz_fidelity("ionq_forte_enterprise", n_qubits=5)
    qc.hardware_presets()                         # the verified device calibration numbers
    qc.vqe_h2(seed=0)                             # H2 ground-state energy (from-scratch VQE)
"""
from ._api import (__version__, info, hardware_presets, noise_model, run_qasm, ghz_mps, bb84,  # noqa: F401
                   noisy_ghz_fidelity, vqe_h2, CALIBRATION_STATEMENT)

__all__ = ["__version__", "info", "hardware_presets", "noise_model", "run_qasm", "ghz_mps", "bb84",
           "noisy_ghz_fidelity", "vqe_h2", "CALIBRATION_STATEMENT"]
