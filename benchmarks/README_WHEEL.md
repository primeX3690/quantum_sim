# my-quantum-core (compiled distribution)

A zero-SDK quantum circuit simulator: statevector + matrix-product-state engines, Kraus noise models calibrated
from verified hardware presets, BB84 QKD, VQE, OpenQASM. The engine ships as compiled binaries (Cython + C++17/Eigen/OpenMP).

    pip install my_quantum_core-3.2.0-*.whl

    import quantum_core as qc
    print(qc.info())
    print(qc.noisy_ghz_fidelity("ibm_fez"))
    print(qc.bb84(5000, eavesdropper=True, seed=1)["qber"])

> Noise presets calibrated from official public hardware datasheets and IBM Quantum backend telemetry.
