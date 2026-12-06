# 5-qubit GHZ fidelity across verified hardware presets

> Noise presets calibrated from official public hardware datasheets and IBM Quantum backend telemetry.

| preset | processor | F_ghz | P(00000)+P(11111) after readout | Hellinger fid. | purity | circuit time (ns) | engines agree (|dF|) |
|---|---|---:|---:|---:|---:|---:|---:|
| ibm_fez | IBM Quantum Heron r2 | 0.98490 | 0.93520 | 0.93520 | 0.97006 | 304 | 4.4e-16 |
| ibm_marrakesh | IBM Quantum Heron r2 | 0.98459 | 0.93383 | 0.93383 | 0.96945 | 304 | 4.4e-16 |
| ionq_forte_enterprise | IonQ Forte Enterprise | 0.97941 | 0.96085 | 0.96085 | 0.95929 | 2535000 | 2.2e-16 |
| qpiai_indus_25q | QpiAI Indus 25-Qubit | 0.80252 | 0.71042 | 0.71035 | 0.64791 | 640 | 0.0e+00 |

Circuit: H on q0, then CNOT 0-1, 1-2, 2-3, 3-4, exact density matrix, depolarizing gate errors (average gate infidelity = preset error), T1/T2 relaxation over every gate duration (ASAP schedule), symmetric readout flip.
Median/datasheet values: one number per device; real chips vary qubit to qubit. A published RB error already contains some decoherence, so applying both slightly over-counts it.
