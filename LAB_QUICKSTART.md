# qsim lab quick start

No Qiskit, Cirq, PennyLane, QuTiP or Stim. Runtime needs NumPy (psutil recommended); the C++ core is compiled
with the bundled Eigen. Pick one of the three routes.

## 1. Docker
```bash
docker build -t qsim:latest .
docker run --rm qsim:latest sense --sensor nv_diamond --protocol ramsey --field-nt 50
docker run --rm qsim:latest bench --qubits 24
docker run --rm -v "$PWD:/work" qsim:latest run examples/bell.qasm --backend cpp --shots 1024
docker run --rm -v "$PWD:/work" --user "$(id -u):$(id -g)" qsim:latest validate
```
The container only sees your files through `-v "$PWD:/work"`. Without it, `run circuit.qasm` cannot find the file
and `validate` writes a report that disappears with the container.
`docker compose run --rm qsim run examples/bell.qasm` does the mounting for you.

## 2. Linux server (no Docker)
Needs Python 3.9+, g++ 9+.
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install numpy psutil pybind11
python build_cpp.py
python -m public_api.quantum_core run examples/bell.qasm --noise ionq_aria --shots 2048 --json
```

## 3. Air-gapped lab machine
**Option A, single executable (no Python on the target).** On a connected Linux machine with the same CPU
architecture and a glibc no newer than the target's:
```bash
pip install numpy psutil pybind11 pyinstaller
python build_standalone.py          # -> dist/qsim
sha256sum dist/qsim
```
Copy `dist/qsim`, then `chmod +x qsim && ./qsim validate --out ./report`.
The executable unpacks into the temp folder; if `/tmp` is mounted `noexec`, set `TMPDIR` to another folder.

**Option B, Docker image.**
```bash
docker save qsim:latest | gzip > qsim_image.tar.gz      # connected machine
gunzip -c qsim_image.tar.gz | docker load               # lab machine
```

## Commands
| Command | What it does |
|---|---|
| `qsim run f.qasm [--noise ...] [--shots N] [--backend auto\|cpp\|numpy\|statevector\|mps] [--json]` | OpenQASM 2.0/3.0 |
| `qsim sense --sensor nv_diamond --protocol odmr\|ramsey\|hahn_echo\|cpmg --field-nt 50` | simulated NV magnetometry |
| `qsim sense --sensor rydberg_rf --protocol odmr --field-v-per-m 0.05` | simulated Rydberg RF E-field |
| `qsim bench --qubits 24` | timing on this machine |
| `qsim validate [--quick]` | writes `VALIDATION_DOSSIER.md` |

## Read before trusting results
* **Auto-MPS** is on by default: 25+ qubits, or a dense state above 60 % of free RAM, goes to MPS. That is cheap for
  GHZ-like circuits. Deeply entangled circuits are truncated (bond cap 256) and can be slow; `qsim` warns when the
  cap is hit. `--no-auto-mps` disables it.
* **Noisy MPS** runs one trajectory per shot; start with a few hundred shots.
* **Noise presets** are one published figure per device, not live calibration. No routing to the coupling map and
  no native-gate compilation (IonQ circuits are not rewritten into GPI/GPI2/MS). `ibm_sherbrooke` is a 2024 snapshot.
* **Sensing** is simulation with literature-typical parameters. A magnetic field (nT) cannot be given to the Rydberg
  electrometer, which senses RF electric fields.

## QKD network (3.6)

```bash
python -m public_api.quantum_core qkd-link --preset chandipur_trial
python -m public_api.quantum_core qkd-net --nodes 25 --topology mesh --loss-db 26 --eavesdropper intercept_resend
python -m pytest -q tests/test_multihop_qkd.py
```

Options and model limits: [QKD_NETWORK.md](QKD_NETWORK.md).
