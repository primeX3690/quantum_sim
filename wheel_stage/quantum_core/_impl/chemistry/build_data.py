"""Regenerate chemistry/data/*.json (needs PySCF):  python -m chemistry.build_data"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from quantum_core._impl.chemistry.molecules import build_with_pyscf, DATA_DIR, DEFAULT_BOND

JOBS = [("H2", b) for b in (0.5, 0.735, 1.0, 1.5, 2.0)] + [("LIH", b) for b in (1.0, 1.595, 2.2, 3.0)] + [("H2O", 0.9584)]
if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    for name, bond in JOBS:
        p = build_with_pyscf(name, bond)
        path = os.path.join(DATA_DIR, f"{name}_{bond:.4f}.json")
        with open(path, "w") as f:
            json.dump(p.to_json_dict(), f)
        print(p, "->", os.path.basename(path))
