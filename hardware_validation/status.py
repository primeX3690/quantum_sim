"""
status.py -- is "validated on real IBM hardware" a claim we are ALLOWED to make?

    python hardware_validation/status.py

Answers YES only if hardware_validation/results/ contains at least one result file written by
run_on_real_ibm_device.py with a job id, a non-simulator backend, raw counts and a timestamp.
Otherwise it prints NOT VALIDATED and what to do. No file => no claim.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load_valid_results():
    good, bad = [], []
    for p in sorted(glob.glob(os.path.join(HERE, "results", "*.json"))):
        try:
            r = json.load(open(p, encoding="utf-8"))
            ok = (r.get("job_id") and r.get("backend") and r.get("simulator") is False
                  and isinstance(r.get("raw_counts"), dict) and sum(r["raw_counts"].values()) == r.get("shots")
                  and r.get("timestamp_utc") and "tvd_ideal" in r and "tvd_noisy" in r)
            (good if ok else bad).append((p, r))
        except Exception as e:                       # corrupt / hand-edited file
            bad.append((p, {"error": str(e)}))
    return good, bad


def status_text():
    good, bad = load_valid_results()
    if not good:
        msg = ("REAL-HARDWARE VALIDATION: NOT VALIDATED (no hardware result on file).\n"
               "  Do not claim it. To obtain one:\n"
               "    pip install -r requirements-dev.txt\n"
               "    export IBM_QUANTUM_API_TOKEN=...   # free Open Plan token\n"
               "    PYTHONPATH=. python3 hardware_validation/run_on_real_ibm_device.py\n")
        if bad:
            msg += f"  ({len(bad)} file(s) in results/ failed validation and were ignored)\n"
        return msg, False
    lines = ["REAL-HARDWARE VALIDATION: VALIDATED -- result file(s) on record:"]
    for p, r in good:
        lines.append(f"  {r['backend']}  job {r['job_id']}  {r['timestamp_utc']}  {r['shots']} shots  "
                     f"TVD vs ideal {r['tvd_ideal']:.4f}, vs noisy model {r['tvd_noisy']:.4f}")
    return "\n".join(lines) + "\n", True


if __name__ == "__main__":
    text, ok = status_text()
    print(text)
    sys.exit(0 if ok else 1)
