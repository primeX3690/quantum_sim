"""tests/test_hardware_status.py -- the 'validated on real hardware' claim must be gated on a real result file."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hardware_validation import status                      # noqa: E402


def _with_results(files):
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "results"))
    for name, content in files.items():
        with open(os.path.join(d, "results", name), "w") as f:
            f.write(content if isinstance(content, str) else json.dumps(content))
    old, status.HERE = status.HERE, d
    try:
        return status.status_text()
    finally:
        status.HERE = old


GOOD = {"job_id": "abc123", "backend": "ibm_example", "simulator": False, "shots": 100,
        "raw_counts": {"00": 48, "11": 49, "01": 3}, "timestamp_utc": "2026-10-14T10:00:00Z",
        "tvd_ideal": 0.03, "tvd_noisy": 0.01}


def test_no_files_means_not_validated():
    text, ok = _with_results({})
    assert ok is False and "NOT VALIDATED" in text


def test_valid_file_means_validated():
    text, ok = _with_results({"ibm_example_abc123.json": GOOD})
    assert ok is True and "abc123" in text


def test_fake_or_simulator_or_tampered_files_are_rejected():
    sim = dict(GOOD, simulator=True)
    nojob = {k: v for k, v in GOOD.items() if k != "job_id"}
    badsum = dict(GOOD, raw_counts={"00": 1})
    text, ok = _with_results({"a.json": sim, "b.json": nojob, "c.json": badsum, "d.json": "{not json"})
    assert ok is False and "failed validation" in text
