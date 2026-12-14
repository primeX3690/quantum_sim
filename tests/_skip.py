"""Shared skip helper: pytest.skip under pytest, SkipTest (understood by run_tests.py) otherwise.
pytest's Skipped derives from BaseException, which the dependency-free runner would not catch."""
import os


class SkipTest(Exception):
    pass


def skip(msg):
    if os.environ.get("PYTEST_CURRENT_TEST"):
        import pytest
        pytest.skip(msg)
    raise SkipTest(msg)
