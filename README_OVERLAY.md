# my_quantum_core v3.3 overlay

Copy these files over your v3.2.0 tree (paths are the package layout your imports use: core_engine/, algorithms/, qasm/,
noise_channel/, validation/, tests/). Nothing is deleted. Then:

    python build_cpp.py                                          # rebuild the C++ core (new headers are picked up automatically)
    PYTHONPATH=. python3 validation/make_validation_report.py    # regenerates VALIDATION_DOSSIER.md / .json on YOUR machine

Documents in this zip: CHANGELOG_3.3.md, QEC_AND_DYNAMIC_CIRCUITS.md (usage of weighted MWPM and noisy dynamic circuits),
CPP_CORE_AND_PACKAGING.md (C++ build, CUDA/nvcc flags), VALIDATION_DOSSIER.md/.json.

`optional/build_cpp.py` is the g++ build script used to produce these results - use it only if you do not already have a build_cpp.py.
VALIDATION_DOSSIER.* here were generated in a sandbox (1 core, no GPU); regenerate them on your machine before sending them anywhere.
