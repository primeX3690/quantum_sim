"""Command-line entry point: `quantum-core ...` (same CLI as the source project, compiled)."""
from quantum_core._impl.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
