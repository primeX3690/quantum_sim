# Native C kernel on Windows (and what happens if it is unavailable)

The native C/OpenMP kernel is **optional**. Without it the engine runs its pure-NumPy path: every result is identical, only gate application is slower (about 3-5x for single gates at 20-22 qubits on the test machine, see `reports/performance/`).

## Honest status

| Platform | Status |
|---|---|
| Linux (gcc) | Built, loaded, self-tested and benchmarked (`reports/native/native_kernel_linux.md`) |
| Windows (MinGW-w64 gcc / MSVC `cl`) | **Not yet compiled by the author.** The C source has the Windows export macro and no POSIX-only headers, and the loader now registers the compiler's DLL folder (needed for MinGW's `libgomp-1.dll`), but a Windows build still has to be run and its report saved. |
| macOS | Not tested |

Do not describe the Windows kernel as "verified" until `reports/native/native_kernel_win32.md` exists and says PASS.

## Verify on Windows (about 5 minutes)

Pick ONE compiler:

* **MinGW-w64** (e.g. MSYS2 `pacman -S mingw-w64-ucrt-x86_64-gcc`), then put its `bin` folder on `PATH`.
* **MSVC**: open "x64 Native Tools Command Prompt for VS" and run Python from there.

```powershell
python build_native.py -v          # builds core_engine\native\libqkernels_win32.dll
python cli.py info                 # backend: native  (or numpy + the reason)
python validation\native_kernel_report.py   # writes reports\native\native_kernel_win32.md
```

Commit `reports/native/native_kernel_win32.md` as the evidence.

## What the engine does when native is not available

| Situation | Behaviour |
|---|---|
| No compiler on PATH | `backend: numpy`, status "no working C compiler found"; a `.failed` marker stops repeated build attempts |
| Compiler exists, build fails | Same, with the last compiler error line in the status; `python build_native.py -v` shows the full log |
| DLL built but cannot load (e.g. `libgomp-1.dll` not found) | Falls back to NumPy; status explains, with a Windows hint |
| Native loads but fails its self-test (native != NumPy on random gates) | Native is disabled, NumPy is used |
| `QCORE_NATIVE=0` | Native forced off |

These fallbacks are covered by `tests/test_native_fallback.py` (run on Linux; the missing-compiler case is simulated by an empty `PATH`).

## Common Windows fixes

* `could not load native lib ... libgomp-1.dll`: add MinGW's `bin` folder to `PATH` (the loader also tries the compiler's own folder), or build without OpenMP (the build already retries without `-fopenmp`; you then get one thread).
* Antivirus quarantined the DLL: rebuild, or use `QCORE_NATIVE=0`.
* MSVC path (`/openmp`) was written but never executed: if it fails, send the `build_native.py -v` log.
