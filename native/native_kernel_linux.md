# Native kernel report

- platform: Linux-6.18.44-fc-v114-x86_64-with-glibc2.39 (x86_64)
- python: 3.12.3, numpy 2.4.4
- compilers on PATH: gcc=/usr/bin/gcc, cc=/usr/bin/cc
- kernel backend in use: **native**
- status: native C (loaded, 1 thread(s))
- threads: 1

- GHZ-10 check with active backend: PASS
- native vs NumPy max difference (H gate, 20 qubits): 0.00e+00 -> PASS
- H gate on 20 qubits, best of 5: native 4.96 ms, numpy 14.69 ms

**Overall: PASS**
