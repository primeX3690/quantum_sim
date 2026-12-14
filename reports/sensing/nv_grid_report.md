# NV-diamond grid current sensor: SIMULATION report

All numbers come from a software model (seed 1). No hardware was measured.

| Quantity | Value |
|---|---|
| Sample rate | 5000 S/s (1482/1500 samples valid) |
| Load current RMS error | 0.0990 A |
| Fault current RMS error | 0.109 A |
| Fault peak, true / measured | 4666 A / 4666 A |
| Fault detection latency | 0.40 ms |
| False alarms before the fault | 0 |
| THD, true / measured | 5.385 % / 5.381 % |
| Field RMS error | 247.5 nT |
| Cramer-Rao bound (per sample) | 189.2 nT |
| RMS error / CRB | 1.31 |
| Sensitivity from CRB | 2.676 nT/sqrt(Hz) |
| Temperature at end, true / measured | 302.50 K / 302.51 K |

## Limits of this model

* The conductor is a single infinite straight wire; neighbouring phases and external fields are not modelled.
* Photon rate, contrast and T2* are assumed values for a good NV ensemble, not a measured device.
* Microwave frequency is updated per shot and a wide-band sweep is available: this needs AWG/FPGA hardware.
* After a lock loss the sensor is blind for the detection sample plus two acquisition sweeps.
* Each sample is an average over its 200 us window, which slightly attenuates the higher harmonics.
* The first sample after power-on is used to find the resonance (not counted as a false alarm).
* Insulation, optics, diamond mounting, EMC and certification are not addressed.
