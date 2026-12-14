"""
sensing -- quantum sensor digital twin and signal processing (NumPy + the C++ core of core_engine).

    solver            Lindblad master equation (C++ RK4 / Krylov, NumPy fallback)
    sensors           NV-centre magnetometer, atomic clock, Rydberg RF electrometer
    protocols         ODMR, Ramsey, Hahn echo, CPMG, XY8, noise spectroscopy
    signal_processor  photon counts -> fields: Bayesian estimator, QFI/CRB, Kalman, readout mitigation

This is a SIMULATION. Default parameters are literature-typical values, not a calibration of any device.
"""
