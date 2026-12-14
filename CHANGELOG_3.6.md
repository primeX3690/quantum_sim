# Changelog 3.6.0 (QKD channel and network)

## Added
* `algorithms/qkd_channel.py`, `algorithms/qkd_network_sim.py`, `tests/test_multihop_qkd.py`, `QKD_NETWORK.md`.
* `qsim qkd-net` and `qsim qkd-link`.
* `chandipur_trial` preset, LDPC reconciliation, `Attack.beam_splitting`.
* `simulate_bb84_link`, `trusted_node_relay`, `xor_bytes`.
* `key_aborted` field in the `simulate_bb84` result.

## Fixed
* `decoy_session(sigma > 0)` took the statistical bounds in the optimistic direction (it lowered Q_mu and
  raised Q_nu, which raises the Y1 bound). It now takes the pessimistic side, so rates with `sigma > 0`
  are lower than in 3.5. Results with `sigma = 0` are unchanged.

## Not done / not verified
* No QKD hardware or field data. Docker image and standalone binary were not rebuilt.
* `VALIDATION_DOSSIER.*` was not regenerated; it still describes 3.5.0.

## Test run (this release, one Linux sandbox)
385 passed, 38 skipped, 0 failed (39 test files, run file by file). Skips are mostly optional C++ / GPU paths.
