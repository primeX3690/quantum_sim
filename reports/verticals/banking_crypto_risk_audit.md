# Quantum-Safe Migration & QKD Inter-Branch Link Readiness Report

**Institution:** Sample Bank (illustrative inventory)  
**Generated (UTC):** 2026-12-20T19:06:27Z  

> These results come from a classical simulation of quantum algorithms and from published resource-estimation models. They are decision-support evidence for a pilot, not a certification, not investment/medical/legal advice and not a claim of quantum advantage on production data.

## 1. Executive summary

* **9 of 12** inventoried cryptographic assets are quantum-vulnerable; **8** violate the Mosca inequality under the central scenario (2035) and **8** under the aggressive scenario (2030).
* **4** assets are exposed to *harvest-now-decrypt-later* and **4** to *trust-now-forge-later*.
* Breaking RSA-2048 needs about **2.000e+07 physical qubits** and **7.778 hours** at p=1e-3 / 1 us cycles (calibrated to Gidney & Ekera 2021). No machine of that class exists today; the risk is timing, not present-day breakability.
* QKD readiness: **5 READY**, **0 MARGINAL**, **0 NOT READY** inter-branch links; 14 trusted relay sites required in total.

## 2. Shor's algorithm resource estimates

Fault-tolerant attack cost (surface code). Physical-qubit overhead is calibrated so that RSA-2048 at p=1e-3 / 1 us reproduces the published ~20 M qubits.

| Type | Bits | p_phys | Cycle (us) | Logical qubits | Distance | Physical qubits | Runtime (h) |
|---|---|---|---|---|---|---|---|
| rsa | 2,048 | 0.001 | 1 | 6,189 | 29 | 2.000e+07 | 7.778 |
| rsa | 3,072 | 0.001 | 1 | 9,287 | 29 | 3.001e+07 | 26.28 |
| rsa | 4,096 | 0.001 | 1 | 12,386 | 31 | 4.554e+07 | 62.33 |
| ecc | 256 | 0.001 | 1 | 2,330 | 31 | 8.567e+06 | 381.6 |
| ecc | 384 | 0.001 | 1 | 3,484 | 33 | 1.446e+07 | 1332 |
| ecc | 521 | 0.001 | 1 | 4,719 | 33 | 1.959e+07 | 3409 |
| rsa | 2,048 | 0.001 | 10 | 6,189 | 27 | 1.742e+07 | 7.778 |
| rsa | 3,072 | 0.001 | 10 | 9,287 | 27 | 2.614e+07 | 26.28 |
| rsa | 4,096 | 0.001 | 10 | 12,386 | 29 | 4.003e+07 | 62.33 |
| ecc | 256 | 0.001 | 10 | 2,330 | 29 | 7.529e+06 | 381.6 |
| ecc | 384 | 0.001 | 10 | 3,484 | 31 | 1.281e+07 | 1332 |
| ecc | 521 | 0.001 | 10 | 4,719 | 31 | 1.735e+07 | 3409 |
| rsa | 2,048 | 1.000e-04 | 1 | 6,189 | 15 | 5.689e+06 | 7.778 |
| rsa | 3,072 | 1.000e-04 | 1 | 9,287 | 15 | 8.537e+06 | 26.28 |
| rsa | 4,096 | 1.000e-04 | 1 | 12,386 | 15 | 1.139e+07 | 62.33 |
| ecc | 256 | 1.000e-04 | 1 | 2,330 | 15 | 2.142e+06 | 381.6 |
| ecc | 384 | 1.000e-04 | 1 | 3,484 | 17 | 4.053e+06 | 1332 |
| ecc | 521 | 1.000e-04 | 1 | 4,719 | 17 | 5.49e+06 | 3409 |
| rsa | 2,048 | 1.000e-04 | 10 | 6,189 | 13 | 4.356e+06 | 7.778 |
| rsa | 3,072 | 1.000e-04 | 10 | 9,287 | 13 | 6.536e+06 | 26.28 |
| rsa | 4,096 | 1.000e-04 | 10 | 12,386 | 15 | 1.139e+07 | 62.33 |
| ecc | 256 | 1.000e-04 | 10 | 2,330 | 15 | 2.142e+06 | 381.6 |
| ecc | 384 | 1.000e-04 | 10 | 3,484 | 15 | 3.202e+06 | 1332 |
| ecc | 521 | 1.000e-04 | 10 | 4,719 | 15 | 4.338e+06 | 3409 |

Published reference points:

* RSA-2048 in ~8 hours with ~20 million noisy qubits (p=1e-3, 1 us cycle) -- *Gidney & Ekera, Quantum 5, 433 (2021)*
* RSA-2048 in under a week with fewer than 1 million noisy qubits (improved arithmetic and yoked surface codes) -- *Gidney, 'How to factor 2048 bit RSA integers with less than a million noisy qubits' (2025)*
* ECDLP on a 256-bit curve: ~2330 logical qubits and ~1.3e11 Toffoli gates -- *Roetteler et al., ASIACRYPT 2017*

### Shor on this simulator (small semiprimes)

| N | Factors | Success | Counting qubits | Work qubits | Time (s) |
|---|---|---|---|---|---|
| 15 | [3, 5] | yes | 8 | 4 | 0.001 |
| 21 | [3, 7] | yes | 10 | 5 | 0.001 |
| 35 | [5, 7] | yes | 12 | 6 | 0.005 |
| 55 | [5, 11] | yes | 12 | 6 | 0.004 |
| 77 | [7, 11] | yes | 14 | 7 | 0.051 |
| 91 | [7, 13] | yes | 14 | 7 | 0.049 |

Statevector simulation cost explodes with key size -- the reason resource *estimation* (above) is the right tool for real key lengths:

| Key bits | Qubits to simulate | log10(bytes needed) |
|---|---|---|
| 64 | 192 | 59 |
| 128 | 384 | 116.8 |
| 1,024 | 3,072 | 926 |
| 2,048 | 6,144 | 1851 |
| 3,072 | 9,216 | 2775 |
| 4,096 | 12,288 | 3700 |

## 3. Cryptographic inventory risk (Mosca inequality: X + Y > Z)

CRQC arrival years are **scenario inputs** {'aggressive': 2030, 'central': 2035, 'conservative': 2040} relative to 2026; X = data shelf-life, Y = migration time.

| Asset | Algorithm | Quantum status | Threat | X (yr) | Y (yr) | Margin, central (yr) | Phase | PQC replacement |
|---|---|---|---|---|---|---|---|---|
| Root and issuing CA of internal PKI | RSA-4096 | BROKEN_BY_SHOR | TNFL | 20 | 4 | -15 | Phase 1 (high priority, complete by Dec 2028) | ML-DSA-65 (FIPS 204); SLH-DSA (FIPS 205) for roots / firmware needing conservative assumptions |
| KYC / loan documents archive (AES-128 at rest) | AES-128 | WEAKENED | HNDL | 25 | 2 | -18 | Phase 1 (high priority, complete by Dec 2028) | AES-256-GCM (already quantum-resistant at 128-bit equivalent) |
| HSM master keys and key-wrapping (card PIN, EMV) | RSA-3072 | BROKEN_BY_SHOR | direct | 15 | 5 | -11 | Phase 1 (high priority, complete by Dec 2028) | ML-KEM-1024 (FIPS 203) wrapping + AES-256 key hierarchy |
| Inter-branch / DC-DR site-to-site VPN (IKEv2 ECDH) | ECDH-384 | BROKEN_BY_SHOR | HNDL | 15 | 2 | -8 | Phase 1 (high priority, complete by Dec 2028) | ML-KEM-768 (FIPS 203), hybrid with X25519/ECDH during transition |
| Payment messaging PKI (SWIFT/RTGS/UPI gateways) signatures | RSA-2048 | BROKEN_BY_SHOR | TNFL | 10 | 4 | -5 | Phase 1 (high priority, complete by Dec 2028) | ML-DSA-65 (FIPS 204); SLH-DSA (FIPS 205) for roots / firmware needing conservative assumptions |
| Code / firmware signing (ATM, POS, mobile app) | ECDSA-256 | BROKEN_BY_SHOR | TNFL | 12 | 3 | -6 | Phase 2 (broad adoption by Dec 2029) | ML-DSA-65 (FIPS 204); SLH-DSA (FIPS 205) for roots / firmware needing conservative assumptions |
| Internet banking TLS (certificates + ECDHE key exchange) | ECDH-256 | BROKEN_BY_SHOR | HNDL | 10 | 3 | -4 | Phase 2 (broad adoption by Dec 2029) | ML-KEM-768 (FIPS 203), hybrid with X25519/ECDH during transition |
| Mobile banking app key agreement (X25519) | X25519-256 | BROKEN_BY_SHOR | HNDL | 8 | 3 | -2 | Phase 2 (broad adoption by Dec 2029) | ML-KEM-768 (FIPS 203), hybrid with X25519/ECDH during transition |
| Customer-facing TLS server certificates | RSA-2048 | BROKEN_BY_SHOR | TNFL | 1 | 2 | 6 | Phase 2 (broad adoption by Dec 2029) | ML-DSA-65 (FIPS 204); SLH-DSA (FIPS 205) for roots / firmware needing conservative assumptions |
| Core banking database encryption (AES-256) | AES-256 | SAFE | none | 15 | 1 | -7 | monitor | AES-256-GCM (already quantum-resistant at 128-bit equivalent) |
| Legacy interface still using 3DES (ATM network) | 3DES-112 | LEGACY_DEPRECATED | none | 5 | 2 | 2 | Phase 2 (broad adoption by Dec 2029) | AES-256-GCM (already quantum-resistant at 128-bit equivalent) |
| Audit-log integrity hashing (SHA-256) | SHA-256 | SAFE | none | 10 | 1 | -2 | monitor | SHA-384 / SHA3-384 for long-lived integrity |

Negative margin = the asset is already inside the danger window under that scenario.

## 4. QKD inter-branch link readiness

Decoy-state BB84 at 1.000e+09 Hz, 0.2 dB/km, detector efficiency 0.2; key demand 200 tunnels x 256 bit / 600 s = **85.33 bit/s**; usable single-hop span at >= 1000 bit/s is **192.1 km**.

| Link | Fiber (km) | Loss (dB) | Unrelayed key rate (bit/s) | Hops | End-to-end key rate (bit/s) | Coverage x demand | Status |
|---|---|---|---|---|---|---|---|
| Mumbai HQ <-> Mumbai data centre (metro) | 28 | 5.6 | 5.33e+06 | 1 | 5.33e+06 | 6.246e+04 | READY |
| Mumbai HQ <-> Pune regional hub | 150 | 30 | 1.719e+04 | 1 | 1.719e+04 | 201.5 | READY |
| Mumbai HQ <-> Ahmedabad hub | 530 | 106 | 0 | 3 | 3736 | 43.78 | READY |
| Mumbai HQ <-> Bengaluru operations | 1060 | 212 | 0 | 6 | 3736 | 43.78 | READY |
| Mumbai HQ <-> Delhi disaster-recovery site | 1440 | 288 | 0 | 8 | 2960 | 34.68 | READY |

Cross-check at 30 km: analytic 0.004857 vs Monte-Carlo 0.004395 key bits/pulse (QBER 0.01437).

Failover simulation: `{'topology': '6-site mesh, 14 dB links', 'baseline_ok': True, 'cut_link': ['N00', 'N01'], 'after_fiber_cut_ok': True, 'rerouted_path': ['N00', 'N03', 'N04', 'N05']}`

Caveats:

* Trusted-node relays are a physical-security liability: every relay site must be hardened and monitored.
* QKD protects key distribution only; national agencies (NSA, NCSC, ANSSI, BSI) recommend PQC as the primary migration path and QKD only as a complement on selected high-assurance links.
* QKD needs authenticated classical channels (information-theoretic MAC or PQC signatures) and dark/dedicated fiber or DWDM isolation.

## 5. Regulatory readiness matrix (RBI Q-SAFE / SAMA 2026-2027)

Readiness checklist built from secondary reporting of the documents (verify against primary texts). Dates for RBI are *recommendations* under consultation.

### RBI Q-SAFE Committee / SETU framework (India)
*Committee recommendations released for public consultation in Dec 2026; not yet binding RBI directions (scope and reporting would be defined by RBI)*  --  software evidence covers 4 of 6 requirements

| ID | Milestone | Requirement | Status in this report |
|---|---|---|---|
| RBI-1 | Dec 2027 | Foundations: board-approved quantum-readiness strategy, accountable executive | INSTITUTION ACTION REQUIRED: governance / third-party evidence cannot be produced by software |
| RBI-2 | Dec 2027 | Cryptographic bill of materials (CBOM) / cryptographic asset inventory | EVIDENCE: asset inventory + classification table in this report |
| RBI-3 | Dec 2028 | Migrate high-priority systems to quantum-safe cryptography | EVIDENCE: phased PQC migration plan in this report |
| RBI-4 | Dec 2029 | Broad adoption of PQC across the institution (legacy databases, external endpoints, archives) | EVIDENCE: phased PQC migration plan in this report |
| RBI-5 | ongoing | Quantum risk assessment feeding enterprise risk management | EVIDENCE: Mosca / HNDL / TNFL assessment + Shor resource analysis in this report |
| RBI-6 | ongoing | Vendor / third-party readiness (core banking, payment intermediaries) | INSTITUTION ACTION REQUIRED: governance / third-party evidence cannot be produced by software |

### SAMA circular 482021280 'Enhancement of Operational Resilience to Address Quantum Computing Risks' (Saudi Arabia)
*In force for SAMA-supervised institutions (issued 27 Aug 2026) per secondary reporting*  --  software evidence covers 2 of 4 requirements

| ID | Milestone | Requirement | Status in this report |
|---|---|---|---|
| SAMA-1 | 31 Dec 2026 | Classify / inventory cryptographic assets | EVIDENCE: asset inventory + classification table in this report |
| SAMA-2 | 31 Mar 2027 | Enterprise-level quantum risk assessment aligned with ERM, with action plans | EVIDENCE: Mosca / HNDL / TNFL assessment + Shor resource analysis in this report |
| SAMA-3 | ongoing | Quantum risk as a standing agenda item of the risk committees (governance) | INSTITUTION ACTION REQUIRED: governance / third-party evidence cannot be produced by software |
| SAMA-4 | ongoing | Third-party / vendor oversight on the critical path | INSTITUTION ACTION REQUIRED: governance / third-party evidence cannot be produced by software |

## 6. Recommended migration programme

1. **Inventory first** (CBOM): confirm the asset table with discovery tooling; classify by shelf-life and exposure.
2. **Hybrid now**: deploy X25519+ML-KEM-768 hybrids on internet-facing TLS and site-to-site VPN (blocks harvest-now-decrypt-later).
3. **Signatures**: dual-sign with ML-DSA-65 where verifiers can be upgraded; use SLH-DSA for roots and firmware; plan certificate-lifetime reductions.
4. **Symmetric**: move AES-128 archives to AES-256; no change needed for AES-256 / SHA-256 beyond inventory.
5. **QKD only where justified**: dedicated high-assurance links; keep PQC as the primary mechanism.
6. **Governance**: board-approved policy, accountable executive, vendor roadmap clauses, annual re-run of this audit.
