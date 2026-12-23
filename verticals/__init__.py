"""
verticals -- commercial B2B solution packs built ON TOP of the quantum simulator (no engine code is modified).

    verticals.banking     Banking & Financial Security Suite   (crypto-risk audit + QKD readiness, portfolio QAOA + credit-risk amplitude estimation)
    verticals.biopharma   Bio-Pharma & Drug Discovery Suite    (VQE binding energies / noisy dissociation curves, HP protein folding + docking)

Run everything:  python -m verticals.run_demo            (writes JSON + Markdown client proof reports to ./reports/verticals)
REST:            POST /api/v3/verticals/banking   and   POST /api/v3/verticals/biopharma
Honest scope: all results are classical SIMULATIONS of quantum algorithms / resource estimates; none claims a quantum speed-up on real data.
"""
__version__ = "1.0"
