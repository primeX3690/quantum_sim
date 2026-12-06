"""
webapp/streamlit_app.py -- optional Streamlit front-end (needs: pip install streamlit).

    streamlit run webapp/streamlit_app.py

It is a thin wrapper over webapp/demo_logic.py (the same tested functions the stdlib
server uses). If you do not want to install anything, use `python webapp/serve.py` instead.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st  # noqa: E402

from webapp import demo_logic as L  # noqa: E402

st.set_page_config(page_title="my_quantum_core demo", page_icon="⚛️", layout="wide")
st.title("my_quantum_core: web demo")
st.caption("From-scratch quantum simulator running on your own machine: no cloud, no Qiskit.")

tab1, tab2, tab3 = st.tabs(["Circuit", "QKD (BB84)", "Teleportation"])

with tab1:
    name = st.selectbox("Preset", list(L.PRESETS))
    text = st.text_area("Circuit (one gate per line, e.g. `h 0`, `cnot 0 1`)", L.PRESETS[name], height=200, key=f"c_{name}")
    c1, c2 = st.columns(2)
    shots = c1.number_input("Shots", 1, L.MAX_SHOTS, 1000)
    backend = c2.selectbox("Backend", ["auto", "statevector", "mps"])
    if st.button("Run circuit", type="primary"):
        try:
            r = L.run_circuit_text(text, shots, 1, backend)
            st.write(f"{r['n_qubits']} qubits, {r['gates']} gates, depth {r['depth']}, backend **{r['backend']}**")
            if "max_bond_dim" in r:
                st.write(f"MPS bond dimension {r['max_bond_dim']}, memory {r['mps_memory_kib']:.1f} KiB")
            st.code(r["drawing"])
            st.bar_chart({c["bits"]: c["count"] for c in r["counts"]})
        except ValueError as e:
            st.error(str(e))

with tab2:
    n = st.slider("Qubits sent", 50, 2000, 400, 50)
    eve = st.checkbox("Eavesdropper on the line")
    if st.button("Run BB84", type="primary"):
        try:
            r = L.run_qkd(n, eve, 1)
            st.metric("QBER", f"{r['qber'] * 100:.1f}%", help=f"alarm above {r['qber_threshold'] * 100:.0f}%")
            (st.error if r["eavesdropper_detected"] else st.success)(
                "EAVESDROPPER DETECTED: key discarded" if r["eavesdropper_detected"] else "Channel looks clean")
            st.caption(r["note"])
        except ValueError as e:
            st.error(str(e))

with tab3:
    th = st.slider("theta", 0.0, 3.14, 1.2)
    ph = st.slider("phi", 0.0, 6.28, 0.5)
    if st.button("Teleport a qubit", type="primary"):
        r = L.run_teleport(th, ph, 1)
        st.write(f"Classical bits sent: {r['m0']}{r['m1']}; fidelity **{r['fidelity']:.6f}**")
