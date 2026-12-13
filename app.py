"""Streamlit chat UI.  streamlit run app.py   (set MODE=gemini in .env to use Gemini)"""
import os

import streamlit as st
from dotenv import load_dotenv

from supportagent.factory import build_agent

load_dotenv()
st.set_page_config(page_title="Kestrel Goods Support", page_icon="🛍️")
st.title("Kestrel Goods Support")
mode = os.getenv("MODE", "extractive")
st.caption(f"Demo store with fictional data. Mode: {mode}. Try order KG100204 with phone digits 9054.")

if "agent" not in st.session_state:
    st.session_state.agent = build_agent(mode)
    st.session_state.chat = []

for role, text, meta in st.session_state.chat:
    with st.chat_message(role):
        st.write(text)
        if meta:
            st.caption(meta)

if q := st.chat_input("Ask about orders, returns, shipping..."):
    with st.chat_message("user"):
        st.write(q)
    r = st.session_state.agent.respond(q)
    meta = f"{r.action} · confidence {r.confidence} · {r.latency_s}s" + (f" · sources: {', '.join(r.citations)}" if r.citations else "")
    with st.chat_message("assistant"):
        st.write(r.text)
        st.caption(meta)
        if r.tool_trace:
            with st.expander("Tool calls"):
                st.json(r.tool_trace)
    st.session_state.chat += [("user", q, ""), ("assistant", r.text, meta)]
