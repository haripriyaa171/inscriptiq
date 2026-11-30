"""InscriptIQ - run:  streamlit run app.py
Flow: landing -> login / register (or guest) -> app shell (sidebar + pages) in ui_pages.py"""
import streamlit as st

st.set_page_config(page_title="InscriptIQ", page_icon="🛕", layout="wide")
import ui_pages as U

SS = st.session_state
SS.setdefault("view", "landing")
{"landing": U.landing, "auth": U.auth_page}.get(SS["view"], U.shell)()
