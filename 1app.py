import streamlit as st
import game_page
import lab_page
import system_page
import theory_page

st.set_page_config(page_title="Avionics Thermal Lab", layout="wide")

pages = [
    st.Page(game_page.render, title="Launch Day (3D game)", url_path="game", default=True),
    st.Page(lab_page.render, title="Pad Cooling Lab", url_path="lab"),
    st.Page(system_page.render, title="Full System Model", url_path="system"),
    st.Page(theory_page.render, title="Theory and Methods", url_path="theory"),
]
st.navigation(pages).run()
