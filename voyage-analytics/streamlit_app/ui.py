"""Shared look and feel, copied from the hotel module so every page matches."""
import streamlit as st

_CSS = """
<style>
.stApp { background-color: #F5F7FB; }
.block-container { padding-top: 2rem; padding-bottom: 2rem; max-width: 1250px; }
h1 { color: #153B50 !important; font-weight: 800 !important; }
h2, h3 { color: #20566B !important; font-weight: 700 !important; }
.stButton > button {
    background-color: #167D8D; color: white; border-radius: 10px; border: none;
    padding: 0.6rem 1.2rem; font-weight: 600; transition: 0.2s ease;
}
.stButton > button:hover { background-color: #105C6A; color: white; border: none; }
[data-testid="stMetric"] {
    background-color: white; padding: 18px; border-radius: 12px;
    border: 1px solid #E2E8F0; box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: white; border-radius: 14px; border: 1px solid #DCE5EC; padding: 10px;
}
[data-testid="stDataFrame"] { border-radius: 10px; }
.stAlert { border-radius: 10px; }
hr { border-color: #DCE5EC; }
</style>
"""


def setup(title: str, icon: str):
    st.set_page_config(page_title=title, page_icon=icon, layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, text: str):
    with st.container(border=True):
        st.title(title)
        st.subheader(subtitle)
        st.write(text)


def footer(module_name: str):
    st.divider()
    st.markdown(
        f"""
        <div style="text-align: center; color: #64748B; padding: 10px;">
            ✈️ <b>Voyage AI</b> | {module_name}
        </div>
        """,
        unsafe_allow_html=True,
    )
