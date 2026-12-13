"""Trang performance — khung tạm, nội dung do lớp sau điền."""
from __future__ import annotations

import streamlit as st

from vn30.m2_6_web_demo import ui


def render():
    ui.setup_page()
    st.title("performance")
    st.info("Trang đang được hoàn thiện.")
