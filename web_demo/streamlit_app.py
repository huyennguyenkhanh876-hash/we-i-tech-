"""Web Demo VN30Forecast AI (môđun 2.6 của Thuyết minh).

Chạy local (từ thư mục gốc repo):
    streamlit run web_demo/streamlit_app.py
Deploy Streamlit Community Cloud: main file = web_demo/streamlit_app.py (dùng web_demo/requirements.txt).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

from vn30.m2_6_web_demo.views import (charts, home, model, module6, multi_horizon,  # noqa: E402
                                     overview, performance, signals, strategy, trade, upload)

st.set_page_config(page_title="VN30Forecast AI", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

pages = {
    "Trang chủ": [
        st.Page(overview.render, title="Tổng quan thị trường", icon=":material/home:", url_path="", default=True),
    ],
    "Giao dịch thử": [
        st.Page(trade.render, title="Sàn giao dịch thử", icon=":material/candlestick_chart:", url_path="giao-dich"),
    ],
    "Phân tích và dự báo": [
        st.Page(charts.render, title="Dữ liệu thị trường", icon=":material/table_chart:", url_path="du-lieu"),
        st.Page(home.render, title="Dự báo VN30 (bài báo)", icon=":material/psychology:", url_path="du-bao"),
        st.Page(multi_horizon.render, title="Dự báo đa khung (module 5)", icon=":material/stacked_line_chart:",
                url_path="da-khung"),
        st.Page(signals.render, title="Tín hiệu giao dịch", icon=":material/swap_vert:", url_path="tin-hieu"),
        st.Page(performance.render, title="Hiệu năng mô hình", icon=":material/monitoring:", url_path="hieu-nang"),
    ],
    "Kết quả nghiên cứu (cho hội đồng)": [
        st.Page(strategy.render, title="Hiệu quả chiến lược", icon=":material/savings:", url_path="hieu-qua"),
        st.Page(module6.render, title="Tín hiệu và backtest (module 6)", icon=":material/fact_check:",
                url_path="module-6"),
        st.Page(model.render, title="Về mô hình", icon=":material/model_training:", url_path="ve-mo-hinh"),
        st.Page(upload.render, title="Thử với dữ liệu của bạn", icon=":material/upload_file:", url_path="thu-du-lieu"),
    ],
}
st.navigation(pages, position="sidebar", expanded=True).run()
