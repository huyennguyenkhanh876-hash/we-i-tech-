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

from vn30.m2_6_web_demo.views import charts, home, model, strategy, trade, upload  # noqa: E402

st.set_page_config(page_title="VN30Forecast AI", page_icon="📈", layout="wide")

pages = {
    "Giao dịch thử": [
        st.Page(trade.render, title="Sàn giao dịch thử", icon=":material/candlestick_chart:", url_path="giao-dich",
                default=True),
    ],
    "Kết quả nghiên cứu (cho hội đồng)": [
        st.Page(home.render, title="Tín hiệu AI theo từng thời điểm", icon=":material/psychology:", url_path="tin-hieu"),
        st.Page(charts.render, title="Biểu đồ và lịch sử tín hiệu", icon=":material/show_chart:", url_path="bieu-do"),
        st.Page(strategy.render, title="Hiệu quả chiến lược", icon=":material/savings:", url_path="hieu-qua"),
        st.Page(model.render, title="Về mô hình", icon=":material/model_training:", url_path="ve-mo-hinh"),
        st.Page(upload.render, title="Thử với dữ liệu của bạn", icon=":material/upload_file:", url_path="thu-du-lieu"),
    ],
}
st.navigation(pages, position="top").run()
