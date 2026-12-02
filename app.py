import json
import uuid
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.predict import load_artifacts, predict_dataframe


st.set_page_config(
    page_title="Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_artifacts():
    return load_artifacts()


def render_browser_history(current_record=None):
    record_json = json.dumps(current_record or {}, ensure_ascii=False)
    components.html(
        f"""
        <style>
          body {{
            background-color: #0e1117;
            color: #ffffff;
            font-family: "Source Sans Pro", sans-serif;
            margin: 0;
          }}
          .history-container {{
            background-color: #0e1117;
            color: #ffffff;
            font-family: "Source Sans Pro", sans-serif;
            padding: 12px;
            border-radius: 8px;
          }}
          h3 {{
            color: #ffffff;
            margin: 0 0 10px 0;
          }}
          #clear-history {{
            background-color: #262730;
            color: #ffffff;
            border: 1px solid #4a4d57;
            border-radius: 6px;
            padding: 6px 12px;
            cursor: pointer;
            margin-bottom: 12px;
          }}
          #clear-history:hover {{
            background-color: #343642;
          }}
          table {{
            border-collapse: collapse;
            width: 100%;
            color: #ffffff;
            background-color: #0e1117;
          }}
          th, td {{
            border: 1px solid #3d4048;
            padding: 8px 10px;
            text-align: left;
            color: #ffffff;
          }}
          th {{
            background-color: #262730;
            font-weight: 600;
          }}
          p {{
            color: #ffffff;
          }}
        </style>
        <div class="history-container">
          <h3>Prediction history</h3>
          <button id="clear-history">Clear history</button>
          <div id="history"></div>
        </div>
        <script>
          const key = "fraud_detection_history_v1";
          const current = {record_json};
          let history = JSON.parse(localStorage.getItem(key) || "[]");

          if (current.run_id && !history.some(item => item.run_id === current.run_id)) {{
            history.unshift(current);
            history = history.slice(0, 20);
            localStorage.setItem(key, JSON.stringify(history));
          }}

          function render() {{
            const target = document.getElementById("history");
            if (!history.length) {{
              target.innerHTML = "<p>Chưa có lịch sử.</p>";
              return;
            }}
            target.innerHTML = "<table>" +
              "<tr><th>Time</th><th>File</th><th>Rows</th><th>Fraud</th><th>Normal</th><th>Fraud rate</th></tr>" +
              history.map(item => `<tr><td>${{item.time}}</td><td>${{item.file_name}}</td><td>${{item.rows}}</td><td>${{item.fraud}}</td><td>${{item.normal}}</td><td>${{item.fraud_rate}}%</td></tr>`).join("") +
              "</table>";
          }}

          document.getElementById("clear-history").onclick = () => {{
            history = [];
            localStorage.removeItem(key);
            render();
          }};
          render();
        </script>
        """,
        height=330,
    )


st.title("🛡️ Fraud Detection")
st.write("Upload a CSV file to score transactions with the trained Random Forest model.")

try:
    model, preprocessing = get_artifacts()
except Exception as exc:
    st.error(f"Không thể tải model artifacts: {exc}")
    st.stop()

with st.sidebar:
    st.header("Model information")
    st.write("Model: Random Forest")
    st.write(f"Features: {len(preprocessing['feature_names'])}")
    st.write(f"Threshold: {model['threshold']:.6f}")
    max_rows = st.number_input(
        "Maximum rows to process",
        min_value=1,
        max_value=200000,
        value=10000,
        step=1000,
    )

uploaded_file = st.file_uploader("Chọn file CSV", type=["csv"])

if uploaded_file is not None and st.button("Chạy dự đoán", type="primary"):
    try:
        input_df = pd.read_csv(uploaded_file, nrows=int(max_rows))
        if input_df.empty:
            st.warning("File CSV không có dữ liệu.")
            st.stop()

        with st.spinner("Đang xử lý dữ liệu và dự đoán..."):
            predictions = predict_dataframe(input_df, model, preprocessing)

        fraud_count = int((predictions["prediction"] == "Fraud").sum())
        normal_count = int((predictions["prediction"] == "Normal").sum())
        total = len(predictions)
        fraud_rate = fraud_count / total * 100
        average_risk = float(predictions["fraud_probability"].mean() * 100)

        st.session_state["predictions"] = predictions
        st.session_state["prediction_file_name"] = uploaded_file.name
        st.session_state["summary"] = {
            "fraud": fraud_count,
            "normal": normal_count,
            "total": total,
            "fraud_rate": fraud_rate,
            "average_risk": average_risk,
        }

    except Exception as exc:
        st.error(f"Không thể dự đoán file này: {exc}")


if "predictions" in st.session_state:
    predictions = st.session_state["predictions"]
    summary = st.session_state["summary"]

    st.subheader("Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total transactions", summary["total"])
    col2.metric("Fraud", summary["fraud"])
    col3.metric("Normal", summary["normal"])
    col4.metric("Average risk score", f"{summary['average_risk']:.2f}%")

    st.progress(min(summary["fraud_rate"] / 100, 1.0))
    st.caption(f"Fraud rate: {summary['fraud_rate']:.2f}%")

    st.subheader("Prediction results")
    st.dataframe(predictions, use_container_width=True, height=500)
    st.download_button(
        "Tải kết quả CSV",
        data=predictions.to_csv(index=False).encode("utf-8-sig"),
        file_name="fraud_predictions.csv",
        mime="text/csv",
    )

    history_record = {
        "run_id": str(uuid.uuid4()),
        "time": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M"),
        "file_name": st.session_state["prediction_file_name"],
        "rows": summary["total"],
        "fraud": summary["fraud"],
        "normal": summary["normal"],
        "fraud_rate": f"{summary['fraud_rate']:.2f}",
    }
    render_browser_history(history_record)
else:
    st.info("Upload a CSV file and click 'Chạy dự đoán' to begin.")
    render_browser_history()
