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


def _get_initial_theme() -> str:
    try:
        theme = getattr(st.context, "theme", None)
        if theme is None:
            return ""
        theme_type = getattr(theme, "type", None)
        if theme_type is None and isinstance(theme, dict):
            theme_type = theme.get("type")
        if theme_type in ("dark", "light"):
            return theme_type
    except Exception:
        pass
    return ""


def render_browser_history(current_record=None):
    record_json = json.dumps(current_record or {}, ensure_ascii=False)
    initial_theme_json = json.dumps(_get_initial_theme())
    components.html(
        f"""
        <style>
          :root {{
            --text: #31333f;
            --surface: #f0f2f6;
            --surface-hover: #e2e5ec;
            --border: #d3d7e0;
            --table-bg: transparent;
          }}
          :root[data-theme="dark"] {{
            --text: #fafafa;
            --surface: #262730;
            --surface-hover: #343642;
            --border: #3d4048;
            --table-bg: transparent;
          }}
          html, body {{
            background: transparent;
            color: var(--text);
            font-family: "Source Sans Pro", sans-serif;
            margin: 0;
          }}
          .history-container {{
            background: transparent;
            color: var(--text);
            font-family: "Source Sans Pro", sans-serif;
            padding: 4px 0;
          }}
          h3 {{
            color: var(--text);
            margin: 0 0 10px 0;
          }}
          #clear-history {{
            background-color: var(--surface);
            color: var(--text);
            border: 1px solid var(--border);
            border-radius: 6px;
            padding: 6px 12px;
            cursor: pointer;
            margin-bottom: 12px;
          }}
          #clear-history:hover {{
            background-color: var(--surface-hover);
          }}
          table {{
            border-collapse: collapse;
            width: 100%;
            color: var(--text);
            background: var(--table-bg);
          }}
          th, td {{
            border: 1px solid var(--border);
            padding: 8px 10px;
            text-align: left;
            color: var(--text);
          }}
          th {{
            background-color: var(--surface);
            font-weight: 600;
          }}
          p {{
            color: var(--text);
          }}
        </style>
        <div class="history-container">
          <h3>Prediction history</h3>
          <button id="clear-history">Clear history</button>
          <div id="history"></div>
        </div>
        <script>
          const initialTheme = {initial_theme_json};

          function parseRgb(colorStr) {{
            if (!colorStr) return null;
            const match = colorStr.match(/rgba?\\(\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,\\s*(\\d+)(?:\\s*,\\s*([\\d.]+))?\\s*\\)/i);
            if (!match) return null;
            const alpha = match[4] !== undefined ? parseFloat(match[4]) : 1;
            if (alpha === 0) return null;
            return {{
              r: parseInt(match[1], 10),
              g: parseInt(match[2], 10),
              b: parseInt(match[3], 10)
            }};
          }}

          function luminance(rgb) {{
            return (0.299 * rgb.r + 0.587 * rgb.g + 0.114 * rgb.b) / 255;
          }}

          function detectTheme() {{
            try {{
              const parentDoc = window.parent.document;
              const parentWin = window.parent;
              const selectors = [
                '[data-testid="stAppViewContainer"]',
                '[data-testid="stApp"]',
                '.stApp',
                'body',
                'html'
              ];
              for (const sel of selectors) {{
                const el = sel === 'body'
                  ? parentDoc.body
                  : sel === 'html'
                    ? parentDoc.documentElement
                    : parentDoc.querySelector(sel);
                if (!el) continue;
                const bg = parseRgb(parentWin.getComputedStyle(el).backgroundColor);
                if (bg) {{
                  return luminance(bg) < 0.5 ? "dark" : "light";
                }}
              }}
              const textTarget = parentDoc.querySelector('[data-testid="stAppViewContainer"]') || parentDoc.body;
              if (textTarget) {{
                const fg = parseRgb(parentWin.getComputedStyle(textTarget).color);
                if (fg) {{
                  return luminance(fg) > 0.5 ? "dark" : "light";
                }}
              }}
            }} catch (e) {{
              // Fall back when parent DOM cannot be inspected
            }}
            if (initialTheme === "dark" || initialTheme === "light") {{
              return initialTheme;
            }}
            return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
              ? "dark"
              : "light";
          }}

          function applyTheme() {{
            document.documentElement.setAttribute("data-theme", detectTheme());
          }}

          applyTheme();

          let rafScheduled = false;
          function scheduleThemeUpdate() {{
            if (rafScheduled) return;
            rafScheduled = true;
            requestAnimationFrame(() => {{
              rafScheduled = false;
              applyTheme();
            }});
          }}

          try {{
            const parentDoc = window.parent.document;
            const headObserver = new MutationObserver(scheduleThemeUpdate);
            if (parentDoc.head) {{
              headObserver.observe(parentDoc.head, {{
                childList: true,
                subtree: true,
                characterData: true
              }});
            }}
            const attrObserver = new MutationObserver(scheduleThemeUpdate);
            if (parentDoc.documentElement) {{
              attrObserver.observe(parentDoc.documentElement, {{ attributes: true }});
            }}
            const stApp = parentDoc.querySelector('[data-testid="stApp"]');
            if (stApp) {{
              attrObserver.observe(stApp, {{ attributes: true }});
            }}
          }} catch (e) {{
            // Ignore cross-origin restrictions
          }}

          if (window.matchMedia) {{
            const mq = window.matchMedia("(prefers-color-scheme: dark)");
            if (mq.addEventListener) {{
              mq.addEventListener("change", applyTheme);
            }} else if (mq.addListener) {{
              mq.addListener(applyTheme);
            }}
          }}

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
