"""Interactive PTB-XL ECG record explorer using held-out test examples."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.signal import welch

from ecg_lab import CLASSES, CLASS_NAMES
from ecg_lab.signal import FS, LEADS, approximate_r_peaks

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(page_title="ECG Signal Lab", page_icon="♥", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1450px; padding-top: 1.8rem;}
h1, h2, h3 {color: #16333d;}
div[data-testid="stMetric"] {background: #f0f6f6; border: 1px solid #d7e6e6; padding: 0.8rem; border-radius: 0.7rem;}
div[data-testid="stMetric"] * {color: #16333d !important;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_examples():
    table = pd.read_csv(RESULTS / "dashboard_examples.csv")
    arrays = np.load(RESULTS / "dashboard_examples.npz")
    return table, arrays["raw"], arrays["filtered"]


@st.cache_data
def load_metrics():
    return pd.read_csv(RESULTS / "metrics.csv"), pd.read_csv(RESULTS / "per_class_metrics.csv")


st.title("ECG Signal Lab")
st.write("An electrocardiogram (ECG) records the heart’s electrical activity over time. This project explores how signal processing and machine learning can identify patterns in those recordings. Each example contains **10 seconds of data from 12 leads**—different views of the same heart activity.")
st.write("Compare a model using 96 measured signal features with a **convolutional neural network (CNN)** that learns from waveforms. The models were developed using 21,388 PTB-XL ECGs; this explorer shows **27 selected examples from the unseen test set**, including successful predictions and errors.")
st.caption("A research and learning demonstration. Predictions are not a medical diagnosis.")

with st.expander("Start here: how to use this dashboard", expanded=True):
    st.markdown("""
1. **Choose an ECG in the sidebar** (open it with the top-left arrow on a narrow screen). Start with record **9** for a normal example, **162** for several matching labels, or **274** for a missed label. Keep **Show records → All** to find all three.
2. **Explore the signal.** Switch between Raw and Filtered, select leads, and zoom with the time slider. Hover over a trace to read its amplitude and time.
3. **Compare labels and scores.** Dataset labels are the reference annotations. CNN predicted labels are the model’s decisions; a recording can have several labels at once. Scroll down to inspect the scores and the full test-set results.
""")
    st.caption("The controls change the waveform view. Peak and frequency charts show the full recording; saved model scores stay the same when you change the view.")

with st.expander("What do the label abbreviations mean?"):
    st.markdown("""
| Label | Meaning in this dataset |
|---|---|
| **NORM** | Normal ECG |
| **MI** | Myocardial infarction category |
| **STTC** | Changes in the ST segment or T wave |
| **CD** | Conduction disturbance: an electrical conduction pattern |
| **HYP** | Hypertrophy category: patterns associated with enlarged heart muscle |

These are broad recording-level annotations. A mismatch shows disagreement with the dataset label and is useful for investigating model errors.
""")
if not (RESULTS / "dashboard_examples.csv").exists():
    st.error("Run the experiment first: python -m ecg_lab.run --data-dir data --cache-dir cache --results-dir results --prepare")
    st.stop()

records, raw_all, filtered_all = load_examples()
metrics, per_class = load_metrics()
with st.sidebar:
    st.header("Record explorer")
    class_filter = st.selectbox("Show records", ["All"] + list(CLASSES), format_func=lambda x: "All" if x == "All" else CLASS_NAMES[x], help="Filter examples by their dataset annotation, not the model prediction.")
    candidates = records if class_filter == "All" else records.loc[records[class_filter].eq(1)]
    selected_id = st.selectbox("ECG record ID", candidates.ecg_id.astype(int).tolist())
    display = st.radio("Signal", ["Filtered", "Raw"], horizontal=True)
    chosen_leads = st.multiselect("Leads", LEADS, default=["II", "V1", "V5"])
    time_range = st.slider("Time range (seconds)", 0.0, 10.0, (0.0, 10.0), 0.1)
    st.markdown("[Dataset source: PTB-XL v1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)")

position = int(records.index[records.ecg_id.eq(selected_id)][0])
row = records.iloc[position]
raw, filtered = raw_all[position], filtered_all[position]
wave = filtered if display == "Filtered" else raw
truth = [name for name in CLASSES if row[name] == 1]
predicted = [name for name in CLASSES if row[f"cnn_pred_{name}"] == 1]

col1, col2, col3 = st.columns(3)
col1.metric("Dataset labels", ", ".join(truth) or "None")
col2.metric("CNN predicted labels", ", ".join(predicted) or "None")
col3.metric("Low-variation leads", f"{int(row.flat_leads)} / 12", help="Number of raw leads with standard deviation below 0.01 mV. This is a simple quality flag, not a clinical assessment.")

st.subheader("Waveform")
st.caption("ECG amplitude is measured in millivolts (mV). Filtered applies a 0.5–40 Hz bandpass to reduce slow baseline movement and higher-frequency components. Compare it with Raw to see the processing effect.")
if not chosen_leads:
    st.info("Select at least one lead in the sidebar.")
else:
    time = np.arange(len(wave)) / FS
    mask = (time >= time_range[0]) & (time <= time_range[1])
    fig = go.Figure()
    spacing = max(0.8, float(np.max(np.ptp(wave[:, [LEADS.index(name) for name in chosen_leads]], axis=0))) * 1.2)
    for j, name in enumerate(chosen_leads):
        absolute = wave[:, LEADS.index(name)]
        values = absolute - j * spacing
        fig.add_trace(go.Scatter(x=time[mask], y=values[mask], customdata=absolute[mask], mode="lines", name=name, line=dict(width=1.2), hovertemplate=f"{name}: %{{customdata:.2f}} mV at %{{x:.2f}} s<extra></extra>"))
    fig.update_layout(height=max(320, 105 * len(chosen_leads)), margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Time (seconds)", yaxis_title="Leads, vertically offset (mV)", plot_bgcolor="#fbfdfd", legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Traces are vertically offset for readability. Hover values show absolute amplitude.")

left, right = st.columns(2)
with left:
    st.subheader("Lead II and approximate peaks")
    peaks = approximate_r_peaks(filtered[:, 1])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.arange(len(filtered)) / FS, y=filtered[:, 1], mode="lines", name="Filtered lead II", line=dict(color="#257985")))
    fig.add_trace(go.Scatter(x=peaks / FS, y=filtered[peaks, 1], mode="markers", name="Approximate peaks", marker=dict(color="#c04f48", size=7)))
    fig.update_layout(height=300, xaxis_title="Time (seconds)", yaxis_title="Amplitude (mV)", margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")
    st.caption("Peak markers are algorithmic estimates for exploration, not verified beat labels.")
with right:
    st.subheader("Lead II frequency content")
    st.caption("This chart shows how signal power is distributed across frequencies. A higher curve means more power at that frequency; the vertical scale is logarithmic. Differences between the curves show the filter’s effect.")
    freq_raw, power_raw = welch(raw[:, 1], fs=FS, nperseg=256)
    freq_filtered, power_filtered = welch(filtered[:, 1], fs=FS, nperseg=256)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=freq_raw, y=power_raw, name="Raw", line=dict(color="#889fa8")))
    fig.add_trace(go.Scatter(x=freq_filtered, y=power_filtered, name="Filtered", line=dict(color="#c04f48")))
    fig.update_layout(height=300, xaxis_title="Frequency (Hz)", yaxis_title="Power spectral density (mV²/Hz)", yaxis_type="log", xaxis_range=[0, 50], margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

st.subheader("Model scores")
st.write("The **feature baseline** uses logistic regression on measured waveform properties. The **ECG CNN** uses the waveform itself. Each class has a separate score, so the scores do not need to add up to 100%. The CNN predicts a label when its score reaches that class’s threshold, selected using validation data.")
thresholds = json.loads((RESULTS / "thresholds.json").read_text())["ECG CNN"]
score_table = pd.DataFrame({
    "Class": [f"{name} — {CLASS_NAMES[name]}" for name in CLASSES],
    "Dataset label": ["Yes" if row[name] else "No" for name in CLASSES],
    "Feature baseline": [row[f"baseline_{name}"] for name in CLASSES],
    "ECG CNN": [row[f"cnn_{name}"] for name in CLASSES],
    "CNN threshold": [thresholds[name] for name in CLASSES],
    "CNN decision": ["Yes" if row[f"cnn_pred_{name}"] else "No" for name in CLASSES],
})
st.dataframe(score_table.style.format({"Feature baseline": "{:.1%}", "ECG CNN": "{:.1%}", "CNN threshold": "{:.1%}"}), hide_index=True, width="stretch")
st.caption("Scores are model outputs, not clinical probabilities. Class thresholds were selected on validation fold 9; the records shown come from test fold 10.")

with st.expander("Held-out results and study limits"):
    st.write("These results cover all **2,158 test recordings**, rather than only the selected examples above. Test patients were kept separate from training and validation patients.")
    st.markdown("**F1** balances precision (how often positive predictions match the labels) and recall (how many labeled positives are found). **PR-AUC** summarizes precision and recall across thresholds. **ROC-AUC** measures how well scores rank positives above negatives. **Macro** gives each class equal weight; **micro F1** pools all label decisions. **Exact-match accuracy** requires every label for a recording to match. Higher values indicate better performance for these metrics.")
    st.dataframe(metrics.loc[metrics.split.eq("test")].style.format({"macro_f1": "{:.3f}", "macro_pr_auc": "{:.3f}", "macro_roc_auc": "{:.3f}", "micro_f1": "{:.3f}", "exact_match_accuracy": "{:.3f}"}), hide_index=True, width="stretch")
    st.write("PTB-XL contains 10-second clinical ECGs. The labels describe recordings, not individual beats. This project measures performance on its provided patient-separated split; it does not establish performance on other hospitals, devices, or clinical populations.")
