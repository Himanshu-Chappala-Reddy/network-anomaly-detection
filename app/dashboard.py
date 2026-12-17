
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import predict_traffic
from src.preprocessing import load_dataset


st.set_page_config(
    page_title="Network Anomaly Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Network Anomaly Detection System")

st.markdown(
    "Machine learning powered network traffic monitoring "
    "and anomaly detection."
)

st.info(
    "Research prototype using simulated network traffic. "
    "Predictions are not confirmed security incidents."
)


@st.cache_data
def get_dataset():
    return load_dataset()


try:
    df = get_dataset()
except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# Dashboard overview
st.header("Network Traffic Overview")

total_connections = len(df)
normal_connections = (df["label"] == "normal").sum()
anomalous_connections = (df["label"] == "anomaly").sum()

col1, col2, col3 = st.columns(3)

col1.metric("Total Connections", f"{total_connections:,}")
col2.metric("Normal Connections", f"{normal_connections:,}")
col3.metric("Anomalous Connections", f"{anomalous_connections:,}")

st.divider()


# Traffic distribution
st.subheader("Traffic Distribution")

distribution = (
    df["label"]
    .value_counts()
    .rename_axis("Traffic Type")
    .reset_index(name="Connections")
)

fig = px.pie(
    distribution,
    names="Traffic Type",
    values="Connections",
    hole=0.45,
    title="Normal vs Anomalous Traffic",
)

st.plotly_chart(fig, use_container_width=True)


# Traffic feature analysis
st.subheader("Network Traffic Analysis")

feature = st.selectbox(
    "Choose a network feature",
    [
        "duration",
        "src_bytes",
        "dst_bytes",
        "packets",
        "failed_logins",
        "connection_count",
        "unique_dst_ports",
    ],
)

fig2 = px.histogram(
    df,
    x=feature,
    color="label",
    marginal="box",
    title=f"Distribution of {feature}",
    barmode="overlay",
    opacity=0.65,
)

st.plotly_chart(fig2, use_container_width=True)

st.divider()


# Interactive prediction
st.header("🔍 Test Individual Network Traffic")

st.write(
    "Enter network connection characteristics to "
    "check whether the model identifies an anomaly."
)

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        duration = st.number_input(
            "Connection Duration",
            min_value=0.0,
            value=2.0,
        )

        src_bytes = st.number_input(
            "Source Bytes",
            min_value=0.0,
            value=1000.0,
        )

        dst_bytes = st.number_input(
            "Destination Bytes",
            min_value=0.0,
            value=1200.0,
        )

        packets = st.number_input(
            "Packets",
            min_value=1,
            value=15,
        )

        failed_logins = st.number_input(
            "Failed Login Attempts",
            min_value=0,
            value=0,
        )

    with col2:
        connection_count = st.number_input(
            "Connection Count",
            min_value=1,
            value=4,
        )

        unique_dst_ports = st.number_input(
            "Unique Destination Ports",
            min_value=1,
            value=2,
        )

        protocol = st.selectbox(
            "Protocol",
            ["TCP", "UDP", "ICMP"],
        )

        protocol_tcp = int(protocol == "TCP")
        protocol_udp = int(protocol == "UDP")
        protocol_icmp = int(protocol == "ICMP")

    submitted = st.form_submit_button(
        "Analyze Network Traffic",
        use_container_width=True,
    )


if submitted:

    try:
        result = predict_traffic(
            duration=duration,
            src_bytes=src_bytes,
            dst_bytes=dst_bytes,
            packets=packets,
            failed_logins=failed_logins,
            connection_count=connection_count,
            unique_dst_ports=unique_dst_ports,
            protocol_tcp=protocol_tcp,
            protocol_udp=protocol_udp,
            protocol_icmp=protocol_icmp,
        )

        st.subheader("Analysis Result")

        if result["prediction"] == "Anomaly":
            st.error("⚠️ Suspicious network activity detected!")
        else:
            st.success("✅ Traffic classified as normal.")

        st.metric(
            "Isolation Forest Decision Score",
            f"{result['anomaly_score']:.4f}",
        )

        st.caption(
            "Negative scores indicate anomalies; "
            "positive scores indicate normal traffic. "
            "This score is not a probability."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")


st.divider()

st.caption(
    "Network Anomaly Detection | Undergraduate Cybersecurity AI Project"
)
