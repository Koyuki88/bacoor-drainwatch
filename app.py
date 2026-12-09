"""
AgosGuard — Bacoor Hydro-Telemetry & Smart Culvert Monitor
Cavite State University | Department of Computer & Electronics Engineering (CPEN111)
"""

import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    from azure.cosmos import CosmosClient
    AZURE_SDK_AVAILABLE = True
except ImportError:
    AZURE_SDK_AVAILABLE = False

# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------
DATASET_CANDIDATES = [
    "drainage_data_2000 FINAL.csv",
    "drainage_data.csv",
    "drainage_data_augmented.csv",
]

CLASS_ORDER = ["NORMAL", "WARNING", "HVYRAIN", "OBSTRUCT"]
NORMAL_LEVEL_CM = 23.00
WARNING_LEVEL_CM = 21.00
CRITICAL_OVERFLOW_CM = 20.00
CANAL_BED_DISTANCE_CM = 26.00
LOW_FLOW_THRESHOLD = 3.50

STATE_INFO = {
    "NORMAL": {
        "title": "Normal Flow",
        "color": "#10B981",
        "bg": "rgba(16, 185, 129, 0.12)",
        "buzzer": "Silent (0 Hz)",
        "cadence": "60s Eco Upload",
        "desc": "Safe water clearance with unobstructed baseline discharge.",
        "action": "Routine monitoring active. Keep manual PVC diversion valve CLOSED.",
    },
    "WARNING": {
        "title": "Rising Water Advisory",
        "color": "#F59E0B",
        "bg": "rgba(245, 158, 11, 0.12)",
        "buzzer": "1000 Hz Intermittent",
        "cadence": "10s Watch Upload",
        "desc": "Water level entering advisory band (21.0–23.0 cm).",
        "action": "Monitor rise rate (Δd/Δt) and inspect culvert intake for early debris.",
    },
    "HVYRAIN": {
        "title": "Heavy Rain Surge",
        "color": "#F97316",
        "bg": "rgba(249, 115, 22, 0.14)",
        "buzzer": "2500 Hz Rapid Alarm",
        "cadence": "2s Alert Upload",
        "desc": "Critical water level (< 21.0 cm) with rapid free flow (>= 3.5 L/min).",
        "action": "Activate storm surge watch and alert lowland residents along outfall.",
    },
    "OBSTRUCT": {
        "title": "Severe Obstruction",
        "color": "#EF4444",
        "bg": "rgba(239, 68, 68, 0.15)",
        "buzzer": "2500 Hz Rapid Alarm",
        "cadence": "1s Emergency Upload",
        "desc": "Critical water backup (< 21.0 cm) with choked flow (< 3.5 L/min).",
        "action": "Dispatch crew immediately and open the manual 2-inch PVC bypass valve.",
    },
}

# -----------------------------------------------------------------------------
# Page Config & Minimal Clean CSS (Native Dark Theme via .streamlit/config.toml)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AgosGuard · Bacoor Hydro-Telemetry",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse 80% 45% at 50% -10%, rgba(56, 189, 248, 0.12), transparent 65%),
        radial-gradient(ellipse 50% 40% at 95% 15%, rgba(99, 102, 241, 0.08), transparent 60%),
        #0B1120 !important;
}

/* Keep Streamlit top chrome subtle while keeping mobile sidebar toggle easy to tap */
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 3rem !important;
}
.block-container {
    padding-top: 2.5rem !important;
    padding-bottom: 2rem !important;
    padding-left: 2.0rem !important;
    padding-right: 2.0rem !important;
    max-width: 100% !important;
}

/* Clean Sidebar Navigation */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0E1628 0%, #0B1120 100%) !important;
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}
.brand-box {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 0 12px 0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    margin-bottom: 10px;
}
.brand-icon {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, #0284C7 0%, #38BDF8 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 14px rgba(56, 189, 248, 0.30);
    flex-shrink: 0;
}
.nav-brand {
    font-size: 1.08rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    line-height: 1.15;
}
.nav-sub {
    font-size: 0.72rem;
    color: #94A3B8;
    margin-top: 2px;
}
.nav-section {
    font-size: 0.67rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #64748B;
    margin: 14px 0 7px 0;
}
.hw-card {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 0.74rem;
    color: #94A3B8;
}
.hw-row {
    display: flex;
    justify-content: space-between;
    padding: 3px 0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
}
.hw-row:last-child { border-bottom: none; }
.hw-val {
    font-family: 'JetBrains Mono', monospace;
    color: #E2E8F0;
    font-weight: 600;
}

/* Page Header */
.page-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding-bottom: 14px;
    margin-bottom: 18px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.14);
}
.page-title {
    font-size: 1.55rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.025em;
    margin: 0;
}
.page-sub {
    font-size: 0.85rem;
    color: #94A3B8;
    margin-top: 3px;
}

/* Status Pill */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    font-weight: 700;
    padding: 8px 16px;
    border-radius: 999px;
    box-shadow: 0 0 20px rgba(0, 0, 0, 0.25);
}

/* Elevated Glass Cards */
.card {
    background: linear-gradient(180deg, rgba(22, 33, 56, 0.88) 0%, rgba(15, 23, 42, 0.92) 100%);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 14px;
    box-shadow: 0 6px 20px rgba(2, 6, 23, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.04);
}
.kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #94A3B8;
}
.kpi-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
}
.kpi-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.85rem;
    font-weight: 700;
    color: #FFFFFF;
    margin: 2px 0 6px 0;
    line-height: 1.1;
}
.kpi-sub {
    font-size: 0.79rem;
    font-weight: 500;
    color: #94A3B8;
}
.mini-bar {
    height: 4px;
    background: rgba(148, 163, 184, 0.16);
    border-radius: 999px;
    margin-top: 10px;
    overflow: hidden;
}
.mini-bar-fill {
    height: 100%;
    border-radius: 999px;
}

/* Probability Bar */
.p-row { margin-bottom: 10px; }
.p-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    font-weight: 600;
    color: #CBD5E1;
    margin-bottom: 4px;
}
.p-track {
    height: 8px;
    background: rgba(148, 163, 184, 0.14);
    border-radius: 999px;
    overflow: hidden;
}
.p-fill {
    height: 100%;
    border-radius: 999px;
}

/* Valve Status */
.valve-tag {
    margin-top: 10px;
    padding: 11px 12px;
    border-radius: 10px;
    text-align: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 700;
}

/* Recent Readings Table Card */
.table-wrap {
    width: 100%;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
}
.log-table {
    width: 100%;
    min-width: 340px;
    border-collapse: collapse;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
}
.log-table th {
    text-align: left;
    color: #64748B;
    font-weight: 700;
    padding: 6px 8px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
    text-transform: uppercase;
    font-size: 0.68rem;
    letter-spacing: 0.06em;
    white-space: nowrap;
}
.log-table td {
    padding: 7px 8px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.08);
    color: #E2E8F0;
    white-space: nowrap;
}

/* Mobile & Tablet Responsive Overrides */
@media (max-width: 768px) {
    .block-container {
        padding-top: 3.1rem !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
        padding-bottom: 2rem !important;
    }
    .page-head {
        gap: 8px;
        padding-bottom: 10px;
        margin-bottom: 12px;
    }
    .page-title {
        font-size: 1.25rem !important;
    }
    .page-sub {
        font-size: 0.78rem !important;
    }
    .status-badge {
        font-size: 0.74rem !important;
        padding: 6px 12px !important;
    }
    .card {
        padding: 12px 14px !important;
        margin-bottom: 10px !important;
        border-radius: 12px !important;
    }
    .kpi-val {
        font-size: 1.45rem !important;
    }
    .kpi-sub {
        font-size: 0.74rem !important;
    }
    .log-table {
        font-size: 0.72rem !important;
    }
    .log-table th, .log-table td {
        padding: 6px 6px !important;
    }
}
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Data & ML Loaders
# -----------------------------------------------------------------------------
def resolve_dataset_path() -> str:
    for p in DATASET_CANDIDATES:
        if os.path.exists(p):
            return p
    return DATASET_CANDIDATES[0]


@st.cache_data
def load_dataset(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        return pd.DataFrame(columns=["pc_timestamp", "elapsed_ms", "distance_cm", "flow_l_min", "status", "delta_d_cm_s"])
    df = pd.read_csv(filepath)
    df["distance_cm"] = pd.to_numeric(df["distance_cm"], errors="coerce")
    df["flow_l_min"] = pd.to_numeric(df["flow_l_min"], errors="coerce")
    if "status" in df.columns:
        df["status"] = df["status"].astype(str).str.strip()
    df = df.dropna(subset=["distance_cm", "flow_l_min"]).reset_index(drop=True)
    if "delta_d_cm_s" not in df.columns:
        df["delta_d_cm_s"] = df["distance_cm"].diff().fillna(0.0).clip(-5.0, 5.0)
    return df


@st.cache_resource
def run_benchmark(filepath: str):
    df = load_dataset(filepath)
    if df.empty or "status" not in df.columns or df["status"].nunique() < 2:
        return None

    feats = ["distance_cm", "flow_l_min", "delta_d_cm_s"]
    X, y = df[feats], df["status"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "Random Forest (RF)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42)),
        ]),
        "Decision Tree (DT)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
        ]),
        "K-Nearest Neighbors (KNN)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
    }

    labels = [c for c in CLASS_ORDER if c in y.unique()]
    rows, details = [], {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        t0 = time.perf_counter()
        y_pred = pipe.predict(X_test)
        lat_ms = ((time.perf_counter() - t0) / len(X_test)) * 1000.0

        acc = accuracy_score(y_test, y_pred)
        prec_m = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec_m = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1_m = f1_score(y_test, y_pred, average="macro", zero_division=0)
        cv = cross_val_score(pipe, X, y, cv=skf, scoring="accuracy").mean()
        p_c, r_c, f_c, _ = precision_recall_fscore_support(y_test, y_pred, labels=labels, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        obs_i = labels.index("OBSTRUCT") if "OBSTRUCT" in labels else 0

        rows.append({
            "Model": name,
            "Accuracy (%)": round(acc * 100, 2),
            "5-Fold CV (%)": round(cv * 100, 2),
            "Precision (%)": round(prec_m * 100, 2),
            "Recall (%)": round(rec_m * 100, 2),
            "OBSTRUCT Recall (%)": round(r_c[obs_i] * 100, 2),
            "Macro F1 (%)": round(f1_m * 100, 2),
            "Latency (ms)": round(lat_ms, 4),
        })
        details[name] = {"pipe": pipe, "cm": cm, "labels": labels, "p_c": p_c, "r_c": r_c, "f_c": f_c}

    return {"summary": pd.DataFrame(rows), "details": details, "labels": labels, "n_train": len(X_train), "n_test": len(X_test)}


@st.cache_resource
def get_cosmos_container():
    if not AZURE_SDK_AVAILABLE:
        return None, None, "azure-cosmos package not installed"
    try:
        endpoint = st.secrets["COSMOS_ENDPOINT"]
        key = st.secrets["COSMOS_KEY"]
        db_name = st.secrets.get("COSMOS_DATABASE", "DrainageDB")
        container_name = st.secrets.get("COSMOS_CONTAINER", "telemetry")
        device_id = st.secrets.get("DEVICE_ID", "esp32-drainage-node01")
        client = CosmosClient(endpoint, credential=key)
        db = client.get_database_client(db_name)
        container = db.get_container_client(container_name)
        return container, device_id, None
    except Exception as exc:
        return None, None, str(exc)


def fetch_cosmos_telemetry(limit: int = 50):
    container, device_id, err = get_cosmos_container()
    if err or container is None:
        return pd.DataFrame(), f"Cosmos DB unavailable: {err}"
    try:
        query = (
            f"SELECT TOP {int(limit)} c.deviceId, c.timestamp, c.elapsed_ms, "
            f"c.distance_cm, c.flow_l_min, c.status, c.rssi, c._ts "
            f"FROM c ORDER BY c._ts DESC"
        )
        items = list(container.query_items(query=query, enable_cross_partition_query=True))
        if not items:
            return pd.DataFrame(), f"Connected to Cosmos DB ({device_id}) — 0 telemetry documents yet."

        df_c = pd.DataFrame(items).iloc[::-1].reset_index(drop=True)
        df_c["distance_cm"] = pd.to_numeric(df_c.get("distance_cm"), errors="coerce")
        df_c["flow_l_min"] = pd.to_numeric(df_c.get("flow_l_min"), errors="coerce")
        df_c = df_c.dropna(subset=["distance_cm", "flow_l_min"]).reset_index(drop=True)
        if df_c.empty:
            return pd.DataFrame(), "Connected to Cosmos DB — waiting for valid sensor documents."
        df_c["delta_d_cm_s"] = df_c["distance_cm"].diff().fillna(0.0).clip(-5.0, 5.0)
        df_c["pc_timestamp"] = df_c.get("timestamp", datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ"))
        df_c["seq"] = list(range(1, len(df_c) + 1))
        return df_c, f"Connected · {len(df_c)} live documents loaded from DrainageDB/telemetry"
    except Exception as exc:
        return pd.DataFrame(), f"Cosmos DB query error: {exc}"


def predict_live(bench, d: float, f: float, dd: float):
    if bench is not None:
        pipe = bench["details"]["Random Forest (RF)"]["pipe"]
        Xin = pd.DataFrame([[d, f, dd]], columns=["distance_cm", "flow_l_min", "delta_d_cm_s"])
        pred = str(pipe.predict(Xin)[0])
        probs = pipe.predict_proba(Xin)[0]
        return pred, dict(zip(pipe.classes_, probs * 100.0))

    if d >= NORMAL_LEVEL_CM:
        s = "NORMAL"
    elif d >= WARNING_LEVEL_CM:
        s = "WARNING"
    elif f >= LOW_FLOW_THRESHOLD:
        s = "HVYRAIN"
    else:
        s = "OBSTRUCT"
    return s, {c: (97.0 if c == s else 1.0) for c in CLASS_ORDER}


# -----------------------------------------------------------------------------
# Session State
# -----------------------------------------------------------------------------
for k, v in {
    "page": "Overview",
    "source": "Real Dataset (N=2,000)",
    "replay_idx": 50,
    "auto_play": False,
    "valve_open": False,
    "manual_d": 20.4,
    "manual_f": 0.0,
    "azure_payload": {
        "deviceId": "esp32-drainage-node01",
        "distance_cm": 20.45,
        "flow_l_min": 0.00,
        "delta_d_cm_s": -0.35,
        "status": "OBSTRUCT",
    },
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

dataset_path = resolve_dataset_path()
df_data = load_dataset(dataset_path)
bench = run_benchmark(dataset_path)
total_rows = len(df_data)

# -----------------------------------------------------------------------------
# Simple, Clean Left Navigation Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="brand-box">
        <div class="brand-icon">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
                <path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"></path>
            </svg>
        </div>
        <div>
            <div class="nav-brand">AgosGuard</div>
            <div class="nav-sub">Bacoor Hydro-Telemetry</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="nav-section">Navigation</div>', unsafe_allow_html=True)
    for page_name in ["Overview", "Model Benchmark", "Dataset & EDA", "Azure Cloud"]:
        is_active = st.session_state.page == page_name
        if st.button(
            page_name,
            key=f"nav_{page_name}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state.page = page_name
            st.rerun()

    st.markdown('<div class="nav-section">Telemetry Source</div>', unsafe_allow_html=True)
    source_options = ["Real Dataset (N=2,000)", "Azure Cosmos DB (Live)", "Manual Test"]
    if st.session_state.source not in source_options:
        st.session_state.source = source_options[0]
    st.session_state.source = st.selectbox(
        "Source",
        source_options,
        index=source_options.index(st.session_state.source),
        label_visibility="collapsed",
    )

    if st.session_state.source == "Real Dataset (N=2,000)" and total_rows > 0:
        st.markdown('<div class="nav-section">Jump to Event</div>', unsafe_allow_html=True)
        jump = st.selectbox("Jump to class", ["Select state...", "NORMAL", "WARNING", "HVYRAIN", "OBSTRUCT"], label_visibility="collapsed")
        if jump != "Select state...":
            matches = df_data.index[df_data["status"] == jump]
            if len(matches) > 0:
                target = int(matches[min(25, len(matches) - 1)])
                if st.session_state.replay_idx != target:
                    st.session_state.replay_idx = target
                    st.rerun()

        st.session_state.auto_play = st.toggle("Auto-Play (1 Hz)", value=st.session_state.auto_play)

    elif st.session_state.source == "Azure Cosmos DB (Live)":
        st.markdown('<div class="nav-section">Azure Live Polling</div>', unsafe_allow_html=True)
        if st.button("Refresh Cosmos DB Now", use_container_width=True):
            st.rerun()
        st.session_state.auto_play = st.toggle("Auto-Poll Azure (5s)", value=st.session_state.auto_play)

    elif st.session_state.source == "Manual Test":
        st.markdown('<div class="nav-section">Manual Inputs</div>', unsafe_allow_html=True)
        st.session_state.manual_d = st.slider("Distance (cm)", 18.0, 29.0, float(st.session_state.manual_d), 0.1)
        st.session_state.manual_f = st.slider("Flow (L/min)", 0.0, 30.0, float(st.session_state.manual_f), 0.5)

    st.markdown('<div class="nav-section">Active Hardware Node</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="hw-card">
        <div class="hw-row"><span>Device</span><span class="hw-val">esp32-node01</span></div>
        <div class="hw-row"><span>Level</span><span class="hw-val">JSN-SR04T</span></div>
        <div class="hw-row"><span>Flow</span><span class="hw-val">YF-DN50 2"</span></div>
        <div class="hw-row"><span>Time</span><span class="hw-val">{datetime.now().strftime("%H:%M:%S")} PHT</span></div>
    </div>
    """, unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Resolve Current Reading & Window
# -----------------------------------------------------------------------------
gt_label = None
cosmos_status_msg = None
if st.session_state.source == "Real Dataset (N=2,000)" and total_rows > 0:
    idx = min(st.session_state.replay_idx, total_rows - 1)
    row = df_data.iloc[idx]
    cur_d, cur_f, cur_dd = float(row["distance_cm"]), float(row["flow_l_min"]), float(row["delta_d_cm_s"])
    gt_label = str(row.get("status", ""))
    start_i = max(0, idx - 49)
    win_df = df_data.iloc[start_i : idx + 1].copy()
    win_df["seq"] = list(range(start_i + 1, idx + 2))
elif st.session_state.source == "Manual Test":
    cur_d, cur_f, cur_dd = float(st.session_state.manual_d), float(st.session_state.manual_f), 0.0
    win_df = pd.DataFrame({"seq": [1], "distance_cm": [cur_d], "flow_l_min": [cur_f]})
else:
    df_cosmos, cosmos_status_msg = fetch_cosmos_telemetry(limit=50)
    if not df_cosmos.empty:
        last_row = df_cosmos.iloc[-1]
        cur_d = float(last_row["distance_cm"])
        cur_f = float(last_row["flow_l_min"])
        cur_dd = float(last_row["delta_d_cm_s"])
        gt_label = str(last_row.get("status", ""))
        win_df = df_cosmos.copy()
    else:
        p = st.session_state.azure_payload
        cur_d, cur_f, cur_dd = float(p.get("distance_cm", 20.45)), float(p.get("flow_l_min", 0.0)), float(p.get("delta_d_cm_s", 0.0))
        gt_label = p.get("status")
        win_df = pd.DataFrame({"seq": [1], "distance_cm": [cur_d], "flow_l_min": [cur_f]})

pred_status, prob_map = predict_live(bench, cur_d, cur_f, cur_dd)
conf_pct = float(prob_map.get(pred_status, 0.0))
depth_cm = max(0.0, CANAL_BED_DISTANCE_CM - cur_d)
cap_pct = float(np.clip((depth_cm / (CANAL_BED_DISTANCE_CM - CRITICAL_OVERFLOW_CM)) * 100.0, 0.0, 100.0))
info = STATE_INFO[pred_status]

# =============================================================================
# PAGE 1: OVERVIEW
# =============================================================================
if st.session_state.page == "Overview":
    st.markdown(f"""
    <div class="page-head">
        <div>
            <div class="page-title">Live Drainage Operations</div>
            <div class="page-sub">Real-time dual-sensor monitoring &amp; Random Forest obstruction classification</div>
        </div>
        <div class="status-badge" style="background:{info['bg']}; color:{info['color']}; border:1px solid {info['color']}66;">
            ● {pred_status} · {conf_pct:.1f}%
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Row 1: 4 Visual KPI Cards with Top Accent & Mini Progress Bars
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    flow_col = "#10B981" if cur_f >= LOW_FLOW_THRESHOLD else "#EF4444"
    cap_col = "#EF4444" if cap_pct >= 80 else ("#F59E0B" if cap_pct >= 50 else "#10B981")
    flow_pct = min(100.0, (cur_f / 30.0) * 100.0)
    dist_pct = min(100.0, max(5.0, ((29.0 - cur_d) / 10.0) * 100.0))

    with k1:
        st.markdown(f"""<div class="card" style="border-top:3px solid #A78BFA;">
            <div class="kpi-top"><span class="kpi-label">Ultrasonic Air Gap</span><span class="kpi-dot" style="background:#A78BFA;"></span></div>
            <div class="kpi-val">{cur_d:.2f}<span style="font-size:0.9rem;color:#94A3B8;"> cm</span></div>
            <div class="kpi-sub">Water Depth: {depth_cm:.2f} cm</div>
            <div class="mini-bar"><div class="mini-bar-fill" style="width:{dist_pct:.0f}%;background:#A78BFA;"></div></div>
        </div>""", unsafe_allow_html=True)
    with k2:
        st.markdown(f"""<div class="card" style="border-top:3px solid #38BDF8;">
            <div class="kpi-top"><span class="kpi-label">YF-DN50 Flow Rate</span><span class="kpi-dot" style="background:{flow_col};"></span></div>
            <div class="kpi-val">{cur_f:.1f}<span style="font-size:0.9rem;color:#94A3B8;"> L/min</span></div>
            <div class="kpi-sub" style="color:{flow_col};">{'Free discharge (>= 3.5)' if cur_f >= LOW_FLOW_THRESHOLD else 'Choked flow (< 3.5)'}</div>
            <div class="mini-bar"><div class="mini-bar-fill" style="width:{max(3.0, flow_pct):.0f}%;background:{flow_col};"></div></div>
        </div>""", unsafe_allow_html=True)
    with k3:
        rise_txt = "Water rising" if cur_dd < -0.05 else ("Water receding" if cur_dd > 0.05 else "Steady water surface")
        rise_col = "#EF4444" if cur_dd < -0.05 else "#38BDF8"
        st.markdown(f"""<div class="card" style="border-top:3px solid {rise_col};">
            <div class="kpi-top"><span class="kpi-label">Rise Velocity (Δd/Δt)</span><span class="kpi-dot" style="background:{rise_col};"></span></div>
            <div class="kpi-val">{cur_dd:+.2f}<span style="font-size:0.9rem;color:#94A3B8;"> cm/s</span></div>
            <div class="kpi-sub">{rise_txt}</div>
            <div class="mini-bar"><div class="mini-bar-fill" style="width:{min(100.0, abs(cur_dd)*35.0 + 12.0):.0f}%;background:{rise_col};"></div></div>
        </div>""", unsafe_allow_html=True)
    with k4:
        st.markdown(f"""<div class="card" style="border-top:3px solid {cap_col};">
            <div class="kpi-top"><span class="kpi-label">Culvert Capacity</span><span class="kpi-dot" style="background:{cap_col};"></span></div>
            <div class="kpi-val" style="color:{cap_col};">{cap_pct:.0f}<span style="font-size:0.95rem;color:#94A3B8;">%</span></div>
            <div class="kpi-sub">Overflow crest at 20.0 cm</div>
            <div class="mini-bar"><div class="mini-bar-fill" style="width:{max(3.0, cap_pct):.0f}%;background:{cap_col};"></div></div>
        </div>""", unsafe_allow_html=True)

    # Row 2: Main Chart + Recent Feed (Left) | Live Culvert Twin + Diagnosis + Confidence + Valve (Right)
    col_main, col_side = st.columns([8, 4], gap="medium")

    with col_main:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(
                x=win_df["seq"], y=win_df["distance_cm"],
                name="Distance (cm, ↑ Rising)", mode="lines+markers",
                line=dict(color="#A78BFA", width=2.8, shape="spline"), marker=dict(size=5),
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=win_df["seq"], y=win_df["flow_l_min"],
                name="Flow Rate (L/min)", mode="lines+markers",
                line=dict(color="#38BDF8", width=2.2), marker=dict(size=4),
                fill="tozeroy", fillcolor="rgba(56, 189, 248, 0.10)",
            ),
            secondary_y=True,
        )
        fig.add_hline(y=NORMAL_LEVEL_CM, line_dash="dot", line_color="#10B981", annotation_text="Normal 23 cm", secondary_y=False)
        fig.add_hline(y=WARNING_LEVEL_CM, line_dash="dash", line_color="#F59E0B", annotation_text="Warning 21 cm", secondary_y=False)
        fig.add_hline(y=CRITICAL_OVERFLOW_CM, line_dash="solid", line_color="#EF4444", annotation_text="Overflow 20 cm", secondary_y=False)
        fig.add_hline(y=LOW_FLOW_THRESHOLD, line_dash="dashdot", line_color="#38BDF8", annotation_text="3.5 L/m Cutoff", secondary_y=True)

        fig.update_yaxes(title_text="Distance (cm) ↑ Rising", range=[29.5, 19.0], secondary_y=False, gridcolor="#1E293B", zeroline=False)
        fig.update_yaxes(title_text="Flow (L/min)", range=[-1.0, 35.0], secondary_y=True, showgrid=False, zeroline=False)
        fig.update_xaxes(title_text="Sample Index (1 Hz)", gridcolor="#1E293B")
        fig.update_layout(
            title=dict(text="Dual-Sensor Hydraulic Trajectory (50s)", font=dict(size=13, color="#F8FAFC"), x=0.01, xanchor="left"),
            height=360,
            margin=dict(l=10, r=10, t=42, b=52),
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5, font=dict(size=10)),
            hovermode="x unified",
            paper_bgcolor="#111A2E",
            plot_bgcolor="#0C1425",
            font=dict(color="#CBD5E1", size=10),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False, "responsive": True})

        # Compact Timeline Bar underneath the chart
        if st.session_state.source == "Real Dataset (N=2,000)" and total_rows > 0:
            p1, p2, p3 = st.columns([1.2, 1.2, 7.6])
            with p1:
                if st.button("← Prev", use_container_width=True):
                    st.session_state.replay_idx = max(0, st.session_state.replay_idx - 1)
                    st.rerun()
            with p2:
                if st.button("Next →", use_container_width=True):
                    st.session_state.replay_idx = (st.session_state.replay_idx + 1) % total_rows
                    st.rerun()
            with p3:
                st.session_state.replay_idx = st.slider(
                    "Sample", 0, total_rows - 1, st.session_state.replay_idx, 1, label_visibility="collapsed"
                )

        # Recent 6 Readings Feed (fills bottom cleanly with live audit data)
        recent = win_df.tail(6).iloc[::-1]
        rows_html = ""
        for _, r in recent.iterrows():
            st_val = str(r.get("status", pred_status))
            c_col = STATE_INFO.get(st_val, info)["color"]
            ts_val = str(r.get("pc_timestamp", datetime.now().strftime("%H:%M:%S")))[-8:]
            rows_html += (
                f"<tr><td>#{int(r['seq'])}</td><td>{ts_val}</td>"
                f"<td>{float(r['distance_cm']):.2f} cm</td>"
                f"<td>{float(r['flow_l_min']):.1f} L/m</td>"
                f"<td style='color:{c_col};font-weight:700;'>● {st_val}</td></tr>"
            )
        st.markdown(f"""
        <div class="card" style="margin-top:8px;">
            <div class="kpi-top"><span class="kpi-label">Recent Telemetry Feed (Latest 6 Readings)</span><span style="font-size:0.72rem;color:#64748B;">1 Hz Log</span></div>
            <div class="table-wrap">
                <table class="log-table">
                    <thead><tr><th>Sample</th><th>Time</th><th>Distance</th><th>Flow</th><th>State</th></tr></thead>
                    <tbody>{rows_html}</tbody>
                </table>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_side:
        # Live Culvert Cross-Section Digital Twin (SVG)
        water_h = int(np.clip((cap_pct / 100.0) * 66, 6, 66))
        water_y = 114 - water_h
        flow_visual = (
            '<rect x="195" y="72" width="22" height="42" rx="4" fill="#EF4444" opacity="0.85"/>'
            '<text x="206" y="96" text-anchor="middle" fill="#FFFFFF" font-size="9" font-weight="700">CLOG</text>'
            if pred_status == "OBSTRUCT"
            else '<text x="195" y="97" fill="#7DD3FC" font-size="13" font-weight="700">→ → →</text>'
        )
        bypass_color = "#10B981" if st.session_state.valve_open else "#334155"
        st.markdown(f"""
        <div class="card" style="padding:14px 16px;">
            <div class="kpi-top"><span class="kpi-label">Live 2" PVC Culvert Twin</span><span style="font-family:'JetBrains Mono',monospace;font-size:0.74rem;color:{info['color']};">{cap_pct:.0f}% FULL</span></div>
            <svg viewBox="0 0 320 135" width="100%" style="display:block; margin-top:4px;">
                <rect x="10" y="48" width="265" height="68" rx="8" fill="#0B1324" stroke="#334155" stroke-width="2"/>
                <rect x="12" y="{water_y}" width="261" height="{water_h}" rx="5" fill="{info['color']}" opacity="0.32"/>
                <line x1="12" y1="{water_y}" x2="273" y2="{water_y}" stroke="{info['color']}" stroke-width="2.2"/>
                <rect x="78" y="8" width="38" height="40" rx="5" fill="#1E293B" stroke="#475569" stroke-width="1.5"/>
                <text x="97" y="25" text-anchor="middle" fill="#CBD5E1" font-size="8" font-weight="700">JSN</text>
                <text x="97" y="36" text-anchor="middle" fill="#94A3B8" font-size="7">SR04T</text>
                <line x1="97" y1="48" x2="97" y2="{water_y}" stroke="#A78BFA" stroke-width="1.5" stroke-dasharray="3,3"/>
                <text x="104" y="{max(60, (48 + water_y)//2)}" fill="#C4B5FD" font-size="9" font-family="JetBrains Mono">{cur_d:.1f} cm</text>
                {flow_visual}
                <rect x="275" y="70" width="34" height="24" rx="4" fill="{bypass_color}" opacity="0.85"/>
                <text x="292" y="85" text-anchor="middle" fill="#FFFFFF" font-size="7.5" font-weight="700">VALVE</text>
                <text x="22" y="130" fill="#64748B" font-size="8.5">Inlet</text>
                <text x="135" y="130" fill="#64748B" font-size="8.5">YF-DN50: {cur_f:.1f} L/m</text>
                <text x="260" y="130" fill="#64748B" font-size="8.5">Bypass</text>
            </svg>
        </div>
        """, unsafe_allow_html=True)

        gt_line = f"<br><span style='color:#64748B;'>Ground Truth: {gt_label}</span>" if gt_label else ""
        st.markdown(f"""
        <div class="card" style="border-left: 4px solid {info['color']};">
            <div class="kpi-label" style="color:{info['color']};">{info['title']}</div>
            <div style="font-size:0.85rem; color:#E2E8F0; margin:7px 0;">{info['desc']}</div>
            <div style="font-size:0.81rem; color:#CBD5E1; background:rgba(11,17,32,0.75); padding:9px 11px; border-radius:8px; border:1px solid rgba(148,163,184,0.14);">
                <strong>Protocol:</strong> {info['action']}
            </div>
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.73rem; color:#94A3B8; margin-top:9px;">
                Buzzer: {info['buzzer']}<br>Upload: {info['cadence']}{gt_line}
            </div>
        </div>
        """, unsafe_allow_html=True)

        bars_html = ""
        for cls in CLASS_ORDER:
            pct = float(prob_map.get(cls, 0.0))
            c = STATE_INFO[cls]["color"]
            bars_html += f"""
            <div class="p-row">
                <div class="p-head"><span>{cls}</span><span style="color:{c}; font-family:'JetBrains Mono',monospace;">{pct:.1f}%</span></div>
                <div class="p-track"><div class="p-fill" style="width:{max(1.5, pct)}%; background:{c};"></div></div>
            </div>"""
        st.markdown(f'<div class="card"><div class="kpi-label" style="margin-bottom:10px;">Model Confidence</div>{bars_html}</div>', unsafe_allow_html=True)

        v_btn = "Mark Manual Valve CLOSED" if st.session_state.valve_open else "Confirm Manual Valve OPENED"
        if st.button(v_btn, use_container_width=True, type="primary" if pred_status == "OBSTRUCT" else "secondary"):
            st.session_state.valve_open = not st.session_state.valve_open
            st.rerun()

        if st.session_state.valve_open:
            st.markdown('<div class="valve-tag" style="background:rgba(16,185,129,0.14); border:1px solid #10B981; color:#34D399;">MANUAL VALVE OPEN · BYPASS ACTIVE</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="valve-tag" style="background:rgba(15,23,42,0.85); border:1px solid rgba(148,163,184,0.18); color:#94A3B8;">MANUAL VALVE CLOSED · MAIN CONDUIT</div>', unsafe_allow_html=True)

# =============================================================================
# PAGE 2: MODEL BENCHMARK
# =============================================================================
elif st.session_state.page == "Model Benchmark":
    st.markdown("""
    <div class="page-head">
        <div>
            <div class="page-title">Model Benchmark (RF vs. DT vs. KNN)</div>
            <div class="page-sub">80/20 stratified split (1,600 train / 400 test) + 5-fold CV on distance_cm, flow_l_min, and delta_d_cm_s</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if bench is None:
        st.warning("Dataset missing or insufficient classes.")
    else:
        st.dataframe(bench["summary"], use_container_width=True, hide_index=True)

        chosen = st.selectbox("Inspect Model", list(bench["details"].keys()), index=0)
        det = bench["details"][chosen]
        labels = det["labels"]

        c1, c2 = st.columns(2, gap="medium")
        with c1:
            fig_cm = go.Figure(data=go.Heatmap(
                z=det["cm"], x=labels, y=labels, colorscale="Teal",
                text=det["cm"], texttemplate="%{text}", textfont={"size": 15, "color": "#FFFFFF"},
            ))
            fig_cm.update_layout(
                title=dict(text=f"Confusion Matrix — {chosen}", font=dict(size=13)),
                xaxis_title="Predicted", yaxis_title="True Empirical",
                yaxis=dict(autorange="reversed"),
                margin=dict(l=12, r=12, t=42, b=24),
                height=340, paper_bgcolor="#111827", plot_bgcolor="#0F172A", font=dict(color="#E2E8F0", size=11),
            )
            st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False, "responsive": True})

        with c2:
            fig_m = go.Figure()
            fig_m.add_trace(go.Bar(name="Precision (%)", x=labels, y=det["p_c"] * 100, marker_color="#38BDF8"))
            fig_m.add_trace(go.Bar(name="Recall (%)", x=labels, y=det["r_c"] * 100, marker_color="#EF4444"))
            fig_m.add_trace(go.Bar(name="F1-Score (%)", x=labels, y=det["f_c"] * 100, marker_color="#10B981"))
            fig_m.update_layout(
                title=dict(text=f"Per-Class Metrics — {chosen}", font=dict(size=13)),
                barmode="group", yaxis=dict(range=[0, 108], gridcolor="#1E293B", title="Score (%)"),
                margin=dict(l=12, r=12, t=42, b=52),
                height=340, paper_bgcolor="#111827", plot_bgcolor="#0F172A",
                legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5, font=dict(size=10)),
                font=dict(color="#E2E8F0", size=11),
            )
            st.plotly_chart(fig_m, use_container_width=True, config={"displayModeBar": False, "responsive": True})

# =============================================================================
# PAGE 3: DATASET & EDA
# =============================================================================
elif st.session_state.page == "Dataset & EDA":
    st.markdown(f"""
    <div class="page-head">
        <div>
            <div class="page-title">Empirical Dataset &amp; EDA</div>
            <div class="page-sub">Source: {os.path.basename(dataset_path)} · {total_rows:,} balanced 1 Hz observations</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if not df_data.empty:
        c1, c2 = st.columns([7, 5], gap="medium")
        with c1:
            fig_sc = go.Figure()
            for cls in CLASS_ORDER:
                sub = df_data[df_data["status"] == cls]
                if not sub.empty:
                    fig_sc.add_trace(go.Scatter(
                        x=sub["distance_cm"], y=sub["flow_l_min"], mode="markers",
                        name=f"{cls} (n={len(sub)})",
                        marker=dict(color=STATE_INFO[cls]["color"], size=6, opacity=0.7),
                    ))
            fig_sc.add_vline(x=21.0, line_dash="dash", line_color="#EF4444")
            fig_sc.add_vline(x=23.0, line_dash="dot", line_color="#10B981")
            fig_sc.add_hline(y=3.5, line_dash="dashdot", line_color="#38BDF8")
            fig_sc.update_layout(
                title=dict(text="2D Feature Space: Distance vs. Flow", font=dict(size=13)),
                xaxis_title="Distance (cm)", yaxis_title="Flow Rate (L/min)",
                xaxis=dict(gridcolor="#1E293B"), yaxis=dict(gridcolor="#1E293B"),
                margin=dict(l=12, r=12, t=42, b=58),
                legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=10)),
                height=360, paper_bgcolor="#111827", plot_bgcolor="#0F172A", font=dict(color="#E2E8F0", size=11),
            )
            st.plotly_chart(fig_sc, use_container_width=True, config={"displayModeBar": False, "responsive": True})

        with c2:
            vc = df_data["status"].value_counts().reindex(CLASS_ORDER, fill_value=0)
            fig_b = go.Figure(go.Bar(
                x=vc.index, y=vc.values,
                marker_color=[STATE_INFO[c]["color"] for c in vc.index],
                text=vc.values, textposition="outside", textfont=dict(color="#F8FAFC"),
            ))
            fig_b.update_layout(
                title="Class Balance (500 / Class)",
                yaxis=dict(range=[0, max(vc.values) * 1.18], gridcolor="#1E293B", title="Samples"),
                height=400, paper_bgcolor="#111827", plot_bgcolor="#0F172A", font=dict(color="#E2E8F0"),
            )
            st.plotly_chart(fig_b, use_container_width=True)

        st.dataframe(df_data, use_container_width=True, height=340)

# =============================================================================
# PAGE 4: AZURE CLOUD
# =============================================================================
else:
    st.markdown("""
    <div class="page-head">
        <div>
            <div class="page-title">Azure Cloud &amp; Quota Planner</div>
            <div class="page-sub">Hub: iot-drainage-electives.azure-devices.net · Device: esp32-drainage-node01 · F1 Limit: 8,000 msgs/day</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    q1, q2 = st.columns(2, gap="medium")
    with q1:
        st.markdown("#### Adaptive Upload Quota Calculator")
        norm_s = st.slider("NORMAL Upload Interval (seconds)", 5, 120, 60, 5)
        alert_s = st.slider("ALERT Upload Interval (seconds)", 1, 15, 2, 1)
        alert_h = st.slider("Expected Alert Hours / Day", 0.0, 6.0, 1.0, 0.5)

        daily = int(((24.0 - alert_h) * 3600) / norm_s) + int((alert_h * 3600) / alert_s)
        pct = (daily / 8000.0) * 100.0
        if daily <= 8000:
            st.success(f"{daily:,} / 8,000 msgs/day ({pct:.1f}% of Free Tier) — ₱0.00/month")
        else:
            st.error(f"{daily:,} / 8,000 msgs/day — Exceeds Free Tier limit!")

    with q2:
        st.markdown("#### Live Azure Cosmos DB (`DrainageDB / telemetry`)")
        df_c_check, msg_c = fetch_cosmos_telemetry(limit=20)
        if not df_c_check.empty:
            st.success(msg_c)
            st.dataframe(df_c_check[["pc_timestamp", "distance_cm", "flow_l_min", "status", "rssi"]].iloc[::-1], use_container_width=True, height=220, hide_index=True)
        else:
            st.info(msg_c)
        if st.button("Test / Refresh Cosmos DB Connection", use_container_width=True, type="primary"):
            st.rerun()

if st.session_state.auto_play:
    if st.session_state.source == "Real Dataset (N=2,000)" and total_rows > 0:
        time.sleep(1.0)
        st.session_state.replay_idx = (st.session_state.replay_idx + 1) % total_rows
        st.rerun()
    elif st.session_state.source == "Azure Cosmos DB (Live)":
        time.sleep(5.0)
        st.rerun()
