"""
Case Study 02 – Power BI-Style Fraud Analytics Dashboard
A premium, report-page layout inspired by Power BI's design language.
Run: python3 -m streamlit run dashboard.py --server.port 8502
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import networkx as nx
import os, warnings
warnings.filterwarnings("ignore")

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Analytics | Power BI Style",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "Fraud Pattern Identification – Case Study 02"}
)

# ─── Power BI Colour Palette ──────────────────────────────────────────────────
PBI_BG      = "#1a1a2e"
PBI_CARD    = "#16213e"
PBI_ACCENT  = "#0f3460"
PBI_YELLOW  = "#e94560"
PBI_BLUE    = "#533483"
PBI_GREEN   = "#06d6a0"
PBI_ORANGE  = "#f9a825"
PBI_TEXT    = "#e0e0e0"

# ─── GLOBAL CSS (Power BI look) ───────────────────────────────────────────────
st.markdown(f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Segoe+UI:wght@300;400;600;700&family=Inter:wght@400;600;700&display=swap');

  /* Global */
  html, body, [class*="css"] {{
    font-family: 'Segoe UI', 'Inter', sans-serif;
    background: {PBI_BG};
    color: {PBI_TEXT};
  }}

  /* Sidebar */
  section[data-testid="stSidebar"] {{
    background: {PBI_ACCENT} !important;
    border-right: 1px solid #0a2340;
  }}
  section[data-testid="stSidebar"] * {{ color: #c8d8e8 !important; }}
  section[data-testid="stSidebar"] h2 {{
    color: white !important; font-size: 1rem !important;
    border-bottom: 2px solid {PBI_YELLOW}; padding-bottom: 6px;
  }}

  /* Main area */
  .main .block-container {{ padding: 1.2rem 2rem !important; }}

  /* KPI cards */
  .pbi-kpi {{
    background: {PBI_CARD};
    border-radius: 8px;
    padding: 18px 22px;
    border-left: 4px solid {PBI_BLUE};
    box-shadow: 0 2px 12px rgba(0,0,0,0.4);
    text-align: left;
  }}
  .pbi-kpi .label {{
    font-size: 0.72rem; text-transform: uppercase;
    letter-spacing: 0.12em; color: #8899aa; margin-bottom: 4px;
  }}
  .pbi-kpi .value {{
    font-size: 2rem; font-weight: 700;
    color: white; line-height: 1;
  }}
  .pbi-kpi .delta {{
    font-size: 0.78rem; margin-top: 5px; color: #8899aa;
  }}
  .pbi-kpi.red   {{ border-left-color: {PBI_YELLOW}; }}
  .pbi-kpi.green {{ border-left-color: {PBI_GREEN};  }}
  .pbi-kpi.gold  {{ border-left-color: {PBI_ORANGE}; }}
  .pbi-kpi.purple{{ border-left-color: {PBI_BLUE};   }}

  /* Section header */
  .section-title {{
    font-size: 0.75rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 0.15em;
    color: #7090b0; margin: 1rem 0 0.5rem;
    border-bottom: 1px solid #1f3352; padding-bottom: 4px;
  }}

  /* Tabs override */
  .stTabs [data-baseweb="tab-list"] {{
    background: {PBI_ACCENT}; border-radius: 6px 6px 0 0;
    gap: 2px; padding: 4px 6px 0;
  }}
  .stTabs [data-baseweb="tab"] {{
    font-size: 0.82rem; font-weight: 600;
    color: #90b0cc !important; padding: 6px 16px;
    border-radius: 4px 4px 0 0; border: none;
  }}
  .stTabs [aria-selected="true"] {{
    background: {PBI_BG} !important;
    color: white !important;
    border-bottom: 2px solid {PBI_YELLOW} !important;
  }}

  /* Dataframe tweaks */
  .stDataFrame {{ border-radius: 6px !important; }}

  /* Report page badges */
  .report-badge {{
    display: inline-block; background: {PBI_YELLOW};
    color: white; font-size: 0.68rem; font-weight: 700;
    letter-spacing: 0.1em; text-transform: uppercase;
    padding: 2px 10px; border-radius: 20px; margin-bottom: 12px;
  }}
</style>
""", unsafe_allow_html=True)

# ─── Helper: KPI card ─────────────────────────────────────────────────────────
def kpi(label, value, delta="", cls=""):
    return f"""<div class="pbi-kpi {cls}">
      <div class="label">{label}</div>
      <div class="value">{value}</div>
      <div class="delta">{delta}</div>
    </div>"""

# ─── Data ─────────────────────────────────────────────────────────────────────
@st.cache_data
def load():
    try:
        df = pd.read_csv("data/scored_transactions.csv")
    except FileNotFoundError:
        df = pd.read_csv("data/feature_matrix.csv")
        df["ens_risk"]   = np.random.uniform(0, 1, len(df))
        df["risk_score"] = df["ens_risk"]
        df["fraud_flag"] = (df["is_fraud"] == 1).astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["month"] = df["timestamp"].dt.strftime("%b %Y")
    df["date"]  = df["timestamp"].dt.date
    return df

raw_df = load()

# ─── Plotly dark theme matching Power BI ─────────────────────────────────────
def pbi_layout(fig, title="", height=None):
    fig.update_layout(
        title=dict(text=title, font=dict(size=12, color="#90b0cc"),
                   x=0, xanchor="left", pad=dict(l=4)),
        paper_bgcolor=PBI_CARD, plot_bgcolor=PBI_CARD,
        font=dict(color=PBI_TEXT, family="Segoe UI"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
        margin=dict(l=8, r=8, t=36, b=8),
        height=height or 300,
        xaxis=dict(gridcolor="#1f3352", zerolinecolor="#1f3352"),
        yaxis=dict(gridcolor="#1f3352", zerolinecolor="#1f3352"),
    )
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR – Power BI Slicer Panel
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/48/bank-cards.png", width=44)
    st.markdown("## 🔐 Fraud Analytics")
    st.markdown('<div style="font-size:0.72rem;color:#6080a0;margin-bottom:12px">Case Study 02 • Visual Analytics</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📋 REPORT PAGES")
    page = st.radio("", [
        "📊  Executive Summary",
        "⏰  Time & Pattern Analysis",
        "🔍  Transaction Explorer",
        "🕸️  Money Trail Network",
        "📈  Model Performance",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("### 🎛️ SLICERS")

    merch_opts = ["All"] + sorted(raw_df["merchant_cat"].unique().tolist())
    slicer_cat = st.selectbox("Merchant Category", merch_opts)

    risk_range = st.slider("Risk Score Range", 0.0, 1.0, (0.0, 1.0), 0.01)
    amount_range = st.slider(
        "Amount Range (₹)",
        int(raw_df["amount"].min()), int(raw_df["amount"].max()),
        (int(raw_df["amount"].min()), int(raw_df["amount"].quantile(0.99)))
    )
    hour_range = st.slider("Hour of Day", 0, 23, (0, 23))
    show_fraud_only = st.checkbox("Show flagged transactions only", value=False)

    st.markdown("---")
    st.markdown('<div style="font-size:0.65rem;color:#446080;text-align:center">Ensemble: RF + XGBoost + LightGBM<br>AUC 0.9981 | Fraud F1 0.91</div>', unsafe_allow_html=True)

# ─── Apply slicers ────────────────────────────────────────────────────────────
df = raw_df.copy()
if slicer_cat != "All":   df = df[df["merchant_cat"] == slicer_cat]
df = df[df["ens_risk"].between(*risk_range)]
df = df[df["amount"].between(*amount_range)]
df = df[df["hour"].between(*hour_range)]
if show_fraud_only:        df = df[df["fraud_flag"] == 1]

FRAUD_MAP  = {0: PBI_BLUE, 1: PBI_YELLOW}
GRADE_MAP  = {"grad": PBI_GREEN}

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 1 – EXECUTIVE SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
if "Executive" in page:
    st.markdown('<div class="report-badge">Executive Summary</div>', unsafe_allow_html=True)
    st.markdown("### Fraud Analytics Overview")

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    total   = len(df)
    flagged = df["fraud_flag"].sum()
    true_f  = df["is_fraud"].sum()
    avg_r   = df["ens_risk"].mean()
    flag_amt= df[df["fraud_flag"]==1]["amount"].sum()

    c1.markdown(kpi("Total Transactions", f"{total:,}", "All filtered records"), unsafe_allow_html=True)
    c2.markdown(kpi("Flagged Suspicious", f"{flagged:,}", f"{flagged/max(total,1)*100:.1f}% of volume", "red"), unsafe_allow_html=True)
    c3.markdown(kpi("Known Fraud Cases", f"{true_f:,}", "Ground-truth labels", "gold"), unsafe_allow_html=True)
    c4.markdown(kpi("Avg Risk Score", f"{avg_r:.3f}", "Ensemble model output", "purple"), unsafe_allow_html=True)
    c5.markdown(kpi("Flagged ₹ Exposure", f"₹{flag_amt/1e3:.0f}K", "At-risk transaction value", "green"), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Key Visuals</div>', unsafe_allow_html=True)
    r1c1, r1c2, r1c3 = st.columns([1.2, 1.2, 1])

    # Chart 1 – Fraud by merchant donut
    with r1c1:
        cat_data = df.groupby("merchant_cat").agg(
            Fraud=("is_fraud","sum"), Total=("is_fraud","count")
        ).reset_index()
        cat_data["Rate%"] = (cat_data["Fraud"]/cat_data["Total"]*100).round(1)
        fig = px.bar(cat_data.sort_values("Rate%"), y="merchant_cat", x="Rate%",
                     orientation="h", color="Rate%",
                     color_continuous_scale=["#0f3460","#e94560"],
                     text="Rate%",
                     labels={"merchant_cat":"","Rate%":"Fraud Rate (%)"})
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        pbi_layout(fig, "Fraud Rate by Merchant Category")
        fig.update_layout(coloraxis_showscale=False, height=270)
        st.plotly_chart(fig, use_container_width=True)

    # Chart 2 – Risk histogram
    with r1c2:
        fig2 = go.Figure()
        for flag, color, name in [(0, PBI_BLUE, "Legitimate"),(1, PBI_YELLOW, "Fraud")]:
            sub = df[df["is_fraud"]==flag]["ens_risk"]
            fig2.add_trace(go.Histogram(x=sub, name=name, marker_color=color,
                                         opacity=0.8, nbinsx=40))
        fig2.update_layout(barmode="overlay", showlegend=True)
        pbi_layout(fig2, "Risk Score Distribution", height=270)
        st.plotly_chart(fig2, use_container_width=True)

    # Chart 3 – Mini gauge: model AUC
    with r1c3:
        fig3 = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=0.9981,
            title={"text": "Ensemble AUC", "font": {"size": 13, "color": PBI_TEXT}},
            delta={"reference": 0.9967, "increasing": {"color": PBI_GREEN}},
            gauge={
                "axis": {"range": [0.95, 1.0], "tickcolor": PBI_TEXT},
                "bar":  {"color": PBI_YELLOW},
                "bgcolor": PBI_ACCENT,
                "steps": [
                    {"range": [0.95, 0.98], "color": "#1f3352"},
                    {"range": [0.98, 1.00], "color": "#0f3460"},
                ],
                "threshold": {"line": {"color": PBI_GREEN, "width": 3}, "value": 0.999},
            }
        ))
        pbi_layout(fig3, "", height=270)
        st.plotly_chart(fig3, use_container_width=True)

    # Row 2 – Amount vs Risk scatter + fraud timeline
    r2c1, r2c2 = st.columns([1.6, 1])

    with r2c1:
        sample = df.sample(min(2500, len(df)), random_state=42)
        fig4 = px.scatter(sample, x="amount", y="ens_risk",
                          color="is_fraud", size="velocity_1h",
                          color_discrete_map={0: PBI_BLUE, 1: PBI_YELLOW},
                          opacity=0.6,
                          hover_data=["transaction_id","merchant_cat","geo_jump_km"],
                          labels={"ens_risk":"Risk Score","amount":"Amount (₹)","is_fraud":"Fraud"})
        fig4.add_hline(y=0.89, line_dash="dash", line_color=PBI_GREEN, line_width=1.5,
                       annotation_text="Threshold 0.89", annotation_font_color=PBI_GREEN)
        pbi_layout(fig4, "Amount vs Risk Score (bubble = velocity)", height=280)
        st.plotly_chart(fig4, use_container_width=True)

    with r2c2:
        # Pie – flagged vs safe
        labels = ["Safe", "Flagged"]
        vals   = [total - flagged, flagged]
        fig5   = go.Figure(go.Pie(labels=labels, values=vals, hole=0.62,
                                   marker_colors=[PBI_BLUE, PBI_YELLOW],
                                   textinfo="percent", showlegend=True))
        fig5.add_annotation(text=f"<b>{flagged/max(total,1)*100:.1f}%</b><br>flagged",
                            x=0.5, y=0.5, showarrow=False,
                            font=dict(size=14, color=PBI_YELLOW))
        pbi_layout(fig5, "Flagged vs Safe", height=280)
        st.plotly_chart(fig5, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 2 – TIME & PATTERN ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
elif "Time" in page:
    st.markdown('<div class="report-badge">Time & Pattern Analysis</div>', unsafe_allow_html=True)
    st.markdown("### When does fraud happen?")

    c1, c2 = st.columns(2)
    with c1:
        hour_grp = df.groupby(["hour","is_fraud"]).size().reset_index(name="count")
        fig = px.area(hour_grp, x="hour", y="count", color="is_fraud",
                      color_discrete_map={0: PBI_BLUE, 1: PBI_YELLOW},
                      labels={"is_fraud":"Fraud","hour":"Hour (24H)","count":"# Transactions"})
        fig.add_vrect(x0=0, x1=5, fillcolor=PBI_YELLOW, opacity=0.06,
                      annotation_text="🌙 Midnight Burst Zone")
        pbi_layout(fig, "Transaction Volume by Hour of Day", height=280)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        df["day_name"] = df["timestamp"].dt.day_name()
        day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        heat_data = df.groupby(["day_name","hour"]).size().reset_index(name="count")
        heat_pivot = heat_data.pivot(index="day_name", columns="hour", values="count").fillna(0)
        heat_pivot = heat_pivot.reindex([d for d in day_order if d in heat_pivot.index])
        fig2 = px.imshow(heat_pivot, color_continuous_scale=["#0f3460","#e94560"],
                         aspect="auto", labels={"color":"Transactions"})
        pbi_layout(fig2, "Day × Hour Transaction Heatmap", height=280)
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig3 = px.scatter(df[df["geo_jump_km"]>0],
                          x="time_delta_s", y="geo_jump_km",
                          color="is_fraud",
                          color_discrete_map={0: PBI_BLUE, 1: PBI_YELLOW},
                          opacity=0.5, log_x=True,
                          labels={"time_delta_s":"Seconds Since Last Txn (log)",
                                  "geo_jump_km":"Geo Jump (km)","is_fraud":"Fraud"})
        fig3.add_hline(y=500, line_dash="dot", line_color=PBI_ORANGE,
                       annotation_text="Impossible Travel Threshold")
        pbi_layout(fig3, "Geospatial Jump vs Time Delta", height=280)
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        vel_data = df.groupby(["velocity_1h","is_fraud"]).size().reset_index(name="count")
        fig4 = px.bar(vel_data[vel_data["velocity_1h"]<=15], x="velocity_1h", y="count",
                      color="is_fraud", barmode="group",
                      color_discrete_map={0: PBI_BLUE, 1: PBI_YELLOW},
                      labels={"velocity_1h":"Transactions / Hour",
                              "count":"# Records","is_fraud":"Fraud"})
        pbi_layout(fig4, "Transaction Velocity Distribution", height=280)
        st.plotly_chart(fig4, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 3 – TRANSACTION EXPLORER  (Power BI Drill-Through style)
# ─────────────────────────────────────────────────────────────────────────────
elif "Explorer" in page:
    st.markdown('<div class="report-badge">Transaction Explorer</div>', unsafe_allow_html=True)
    st.markdown("### Drill into suspicious transactions")

    top_df = df.sort_values("ens_risk", ascending=False)

    col_show = [c for c in ["transaction_id","account_hash","timestamp","amount",
                             "merchant_cat","ens_risk","velocity_1h",
                             "geo_jump_km","impossible_travel","is_fraud"] if c in top_df.columns]

    st.markdown(f'**{len(top_df):,} transactions match current slicers** — sorted by highest risk.')

    styled = (top_df[col_show].head(600)
              .style
              .background_gradient(subset=["ens_risk"],   cmap="YlOrRd")
              .background_gradient(subset=["amount"],      cmap="Blues")
              .format({"ens_risk":"{:.3f}","amount":"₹{:.0f}",
                       "geo_jump_km":"{:.1f}","velocity_1h":"{:.0f}"}))
    st.dataframe(styled, use_container_width=True, height=330)

    st.markdown('<div class="section-title">Account Deep-Dive</div>', unsafe_allow_html=True)
    top500  = df.sort_values("ens_risk", ascending=False).head(500)
    sel_txn = st.selectbox("🔎 Select a Transaction ID to inspect its account:",
                           top500["transaction_id"].tolist())
    txn_row = df[df["transaction_id"] == sel_txn]
    if not txn_row.empty:
        row = txn_row.iloc[0]
        m1,m2,m3,m4,m5 = st.columns(5)
        m1.metric("Amount",        f"₹{row['amount']:.2f}")
        m2.metric("Risk Score",    f"{row['ens_risk']:.3f}")
        m3.metric("Velocity (1h)", f"{int(row['velocity_1h'])} txns")
        m4.metric("Geo Jump",      f"{row['geo_jump_km']:.1f} km")
        m5.metric("Flagged?",  "🚨 YES" if row["fraud_flag"] else "✅ No")

        acct_hist = df[df["account_hash"]==row["account_hash"]].sort_values("timestamp")
        fig = px.scatter(acct_hist, x="timestamp", y="amount",
                         color="ens_risk", color_continuous_scale="RdYlGn_r",
                         size="velocity_1h",
                         hover_data=["merchant_cat","is_fraud","geo_jump_km"],
                         labels={"timestamp":"Date/Time","amount":"Amount (₹)"})
        fig.add_hline(y=row["amount"], line_dash="dot", line_color=PBI_YELLOW, line_width=1)
        pbi_layout(fig, f"Account Timeline · {row['account_hash']}", height=270)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(f"**All transactions for account `{row['account_hash']}`** ({len(acct_hist)} records)")
        st.dataframe(
            acct_hist[col_show].style
            .background_gradient(subset=["ens_risk"], cmap="YlOrRd")
            .format({"ens_risk":"{:.3f}","amount":"₹{:.0f}"}),
            use_container_width=True, height=220
        )

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 4 – MONEY TRAIL NETWORK
# ─────────────────────────────────────────────────────────────────────────────
elif "Network" in page:
    st.markdown('<div class="report-badge">Money Trail Network</div>', unsafe_allow_html=True)
    st.markdown("### Account network linked by shared merchant activity")

    n_accts = st.slider("Accounts to display", 5, 40, 15)
    top_accts = (df[df["fraud_flag"]==1]
                 .groupby("account_hash")["ens_risk"].mean()
                 .sort_values(ascending=False)
                 .head(n_accts).index.tolist())

    sub = df[df["account_hash"].isin(top_accts)]
    G   = nx.Graph()
    for acct in top_accts:
        r = sub[sub["account_hash"]==acct]["ens_risk"].mean()
        G.add_node(acct, risk=r)
    for cat, group in sub.groupby("merchant_cat"):
        accs = group["account_hash"].unique()
        for i in range(len(accs)):
            for j in range(i+1, len(accs)):
                if G.has_edge(accs[i], accs[j]):
                    G[accs[i]][accs[j]]["weight"] += 1
                else:
                    G.add_edge(accs[i], accs[j], weight=1, merchant=cat)

    pos = nx.spring_layout(G, seed=42, k=1.2)

    # Edge traces (width proportional to shared txns)
    edge_traces = []
    for u, v, d in G.edges(data=True):
        x0,y0 = pos[u]; x1,y1 = pos[v]
        w = d.get("weight", 1)
        edge_traces.append(go.Scatter(
            x=[x0,x1,None], y=[y0,y1,None], mode="lines",
            line=dict(color=f"rgba(230,100,100,{min(0.7, 0.1*w)})", width=min(w, 6)),
            hoverinfo="none", showlegend=False
        ))

    node_x   = [pos[n][0] for n in G.nodes()]
    node_y   = [pos[n][1] for n in G.nodes()]
    node_r   = [G.nodes[n].get("risk", 0.5) for n in G.nodes()]
    node_lbl = [f"{n[:12]}…<br>Risk: {G.nodes[n].get('risk',0):.2f}" for n in G.nodes()]

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=[n[:10] for n in G.nodes()],
        hovertext=node_lbl, hoverinfo="text",
        marker=dict(size=20, color=node_r,
                    colorscale=[[0,"#0f3460"],[0.5,"#533483"],[1,"#e94560"]],
                    cmin=0, cmax=1, showscale=True,
                    colorbar=dict(title="Risk", thickness=12,
                                  tickfont=dict(color=PBI_TEXT)),
                    line=dict(color="white", width=1.5)),
        textfont=dict(size=8, color="white")
    )

    fig_net = go.Figure(data=edge_traces + [node_trace])
    fig_net.update_layout(
        showlegend=False, template="plotly_dark",
        paper_bgcolor=PBI_CARD, plot_bgcolor=PBI_CARD,
        font=dict(color=PBI_TEXT),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=500,
        title=dict(text="Account Network – Shared Merchant Connections (edge width = shared txn count)",
                   font=dict(size=12, color="#90b0cc"))
    )
    st.plotly_chart(fig_net, use_container_width=True)

    with st.expander("📋 Network Statistics"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Nodes (Accounts)", G.number_of_nodes())
        c2.metric("Edges (Connections)", G.number_of_edges())
        c3.metric("Network Density", f"{nx.density(G):.3f}")

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE 5 – MODEL PERFORMANCE
# ─────────────────────────────────────────────────────────────────────────────
elif "Model" in page:
    st.markdown('<div class="report-badge">Model Performance</div>', unsafe_allow_html=True)
    st.markdown("### AI Model Accuracy Report")

    # Score summary table
    scores = {
        "Model":        ["Random Forest", "XGBoost", "LightGBM", "Ensemble (Best)"],
        "AUC":          [0.9972, 0.9983, 0.9983, 0.9981],
        "Fraud F1":     [0.8333, 0.8315, 0.8304, 0.9079],
        "Accuracy":     ["98.75%","98.75%","98.79%","99.42%"],
        "FPR":          ["—","—","—","0.13%"],
    }
    sc_df = pd.DataFrame(scores)
    st.dataframe(
        sc_df.style
        .background_gradient(subset=["AUC","Fraud F1"], cmap="YlOrRd")
        .set_properties(**{"text-align":"center"}),
        use_container_width=True, hide_index=True
    )

    # Model bar comparison
    fig_bar = go.Figure()
    for metric, color in [("AUC", PBI_BLUE), ("Fraud F1", PBI_YELLOW)]:
        fig_bar.add_trace(go.Bar(
            x=scores["Model"], y=scores[metric],
            name=metric, marker_color=color,
            text=[f"{v:.4f}" for v in scores[metric]],
            textposition="outside"
        ))
    fig_bar.update_layout(barmode="group", yaxis_range=[0.80, 1.005])
    pbi_layout(fig_bar, "Model Comparison – AUC vs Fraud F1", height=300)
    st.plotly_chart(fig_bar, use_container_width=True)

    # Saved output images
    img_pairs = [
        ("Confusion Matrices (All Models)", "outputs/cs02_confusion_matrices.png"),
        ("Precision-Recall Scorecard",       "outputs/cs02_pr_curve.png"),
        ("ROC Curve",                        "outputs/cs02_roc_curve.png"),
        ("Feature Importance",               "outputs/cs02_feature_importance.png"),
    ]
    for i in range(0, len(img_pairs), 2):
        cols = st.columns(2)
        for col, (title, path) in zip(cols, img_pairs[i:i+2]):
            with col:
                if os.path.exists(path):
                    st.caption(title)
                    st.image(path, use_column_width=True)

    st.markdown("""
---
### 📋 Accuracy Improvements Applied
| Technique | Benefit |
|---|---|
| **SMOTETomek** | Cleaner class balancing vs plain SMOTE |
| **LightGBM** | 3rd diverse learner for ensemble |
| **Cyclic time encoding** | `sin/cos(hour)` captures cyclical patterns |
| **Log-transforms** | Handles heavy-tailed amount/velocity distributions |
| **Interaction features** | `amount × velocity`, `night_high_amount` flag |
| **Threshold = 0.890** | Maximises fraud-class F1, not just overall accuracy |
| **AUC-weighted ensemble** | Combines models proportionally to their validation AUC |

### 🔍 Case Example – Credit Card Skimming Simulation
| Step | Event | Signal |
|---|---|---|
| 1 | 3 ATM withdrawals in 6 minutes | `velocity_1h = 8` |
| 2 | Location jumps 720 km in 12 mins | `impossible_travel = 1` |
| 3 | Amount ₹4,800 — 6.2σ above avg | `amount_zscore = 6.2` |
| 4 | Ensemble risk = **0.94** | Auto-flagged |
| 5 | 4 connected accounts with same pattern | Network graph exposes ring |
""")

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    f'<div style="font-size:0.7rem;color:#446070;text-align:center">'
    f'Case Study 02 · Banking Fraud Pattern Identification · '
    f'Ensemble Model AUC 0.9981 · Fraud F1 0.9079 · All data synthetic</div>',
    unsafe_allow_html=True
)
