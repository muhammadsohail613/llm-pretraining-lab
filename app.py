import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import json
from pathlib import Path

st.set_page_config(page_title="LLM Training Lab", layout="wide", initial_sidebar_state="expanded")

st.markdown("""<style>
.block-container{padding-top:1.5rem;padding-bottom:2rem;max-width:1400px}
#MainMenu,footer{visibility:hidden}

section[data-testid="stSidebar"]>div:first-child{background:#0f172a;padding:1.5rem 1rem}
section[data-testid="stSidebar"] .stCheckbox label{color:#cbd5e1!important;font-size:12px!important}
section[data-testid="stSidebar"] input{background:#1e293b!important;color:#e2e8f0!important;border:1px solid #334155!important;font-size:12px!important}
section[data-testid="stSidebar"] button{border:1px solid #334155!important;background:transparent!important}
section[data-testid="stSidebar"] button p{color:#e2e8f0!important}
section[data-testid="stSidebar"] hr{border-color:#1e293b!important;margin:10px 0}

.stTabs [data-baseweb="tab-list"]{gap:0;border-bottom:1.5px solid #e2e8f0;background:transparent}
.stTabs [data-baseweb="tab"]{padding:10px 22px;font-size:13px;font-weight:500;color:#64748b;background:transparent;border:none;border-bottom:2px solid transparent;margin-bottom:-1.5px}
.stTabs [aria-selected="true"]{color:#1e40af!important;border-bottom:2px solid #1e40af!important;font-weight:600}
.stTabs [data-baseweb="tab-panel"]{padding-top:1.5rem}

.kpi-outer{border:1px solid #e2e8f0;border-radius:6px;overflow:hidden;background:#fff}
.kpi-accent{height:3px;width:100%}
.kpi-body{padding:16px 18px}
.kpi-run{font-size:12px;font-weight:700;margin-bottom:12px;padding-bottom:10px;border-bottom:1px solid #f1f5f9}
.kpi-label{font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:#94a3b8;margin-bottom:3px}
.kpi-value{font-size:26px;font-weight:700;color:#0f172a;line-height:1.1;margin-bottom:12px}
.kpi-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.kpi-mini-label{font-size:10px;color:#94a3b8;margin-bottom:1px}
.kpi-mini-value{font-size:14px;font-weight:600;color:#1e293b}

.sec-label{font-size:11px;font-weight:700;color:#94a3b8;text-transform:uppercase;letter-spacing:.08em;margin:20px 0 10px;padding-bottom:6px;border-bottom:1px solid #f1f5f9}
.best-pill{display:inline-block;background:#f0fdf4;color:#15803d;font-size:10px;font-weight:700;padding:2px 8px;border-radius:3px;border:1px solid #86efac;margin-left:6px;vertical-align:middle}
.diff-row{padding:8px 12px;border-radius:4px;margin-bottom:3px}
.diff-changed{background:#fffbeb;border-left:3px solid #f59e0b}
.diff-same{background:#f8fafc;border-left:3px solid #f1f5f9}
.diff-key{font-size:10px;font-weight:600;text-transform:uppercase;color:#94a3b8;margin-bottom:2px;letter-spacing:.04em}
.diff-val{font-size:13px;color:#1e293b}
.diff-val-hi{font-size:13px;color:#92400e;font-weight:700}
</style>""", unsafe_allow_html=True)

RUN_COLORS = {
    "baseline":           "#1e40af",
    "exp1_high_lr":       "#b91c1c",
    "exp2_small_model":   "#15803d",
    "exp3_larger_batch":  "#6d28d9",
}
FALLBACK = ["#2563eb","#dc2626","#16a34a","#7c3aed","#ea580c","#0d9488"]

def rc(name):
    if name in RUN_COLORS:
        return RUN_COLORS[name]
    keys = list(RUN_COLORS.keys())
    return FALLBACK[len(keys) % len(FALLBACK)]

def chart_layout(ylabel="", xlabel="Step"):
    return dict(
        plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(title=xlabel, showgrid=True, gridcolor="#f1f5f9", gridwidth=1,
                   showline=True, linecolor="#e2e8f0", tickfont=dict(size=11, color="#64748b"),
                   title_font=dict(size=11, color="#6b7280"), zeroline=False),
        yaxis=dict(title=ylabel, showgrid=True, gridcolor="#f1f5f9", gridwidth=1,
                   showline=False, tickfont=dict(size=11, color="#64748b"),
                   title_font=dict(size=11, color="#6b7280"), zeroline=False),
        legend=dict(orientation="h", y=1.12, x=0, bgcolor="rgba(255,255,255,0.9)",
                    bordercolor="#e2e8f0", borderwidth=1, font=dict(size=11, color="#374151")),
        hovermode="x unified",
        margin=dict(t=50, b=50, l=60, r=15),
        hoverlabel=dict(bgcolor="white", bordercolor="#e2e8f0", font=dict(size=12, color="#1e293b")),
        font=dict(family="-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"),
    )

@st.cache_data
def load_runs(runs_dir):
    runs = {}
    p = Path(runs_dir)
    if not p.exists():
        return runs
    for run_dir in sorted(p.iterdir()):
        if not run_dir.is_dir():
            continue
        mp = run_dir / "metrics.jsonl"
        if not mp.exists():
            continue
        entries = []
        with open(mp) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except Exception:
                        pass
        config = {}
        cp = run_dir / "config.json"
        if cp.exists():
            with open(cp) as f:
                config = json.load(f)
        if entries:
            runs[run_dir.name] = {
                "entries":  entries,
                "config":   config,
                "df":       pd.DataFrame(entries),
                "has_ckpt": (run_dir / "ckpt.pt").exists(),
            }
    return runs

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        "<div style='font-size:15px;font-weight:700;color:#f1f5f9;letter-spacing:-.01em'>LLM Training Lab</div>"
        "<div style='font-size:11px;color:#475569;margin-top:3px;margin-bottom:16px'>Pretraining observability</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr/>", unsafe_allow_html=True)
    runs_dir = st.text_input("Runs directory", value="../runs")
    if st.button("Reload data"):
        st.cache_data.clear()
        st.rerun()

    runs = load_runs(runs_dir)
    if not runs:
        st.warning(f"No runs found in `{runs_dir}`")
        st.stop()

    st.markdown(
        f"<div style='font-size:11px;color:#475569;margin:10px 0 14px'>{len(runs)} run(s) loaded</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:11px;font-weight:600;color:#475569;text-transform:uppercase;"
        "letter-spacing:.06em;margin-bottom:10px'>Experiments</div>",
        unsafe_allow_html=True,
    )
    selected = []
    for run_name in runs:
        if st.checkbox(run_name, value=True, key=f"chk_{run_name}"):
            selected.append(run_name)

    if not selected:
        st.warning("Select at least one run.")
        st.stop()

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:11px;font-weight:600;color:#475569;text-transform:uppercase;"
        "letter-spacing:.06em;margin-bottom:10px'>Checkpoints</div>",
        unsafe_allow_html=True,
    )
    for run_name in runs:
        ok = runs[run_name]["has_ckpt"]
        dot = "#22c55e" if ok else "#ef4444"
        label = "Saved" if ok else "Missing"
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:7px;padding:3px 0'>"
            f"<div style='width:6px;height:6px;border-radius:50%;background:{dot};flex-shrink:0'></div>"
            f"<span style='font-size:11px;color:#94a3b8;flex:1'>{run_name}</span>"
            f"<span style='font-size:11px;color:{dot}'>{label}</span></div>",
            unsafe_allow_html=True,
        )

# ── Page header ───────────────────────────────────────────────────────────────
best_run = min(
    selected,
    key=lambda r: next((e["val_loss"] for e in reversed(runs[r]["entries"]) if e["val_loss"] is not None), 99),
)
best_val = next((e["val_loss"] for e in reversed(runs[best_run]["entries"]) if e["val_loss"] is not None), None)

left_h, right_h = st.columns([3, 1])
with left_h:
    st.markdown(
        "<h1 style='font-size:22px;font-weight:700;color:#0f172a;letter-spacing:-.02em;margin-bottom:4px'>"
        "LLM Training Lab</h1>"
        "<p style='font-size:13px;color:#64748b;margin-top:0'>Pretraining observability · "
        "Experiment tracking · Failure recovery</p>",
        unsafe_allow_html=True,
    )
with right_h:
    if best_val is not None:
        st.markdown(
            f"<div style='text-align:right;padding-top:6px'>"
            f"<div style='font-size:10px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:#94a3b8'>Best val loss</div>"
            f"<div style='font-size:30px;font-weight:700;color:#0f172a;line-height:1.1'>{best_val:.4f}</div>"
            f"<div style='font-size:11px;color:#64748b'>{best_run}</div></div>",
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:1px;background:#e2e8f0;margin:6px 0 0'></div>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Loss Curves", "Throughput & Memory", "Config Diff"])

# ── Overview ──────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("<div class='sec-label'>Run summary</div>", unsafe_allow_html=True)
    cols = st.columns(len(selected))

    for i, run_name in enumerate(selected):
        entries = runs[run_name]["entries"]
        cfg     = runs[run_name]["config"]
        c       = rc(run_name)

        ft  = entries[-1]["train_loss"]
        fv  = next((e["val_loss"] for e in reversed(entries) if e["val_loss"] is not None), None)
        tps = sum(e["tokens_per_sec"] for e in entries[1:]) / max(len(entries) - 1, 1)
        gpu = sum(e["gpu_mem_mb"] for e in entries) / len(entries)

        fv_str   = f"{fv:.4f}" if fv is not None else "N/A"
        best_tag = "<span class='best-pill'>Best</span>" if run_name == best_run else ""

        with cols[i]:
            st.markdown(f"""
<div class="kpi-outer">
  <div class="kpi-accent" style="background:{c}"></div>
  <div class="kpi-body">
    <div class="kpi-run" style="color:{c}">{run_name}{best_tag}</div>
    <div class="kpi-label">Final validation loss</div>
    <div class="kpi-value">{fv_str}</div>
    <div class="kpi-grid">
      <div><div class="kpi-mini-label">Train loss</div><div class="kpi-mini-value">{ft:.4f}</div></div>
      <div><div class="kpi-mini-label">Avg tok / s</div><div class="kpi-mini-value">{tps:,.0f}</div></div>
      <div><div class="kpi-mini-label">Layers / Embed</div><div class="kpi-mini-value">{cfg.get('n_layer','—')} / {cfg.get('n_embd','—')}</div></div>
      <div><div class="kpi-mini-label">Avg GPU (MB)</div><div class="kpi-mini-value">{gpu:.0f}</div></div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    st.markdown("<div class='sec-label' style='margin-top:28px'>Full comparison</div>", unsafe_allow_html=True)
    rows = []
    for run_name in selected:
        entries = runs[run_name]["entries"]
        cfg     = runs[run_name]["config"]
        ft  = entries[-1]["train_loss"]
        fv  = next((e["val_loss"] for e in reversed(entries) if e["val_loss"] is not None), None)
        tps = sum(e["tokens_per_sec"] for e in entries[1:]) / max(len(entries) - 1, 1)
        gpu = sum(e["gpu_mem_mb"] for e in entries) / len(entries)
        rows.append({
            "Run":               run_name,
            "Description":       cfg.get("description", ""),
            "Learning rate":     cfg.get("learning_rate", "—"),
            "Batch size":        cfg.get("batch_size",    "—"),
            "Layers":            cfg.get("n_layer",       "—"),
            "Embed dim":         cfg.get("n_embd",        "—"),
            "Final train loss":  round(ft, 4),
            "Final val loss":    round(fv, 4) if fv else None,
            "Avg tok/s":         int(tps),
            "Avg GPU (MB)":      round(gpu, 1),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ── Loss Curves ───────────────────────────────────────────────────────────────
with tab2:
    cl, cr = st.columns(2)
    with cl:
        st.markdown("<div class='sec-label'>Training loss</div>", unsafe_allow_html=True)
        fig = go.Figure()
        for r in selected:
            df = runs[r]["df"]
            fig.add_trace(go.Scatter(x=df["step"], y=df["train_loss"], name=r,
                line=dict(color=rc(r), width=2), mode="lines",
                hovertemplate="<b>" + r + "</b><br>Step %{x}  |  Loss %{y:.4f}<extra></extra>"))
        layout = chart_layout("Cross-entropy loss")
        layout["height"] = 360
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

    with cr:
        st.markdown("<div class='sec-label'>Validation loss</div>", unsafe_allow_html=True)
        fig2 = go.Figure()
        for r in selected:
            ve = [(e["step"], e["val_loss"]) for e in runs[r]["entries"] if e["val_loss"] is not None]
            if ve:
                xs, ys = zip(*ve)
                fig2.add_trace(go.Scatter(x=list(xs), y=list(ys), name=r,
                    line=dict(color=rc(r), width=2), mode="lines+markers",
                    marker=dict(size=5),
                    hovertemplate="<b>" + r + "</b><br>Step %{x}  |  Val %{y:.4f}<extra></extra>"))
        layout2 = chart_layout("Cross-entropy loss")
        layout2["height"] = 360
        fig2.update_layout(**layout2)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("<div class='sec-label' style='margin-top:4px'>Generalisation gap — final step val loss minus train loss</div>", unsafe_allow_html=True)
    gap_rows = []
    for r in selected:
        entries = runs[r]["entries"]
        ft = entries[-1]["train_loss"]
        fv = next((e["val_loss"] for e in reversed(entries) if e["val_loss"] is not None), None)
        if fv is not None:
            gap_rows.append({"run": r, "gap": round(fv - ft, 4)})
    if gap_rows:
        fig3 = go.Figure(go.Bar(
            x=[d["run"] for d in gap_rows],
            y=[d["gap"] for d in gap_rows],
            marker_color=[rc(d["run"]) for d in gap_rows],
            marker_line_width=0,
            text=[str(d["gap"]) for d in gap_rows],
            textposition="outside",
            textfont=dict(size=12, color="#374151"),
        ))
        layout3 = chart_layout("Val loss − Train loss", "Run")
        layout3["height"]     = 260
        layout3["showlegend"] = False
        layout3["margin"]     = dict(t=20, b=50, l=60, r=15)
        fig3.update_layout(**layout3)
        st.plotly_chart(fig3, use_container_width=True)

# ── Throughput & Memory ───────────────────────────────────────────────────────
with tab3:
    c1, c2 = st.columns(2)
    for field, label, ylabel, col in [
        ("tokens_per_sec", "Tokens per second", "Tokens / sec", c1),
        ("step_time_ms",   "Step time",         "Milliseconds", c2),
    ]:
        with col:
            st.markdown(f"<div class='sec-label'>{label}</div>", unsafe_allow_html=True)
            fig = go.Figure()
            for r in selected:
                df = runs[r]["df"]
                df2 = df[df["step"] > 0]
                fig.add_trace(go.Scatter(x=df2["step"], y=df2[field], name=r,
                    line=dict(color=rc(r), width=1.8), mode="lines",
                    hovertemplate="<b>" + r + "</b><br>Step %{x}  |  %{y:,.1f}<extra></extra>"))
            lay = chart_layout(ylabel)
            lay["height"] = 310
            fig.update_layout(**lay)
            st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    for field, label, col in [
        ("gpu_mem_mb", "GPU memory (MB)", c3),
        ("cpu_mem_mb", "CPU memory (MB)", c4),
    ]:
        with col:
            st.markdown(f"<div class='sec-label'>{label}</div>", unsafe_allow_html=True)
            fig = go.Figure()
            for r in selected:
                df = runs[r]["df"]
                fig.add_trace(go.Scatter(x=df["step"], y=df[field], name=r,
                    line=dict(color=rc(r), width=1.8), mode="lines",
                    hovertemplate="<b>" + r + "</b><br>Step %{x}  |  %{y:.1f} MB<extra></extra>"))
            lay = chart_layout("MB")
            lay["height"] = 290
            fig.update_layout(**lay)
            st.plotly_chart(fig, use_container_width=True)

# ── Config Diff ───────────────────────────────────────────────────────────────
with tab4:
    if len(selected) < 2:
        st.info("Select at least 2 runs in the sidebar to compare configurations.")
    else:
        pick_a, pick_b = st.columns(2)
        with pick_a:
            run_a = st.selectbox("Run A", selected, index=0)
        with pick_b:
            run_b = st.selectbox("Run B", selected, index=min(1, len(selected) - 1))

        st.markdown(
            "<div class='sec-label' style='margin-top:16px'>"
            "Configuration diff — amber rows indicate changed values</div>",
            unsafe_allow_html=True,
        )

        cfg_a    = runs[run_a]["config"]
        cfg_b    = runs[run_b]["config"]
        all_keys = sorted(set(list(cfg_a.keys()) + list(cfg_b.keys())))

        head_a, head_b = st.columns(2)
        for col, name in [(head_a, run_a), (head_b, run_b)]:
            with col:
                st.markdown(
                    f"<div style='font-size:12px;font-weight:700;color:#0f172a;"
                    f"padding:8px 12px;background:#f8fafc;border-radius:4px;margin-bottom:6px'>{name}</div>",
                    unsafe_allow_html=True,
                )

        for key in all_keys:
            va   = cfg_a.get(key, "—")
            vb   = cfg_b.get(key, "—")
            diff = va != vb
            row_cls = "diff-changed" if diff else "diff-same"
            val_cls = "diff-val-hi"  if diff else "diff-val"
            col_a, col_b = st.columns(2)
            for col, val in [(col_a, va), (col_b, vb)]:
                with col:
                    st.markdown(
                        f"<div class='diff-row {row_cls}'>"
                        f"<div class='diff-key'>{key}</div>"
                        f"<div class='{val_cls}'>{val}</div></div>",
                        unsafe_allow_html=True,
                    )