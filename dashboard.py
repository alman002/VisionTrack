"""Presentation helpers for the local inspection dashboard."""

import json
from base64 import b64encode
from collections import Counter
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

if TYPE_CHECKING:
    from visiontrack.pipeline import Result

LABELS = {"Bolt": "#43D9EC", "Washer": "#A591FF", "Hex nut": "#FFBC63"}
METRICS = {
    "Detections": "M3 9V4h6m6 0h6v5m0 6v5h-6m-6 0H3v-5M8 8h8v8H8z",
    "Unique tracks": "M4 19h11a4 4 0 0 0 0-8H9a3 3 0 0 1 0-6h8m-3-3 4 3-4 3",
    "Event F1": "M4 13l5 5L21 6M8 6h-5v5m13 9h5v-5",
    "Throughput": "M3 17a10 10 0 1 1 18 0M12 15l5-7M6 14h1M9 9l-1-1",
    "Avg. latency": "M21 13a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 8v5l3 2M10 1h4",
}
STYLE = """
<style>
[data-testid=stMainBlockContainer] {max-width:1440px;padding:1.4rem 3.6% 4rem}
[data-testid=stHeader] {display:none}
[data-testid=stAppViewContainer],.stApp {background:#0b0f14}
[data-testid=stHtml], .stButton button,.stDownloadButton button {font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
.stButton button,.stDownloadButton button,[data-testid=stPopover] button {transition:background .18s,border-color .18s;border-radius:9px}
button[kind=primary] p {font-weight:700}
button[kind=primary],button[kind=primary] p,button[kind=primary] span {color:#07212b!important}
button[kind=secondary] {background:#141b23}
[data-baseweb=tab-list] {gap:2rem}
[data-baseweb=tab] p {font-weight:550}
[data-baseweb=tab] {padding-bottom:13px}
[data-baseweb=tab-panel] {padding-top:1.1rem}
.st-key-feed,.st-key-trend,.st-key-evaluation {background:#121820;border:1px solid #25303b;border-radius:15px;padding:16px}
.st-key-feed video,.st-key-feed [data-testid=stImage] img {border-radius:9px;display:block}
.vt-brand,.vt-heading,.vt-row,.vt-name,.vt-title,.vt-state {display:flex;align-items:center}
.vt-brand {gap:11px;font-size:24px;letter-spacing:-.8px;font-weight:700}
.vt-brand span {font-weight:450;color:#98a8ba;font-size:14px;letter-spacing:0;border-left:1px solid #37414c;padding-left:16px;margin-left:6px}
.vt-title {font-size:16px;font-weight:620;letter-spacing:-.15px;gap:9px}
.vt-row {justify-content:space-between;gap:6px}
.vt-muted,.vt-caption {font-size:13px;color:#a2b0c1}
.vt-caption {font-variant-numeric:tabular-nums}
.vt-state {width:max-content;gap:8px;font-size:12px;color:#56e5b5;font-weight:550}
.vt-state:before {content:"";width:7px;height:7px;border-radius:50%;background:#3ee0ad;box-shadow:0 0 0 4px #3ee0ad16}
.vt-stack {display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:14px}
.vt-card {background:#121820;border:1px solid #25303b;border-radius:14px;padding:17px 19px;color:#edf3fa}
.vt-heading {color:#aab9c9;font-size:14px;gap:9px;font-weight:500}
.vt-number {font-size:29px;line-height:1.2;letter-spacing:-.7px;font-weight:600;margin-top:8px;font-variant-numeric:tabular-nums}
.vt-number small {font-size:14px;letter-spacing:0;color:#9fafc1;font-weight:500}
.vt-dot {width:8px;height:8px;display:inline-block;border-radius:50%;flex:none}
.vt-distribution {display:flex;align-items:center;justify-content:space-evenly;gap:5%;padding:19px 0 5px}
.vt-counts {display:grid;grid-template-columns:1fr auto;gap:13px 12px;align-items:center;min-width:43%;font-size:14px}
.vt-name {gap:9px;white-space:nowrap}
.vt-counter {width:43%;max-width:142px;aspect-ratio:1;border-radius:50%;display:grid;place-items:center}
.vt-counter>div {border-radius:50%;background:#121820;width:83%;height:83%;display:grid;align-content:center;justify-items:center}
.vt-counter b {font-size:34px;letter-spacing:-1px;line-height:1.2}
.vt-log {display:grid;grid-template-columns:1fr auto auto;gap:0 16px;font-size:14px;padding-top:10px}
.vt-log>div {border-bottom:1px solid #242d38;padding:clamp(8px,calc(3vw - 29px),14px) 0}
.vt-log>div:nth-last-child(-n+3) {border-bottom:0;padding-bottom:0}
.vt-log>div:nth-child(-n+3) {font-size:12px;color:#91a2b7}
.vt-mono {font:13px ui-monospace,SFMono-Regular,Consolas,monospace;color:#b3c2d3;text-align:right}
.vt-empty {padding:24px 0;color:#a5b4c6;font-size:14px}
.vt-hero {font-size:clamp(25px,2.5vw,36px);font-weight:640;letter-spacing:-1px;line-height:1.15;margin:13px 0 16px}
.vt-tag {font-size:11px;color:#48dbec;text-transform:uppercase;font-weight:670;letter-spacing:1.5px}
.vt-copy {font-size:15px;line-height:1.6;color:#adbbcb}
@media(max-width:1100px) {
  .vt-brand span{display:none}.vt-card{padding:15px 12px}.vt-stack{gap:8px}
  .vt-distribution{gap:10px}.vt-log{gap:0 7px}.vt-counts{gap:9px}
}
@media(max-width:830px) {
  .vt-stack{grid-template-columns:repeat(3,minmax(0,1fr))}.vt-heading{font-size:13px}
  .vt-number{font-size:23px}.vt-distribution{flex-wrap:wrap}.vt-log{font-size:12px}
}
@media(max-width:620px) {
  .vt-stack{grid-template-columns:repeat(2,minmax(0,1fr))}.vt-stack>div:last-child{grid-column:span 2}
  .vt-card{padding:12px}.vt-log{font-size:14px}
  [data-baseweb=tab-list]{gap:1rem}
}
</style>
"""


def _symbol(svg: str) -> str:
    """Wrap static SVG artwork as an image for Streamlit's HTML renderer."""
    data = b64encode(svg.encode()).decode("ascii")
    return f'<img src="data:image/svg+xml;base64,{data}" alt="" style="flex:none">'


def icon(path: str) -> str:
    return _symbol(
        '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#5adced" '
        f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="{path}"/></svg>'
    )


def brand() -> None:
    mark = _symbol("""
      <svg xmlns="http://www.w3.org/2000/svg" width="39" height="39" viewBox="0 0 40 40" fill="none">
        <rect width="40" height="40" rx="11" fill="#44d9ea"/>
        <path d="M8 15V9h7m10 0h7v6M8 25v6h7m10 0h7v-6" stroke="#08191e" stroke-width="2.5" stroke-linejoin="round"/>
        <path d="M12 16l8-5 8 5v8l-8 5-8-5z" fill="#08191e"/>
        <circle cx="20" cy="20" r="4" fill="#44d9ea"/>
      </svg>""")
    st.html(f'<div class="vt-brand">{mark} VisionTrack<span>Conveyor inspection</span></div>')


def preview() -> None:
    left, right = st.columns([2.1, 1], vertical_alignment="center", gap="large")
    with left:
        image = Path("assets/preview.jpg")
        if image.exists():
            st.image(
                str(image),
                width="stretch",
                caption="Sample inspection  ·  Synthetic conveyor  ·  Model predictions",
            )
        else:
            st.html('<div class="vt-card vt-hero">No clip loaded</div>')
    with right:
        st.html("""
        <div class="vt-tag">Local inspection</div>
        <div class="vt-hero">Count parts as they cross the line.</div>
        <div class="vt-copy">Select <strong>Run demo</strong> or upload a short top-down clip of bright metal parts on a dark belt. Video stays on this machine.<br><br>
        Use <strong>Settings</strong> to switch to a challenging scene, move the line or change the counting direction.</div>
        """)


def stats(result: "Result") -> None:
    values = [
        (f"{sum(result.detections):,}", "", "Sum of per-frame detections, including repeat views"),
        (str(result.unique), "", "Confirmed IDs, including tracks that never crossed"),
        (
            "—" if result.event_f1 is None else f"{result.event_f1:.1%}",
            "",
            "Class and time matched crossings on synthetic clips only",
        ),
        (f"{result.processing_fps:.1f}", "FPS", "Detection, classification and tracking only"),
        (f"{result.latency_ms:.2f}", "ms", "Mean inference time per frame, excluding encoding"),
    ]
    cards = ""
    for (name, path), (value, unit, hint) in zip(METRICS.items(), values, strict=True):
        cards += f"""<div class="vt-card" title="{hint}">
            <div class="vt-heading">{icon(path)} {name}</div>
            <div class="vt-number">{value} <small>{unit}</small></div></div>"""
    st.html(f'<div class="vt-stack">{cards}</div>')


def part_name(label: str) -> str:
    return f'<div class="vt-name"><i class="vt-dot" style="background:{LABELS[label]}"></i>{escape(label)}</div>'


def results_panel(result: "Result") -> None:
    events = result.events
    counts = Counter(e.label for e in events)
    total = len(events)
    offset = 0
    stops = []
    caption = ""
    for label, color in LABELS.items():
        value = counts[label]
        end = offset + 100 * value / max(total, 1)
        if value:
            stops.append(f"{color} {offset}% {end}%")
        offset = end
        caption += part_name(label) + f'<b style="text-align:right">{value}</b>'
    gradient = f"conic-gradient({','.join(stops)})" if stops else "#293441"
    state = '<span class="vt-state">Complete</span>'
    st.html(f"""
    <div class="vt-card">
      <div class="vt-row"><div class="vt-title">Counted parts</div>{state}</div>
      <div class="vt-distribution">
        <div class="vt-counter" style="background:{gradient}">
        <div><b>{total}</b><span class="vt-muted">Total</span></div></div>
        <div class="vt-counts">{caption}</div>
      </div>
    </div>
    """)
    rows = ""
    for e in reversed(events[-5:]):
        rows += (
            part_name(e.label)
            + f'<div class="vt-mono">#{e.track_id:02d}</div><div class="vt-mono">{e.time_s:.2f} s</div>'
        )
    body = (
        f'<div class="vt-log"><div>Part</div><div>Track</div><div>Time</div>{rows}</div>'
        if rows
        else '<div class="vt-empty">No confirmed crossings. Check the line position and direction.</div>'
    )
    st.html(f"""
    <div class="vt-card">
        <div class="vt-row"><div class="vt-title">Latest crossings</div><span class="vt-muted">{min(5, total)} of {total}</span></div>
        {body}
    </div>""")


def line_chart(fig: go.Figure, *, height: int, y: str) -> None:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=12, l=58, b=30, r=24),
        font=dict(color="#ACBDCD", size=12),
        legend=dict(orientation="h", y=1.04, x=1, xanchor="right", yanchor="bottom"),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#17222c", font_color="#f4f6fc"),
    )
    fig.update_xaxes(gridcolor="#202a35", ticksuffix=" s", zeroline=False, automargin=True)
    maximum = max((max(series.y, default=0) for series in fig.data), default=0)
    fig.update_yaxes(
        gridcolor="#26323e",
        rangemode="tozero",
        tickformat="d",
        title=y,
        automargin=True,
        zeroline=False,
        dtick=1 if maximum <= 6 else None,
        range=[0, 1] if maximum == 0 else None,
    )
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, width="stretch")


def timeline(result: "Result") -> None:
    fig = go.Figure()
    for label, color in LABELS.items():
        times = sorted(e.time_s for e in result.events if e.label == label)
        fig.add_trace(
            go.Scatter(
                x=[0, *times, len(result.detections) / result.fps],
                y=[0, *range(1, len(times) + 1), len(times)],
                name=label,
                line=dict(color=color, width=2.5, shape="hv"),
                mode="lines+markers",
                marker_size=5,
                hovertemplate="%{y}<extra></extra>",
            )
        )
    line_chart(fig, height=245, y="Counted")


def analytics(result: "Result") -> None:
    st.subheader("Detection activity")
    st.caption(
        "Each observation is one detected part in one frame. A moving part can appear in multiple frames."
    )
    fig = go.Figure(
        go.Scatter(
            x=[i / result.fps for i in range(len(result.detections))],
            y=result.detections,
            line=dict(color="#43D9EC", width=2),
            mode="lines",
            fill="tozeroy",
            fillcolor="rgba(67,217,236,0.07)",
            hovertemplate="%{y} detections<extra></extra>",
        )
    )
    line_chart(fig, height=255, y="Detections")
    left, right = st.columns([1.2, 2], gap="large")
    with left:
        st.subheader("Class distribution")
        counts = Counter(e.label for e in result.events)
        fig = go.Figure(
            go.Bar(
                y=list(LABELS),
                x=[counts[k] for k in LABELS],
                orientation="h",
                marker_color=list(LABELS.values()),
                hovertemplate="%{y} · %{x} crossings<extra></extra>",
                textposition="auto",
                texttemplate="%{x}",
            )
        )
        fig.update_layout(
            height=220,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=0, l=70, b=30, r=18),
            font=dict(color="#d9e4ee"),
            bargap=0.45,
        )
        fig.update_yaxes(automargin=True, autorange="reversed", ticklabelstandoff=8)
        largest = max(counts.values(), default=0)
        fig.update_xaxes(
            gridcolor="#26323e",
            tickformat="d",
            zeroline=False,
            dtick=1 if largest <= 6 else None,
            range=[0, 1] if largest == 0 else None,
        )
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, width="stretch")
        if result.reference_count is not None:
            diff = abs(len(result.events) - result.reference_count)
            st.caption(
                f"Synthetic reference · {result.reference_count} crossings · Absolute count error {diff}"
            )
        else:
            st.caption("No reference events are available for uploaded clips.")
    with right:
        st.subheader("All crossings")
        if result.events:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Time (s)": round(e.time_s, 3),
                            "Frame": e.frame,
                            "Track ID": e.track_id,
                            "Class": e.label,
                            "Direction": e.direction.title(),
                        }
                        for e in result.events
                    ]
                ),
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("No crossings in this clip.")


def evaluation() -> None:
    report = Path("reports/metrics.json")
    if not report.exists():
        st.info("Generate the benchmark with `uv run python -m visiontrack.evaluate`.")
        return
    metrics = json.loads(report.read_text())
    test = metrics["classification"]
    training = metrics["training"]
    sizes = len(test["labels"])
    clip_count = sum(len(scenario["clips"]) for scenario in metrics["scenarios"].values())
    st.subheader("Held-out synthetic benchmark")
    st.caption(
        f"{clip_count} independent videos · {test['per_class'] * sizes} test crops · "
        f"Measured on {metrics['hardware']['cpu']}. These results do not estimate production accuracy."
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Classifier selection · validation crops**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Classifier": k,
                        "Accuracy": f"{v['accuracy']:.2%}",
                        "Macro F1": f"{v['macro_f1']:.2%}",
                    }
                    for k, v in training["validation"].items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"{training['train_per_class'] * sizes} train · {training['validation_per_class'] * sizes} "
            f"validation · Selected {training['selected']}"
        )
        st.markdown("**Independent test crops**")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy", f"{test['accuracy']:.2%}")
        c2.metric("Macro F1", f"{test['macro_f1']:.2%}")
        st.caption(
            f"Macro precision {test['macro_precision']:.2%} · Macro recall {test['macro_recall']:.2%}"
        )
    with right:
        st.markdown("**Confusion matrix · test crops**")
        heatmap = go.Figure(
            go.Heatmap(
                x=test["labels"],
                y=test["labels"],
                z=test["confusion_matrix"],
                texttemplate="%{z}",
                textfont_size=16,
                showscale=False,
                colorscale=[[0, "#172431"], [1, "#4cdae9"]],
                hovertemplate="True %{y} · Predicted %{x}<br>%{z} samples<extra></extra>",
            )
        )
        heatmap.update_layout(
            height=290,
            margin=dict(t=6, b=54, l=95, r=15),
            paper_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Predicted",
            yaxis_title="Actual",
            yaxis_autorange="reversed",
            font=dict(color="#D5E1EE"),
        )
        st.plotly_chart(heatmap, theme=None, config={"displayModeBar": False}, width="stretch")
    st.markdown("**End-to-end tracking and counting**")
    rows = []
    for scene, trackers in metrics["scenarios"].items():
        for tracker in ("baseline", "predictive"):
            values = trackers[tracker]
            rows.append(
                {
                    "Scenario": scene.title(),
                    "Tracker": tracker.title(),
                    "Precision": f"{values['precision']:.2%}",
                    "Recall": f"{values['recall']:.2%}",
                    "Event F1": f"{values['f1']:.2%}",
                    "Count MAE": round(values["mae"], 3),
                    "ID changes": values["id_switches"],
                    "FPS": round(values["processing_fps"], 1),
                    "ms/frame": round(values["latency_ms"], 2),
                }
            )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        f"One-to-one matching by class and direction within ±{metrics['video']['tolerance_s']:.2f} s. "
        "MAE is the mean absolute count difference per clip. FPS excludes video I/O."
    )
    st.download_button(
        "Download benchmark",
        report.read_bytes(),
        file_name="visiontrack-benchmark.json",
        mime="application/json",
        icon=":material/download:",
        on_click="ignore",
    )
