"""VisionTrack local Streamlit dashboard.

The model is shared, but uploaded data and inspection results live only in the
current Streamlit session. Widget reruns reuse the last completed inspection.
"""

import logging
from html import escape

import streamlit as st
from sklearn.pipeline import Pipeline

import dashboard as ui
from visiontrack.media import MAX_FRAMES
from visiontrack.pipeline import MAX_BYTES, Config, Result, VideoError, load_classifier, process

st.set_page_config(
    page_title="VisionTrack · Conveyor inspection",
    page_icon=":material/center_focus_strong:",
    layout="wide",
)
st.html(ui.STYLE)


@st.cache_resource(show_spinner=False)
def classifier() -> Pipeline:
    return load_classifier()


@st.dialog("Open a local clip")
def upload() -> None:
    st.write("Choose a top-down clip of bright parts moving on a dark belt.")
    st.caption(
        "MP4 or AVI · Constant frame rate · Up to 32 MiB, 1920 × 1080, 15 seconds "
        "and 360 frames. This local app processes your clip on this machine."
    )
    clip = st.file_uploader("Conveyor footage", type=["mp4", "avi"], label_visibility="collapsed")
    if st.button(
        "Analyze clip",
        type="primary",
        icon=":material/play_arrow:",
        disabled=clip is None,
        width="stretch",
    ):
        if not 0 < clip.size <= MAX_BYTES:
            st.error("Choose a nonempty file of up to 32 MiB.")
            return
        st.session_state.request = (clip.getvalue(), clip.name)
        st.rerun()


@st.dialog("Inspection settings")
def settings(cfg: Config) -> None:
    with st.form("configuration", border=False):
        challenging = st.segmented_control(
            "Demo scene",
            ["Clean", "Challenging"],
            default="Challenging" if cfg.challenging else "Clean",
            help="The challenging scene includes partial occlusion and harder lighting.",
            width="stretch",
        )
        line = st.slider("Counting line · % from left", 10, 90, int(round(cfg.line * 100)), step=1)
        direction = st.radio(
            "Count moving",
            ["Right", "Left"],
            index=int(cfg.direction == "left"),
            horizontal=True,
            help="The built-in conveyor moves to the right. Use Left for clips with reverse motion.",
        )
        with st.expander("Detection and tracking"):
            threshold = st.slider(
                "Brightness threshold",
                60,
                220,
                int(cfg.threshold),
                help="Lower values include darker components.",
            )
            area = st.slider("Minimum component area (px²)", 50, 1000, int(cfg.min_area), step=10)
            gate = st.slider(
                "Matching distance (px)",
                15,
                120,
                int(cfg.gate),
                help="Wider gates accept larger displacement between frames but can confuse nearby parts.",
            )
        st.write("Annotations")
        with st.container(horizontal=True):
            boxes = st.checkbox("Bounding boxes", value=cfg.show_boxes)
            labels = st.checkbox("IDs and classes", value=cfg.show_labels)
        if st.form_submit_button(
            "Apply and reprocess" if "source" in st.session_state else "Apply settings",
            type="primary",
            width="stretch",
        ):
            st.session_state.config = Config(
                seed=cfg.seed,
                challenging=challenging == "Challenging",
                line=line / 100,
                direction=direction.lower(),
                threshold=threshold,
                min_area=area,
                gate=gate,
                show_boxes=boxes,
                show_labels=labels,
            )
            if "source" in st.session_state:
                st.session_state.request = st.session_state.source
            st.rerun()


def reset() -> None:
    st.session_state.clear()


def toolbar(cfg: Config) -> None:
    brand, actions = st.columns([1, 1.55], vertical_alignment="center")
    with brand:
        ui.brand()
    with (
        actions,
        st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"),
    ):
        st.button(
            "Reset",
            icon=":material/restart_alt:",
            on_click=reset,
            help="Clear the current clip, results and settings",
        )
        if st.button("Settings", icon=":material/tune:"):
            settings(cfg)
        if st.button("Upload", icon=":material/upload:"):
            upload()
        if st.button("Run demo", type="primary", icon=":material/play_arrow:"):
            st.session_state.request = (None, "")


def inspect_clip(cfg: Config) -> None:
    data, filename = st.session_state.pop("request")
    progress = st.progress(0, text="Preparing the local classifier…")

    def update(fraction: float) -> None:
        ratio = max(0.0, min(1.0, float(fraction)))
        text = f"Inspecting conveyor · {ratio:.0%}"
        if data is not None:
            text = f"{round(MAX_FRAMES * ratio)} frames inspected · {MAX_FRAMES} frame limit"
        progress.progress(ratio, text=text if ratio < 1 else "Preparing playback…")

    try:
        result = process(classifier(), cfg, data=data, filename=filename, progress=update)
    except VideoError as exc:
        st.error(f"Unable to analyze this clip. {exc}")
        if "source" in st.session_state:
            st.caption("The previous inspection is still shown below.")
    except Exception:
        logging.exception("Inspection failed")
        st.error("Inspection failed. Check the local server log for details.")
    else:
        st.session_state.result = result
        st.session_state.source = (data, filename)
        # Reset navigation for a clip with a potentially different length.
        st.session_state.pop("frame_index", None)
        st.session_state.pop("view_mode", None)
    finally:
        progress.empty()


@st.fragment
def viewer() -> None:
    result = st.session_state.result
    cfg = result.config
    _, filename = st.session_state.source
    name = filename or ("Challenging demo" if cfg.challenging else "Clean demo")
    title, toggle = st.columns([1, 1.45], vertical_alignment="center")
    with title:
        st.html(
            f'<div class="vt-title">{ui.icon("M3 5h13v14H3zM16 10l5-3v10l-5-3")} Conveyor view</div>'
        )
    with toggle, st.container(horizontal=True, horizontal_alignment="right"):
        mode = st.segmented_control(
            "View mode",
            ["Playback", "Frames", "Compare"],
            default="Playback",
            label_visibility="collapsed",
            key="view_mode",
        )
    count = len(result.annotated)
    if mode in ("Playback", None) and result.video:
        st.video(result.video, format="video/mp4", loop=True)
    else:
        if not result.video:
            st.caption("Video encoding unavailable. Inspect individual frames below.")
        frame = st.slider("Frame", 0, count - 1, key="frame_index") if count > 1 else 0
        if mode == "Compare":
            before, after = st.columns(2)
            before.image(result.originals[frame], caption="Original", width="stretch")
            after.image(result.annotated[frame], caption="Processed", width="stretch")
        else:
            st.image(result.annotated[frame], width="stretch")
        st.caption(
            f"Frame {frame}  ·  {frame / result.fps:.3f} s  ·  {result.detections[frame]} detections"
        )
    arrow = "→" if cfg.direction == "right" else "←"
    st.html(f"""<div class="vt-row vt-caption">
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">{escape(name)} &nbsp; · &nbsp; {count} frames &nbsp; · &nbsp; {result.fps:g} FPS</span>
        <span style="color:#ffc568;white-space:nowrap">Line {cfg.line:.0%} &nbsp;{arrow}</span></div>""")


def overview(result: Result) -> None:
    ui.stats(result)
    view, panel = st.columns([2.25, 1], gap="medium")
    with view, st.container(key="feed"):
        viewer()
    with panel:
        ui.results_panel(result)
    with st.container(key="trend"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.html(
                f'<div class="vt-title">{ui.icon("M2 17l6-7 5 4 9-10")} Crossing timeline</div>'
            )
            st.download_button(
                "CSV",
                result.csv(),
                file_name="visiontrack-events.csv",
                mime="text/csv",
                icon=":material/download:",
                on_click="ignore",
            )
            st.download_button(
                "JSON",
                result.json(),
                file_name="visiontrack-events.json",
                mime="application/json",
                icon=":material/download:",
                on_click="ignore",
            )
            if result.video:
                st.download_button(
                    "MP4",
                    result.video,
                    file_name="visiontrack-annotated.mp4",
                    mime="video/mp4",
                    icon=":material/download:",
                    on_click="ignore",
                )
        ui.timeline(result)


def main() -> None:
    cfg = st.session_state.get("config", Config())
    toolbar(cfg)
    if "request" in st.session_state:
        inspect_clip(cfg)
    result = st.session_state.get("result")
    inspection, analytics, benchmark = st.tabs(["Inspection", "Analytics", "Model evaluation"])
    with inspection:
        if result is None:
            ui.preview()
        else:
            overview(result)
    with analytics:
        if result is None:
            st.info(
                "Run a demo or upload a clip to see detection activity and the full crossing log."
            )
        else:
            ui.analytics(result)
    with benchmark:
        ui.evaluation()


main()
