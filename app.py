"""Streamlit entry point for the local portfolio demo."""

import json
from pathlib import Path

import streamlit as st

from media_origin.files import digest_file
from media_origin.media import MediaError
from media_origin.model import Detector, INCONCLUSIVE, STRONG

BUNDLE = Path(__file__).resolve().parent / "artifacts" / "model-bundle.json"


@st.cache_resource(show_spinner=False)
def load_detector(path: Path, version: str) -> Detector:
    """Cache the CPU encoder for this specific bundle digest."""
    return Detector(path)


def clear_report() -> None:
    st.session_state.pop("analysis", None)


def clear_media() -> None:
    clear_report()
    st.session_state["upload_key"] += 1


def show_report(result) -> None:
    report = result.report
    st.subheader("Analysis")
    if report["finding"] == INCONCLUSIVE:
        st.warning(report["finding"])
    else:
        st.info(report["finding"])
    if report["finding"] == STRONG:
        st.write("Seek independent evidence about how this file was made.")
    elif report["finding"] != INCONCLUSIVE:
        st.write("Use independent source verification to establish provenance.")
    st.caption(f'{report["width"]} × {report["height"]} px · Model {report["model_version"]}')
    for limitation in report["limitations"]:
        st.write(limitation)
    if result.previews:
        st.subheader(f'Sampled frames · {report["duration_seconds"]:.2f} s clip')
        columns = st.columns(4)
        for index, (frame, timestamp) in enumerate(
            zip(result.previews, report["sampled_timestamps_seconds"], strict=True)
        ):
            columns[index % 4].image(frame, caption=f"{timestamp:.2f} s", width="stretch")
    st.download_button(
        "Download JSON report",
        json.dumps(report, ensure_ascii=False, indent=2),
        file_name="media-origin-report.json",
        mime="application/json",
        on_click="ignore",
    )


def main() -> None:
    st.set_page_config(page_title="Media Origin")
    st.title("Media Origin")
    st.write("Check an image or short video for signs of AI generation. Analysis runs on this laptop.")
    if not BUNDLE.is_file():
        st.error("The detector bundle is missing. Complete the model setup in the README.")
        return
    st.session_state.setdefault("upload_key", 0)
    asset = st.file_uploader(
        "Choose an image or video",
        type=["jpeg", "jpg", "png", "mp4"],
        help="JPEG or PNG up to 10 MiB and 20 megapixels. H.264 MP4 up to 50 MiB, 30 seconds and 1080p.",
        key=f'media_{st.session_state["upload_key"]}',
        on_change=clear_report,
    )
    analyze_col, clear_col = st.columns([1, 2])
    if analyze_col.button("Analyze", type="primary", disabled=asset is None):
        clear_report()
        try:
            with st.spinner("Analyzing media on CPU…"):
                detector = load_detector(BUNDLE, digest_file(BUNDLE))
                st.session_state["analysis"] = detector.analyze(asset.getvalue())
        except (MediaError, ValueError, OSError) as error:
            st.error(str(error))
    clear_col.button("Clear media and result", on_click=clear_media, disabled=asset is None)
    if "analysis" in st.session_state:
        show_report(st.session_state["analysis"])


if __name__ == "__main__":
    main()
