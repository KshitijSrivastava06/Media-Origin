"""Exercise the local Streamlit workflow without downloading model weights."""

import json

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

import app
from media_origin.model import Detector, STRONG
from test_media import image_bytes, video_bytes


def run_app():
    from app import main

    main()


class FixedEncoder:
    def embed(self, images):
        return np.ones((len(images), 1))


def test_upload_analyze_export_and_clear(tmp_path, monkeypatch):
    path = tmp_path / "bundle.json"
    path.write_text("{}", encoding="utf-8")
    detector = Detector.__new__(Detector)
    detector.bundle = {
        "classifier": {"weights": [3.0], "bias": 0.0},
        "image_thresholds": {"low": 0.25, "high": 0.75},
        "video_thresholds": {"low": 0.25, "high": 0.75},
        "aggregation": "median",
    }
    detector.version = "fixture"
    detector.encoder = FixedEncoder()
    monkeypatch.setattr(app, "BUNDLE", path)
    monkeypatch.setattr(app, "load_detector", lambda *_: detector)
    exports = []
    download_button = st.download_button

    def capture_export(label, data, **kwargs):
        exports.append(json.loads(data))
        return download_button(label, data, **kwargs)

    monkeypatch.setattr(st, "download_button", capture_export)
    demo = AppTest.from_function(run_app).run()
    demo.file_uploader[0].upload("sample.jpg", image_bytes(), "image/jpeg").run()
    demo.button[0].click().run()
    assert not demo.exception
    assert demo.info[0].value == STRONG
    assert exports[-1] == demo.session_state["analysis"].report
    assert exports[-1]["modality"] == "image"

    demo.file_uploader[0].upload("sample.mp4", video_bytes((0, 100, 200)), "video/mp4").run()
    assert "analysis" not in demo.session_state
    demo.button[0].click().run()
    assert not demo.exception
    assert exports[-1]["sampled_timestamps_seconds"]
    assert exports[-1] == demo.session_state["analysis"].report

    demo.button[1].click().run()
    assert "analysis" not in demo.session_state
    assert demo.file_uploader[0].value is None
