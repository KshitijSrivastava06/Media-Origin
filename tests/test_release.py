"""Verify the locally trained release when the weights and dataset are present."""

import ipaddress
import json
import socket
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from media_origin.dataset import asset_path, read_manifest
from media_origin.files import digest_file
from media_origin.model import Detector
from media_origin.prepare import ENCODER_NAME, ENCODER_SHA256

MANIFEST = Path("data/manifest.csv")
BUNDLE = Path("artifacts/model-bundle.json")


@pytest.mark.skipif(not BUNDLE.exists(), reason="Train the local model to enable the release smoke test")
def test_real_media_inference_with_only_loopback_networking(monkeypatch):
    connect = socket.socket.connect

    def loopback_only(client, address):
        # Windows asyncio uses a loopback TCP socket to implement its local socket pair.
        if client.family in (socket.AF_INET, socket.AF_INET6):
            host = address[0]
            assert host == "localhost" or ipaddress.ip_address(host).is_loopback
        return connect(client, address)

    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    exports = []
    download_button = st.download_button

    def capture_export(label, data, **kwargs):
        exports.append(json.loads(data))
        return download_button(label, data, **kwargs)

    monkeypatch.setattr(st, "download_button", capture_export)
    assert digest_file(BUNDLE.parent / ENCODER_NAME) == ENCODER_SHA256
    assets = read_manifest(MANIFEST)
    detector = Detector(BUNDLE)
    demo = AppTest.from_file(Path("app.py").resolve(), default_timeout=35).run()

    for kind, mime in (("image", "image/jpeg"), ("video", "video/mp4")):
        asset = next(
            sample for sample in assets
            if sample.modality == kind and sample.label == "generated" and sample.split == "validation"
        )
        path = asset_path(MANIFEST.parent, asset)
        payload = path.read_bytes()
        demo.file_uploader[0].upload(path.name, payload, mime).run()
        demo.button[0].click().run()
        assert not demo.exception
        screen_report = demo.session_state["analysis"].report
        assert screen_report == exports[-1]
        local_report = detector.analyze(payload).report
        assert all(screen_report[key] == value for key, value in local_report.items() if key != "analyzed_at")
        if kind == "video":
            assert 1 <= len(screen_report["sampled_timestamps_seconds"]) <= 8
        print(f"{kind}: {asset.asset_id} -> {screen_report['finding']} ({screen_report['model_version']})")
        demo.button[1].click().run()
        assert "analysis" not in demo.session_state
        assert demo.file_uploader[0].value is None
