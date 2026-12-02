"""Test split integrity, preprocessing, decision rules and report metrics."""

import csv
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from media_origin.dataset import COLUMNS, Asset, audit
from media_origin.encoder import preprocess
from media_origin.evaluate import summarize
from media_origin.model import INCONCLUSIVE, STRONG, WEAK, classify, clip_features, combine
from media_origin.train import choose_thresholds


def test_split_audit_catches_group_and_content_leakage(tmp_path):
    first = Asset("a", "image", "camera", "train", "shared", "", "source", "license", "creator", "url", "media/a.jpg", "a" * 64)
    second = replace(first, asset_id="b", split="test", path="media/b.jpg")
    manifest = tmp_path / "manifest.csv"

    def write(rows):
        with manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(vars(row) for row in rows)

    write([first, second])
    with pytest.raises(ValueError, match="Group crosses splits"):
        audit(manifest, verify_media=False)
    write([first, replace(second, group="independent")])
    with pytest.raises(ValueError, match="Duplicate content crosses splits"):
        audit(manifest, verify_media=False)


def test_extreme_aspect_ratio_stays_bounded():
    pixels = preprocess(Image.new("RGB", (1, 100_000)))
    assert pixels.shape == (3, 224, 224)
    assert pixels.dtype == np.float32
    assert np.isfinite(pixels).all()


def test_conflicting_video_samples_and_low_resolution_abstain():
    bundle = {
        "image_thresholds": {"low": 0.3, "high": 0.7},
        "video_thresholds": {"low": 0.25, "high": 0.8},
        "aggregation": "median",
    }
    assert classify("video", 256, 256, np.array([0.1, 0.3, 0.9]), bundle)[0] == INCONCLUSIVE
    assert classify("video", 256, 256, np.array([0.8, 0.9]), bundle)[0] == STRONG
    assert classify("image", 80, 100, np.array([0.99]), bundle)[0] == INCONCLUSIVE
    assert classify("image", 256, 256, np.array([0.1]), bundle)[0] == WEAK
    assert combine(np.array([0.1, 0.2, 0.9]), "median") == pytest.approx(0.2)


def test_clip_classifier_uses_temporal_feature_changes_and_keeps_disagreement_policy():
    embeddings = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    feature = clip_features(embeddings, "mean-and-motion")
    assert np.array_equal(feature, np.array([0.5, 0.5, 2.0, 2.0]))
    assert np.array_equal(clip_features(embeddings[:1], "mean-and-motion")[2:], np.zeros(2))
    bundle = {"image_thresholds": {"low": 0.3, "high": 0.7}, "video_thresholds": {"low": 0.2, "high": 0.8}}
    assert classify("video", 256, 256, np.array([0.4, 0.5]), bundle, clip_score=0.9)[0] == STRONG
    assert classify("video", 256, 256, np.array([0.2, 0.9]), bundle, clip_score=0.9)[0] == INCONCLUSIVE


def test_thresholds_are_deterministic():
    scores = np.array([0.10, 0.15, 0.85, 0.90])
    labels = np.array([0, 0, 1, 1])
    excluded = np.array([False, False, False, False])
    first = choose_thresholds(scores, labels, excluded)
    assert first == choose_thresholds(scores, labels, excluded)
    assert 0.15 <= first["low"] < first["high"] <= 0.85


def test_failures_and_abstentions_stay_in_metric_denominators():
    outcomes = [
        {"label": label, "finding": finding, "seconds": 1}
        for label, finding in [("camera", None), ("camera", WEAK), ("generated", STRONG), ("generated", INCONCLUSIVE)]
    ]
    metrics = summarize(outcomes)["metrics"]
    assert metrics["recall"]["rate"] == 0.5
    assert metrics["recall"]["status"] == "miss"
    assert metrics["camera_coverage"]["rate"] == 0.5
    assert metrics["failure"]["rate"] == 0.25
