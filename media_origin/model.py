"""Load a versioned classifier and turn scores into user-facing findings."""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .encoder import Encoder, PREPROCESSING_VERSION
from .files import digest_file
from .media import decode
from .prepare import ENCODER_NAME, ENCODER_SHA256

BUNDLE_SCHEMA = 1
POLICY_VERSION = "two-thresholds-v1"
MIN_SIDE = 128
STRONG = "Strong generation signal"
WEAK = "Weak generation signal"
INCONCLUSIVE = "Inconclusive"


@dataclass(frozen=True)
class Analysis:
    report: dict
    previews: tuple


def score_features(features: np.ndarray, classifier: dict) -> np.ndarray:
    logits = features @ np.asarray(classifier["weights"]) + classifier["bias"]
    return 1 / (1 + np.exp(-np.clip(logits, -700, 700)))


def combine(scores: np.ndarray, method: str) -> float:
    if method == "median":
        return float(np.median(scores))
    if method == "mean":
        return float(np.mean(scores))
    raise ValueError(f"Unknown video aggregation method: {method}")


def finding(score: float, thresholds: dict) -> str:
    if score >= thresholds["high"]:
        return STRONG
    if score <= thresholds["low"]:
        return WEAK
    return INCONCLUSIVE


def disagree(scores: np.ndarray, thresholds: dict) -> bool:
    return bool(scores.min() <= thresholds["low"] and scores.max() >= thresholds["high"])


def clip_features(embeddings: np.ndarray, method: str) -> np.ndarray:
    pooled = embeddings.mean(axis=0)
    if method == "mean":
        return pooled
    if method == "mean-and-motion":
        # Feature changes supplement the pooled appearance signal.
        motion = np.abs(np.diff(embeddings, axis=0)).mean(axis=0) if len(embeddings) > 1 else np.zeros_like(pooled)
        return np.concatenate((pooled, 4 * motion))
    raise ValueError(f"Unknown clip feature method: {method}")


def classify(
    modality: str, width: int, height: int, scores: np.ndarray, bundle: dict,
    clip_score: float | None = None,
) -> tuple[str, list[str]]:
    if min(width, height) < MIN_SIDE:
        return INCONCLUSIVE, [f"The shorter side is below {MIN_SIDE} pixels."]
    if modality == "video":
        if disagree(scores, bundle["image_thresholds"]):
            return INCONCLUSIVE, ["Sampled frames contain both strong and weak generation signals."]
        score = clip_score if clip_score is not None else combine(scores, bundle["aggregation"])
        label = finding(score, bundle["video_thresholds"])
    else:
        label = finding(float(scores[0]), bundle["image_thresholds"])
    limitations = ["The model score falls between the decision thresholds."] if label == INCONCLUSIVE else []
    return label, limitations


class Detector:
    def __init__(self, bundle_path: Path):
        self.bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        if (
            self.bundle.get("schema") != BUNDLE_SCHEMA
            or self.bundle.get("encoder_sha256") != ENCODER_SHA256
            or self.bundle.get("preprocessing") != PREPROCESSING_VERSION
            or self.bundle.get("policy") != POLICY_VERSION
        ):
            raise ValueError("The detector bundle is incompatible. Train the image model again.")
        self.version = f'{self.bundle["version"]}+{digest_file(bundle_path)[:12]}'
        self.encoder = Encoder(bundle_path.parent / ENCODER_NAME)

    def analyze(self, payload: bytes) -> Analysis:
        media = decode(payload)
        if media.modality == "video" and "video_thresholds" not in self.bundle:
            raise ValueError("Train the video policy and load the complete model bundle to analyze clips.")
        embeddings = self.encoder.embed(media.frames)
        scores = score_features(embeddings, self.bundle["classifier"])
        clip_score = None
        if media.modality == "video" and "video_classifier" in self.bundle:
            features = clip_features(embeddings, self.bundle["clip_feature_method"])
            clip_score = float(score_features(features, self.bundle["video_classifier"]))
        label, limitations = classify(media.modality, media.width, media.height, scores, self.bundle, clip_score)
        report = {
            "schema_version": 1,
            "analyzed_at": datetime.now(timezone.utc).isoformat(),
            "modality": media.modality,
            "width": media.width,
            "height": media.height,
            "finding": label,
            "limitations": limitations,
            "model_version": self.version,
            "policy_version": POLICY_VERSION,
        }
        previews = ()
        if media.modality == "video":
            report["duration_seconds"] = media.duration
            report["sampled_timestamps_seconds"] = list(media.timestamps)
            report["limitations"].append(
                "Video findings cover sampled frames. Short generated inserts can fall between samples."
            )
            previews = media.frames
        return Analysis(report, previews)
