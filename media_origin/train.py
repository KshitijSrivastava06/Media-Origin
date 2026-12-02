"""Fit the image classifier and tune image and video policies on development data."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from .dataset import asset_path, audit, read_manifest
from .encoder import Encoder, PREPROCESSING_VERSION
from .files import digest_file, write_json
from .media import MediaError, decode, read_local
from .model import BUNDLE_SCHEMA, MIN_SIDE, POLICY_VERSION, clip_features, combine, disagree, score_features
from .prepare import ENCODER_NAME, ENCODER_REVISION, ENCODER_SHA256
from .tracking import experiment

SEED = 42
VERSION = "0.1.0"


def feature_rows(assets, data_root: Path, cache: Path, encoder: Encoder) -> list[tuple]:
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, asset in enumerate(assets, start=1):
        cached = cache / f"{asset.sha256}-{ENCODER_SHA256[:12]}-{PREPROCESSING_VERSION}.npz"
        if not cached.exists():
            try:
                media = decode(read_local(asset_path(data_root, asset)))
            except MediaError as error:
                print(f"Skipped development asset {asset.asset_id}: {error}")
                continue
            if media.modality != asset.modality:
                raise ValueError(f"{asset.asset_id}: decoded modality differs from the manifest")
            features = encoder.embed(media.frames)
            with NamedTemporaryFile(dir=cache, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    np.savez(stream, features=features, short_side=min(media.width, media.height))
                    stream.close()
                    temporary.replace(cached)
                finally:
                    temporary.unlink(missing_ok=True)
        with np.load(cached, allow_pickle=False) as data:
            rows.append((asset, data["features"], int(data["short_side"])))
        if index % 25 == 0 or index == len(assets):
            print(f"Prepared features for {index}/{len(assets)} assets ({len(rows)} usable)", flush=True)
    return rows


def choose_thresholds(scores: np.ndarray, labels: np.ndarray, excluded: np.ndarray) -> dict:
    if len(set(labels)) != 2:
        raise ValueError("Threshold tuning requires both validation classes")
    camera = labels == 0
    generated = ~camera
    best_rank, best_thresholds = None, None
    grid = np.arange(1, 20) / 20
    for low in grid:
        for high in grid[grid > low]:
            weak = (scores <= low) & ~excluded
            strong = (scores >= high) & ~excluded
            false_flags = strong[camera].mean()
            recall = strong[generated].mean()
            camera_coverage = (weak | strong)[camera].mean()
            generated_coverage = (weak | strong)[generated].mean()
            # Prioritize reducing excess false flags, then minimize recall and coverage shortfalls.
            rank = (
                max(0, false_flags - 0.10),
                max(0, 0.70 - recall) + max(0, 0.75 - camera_coverage) + max(0, 0.75 - generated_coverage),
                -(recall + weak[camera].mean()) / 2,
                float(high - low),
                float(high),
            )
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_thresholds = {"low": float(low), "high": float(high)}
    return best_thresholds


def validation_metrics(scores: np.ndarray, labels: np.ndarray, excluded: np.ndarray, thresholds: dict) -> dict:
    strong = (scores >= thresholds["high"]) & ~excluded
    weak = (scores <= thresholds["low"]) & ~excluded
    camera = labels == 0
    return {
        "validation_recall": float(strong[~camera].mean()),
        "validation_false_flags": float(strong[camera].mean()),
        "validation_camera_coverage": float((strong | weak)[camera].mean()),
        "validation_generated_coverage": float((strong | weak)[~camera].mean()),
    }


def fit_image(manifest: Path, directory: Path, encoder: Encoder) -> tuple[dict, dict]:
    assets = [asset for asset in read_manifest(manifest) if asset.modality == "image" and asset.split != "test"]
    rows = feature_rows(assets, manifest.parent, directory / "embeddings", encoder)
    training = [
        (features[0], asset.label == "generated")
        for asset, features, side in rows
        if asset.split == "train" and side >= MIN_SIDE
    ]
    if len({label for _, label in training}) != 2:
        raise ValueError("Training requires usable images from both classes")
    features, labels = zip(*training)
    estimator = LogisticRegression(C=1, solver="lbfgs", random_state=SEED, max_iter=1000)
    estimator.fit(np.stack(features), np.array(labels, dtype=int))
    classifier = {"weights": estimator.coef_[0].tolist(), "bias": float(estimator.intercept_[0])}
    validation = [
        (features, asset.label == "generated", side < MIN_SIDE)
        for asset, features, side in rows
        if asset.split == "validation"
    ]
    val_features, val_labels, excluded = zip(*validation)
    scores = score_features(np.concatenate(val_features), classifier)
    val_labels, excluded = np.array(val_labels), np.array(excluded)
    thresholds = choose_thresholds(scores, val_labels, excluded)
    metrics = validation_metrics(scores, val_labels, excluded, thresholds)
    metrics.update(training_samples=len(training), validation_samples=len(validation))
    bundle = {
        "schema": BUNDLE_SCHEMA,
        "version": VERSION,
        "policy": POLICY_VERSION,
        "encoder_revision": ENCODER_REVISION,
        "encoder_sha256": ENCODER_SHA256,
        "preprocessing": PREPROCESSING_VERSION,
        "dataset_sha256": digest_file(manifest),
        "training_seed": SEED,
        "training_source_sha256": {path.name: digest_file(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
        "classifier": classifier,
        "image_thresholds": thresholds,
    }
    return bundle, metrics


def fit_video(manifest: Path, directory: Path, encoder: Encoder, bundle: dict) -> tuple[dict, dict]:
    if bundle["dataset_sha256"] != digest_file(manifest):
        raise ValueError("Image model and video policy must reference the same dataset manifest")
    assets = [asset for asset in read_manifest(manifest) if asset.modality == "video" and asset.split == "validation"]
    rows = feature_rows(assets, manifest.parent, directory / "embeddings", encoder)
    labels = np.array([asset.label == "generated" for asset, _, _ in rows])
    if len(set(labels)) != 2:
        raise ValueError("Video validation requires both classes")
    frame_scores = [score_features(features, bundle["classifier"]) for _, features, _ in rows]
    candidate_scores = {
        method: np.array([combine(scores, method) for scores in frame_scores])
        for method in ("median", "mean")
    }
    metrics = {
        f"{method}_balanced_accuracy": balanced_accuracy_score(labels, scores >= 0.5)
        for method, scores in candidate_scores.items()
    }
    selected = max(candidate_scores, key=lambda method: metrics[f"{method}_balanced_accuracy"])
    exclusions = np.array([
        side < MIN_SIDE or disagree(scores, bundle["image_thresholds"])
        for (_, _, side), scores in zip(rows, frame_scores, strict=True)
    ])
    thresholds = choose_thresholds(candidate_scores[selected], labels, exclusions)
    metrics.update(validation_metrics(candidate_scores[selected], labels, exclusions, thresholds))
    metrics["validation_samples"] = len(rows)
    metrics["conflicting_or_low_quality_fraction"] = float(exclusions.mean())
    return {**bundle, "aggregation": selected, "video_thresholds": thresholds}, metrics


def fit_video_classifier(manifest: Path, directory: Path, encoder: Encoder, bundle: dict) -> tuple[dict, dict]:
    if bundle["dataset_sha256"] != digest_file(manifest):
        raise ValueError("Fit the image model against the video refit manifest first")
    assets = [asset for asset in read_manifest(manifest) if asset.modality == "video" and asset.split != "test"]
    rows = feature_rows(assets, manifest.parent, directory / "embeddings", encoder)
    train = [(asset, embeddings) for asset, embeddings, side in rows if asset.split == "train" and side >= MIN_SIDE]
    validation = [(asset, embeddings, side) for asset, embeddings, side in rows if asset.split == "validation"]
    train_labels = np.array([asset.label == "generated" for asset, _ in train])
    val_labels = np.array([asset.label == "generated" for asset, _, _ in validation])
    if len(set(train_labels)) != 2 or len(set(val_labels)) != 2:
        raise ValueError("The clip classifier requires both classes in train and validation")
    exclusions = np.array([
        side < MIN_SIDE or disagree(score_features(embeddings, bundle["classifier"]), bundle["image_thresholds"])
        for _, embeddings, side in validation
    ])
    best_rank, best = None, None
    metrics = {"training_samples": len(train), "validation_samples": len(validation)}
    for method in ("mean", "mean-and-motion"):
        x_train = np.stack([clip_features(embeddings, method) for _, embeddings in train])
        x_val = np.stack([clip_features(embeddings, method) for _, embeddings, _ in validation])
        for penalty in (1, 10):
            classifier = LogisticRegression(C=penalty, solver="lbfgs", random_state=SEED, max_iter=1000)
            classifier.fit(x_train, train_labels)
            head = {"weights": classifier.coef_[0].tolist(), "bias": float(classifier.intercept_[0])}
            scores = score_features(x_val, head)
            thresholds = choose_thresholds(scores, val_labels, exclusions)
            measured = validation_metrics(scores, val_labels, exclusions, thresholds)
            accuracy = balanced_accuracy_score(val_labels, scores >= 0.5)
            metrics[f"{method}_C{penalty}_balanced_accuracy"] = accuracy
            rank = (
                max(0, measured["validation_false_flags"] - 0.10),
                -measured["validation_recall"],
                -accuracy,
            )
            if best_rank is None or rank < best_rank:
                best_rank = rank
                best = (method, penalty, thresholds, head, measured)
    method, penalty, thresholds, head, measured = best
    metrics.update(measured)
    return {
        **bundle,
        "version": "0.2.0",
        "clip_feature_method": method,
        "clip_regularization_c": penalty,
        "video_classifier": head,
        "video_thresholds": thresholds,
    }, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modality", choices=("image", "video"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--clip-classifier", action="store_true", help="Fit a separate classifier on clips")
    args = parser.parse_args()
    if args.clip_classifier and args.modality != "video":
        parser.error("--clip-classifier applies to video training")
    audit(args.manifest)
    encoder = Encoder(args.artifacts / ENCODER_NAME)
    image_path = args.artifacts / "image-bundle.json"
    params = {
        "seed": SEED,
        "manifest_sha256": digest_file(args.manifest),
        "encoder_sha256": ENCODER_SHA256,
    }
    with experiment(f"train-{args.modality}", params) as run:
        if args.modality == "image":
            bundle, metrics = fit_image(args.manifest, args.artifacts, encoder)
            output = image_path
            run.log_params({"solver": "lbfgs", "C": 1, **bundle["image_thresholds"]})
        else:
            previous = json.loads(image_path.read_text(encoding="utf-8"))
            if args.clip_classifier:
                bundle, metrics = fit_video_classifier(args.manifest, args.artifacts, encoder, previous)
                run.log_params({"clip_features": bundle["clip_feature_method"], "C": bundle["clip_regularization_c"]})
            else:
                bundle, metrics = fit_video(args.manifest, args.artifacts, encoder, previous)
                run.log_param("aggregation", bundle["aggregation"])
            output = args.artifacts / "model-bundle.json"
            run.log_params(bundle["video_thresholds"])
        run.log_metrics(metrics)
        write_json(output, bundle)
        run.log_param("bundle_sha256", digest_file(output))
        run.log_artifact(str(output))
        print(f"Saved {output} ({digest_file(output)})")


if __name__ == "__main__":
    main()
