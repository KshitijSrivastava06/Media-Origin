"""Freeze and evaluate the local model on independent test originals."""

import argparse
import json
import os
import platform
import time
from math import sqrt
from pathlib import Path

import av
import numpy as np

from .dataset import LABELS, MODALITIES, asset_path, audit, read_manifest
from .files import digest_file, write_json
from .media import MediaError, read_local
from .model import INCONCLUSIVE, STRONG, WEAK, Detector
from .recompress import recompress
from .tracking import experiment

TARGETS = {"recall": 0.70, "false_flags": 0.10, "camera_coverage": 0.75, "generated_coverage": 0.75}


def rate(numerator: int, denominator: int) -> dict:
    if denominator == 0:
        return {"count": numerator, "total": denominator, "rate": None, "wilson_95": None}
    probability = numerator / denominator
    z = 1.959963984540054
    divisor = 1 + z**2 / denominator
    center = (probability + z**2 / (2 * denominator)) / divisor
    radius = z * sqrt((probability * (1 - probability) + z**2 / (4 * denominator)) / denominator) / divisor
    return {
        "count": numerator,
        "total": denominator,
        "rate": probability,
        "wilson_95": [max(0, center - radius), min(1, center + radius)],
    }


def summarize(rows: list[dict]) -> dict:
    by_label = {label: [row for row in rows if row["label"] == label] for label in LABELS}
    metrics = {
        "recall": rate(sum(row["finding"] == STRONG for row in by_label["generated"]), len(by_label["generated"])),
        "false_flags": rate(sum(row["finding"] == STRONG for row in by_label["camera"]), len(by_label["camera"])),
        "failure": rate(sum(row["finding"] is None for row in rows), len(rows)),
        "inconclusive": rate(sum(row["finding"] == INCONCLUSIVE for row in rows), len(rows)),
    }
    for label, examples in by_label.items():
        metrics[f"{label}_coverage"] = rate(sum(row["finding"] in {STRONG, WEAK} for row in examples), len(examples))
    for name, target in TARGETS.items():
        value = metrics[name]["rate"]
        meets = value is not None and (value <= target if name == "false_flags" else value >= target)
        metrics[name].update(target=target, status="pass" if meets else "miss")
    successful = [row["seconds"] for row in rows if row["finding"] is not None]
    return {
        "metrics": metrics,
        "runtime_seconds": {
            "successful_samples": len(successful),
            "median": float(np.median(successful)) if successful else None,
            "p95": float(np.percentile(successful, 95)) if successful else None,
        },
    }


def evaluate_asset(detector: Detector, asset, root: Path) -> tuple[dict, dict]:
    base = {"asset_id": asset.asset_id, "label": asset.label, "generator": asset.generator}
    original, transformed = base.copy(), base.copy()
    try:
        payload = read_local(asset_path(root, asset))
        start = time.perf_counter()
        result = detector.analyze(payload).report
        if result["modality"] != asset.modality:
            raise MediaError("Decoded modality differs from the manifest")
        original.update(finding=result["finding"], seconds=time.perf_counter() - start)
    except (MediaError, OSError) as error:
        original.update(finding=None, error=str(error))
        transformed.update(finding=None, error="Original media could not be analyzed")
        return original, transformed
    try:
        variant = recompress(payload, asset.modality)
        start = time.perf_counter()
        report = detector.analyze(variant).report
        transformed.update(finding=report["finding"], seconds=time.perf_counter() - start)
    except (MediaError, OSError, av.error.FFmpegError) as error:
        transformed.update(finding=None, error=str(error))
    return original, transformed


def evaluate(detector: Detector, manifest: Path) -> dict:
    assets = read_manifest(manifest)
    summaries = {}
    for modality in MODALITIES:
        selected = [asset for asset in assets if asset.modality == modality and asset.split == "test"]
        development_families = {
            asset.generator for asset in assets if asset.modality == modality and asset.split != "test" and asset.generator
        }
        originals, variants = [], []
        for index, asset in enumerate(selected, start=1):
            original, variant = evaluate_asset(detector, asset, manifest.parent)
            originals.append(original)
            variants.append(variant)
            outcome = original["finding"] or original["error"]
            print(f"{modality} {index}/{len(selected)} {asset.asset_id}: {outcome}", flush=True)
        test_families = {asset.generator for asset in selected if asset.generator}
        summaries[modality] = {
            "originals": summarize(originals),
            "recompressed": summarize(variants),
            "paired_finding_changes": sum(
                left["finding"] != right["finding"] for left, right in zip(originals, variants, strict=True)
            ),
            "development_generators": sorted(development_families),
            "test_generators": sorted(test_families),
            "test_only_generator_names": sorted(test_families - development_families),
            "original_outcomes": originals,
            "recompressed_outcomes": variants,
        }
    return {
        "model_version": detector.version,
        "manifest_sha256": digest_file(manifest),
        "host": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "logical_processors": os.cpu_count(),
            "python": platform.python_version(),
        },
        "modalities": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    bundle = args.artifacts / "model-bundle.json"
    freeze_path = args.artifacts / "frozen.json"
    release = {"bundle_sha256": digest_file(bundle), "manifest_sha256": digest_file(args.manifest)}
    if args.action == "freeze":
        if freeze_path.exists() and json.loads(freeze_path.read_text(encoding="utf-8")) != release:
            parser.exit(1, "Use a new artifact directory for a different evaluation freeze.\n")
        write_json(freeze_path, release)
        print(f"Frozen {release['bundle_sha256']}")
        return
    if release != json.loads(freeze_path.read_text(encoding="utf-8")):
        parser.exit(1, "The current model or manifest differs from the evaluation freeze.\n")
    audit(args.manifest)
    detector = Detector(bundle)
    if detector.bundle["dataset_sha256"] != release["manifest_sha256"]:
        parser.exit(1, "The bundle and evaluation manifest refer to different data.\n")
    with experiment("evaluate-frozen", release) as run:
        report = evaluate(detector, args.manifest)
        path = args.artifacts / "evaluation.json"
        write_json(path, report)
        run.log_artifact(str(path))
        for modality, summary in report["modalities"].items():
            for cohort in ("originals", "recompressed"):
                for name, outcome in summary[cohort]["metrics"].items():
                    if outcome["rate"] is not None:
                        run.log_metric(f"{modality}_{cohort}_{name}", outcome["rate"])
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
