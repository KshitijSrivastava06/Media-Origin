"""Read and audit the selected dataset before any fitting or evaluation."""

import argparse
import csv
import re
from collections import Counter
from dataclasses import dataclass, fields
from pathlib import Path

from .files import digest_file

MODALITIES = ("image", "video")
LABELS = ("camera", "generated")
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Asset:
    asset_id: str
    modality: str
    label: str
    split: str
    group: str
    generator: str
    source: str
    license: str
    attribution: str
    url: str
    path: str
    sha256: str


COLUMNS = [field.name for field in fields(Asset)]


def asset_path(root: Path, asset: Asset) -> Path:
    path = (root / asset.path).resolve()
    if not path.is_relative_to((root / "media").resolve()):
        raise ValueError(f"{asset.asset_id}: asset path must be in data/media")
    return path


def read_manifest(path: Path) -> list[Asset]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"Expected manifest columns {', '.join(COLUMNS)}")
        assets = [Asset(**row) for row in reader]
    if not assets:
        raise ValueError("The dataset manifest is empty")
    return assets


def audit(path: Path, verify_media: bool = True) -> Counter:
    counts = Counter()
    seen_ids = set()
    split_by_group = {}
    split_by_digest = {}
    label_by_digest = {}
    for asset in read_manifest(path):
        if any(not value for key, value in vars(asset).items() if key != "generator"):
            raise ValueError(f"{asset.asset_id}: missing required metadata")
        if asset.asset_id in seen_ids:
            raise ValueError(f"Duplicate asset ID {asset.asset_id}")
        seen_ids.add(asset.asset_id)
        if asset.modality not in MODALITIES or asset.label not in LABELS or asset.split not in SPLITS:
            raise ValueError(f"{asset.asset_id}: invalid modality, label or split")
        if (asset.label == "generated") != bool(asset.generator):
            raise ValueError(f"{asset.asset_id}: generator required only for generated assets")
        if not re.fullmatch(r"[0-9a-f]{64}", asset.sha256):
            raise ValueError(f"{asset.asset_id}: invalid SHA-256")
        if split_by_group.setdefault(asset.group, asset.split) != asset.split:
            raise ValueError(f"Group crosses splits: {asset.group}")
        if split_by_digest.setdefault(asset.sha256, asset.split) != asset.split:
            raise ValueError(f"Duplicate content crosses splits: {asset.asset_id}")
        if label_by_digest.setdefault(asset.sha256, asset.label) != asset.label:
            raise ValueError(f"Conflicting labels for duplicate content: {asset.asset_id}")
        local_file = asset_path(path.parent, asset)
        if verify_media and digest_file(local_file) != asset.sha256:
            raise ValueError(f"Checksum mismatch: {asset.asset_id}")
        counts[asset.modality, asset.split, asset.label] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, default=Path("data/manifest.csv"))
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    for (modality, split, label), count in sorted(audit(args.manifest, not args.metadata_only).items()):
        print(f"{modality:5} {split:10} {label:9} {count}")


if __name__ == "__main__":
    main()
