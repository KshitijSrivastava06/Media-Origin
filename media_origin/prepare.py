"""Download a small, pinned research subset and write its dataset manifest."""

import argparse
import csv
import hashlib
import json
import random
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import zip_longest
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .dataset import Asset, COLUMNS, audit, asset_path, read_manifest
from .files import digest_file

HUB = "https://huggingface.co"
VIEWER = "https://datasets-server.huggingface.co/rows"
IMAGES = "ComplexDataLab/OpenFake"
IMAGE_REVISION = "d55c35d7425ae688a161c5026000352e0e91d331"
VIDEOS = "faridlab/deepaction_v1"
VIDEO_REVISION = "476932c3369424ca59dc1f8fb758cb3c13fe63fe"
ENCODER_REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"
ENCODER_SHA256 = "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299"
ENCODER_NAME = "clip-vit-b32-int8.onnx"
ENCODER_URL = f"{HUB}/Xenova/clip-vit-base-patch32/resolve/{ENCODER_REVISION}/onnx/vision_model_quantized.onnx"
ENCODER_BYTES = 89_117_001
ENCODER_CHUNK_BYTES = 2 * 1024**2
IMAGE_TARGETS = {"train": 60, "validation": 30, "test": 30}


class DownloadTooLarge(ValueError):
    """A source asset exceeds the selected byte cap."""


def fetch(url: str, max_bytes: int) -> bytes:
    request = Request(url, headers={"User-Agent": "MediaOriginStudentProject/0.1"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                length = response.headers.get("Content-Length")
                if length and int(length) > max_bytes:
                    raise DownloadTooLarge(f"Download exceeds {max_bytes} bytes")
                content = response.read(max_bytes + 1)
            if len(content) > max_bytes:
                raise DownloadTooLarge(f"Download exceeds {max_bytes} bytes")
            return content
        except (OSError, URLError) as error:
            permanent = isinstance(error, HTTPError) and 400 <= error.code < 500 and error.code != 429
            if permanent or attempt == 2:
                # Signed URLs are short lived and do not belong in logs or the manifest.
                detail = error.reason if isinstance(error, URLError) else type(error).__name__
                raise RuntimeError(f"Download failed for {url.split('?')[0]}: {detail}") from None
            time.sleep(2**attempt)
    raise AssertionError("Unreachable download retry state")


def viewer_url(split: str, offset: int, length: int) -> str:
    query = urlencode({"dataset": IMAGES, "config": "core", "split": split, "offset": offset, "length": length})
    return f"{VIEWER}?{query}"


def save_file(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def prepare_encoder(directory: Path) -> None:
    path = directory / ENCODER_NAME
    if path.exists() and digest_file(path) == ENCODER_SHA256:
        print(f"Verified {path}")
        return
    parts_directory = directory / "encoder-parts"
    parts_directory.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, ENCODER_BYTES, ENCODER_CHUNK_BYTES))

    def download_part(start: int) -> Path:
        end = min(start + ENCODER_CHUNK_BYTES, ENCODER_BYTES) - 1
        expected = end - start + 1
        part = parts_directory / f"{start:08d}.part"
        if part.is_file() and part.stat().st_size == expected:
            return part
        for attempt in range(3):
            # A unique URL prevents caches from substituting a different byte range.
            request = Request(
                f"{ENCODER_URL}?slice={start}-{end}-{attempt}",
                headers={"Range": f"bytes={start}-{end}", "User-Agent": "MediaOriginStudentProject/0.1"},
            )
            try:
                with urlopen(request, timeout=45) as response:
                    range_header = response.headers.get("Content-Range")
                    if response.status != 206 or range_header != f"bytes {start}-{end}/{ENCODER_BYTES}":
                        raise OSError(f"Unexpected Content-Range: {range_header}")
                    content = response.read(expected + 1)
                if len(content) != expected:
                    raise OSError(f"Expected {expected} bytes, got {len(content)}")
                save_file(part, content)
                print(f"Encoder bytes {start}-{end} ready", flush=True)
                return part
            except OSError as error:
                if attempt == 2:
                    raise RuntimeError(f"Encoder range {start}-{end} failed: {type(error).__name__}") from None
                time.sleep(2**attempt)
        raise AssertionError("Unreachable encoder retry state")

    with ThreadPoolExecutor(max_workers=8) as pool:
        parts = list(pool.map(download_part, starts))
    content = b"".join(part.read_bytes() for part in parts)
    actual = hashlib.sha256(content).hexdigest()
    if actual != ENCODER_SHA256:
        raise ValueError(
            f"Encoder checksum mismatch for {len(content)} bytes ({actual}). "
            "Remove artifacts/encoder-parts before retrying."
        )
    save_file(path, content)
    for part in parts:
        part.unlink()
    parts_directory.rmdir()
    print(f"Downloaded and verified {path}")


def image_candidates() -> Iterator[tuple[Asset, str]]:
    seen_groups = set()
    for split, desired in IMAGE_TARGETS.items():
        target = desired + 12
        counts = {"camera": 0, "generated": 0}
        camera_source = "docci" if split == "test" else "pexels"
        for offset in range(0, 5000, 60):
            if min(counts.values()) == target:
                break
            page = json.loads(fetch(viewer_url(split, offset, 60), 4 * 1024**2))
            for entry in page["rows"]:
                row = entry["row"]
                is_camera = row["label"] == "real" and row["model"].lower() == camera_source
                is_generated = row["label"] == "fake" and row["type"].lower() in {"base", "image"}
                if not (is_camera or is_generated):
                    continue
                label = "camera" if is_camera else "generated"
                if counts[label] >= target:
                    continue
                uri = row["image"]["src"]
                if f"/{IMAGE_REVISION}/" not in uri:
                    raise ValueError("OpenFake viewer revision changed. Review before changing the pin.")
                prompt = " ".join(row["prompt"].lower().split())
                group = "openfake:" + hashlib.sha256(prompt.encode()).hexdigest()
                if group in seen_groups:
                    continue
                seen_groups.add(group)
                counts[label] += 1
                index = entry["row_idx"]
                asset_id = row["row_id"]
                attribution = "Complex Data Lab"
                terms = "CC-BY-NC-4.0"
                if is_camera:
                    if camera_source == "docci":
                        attribution += "; DOCCI by Onoe et al., Google LLC"
                        terms += "; DOCCI CC-BY-4.0"
                    else:
                        attribution += "; Pexels contributors"
                        terms += "; Pexels License"
                yield Asset(
                    asset_id, "image", label, split, group, "" if is_camera else row["model"],
                    f"{IMAGES}@{IMAGE_REVISION}/core/{split}/{index}",
                    terms, attribution, viewer_url(split, index, 1), f"media/image/{asset_id}-standard.jpg", "",
                ), uri
        if min(counts.values()) < target:
            raise RuntimeError(f"Image subset incomplete for {split}: {counts}")


def video_candidates() -> Iterator[tuple[Asset, str]]:
    repo = json.loads(fetch(f"{HUB}/api/datasets/{VIDEOS}/revision/{VIDEO_REVISION}", 4 * 1024**2))
    paths = {item["rfilename"] for item in repo["siblings"]}
    prompts = sorted(int(path.split("/")[1]) for path in paths if path.startswith("Pexels/") and path.endswith("/a.mp4"))
    if len(prompts) != 100:
        raise ValueError("Expected 100 pinned DeepAction camera action groups")
    random.Random(42).shuffle(prompts)
    for index, prompt in enumerate(prompts[:45]):
        # The classifier is fit on stills, so clips need development and test splits only.
        split = "validation" if index < 15 else "test"
        generator = "StableDiffusion" if split == "test" else ("CogVideoX5B" if index % 2 else "BDAnimateDiffLightning")
        for asset, uri in video_pair(prompt, split, generator):
            relative = asset.source.partition(f"@{VIDEO_REVISION}/")[2]
            if relative not in paths:
                raise ValueError(f"Pinned video missing: {asset.source}")
            yield asset, uri


def video_pair(prompt: int, split: str, generator: str) -> Iterator[tuple[Asset, str]]:
    for folder in ("Pexels", generator):
        relative = f"{folder}/{prompt}/a.mp4"
        is_camera = folder == "Pexels"
        asset_id = f"deepaction-{prompt:02d}-{folder.lower()}"
        uri = f"{HUB}/datasets/{VIDEOS}/resolve/{VIDEO_REVISION}/{relative}"
        yield Asset(
            asset_id, "video", "camera" if is_camera else "generated", split,
            f"deepaction:{prompt}", "" if is_camera else folder,
            f"{VIDEOS}@{VIDEO_REVISION}/{relative}",
            "Pexels License" if is_camera else "CC-BY-4.0",
            "Bohacek and Farid; Pexels contributors" if is_camera else "Bohacek and Farid",
            uri, f"media/video/{asset_id}-excerpt.mp4", "",
        ), uri


def prepare_video_refit(baseline: Path, manifest: Path) -> None:
    if manifest.exists():
        prepare_dataset(manifest)
        return
    original = read_manifest(baseline)
    used_groups = {asset.group for asset in original if asset.modality == "video"}
    repo_url = f"{HUB}/api/datasets/{VIDEOS}/revision/{VIDEO_REVISION}"
    repo = json.loads(fetch(repo_url, 4 * 1024**2))
    available = sorted(
        int(item["rfilename"].split("/")[1])
        for item in repo["siblings"]
        if item["rfilename"].startswith("Pexels/") and item["rfilename"].endswith("/a.mp4")
    )
    prompts = [prompt for prompt in available if f"deepaction:{prompt}" not in used_groups]
    random.Random(43).shuffle(prompts)
    if len(prompts) < 50:
        raise ValueError("The video refit requires 50 unused action groups")
    assets = [asset for asset in original if asset.modality == "image"]
    assets.extend(replace(asset, split="train") for asset in original
                  if asset.modality == "video" and asset.split == "validation")

    def download(entry: tuple[Asset, str]) -> Asset | None:
        try:
            asset = download_asset(manifest.parent, entry)
        except RuntimeError as error:
            print(f"Unavailable: {error}", flush=True)
            return None
        print(f"Ready fresh video {asset.split} {asset.asset_id}", flush=True)
        return asset

    def pair_for(prompt: int, split: str, index: int) -> list[tuple[Asset, str]]:
        development = ("BDAnimateDiffLightning", "CogVideoX5B")
        generator = "StableDiffusion" if split == "test" else development[index % len(development)]
        return list(video_pair(prompt, split, generator))

    assignments = [
        (prompt, "train" if index < 10 else "validation" if index < 20 else "test")
        for index, prompt in enumerate(prompts[:50])
    ]
    entries = [entry for index, (prompt, split) in enumerate(assignments) for entry in pair_for(prompt, split, index)]
    reserves = iter(prompts[50:])
    with ThreadPoolExecutor(max_workers=12) as pool:
        acquired = list(pool.map(download, entries))
        for index, (prompt, split) in enumerate(assignments):
            pair = acquired[index * 2:index * 2 + 2]
            while None in pair:
                replacement = next(reserves, None)
                if replacement is None:
                    raise RuntimeError(f"Ran out of reserve action groups for {split} after {prompt}")
                print(f"Replace unavailable group {prompt} with {replacement} in {split}", flush=True)
                prompt = replacement
                pair = list(pool.map(download, pair_for(prompt, split, index)))
            assets.extend(pair)
    write_manifest(manifest, assets)
    print(audit(manifest))


def download_asset(root: Path, entry: tuple[Asset, str]) -> Asset:
    asset, uri = entry
    local = asset_path(root, asset)
    if local.exists() and (not asset.sha256 or digest_file(local) == asset.sha256):
        return replace(asset, sha256=digest_file(local))
    if asset.modality == "image":
        content = fetch_image(root, asset, uri)
    else:
        from av.error import FFmpegError
        from .benchmark_clip import normalized_excerpt

        for attempt in range(3):
            try:
                source = uri if attempt == 0 else f"{uri}?excerpt_retry={attempt}"
                content = normalized_excerpt(source)
                break
            except (OSError, FFmpegError) as error:
                if attempt == 2:
                    raise RuntimeError(f"{asset.asset_id}: streaming excerpt failed ({type(error).__name__})") from None
                time.sleep(2**attempt)
    digest = hashlib.sha256(content).hexdigest()
    if asset.sha256 and digest != asset.sha256:
        raise ValueError(f"{asset.asset_id}: downloaded checksum differs from manifest")
    save_file(local, content)
    return replace(asset, sha256=digest)


def fetch_image(root: Path, asset: Asset, uri: str) -> bytes:
    from PIL import Image, ImageOps

    # An earlier acquisition may have cached the source JPEG before normalization.
    source_cache = asset_path(root, replace(asset, path=f"media/image/{asset.asset_id}.jpg"))
    if source_cache.is_file():
        content = source_cache.read_bytes()
    else:
        if uri == asset.url:
            uri = json.loads(fetch(uri, 1024**2))["rows"][0]["row"]["image"]["src"]
            if f"/{IMAGE_REVISION}/" not in uri:
                raise ValueError("Image viewer revision differs from the frozen dataset")
        content = fetch(uri, 10 * 1024**2)
    if not asset.path.endswith("-standard.jpg"):
        return content
    output = BytesIO()
    with Image.open(BytesIO(content)) as source:
        source.draft("RGB", (1280, 1280))
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        image.save(output, format="JPEG", quality=92)
    return output.getvalue()


def write_manifest(manifest: Path, assets: list[Asset]) -> None:
    with NamedTemporaryFile(dir=manifest.parent, delete=False, mode="w", newline="", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        try:
            writer.writeheader()
            writer.writerows(vars(asset) for asset in assets)
            stream.close()
            audit(temporary)
            temporary.replace(manifest)
        finally:
            temporary.unlink(missing_ok=True)


def prepare_dataset(manifest: Path) -> None:
    frozen = manifest.exists()
    if frozen:
        entries = [(asset, asset.url) for asset in read_manifest(manifest)]
    else:
        entries = [entry for pair in zip_longest(image_candidates(), video_candidates()) for entry in pair if entry]

    def download(entry: tuple[Asset, str]) -> Asset | None:
        try:
            return download_asset(manifest.parent, entry)
        except (DownloadTooLarge, RuntimeError) as error:
            if frozen or entry[0].modality != "image":
                raise
            print(f"Skipped {entry[0].asset_id}: {error}", flush=True)
            return None

    counts = {}
    used_digests = set()
    with ThreadPoolExecutor(max_workers=8) as pool:
        assets = []
        for asset in pool.map(download, entries):
            if asset is None:
                continue
            key = asset.split, asset.label
            if not frozen and asset.sha256 in used_digests and asset.modality == "image":
                print(f"Skipped duplicate still {asset.asset_id}", flush=True)
                continue
            if not frozen and asset.modality == "image":
                if counts.get(key, 0) >= IMAGE_TARGETS[asset.split]:
                    continue
                counts[key] = counts.get(key, 0) + 1
            assets.append(asset)
            used_digests.add(asset.sha256)
            print(f"Ready {asset.modality} {asset.split} {asset.asset_id}", flush=True)
    if not frozen:
        expected = {
            (split, label): target
            for split, target in IMAGE_TARGETS.items()
            for label in ("camera", "generated")
        }
        if counts != expected:
            raise ValueError(f"Available stills did not fill all split quotas: {counts}")
        write_manifest(manifest, assets)
    print(audit(manifest))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("dataset", "encoder", "video-refit", "all"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.csv"))
    args = parser.parse_args()
    if args.component in ("encoder", "all"):
        prepare_encoder(Path("artifacts"))
    if args.component in ("dataset", "all"):
        prepare_dataset(args.manifest)
    if args.component == "video-refit":
        prepare_video_refit(args.manifest, args.manifest.with_name("video-refit.csv"))


if __name__ == "__main__":
    main()
