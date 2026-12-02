"""Decode bounded local media and sample video using presentation timestamps."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import av
from PIL import Image, ImageOps, UnidentifiedImageError

MIB = 1024**2
IMAGE_BYTES = 10 * MIB
VIDEO_BYTES = 50 * MIB
VIDEO_SECONDS = 30
VIDEO_FRAMES = 3600
SAMPLE_COUNT = 8


class MediaError(ValueError):
    """A media validation error the user can act on."""


@dataclass(frozen=True)
class Visual:
    modality: str
    width: int
    height: int
    frames: tuple[Image.Image, ...]
    duration: float | None = None
    timestamps: tuple[float, ...] = ()


def read_local(path: Path) -> bytes:
    with path.open("rb") as stream:
        payload = stream.read(VIDEO_BYTES + 1)
    if len(payload) > VIDEO_BYTES:
        raise MediaError("Select a file no larger than 50 MiB.")
    return payload


def decode(payload: bytes) -> Visual:
    if payload[:3] == b"\xff\xd8\xff" or payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return _image(payload)
    if payload[4:8] == b"ftyp" and payload[8:12] != b"qt  ":
        return _video(payload)
    raise MediaError("Choose a JPEG, PNG or H.264 MP4 file.")


def _image(payload: bytes) -> Visual:
    if len(payload) > IMAGE_BYTES:
        raise MediaError("Select an image no larger than 10 MiB.")
    try:
        with Image.open(BytesIO(payload), formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > 20_000_000:
                raise MediaError("Resize the image to at most 20 megapixels.")
            if getattr(image, "n_frames", 1) != 1:
                raise MediaError("Choose a still PNG or JPEG for image analysis.")
            rgb = ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError:
        raise MediaError("Resize the image to at most 20 megapixels.") from None
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise MediaError("The image could not be decoded. Try re-exporting it as JPEG or PNG.") from None
    return Visual("image", rgb.width, rgb.height, (rgb,))


def _check_video_size(width: int, height: int) -> None:
    if max(width, height) > 1920 or min(width, height) > 1080:
        raise MediaError("Resize the video to at most 1920 × 1080 pixels in either orientation.")


def _video(payload: bytes) -> Visual:
    if len(payload) > VIDEO_BYTES:
        raise MediaError("Select a video no larger than 50 MiB.")
    try:
        with av.open(BytesIO(payload), format="mp4") as container:
            if not container.streams.video:
                raise MediaError("The MP4 needs a video track.")
            stream = container.streams.video[0]
            if stream.codec_context.name != "h264":
                raise MediaError("Re-export the video as an H.264 MP4.")
            _check_video_size(stream.width, stream.height)
            if stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
            else:
                duration = (container.duration or 0) / av.time_base
            if not 0 < duration <= VIDEO_SECONDS:
                raise MediaError("Choose an MP4 with a readable duration of up to 30 seconds.")
            frames, timestamps, observed_end = _sample_frames(container, stream, duration)
            duration = max(duration, observed_end)
            if duration > VIDEO_SECONDS + 1e-6:
                raise MediaError("Trim the video to 30 seconds or less.")
    except av.error.FFmpegError:
        raise MediaError("The video could not be decoded. Try re-exporting it as an H.264 MP4.") from None
    return Visual("video", frames[0].width, frames[0].height, tuple(frames), duration, tuple(timestamps))


def _sample_frames(container, stream, duration: float) -> tuple[list, list[float], float]:
    targets = [duration * (index + 0.5) / SAMPLE_COUNT for index in range(SAMPLE_COUNT)]
    frames, timestamps = [], []
    first_time = None
    last = None
    target_index = 0
    for frame_index, frame in enumerate(container.decode(stream)):
        if frame_index >= VIDEO_FRAMES:
            raise MediaError("Re-export the clip at a lower frame rate (up to 3,600 frames total).")
        if frame.time is None:
            continue
        _check_video_size(frame.width, frame.height)
        if first_time is None:
            first_time = frame.time
        timestamp = frame.time - first_time
        if timestamp >= VIDEO_SECONDS:
            raise MediaError("Trim the video to 30 seconds or less.")
        if timestamp < 0 or (last is not None and timestamp <= last[0]):
            continue
        last = timestamp, frame
        if target_index < len(targets) and timestamp >= targets[target_index]:
            frames.append(_video_image(frame))
            timestamps.append(timestamp)
            # Several target times can fall between adjacent frames in a sparse clip.
            while target_index < len(targets) and timestamp >= targets[target_index]:
                target_index += 1
    if last is None:
        raise MediaError("The video has no decodable frames with timestamps.")
    if target_index < len(targets) and (not timestamps or last[0] > timestamps[-1]):
        frames.append(_video_image(last[1]))
        timestamps.append(last[0])
    timestamp, frame = last
    # Some variable-frame-rate MP4s report a track duration shorter than the last frame.
    interval = float(frame.duration * frame.time_base) if frame.duration and frame.time_base else 1e-6
    return frames, timestamps, timestamp + interval


def _video_image(frame) -> Image.Image:
    image = frame.to_image()
    rotation = frame.rotation % 360
    if rotation:
        image = image.rotate(rotation, expand=True)
    return image
