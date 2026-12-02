"""Exercise the same decoding paths the app uses."""

from fractions import Fraction
from io import BytesIO

import av
import pytest
from PIL import Image, ImageChops, ImageStat

from media_origin.benchmark_clip import normalized_excerpt
from media_origin.dataset import Asset
from media_origin.media import MediaError, decode
from media_origin.prepare import fetch_image
from media_origin.recompress import recompress


def image_bytes(orientation: int = 1) -> bytes:
    buffer = BytesIO()
    image = Image.new("RGB", (192, 144), "navy")
    exif = image.getexif()
    exif[274] = orientation
    image.save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


def video_bytes(timestamps: tuple[int, ...], codec: str = "libx264") -> bytes:
    buffer = BytesIO()
    with av.open(buffer, "w", format="mp4") as target:
        stream = target.add_stream(codec, rate=10)
        stream.width, stream.height = 192, 144
        stream.pix_fmt = "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for index, timestamp in enumerate(timestamps):
            image = Image.new("RGB", (192, 144), (index % 255, 20, 30))
            frame = av.VideoFrame.from_image(image)
            frame.pts, frame.time_base = timestamp, Fraction(1, 1000)
            target.mux(stream.encode(frame))
        target.mux(stream.encode())
    return buffer.getvalue()


def test_exif_orientation_is_applied():
    media = decode(image_bytes(orientation=6))
    assert (media.width, media.height) == (144, 192)
    assert len(media.frames) == 1


def test_reject_animated_png():
    buffer = BytesIO()
    frames = [Image.new("RGB", (32, 32), color) for color in ("red", "blue")]
    frames[0].save(buffer, "PNG", save_all=True, append_images=frames[1:], duration=100)
    with pytest.raises(MediaError, match="still"):
        decode(buffer.getvalue())


@pytest.mark.parametrize("payload,message", [
    (b"unrecognized", "Choose"),
    (b"\xff\xd8\xffcorrupt", "decoded"),
    (b"\0\0\0\x18ftypisomcorrupt", "decoded"),
    (b"\xff\xd8\xff" + b"\0" * (10 * 1024**2), "10 MiB"),
    (b"\0\0\0\x18ftypisom" + b"\0" * (50 * 1024**2), "50 MiB"),
])
def test_actionable_validation_errors(payload, message):
    with pytest.raises(MediaError, match=message):
        decode(payload)


@pytest.mark.parametrize("timestamps", [(0,), (0, 100, 400, 700, 810, 1500), tuple(range(0, 2000, 100))])
def test_timestamp_sampling_and_recompression(timestamps):
    payload = video_bytes(timestamps)
    media = decode(payload)
    assert media.modality == "video"
    assert 1 <= len(media.frames) <= 8
    assert tuple(sorted(set(media.timestamps))) == media.timestamps
    assert all(0 <= timestamp < media.duration for timestamp in media.timestamps)
    assert all(round(timestamp * 1000) in timestamps for timestamp in media.timestamps)
    variant = decode(recompress(payload, "video"))
    assert variant.duration == pytest.approx(media.duration, abs=0.12)


def test_reject_non_h264_mp4():
    with pytest.raises(MediaError, match="H.264"):
        decode(video_bytes((0, 100, 200), codec="mpeg4"))


def test_benchmark_excerpt_is_reproducible(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(video_bytes(tuple(range(0, 4000, 100))))
    first = decode(normalized_excerpt(str(source)))
    second = decode(normalized_excerpt(str(source)))
    assert first.duration == second.duration == pytest.approx(3)
    assert first.timestamps == second.timestamps
    for before, after in zip(first.frames, second.frames, strict=True):
        difference = ImageStat.Stat(ImageChops.difference(before, after)).mean
        assert max(difference) <= 2


def test_high_resolution_benchmark_image_is_prepared_for_the_same_decoder(tmp_path):
    folder = tmp_path / "media/image"
    folder.mkdir(parents=True)
    source = folder / "sample.jpg"
    Image.new("RGB", (6000, 4000), "navy").save(source, "JPEG")
    with pytest.raises(MediaError, match="20 megapixels"):
        decode(source.read_bytes())
    asset = Asset(
        "sample", "image", "camera", "train", "group", "", "source", "license", "creator",
        "url", "media/image/sample-standard.jpg", "",
    )
    prepared = decode(fetch_image(tmp_path, asset, asset.url))
    assert max(prepared.width, prepared.height) == 1280
