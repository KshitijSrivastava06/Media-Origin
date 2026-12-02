"""Apply matched, lossy transformations to both classes for evaluation."""

from fractions import Fraction
from io import BytesIO

import av

from .media import decode


def recompress(payload: bytes, modality: str) -> bytes:
    output = BytesIO()
    if modality == "image":
        (image,) = decode(payload).frames
        image.thumbnail((768, 768))
        image.save(output, format="JPEG", quality=35)
    else:
        _recompress_video(payload, output)
    return output.getvalue()


def _recompress_video(payload: bytes, output: BytesIO) -> None:
    with av.open(BytesIO(payload)) as source, av.open(output, "w", format="mp4") as target:
        stream = source.streams.video[0]
        encoder = target.add_stream("libx264", rate=stream.average_rate or 24)
        scale = min(1, 480 / max(stream.width, stream.height))
        encoder.width = max(2, int(stream.width * scale) // 2 * 2)
        encoder.height = max(2, int(stream.height * scale) // 2 * 2)
        encoder.pix_fmt = "yuv420p"
        encoder.options = {"crf": "35", "preset": "veryfast"}
        time_base = Fraction(1, 1000)
        encoder.codec_context.time_base = time_base
        first_time, last_pts = None, -1
        for frame in source.decode(stream):
            if frame.time is None:
                continue
            if first_time is None:
                first_time = frame.time
            pts = round((frame.time - first_time) / time_base)
            if pts <= last_pts:
                continue
            last_pts = pts
            frame = frame.reformat(width=encoder.width, height=encoder.height, format=encoder.pix_fmt)
            frame.pts = pts
            frame.time_base = time_base
            target.mux(encoder.encode(frame))
        target.mux(encoder.encode())
