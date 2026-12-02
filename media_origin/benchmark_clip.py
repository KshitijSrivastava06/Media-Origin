"""Create small, uniformly encoded clips from licensed benchmark sources."""

from io import BytesIO

import av

EXCERPT_SECONDS = 3
EXCERPT_FPS = 8
EXCERPT_LONG_EDGE = 480


def normalized_excerpt(url: str) -> bytes:
    output = BytesIO()
    with av.open(url, timeout=(20, 40)) as source, av.open(output, "w", format="mp4") as target:
        stream = source.streams.video[0]
        encoder = target.add_stream("libx264", rate=EXCERPT_FPS)
        encoder.pix_fmt = "yuv420p"
        encoder.codec_context.thread_count = 1
        encoder.options = {"crf": "23", "preset": "veryfast"}
        first_time = None
        next_position = 0
        for frame in source.decode(stream):
            if frame.time is None:
                continue
            if first_time is None:
                first_time = frame.time
            elapsed = frame.time - first_time
            if elapsed >= EXCERPT_SECONDS or next_position >= EXCERPT_SECONDS * EXCERPT_FPS:
                break
            if elapsed + 1e-6 < next_position / EXCERPT_FPS:
                continue
            scale = min(1, EXCERPT_LONG_EDGE / max(frame.width, frame.height))
            width = max(2, int(frame.width * scale) // 2 * 2)
            height = max(2, int(frame.height * scale) // 2 * 2)
            image = frame.reformat(width=width, height=height, format="rgb24").to_image()
            if frame.rotation:
                image = image.rotate(frame.rotation, expand=True)
            if next_position == 0:
                encoder.width, encoder.height = image.size
            # A sparse source frame can be the first decoded frame at several sample times.
            slots = min(int(elapsed * EXCERPT_FPS + 1e-6) + 1, EXCERPT_SECONDS * EXCERPT_FPS)
            while next_position < slots:
                selected = av.VideoFrame.from_image(image)
                selected.pts = next_position
                target.mux(encoder.encode(selected))
                next_position += 1
        if not next_position:
            raise ValueError("Video source has no frames with presentation timestamps")
        target.mux(encoder.encode())
    return output.getvalue()
