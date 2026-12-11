# Problems and resolutions

| Phase | Problem | Resolution or next step |
| --- | --- | --- |
| 1 | The shell defaults to Python 3.14. FFmpeg and FFprobe are absent from PATH. | Use the installed Python 3.12 and PyAV's bundled FFmpeg libraries. |
| 1 | The CommunityForensics dataset viewer returned errors, and the original DOCCI viewer requires an unsupported dataset script. | Use the OpenFake core viewer and select DOCCI rows from its held-out test split. |
| 1 | DeepAction has 100 action groups but gaps in its numeric folder IDs. | Read eligible IDs from the pinned file listing before assigning split groups. |
| 1 | At least one OpenFake asset exceeded 10 MiB. | Select from reserve candidates and keep the intended class counts. |
| 1 | A full encoder download returned bytes that failed the pinned SHA-256. | Use resumable HTTPS ranges. Verify every range's offset and size and verify the assembled SHA-256 before loading. |
| 1 | All 100 DeepAction camera files would require roughly 2.65 GB, and several exceed the demo size limit. | Stream three-second excerpts and apply the same sizing and encoding to both classes. Use 15 action groups for video validation and 30 for test. The still-trained classifier needs no video training split. |
| 2 | The first image fit skipped dozens of high-resolution sources because of the 20-megapixel application limit. This skewed the development class balance. | Prepare the same 1280-pixel JPEG baseline for both classes, retain all split memberships and refit. The initial fit is superseded and was never evaluated on the held-out data. |
| 3 | A variable-frame-rate fixture had a stream duration shorter than its final presentation timestamp. | Integrate the observed end timestamp into the reported duration and enforce the same clip limit. |
| 4 | The first offline smoke test blocked the loopback sockets Windows asyncio uses. Streamlit also resolved the test's relative app path from the tests directory. | Allow loopback while blocking external sockets. Resolve the app path from the project root. |
| 5 | The frozen still-trained baseline missed the recall target on stills and detected 0 of 30 held-out StableDiffusion clips. | Preserve the baseline. Fit a separate clip classifier using development assets and evaluate it on unused action groups. |
| 5 | A camera clip stream returned unexpected EOF during follow-up acquisition. | Retain completed excerpts and retry the stream with a fresh URL. Replace unavailable pairs with unused action groups from the predetermined reserve. |
| 6 | One repeated fixture encode emitted different container bytes while the standalone repeat diagnostic produced identical bytes. | Check decoded-frame agreement in CI, preserve the audited benchmark bytes in a local release snapshot, and continue checking exact manifest hashes. |
| 6 | The active model fell short of the 70% recall target for still images and videos. Recompression further reduced video recall. | Keep the frozen evaluation and label the demo experimental. A future iteration needs additional licensed video sources and a fresh holdout before changing the reported quality claims. |
| 6 | Execution policy blocked recursive cleanup of the temporary verification environment. | The Git-ignored `.venv-verify/` remains in the workspace. The demo uses `.venv/`. |
| Docker | Compose initially bound only IPv4 `127.0.0.1:8502`, causing `localhost:8501` links and IPv6 `::1` loopback lookups to fail or mismatch container logs. | Updated `compose.yaml` to bind both `127.0.0.1` and `[::1]` on `${MEDIA_ORIGIN_PORT:-8501}:8501`, and built and verified the container locally alongside the Linux CI smoke test. |
