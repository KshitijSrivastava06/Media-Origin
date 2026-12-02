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
