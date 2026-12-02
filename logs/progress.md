# Project progress

| Phase | Status | Evidence and resume point |
| --- | --- | --- |
| 1. Environment and data | In progress | Python setup and MLflow verified. The pinned encoder passed its checksum and produced a 2 × 512 CPU embedding batch. Resume the dataset download and verify the manifest before fitting. |
| 2. Image baseline | Implemented, training pending | Fit and rerun with `python -m media_origin.train image` after Phase 1. Compare the resulting bundle checksums. |
| 3. Video scoring | Implemented, tuning pending | Fixture tests cover ordinary, very short and variable-frame-rate clips. Run `python -m media_origin.train video` after Phase 2. |
| 4. Demo | Fixture tests passed | Streamlit and CLI share the detector. Smoke-test both actual modalities after training. |
| 5. Evaluation | Pending | Freeze the bundle and then evaluate the test split. |
| 6. Release | Pending | Verify from a fresh environment and record the reproducible release. |

## Work log

- Inspected `C:\projects`. It contained the two planning documents and a pre-existing npm cache. Python 3.14 is the shell default. The project targets Python 3.12. The machine has 16 logical processors and about 14 GB of RAM.
- Selected CPU ONNX Runtime with a pinned CLIP ViT-B/32 vision export to limit download size. Selected PyAV for bundled FFmpeg libraries because standalone FFmpeg and FFprobe were absent.
- Rewrote both specifications for the solo project and initialized the local Git repository. Created the locked Python environment and ran `pip check`.
- Checked the upstream terms and pinned the OpenFake and DeepAction revisions. Added dataset acquisition, checksums and split validation. `data/README.md` documents sources and limitations.
- Implemented manifest validation, media decoding, feature extraction and caching, fitting, local tracking, the browser and CLI interfaces, and frozen evaluation.
- After resolving the variable-frame-rate duration regression, ran 17 CPU fixture tests successfully. See `tests-app.log`. Ran an MLflow experiment creation and metric write smoke test. See `mlflow-check.log`.
- Replaced bulk clip downloads with matched streamed excerpts after checking the source sizes. Verified the excerpt bytes are reproducible in a fixture, and all 18 tests passed. See `tests-streaming.log`. `encoder.log` records the verified range download and `encoder-check.log` records a real ONNX CPU inference pass.
- Setup and acquisition outputs are kept in `setup.log`, `dataset-streamed.log` and `encoder.log`. Earlier attempts have separate logs with descriptive names. The fresh-environment setup uses `clean-setup.log`.

## Resume checklist

1. From this directory, use `./.venv/Scripts/python.exe`. Run the setup commands in the README if the environment is missing.
2. Check `logs/dataset-streamed.log` and `logs/encoder.log`. When no download command is still running, rerun `python -m media_origin.prepare dataset` and `python -m media_origin.prepare encoder` if necessary. Completed downloads and encoder ranges are reused.
3. Run `python -m media_origin.dataset`, then train the image and video stages in order. Run tests and check the actual app and CLI. Freeze the bundle before evaluation.
