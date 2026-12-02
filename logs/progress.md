# Project progress

| Phase | Status | Evidence and resume point |
| --- | --- | --- |
| 1. Environment and data | Passed | The pinned encoder produced a 2 × 512 CPU embedding batch. The dataset audit verified 240 stills and 90 clips, including 30 test examples in each class for each modality. |
| 2. Image baseline | Passed | The standardized dataset provided all 180 development images. Both locked Python environments produced the same fitted bundle checksum. |
| 3. Video scoring | Baseline passed, follow-up in progress | All 30 baseline validation clips scored. The follow-up trains a clip-specific classifier because the still-trained video path missed the experimental recall target. |
| 4. Demo | Passed on baseline | Real image and video smoke tests passed in a clean environment with external Python sockets blocked. Run the same tests on the final bundle. |
| 5. Evaluation | Baseline frozen and evaluated | Baseline still recall was 16/30 and video recall was 0/30. The full report and a verified media snapshot are in `artifacts/releases/0.1.0/`. Prepare and freeze the follow-up before evaluating fresh clips. |
| 6. Release | In progress | Clean environment and CLI exports verified for the baseline. Repeat for the final model and tag the local release. |

## Work log

- Inspected `C:\projects`. It contained the two planning documents and a pre-existing npm cache. Python 3.14 is the shell default. The project targets Python 3.12. The machine has 16 logical processors and about 14 GB of RAM.
- Selected CPU ONNX Runtime with a pinned CLIP ViT-B/32 vision export to limit download size. Selected PyAV for bundled FFmpeg libraries because standalone FFmpeg and FFprobe were absent.
- Rewrote both specifications for the solo project and initialized the local Git repository. Created the locked Python environment and ran `pip check`.
- Checked the upstream terms and pinned the OpenFake and DeepAction revisions. Added dataset acquisition, checksums and split validation. `data/README.md` documents sources and limitations.
- Implemented manifest validation, media decoding, feature extraction and caching, fitting, local tracking, the browser and CLI interfaces, and frozen evaluation.
- After resolving the variable-frame-rate duration regression, ran 17 CPU fixture tests successfully. See `tests-app.log`. Ran an MLflow experiment creation and metric write smoke test. See `mlflow-check.log`.
- Replaced bulk clip downloads with matched streamed excerpts after checking the source sizes. Verified the excerpt bytes are reproducible in a fixture, and all 18 tests passed. See `tests-streaming.log`. `encoder.log` records the verified range download and `encoder-check.log` records a real ONNX CPU inference pass.
- Setup and acquisition outputs are kept in `setup.log`, `dataset-streamed.log` and `encoder.log`. Earlier attempts have separate logs with descriptive names. The fresh-environment setup uses `clean-setup.log`.
- The initial audit and first image fit are recorded in `dataset-audit.log` and `phase-2-image.log`. The refit uses standardized stills. See `still-normalization.log`, `dataset-final-audit.log` and `phase-2-refit.log`. Use the current manifest and keep the initial artifact only as experiment history.
- `phase-2-release.log` records matching bundle digests across both environments. `phase-3-release.log` and `phase-4-release-verified.log` record video tuning and the real-media demo. The baseline freeze, full metrics and snapshot checks are in `phase-5-freeze.log`, `phase-5-evaluation.log` and `phase-5-baseline-archive.log`.
- The video follow-up downloads fresh action groups. See `video-refit-data.log`. The original holdout remains excluded from the follow-up manifest.

## Resume checklist

1. From this directory, use `./.venv/Scripts/python.exe`. Run the setup commands in the README if the environment is missing.
2. Run `python -m media_origin.dataset`. If data or weights are missing, run `python -m media_origin.prepare dataset` or `python -m media_origin.prepare encoder`. Existing verified files are reused.
3. If `data/video-refit.csv` is missing, resume `python -m media_origin.prepare video-refit`. Fit with that manifest and `--artifacts artifacts/clip-head` for both training commands. Pass `--clip-classifier` to the video command. Copy the verified encoder into that artifact directory, freeze the bundle and evaluate it before promoting it.
