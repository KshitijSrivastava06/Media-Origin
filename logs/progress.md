# Project progress

| Phase | Status | Evidence and resume point |
| --- | --- | --- |
| 1. Environment and data | Passed | The pinned encoder produced a 2 × 512 CPU embedding batch. Audited the initial 330-asset manifest and the follow-up 370-asset manifest. Both include 30 test originals per class per modality. |
| 2. Image baseline | Passed | The standardized dataset provided all 180 development images. Both locked Python environments produced the same fitted bundle checksum. |
| 3. Video scoring | Passed | The baseline tuned on 30 clips. The follow-up trained on 50 clips, selected the policy on 20 validation clips and reproduced the fitted bundle checksum in both environments. |
| 4. Demo | Passed | Real image and video uploads, matching exports and clear behavior passed with external Python sockets blocked in a clean environment. |
| 5. Evaluation | Passed reproducibility criteria | Frozen evaluation reports are available for both releases. Active recall was 16/30 for stills and 20/30 for clips. Both missed the 70% experimental target. |
| 6. Release | Passed | The active 0.2.0 bundle and 370-asset snapshot were verified. All 21 tests passed in a clean environment and the CLI produced both demo reports. |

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
- Captured the follow-up download problem and successful retry in `video-refit-data.log` and `video-refit-resume.log`. `video-refit-audit.log` verifies disjoint test actions and the unchanged still cohort.
- Fit, repeated, froze and evaluated the clip classifier. See `video-refit-fit.log`, `video-refit-repeat.log`, `video-refit-freeze.log` and `video-refit-evaluation.log`. The frozen baseline was also scored on the same fresh clips. See `video-refit-baseline-comparison.log`.
- Verified both local archives, activated 0.2.0, and ran dependency, fixture and real-media tests from the clean environment. See `phase-6-package.log`, `phase-6-release-tests.log`, `phase-6-release-cli-image.log` and `phase-6-release-cli-video.log`.
- Checked the documented Streamlit launch on the loopback interface and verified both manifest checks used by CI. See `phase-6-http-smoke.log` and `phase-6-ci-audits.log`. Local Git release details are in `phase-6-git.log`.

## Resume checklist

1. From this directory, launch the active demo with `./.venv/Scripts/python.exe -m streamlit run app.py`. Run setup from the README if the environment is missing.
2. Audit the active dataset with `python -m media_origin.dataset data/video-refit.csv`. If assets are missing, restore them from `artifacts/releases/0.2.0/benchmark-media.zip` or run the README's preparation command.
3. Review `artifacts/evaluation.json` and `MODEL_CARD.md` before the next experiment. Keep the existing releases and use a new artifact directory for training. Future detection claims require a fresh holdout.

## Docker packaging

- Added a non-root Linux CPU inference image, a narrow build context and read-only model mounts. Compose publishes to `127.0.0.1:8501` and `[::1]:8501` (matching Streamlit's internal port, with `$env:MEDIA_ORIGIN_PORT` available to avoid colliding with a native demo).
- Verified Linux amd64 wheels for all pinned inference dependencies and validated the Compose configuration against the official schema. The existing 21 tests also passed. See `docker-wheels.log`, `docker-config-check.log` and `docker-project-tests.log`.
- Built `media-origin:local` locally with Docker Compose, verified `av` H.264 decoding and `Detector` import inside the container, and confirmed `HTTP 200` on `127.0.0.1:8501` and `localhost:8501` (IPv4 and IPv6). The Linux CI job also builds the image and runs the smoke test.
