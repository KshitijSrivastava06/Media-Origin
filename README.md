# Media Origin

A student-built, local tool that screens still images and short videos for signs of AI generation. The model uses frozen CLIP features and a small logistic regression classifier. The video path combines signals from up to eight timestamped frames.

## Run with Docker

Use Docker Compose with a Linux container engine. The container runs CPU inference using the existing `artifacts/model-bundle.json` and `artifacts/clip-vit-b32-int8.onnx` files. If those files are missing, follow the Windows setup below to prepare them.

```powershell
docker compose up --build --detach --wait
```

Open [Media Origin on port 8501](http://localhost:8501) (or `http://127.0.0.1:8501`). The container publishes only to loopback (`127.0.0.1` and `::1`). Compose mounts the two model files read-only and keeps training data, logs, and caches out of the image. Set `$env:MEDIA_ORIGIN_PORT` (for example, `8502`) before startup if running the Docker and native Windows demos side by side.

```powershell
docker compose logs app
docker compose down
```

After updating a mounted model file, run `docker compose up --detach --force-recreate --wait` to load the new release.

## Run on Windows

From this prepared workspace, launch the demo with PowerShell.

```powershell
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

For a fresh setup, use Python 3.12. Setup downloads packages, encoder weights and a small research dataset. The app uses CPU and can run offline after setup.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.lock
& $python -m media_origin.prepare encoder
& $python -m media_origin.prepare dataset --manifest data/video-refit.csv
& $python -m media_origin.dataset data/video-refit.csv
& $python -m media_origin.train image --manifest data/video-refit.csv
& $python -m media_origin.train video --clip-classifier --manifest data/video-refit.csv
& $python -m streamlit run app.py
```

Open `http://127.0.0.1:8501`. Choose a JPEG, PNG or H.264 MP4 and select **Analyze**. The result includes a model version, limitations and, for video, the exact timestamps the detector assessed. Use **Download JSON report** to save a result. Use **Clear media and result** to release the loaded file and previews.

The CLI uses the same analysis. Replace the example path with your file.

```powershell
& $python -m media_origin .\example.mp4 --output artifacts/report.json
```

During phase 2, use `--bundle artifacts/image-bundle.json` to try image inference before fitting the video policy.

## Evaluate and maintain a release

```powershell
& $python -m pytest -q
& $python -m media_origin.evaluate freeze --manifest data/video-refit.csv
& $python -m media_origin.evaluate run --manifest data/video-refit.csv
```

Freeze the configuration before running the held-out test. The evaluation writes `artifacts/evaluation.json` and records local MLflow runs in `logs/mlruns/`. To train a candidate, use a separate directory with `--artifacts` on both training commands and both evaluation commands. Copy the verified encoder into that directory before training. The CLI can load its bundle with `--bundle`.

The active demo loads `artifacts/model-bundle.json`. The local release directories under `artifacts/releases/` hold a manifest, verified dataset archive, bundle and evaluation for each release. To roll back the demo, restore the earlier bundle to the active path. To recover the exact benchmark files, extract the corresponding `benchmark-media.zip` into `data/` and rerun the manifest audit.

Treat the detector as a learning tool. Use independent evidence to establish authenticity. Brief video edits can fall between samples. See the [model card](MODEL_CARD.md), [dataset sources](data/README.md), and [implementation log](logs/progress.md).

## Directory map

```text
.
├── app.py                 Streamlit demo
├── Dockerfile             Linux CPU inference image
├── compose.yaml           Local container and read-only model mounts
├── media_origin/          Media decoding, model training, inference and evaluation
├── tests/                 CPU regression fixtures and tests
├── data/                  Dataset documentation and pinned manifest
│   └── media/             Downloaded samples, kept local
├── artifacts/             Weights, cached embeddings, model and evaluation
├── logs/                  Resume checklist, command logs and experiment runs
├── .github/workflows/     Windows fixture tests and Linux container smoke test
├── problem.md             Problems and resolutions
├── MODEL_CARD.md           Model provenance, benchmark and limitations
├── prd.md                  Product scope and experimental targets
└── implementation plan.md
```
