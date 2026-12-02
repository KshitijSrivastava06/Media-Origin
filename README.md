# Media Origin

A student-built, local tool that screens still images and short videos for signs of AI generation. The model uses frozen CLIP features and a small logistic regression classifier. The video path combines signals from up to eight timestamped frames.

## Run on Windows

Use PowerShell from this directory with Python 3.12 installed. The first setup downloads packages, encoder weights and a small research dataset. The app uses CPU and can run offline after setup.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.lock
& $python -m media_origin.prepare encoder
& $python -m media_origin.prepare dataset
& $python -m media_origin.dataset
& $python -m media_origin.train image
& $python -m media_origin.train video
& $python -m streamlit run app.py
```

Open `http://127.0.0.1:8501`. Choose a JPEG, PNG or H.264 MP4 and select **Analyze**. The result includes a model version, limitations and, for video, the exact timestamps the detector assessed. Use **Download JSON report** to save a result. Use **Clear media and result** to release the loaded file and previews.

The CLI uses the same analysis. Replace the example path with your file.

```powershell
& $python -m media_origin .\example.mp4 --output artifacts/report.json
```

During phase 2, use `--bundle artifacts/image-bundle.json` to try image inference before fitting the video policy.

## Evaluate and maintain the model

```powershell
& $python -m pytest -q
& $python -m media_origin.evaluate freeze
& $python -m media_origin.evaluate run
```

Freeze the configuration before running the held-out test. The evaluation writes `artifacts/evaluation.json` and records local MLflow runs in `logs/mlruns/`. To compare an updated model, keep the existing artifact directory and use a new directory with `--artifacts` on both training commands and both evaluation commands. Copy the verified encoder into that directory before training. The CLI can load a different complete bundle with `--bundle`. To roll back the app, restore the prior verified bundle to `artifacts/model-bundle.json`.

Treat the detector as a learning tool. Use independent evidence to establish authenticity. Brief video edits can fall between samples. See the [model card](MODEL_CARD.md), [dataset sources](data/README.md), and [implementation log](logs/progress.md).

## Directory map

```text
.
├── app.py                 Streamlit demo
├── media_origin/          Media decoding, model training, inference and evaluation
├── tests/                 CPU regression fixtures and tests
├── data/                  Dataset documentation and pinned manifest
│   └── media/             Downloaded samples, kept local
├── artifacts/             Weights, cached embeddings, model and evaluation
├── logs/                  Resume checklist, command logs and experiment runs
├── .github/workflows/     Windows CI
├── problem.md             Problems and resolutions
├── MODEL_CARD.md           Model provenance, benchmark and limitations
├── prd.md                  Product scope and experimental targets
└── implementation plan.md
```
