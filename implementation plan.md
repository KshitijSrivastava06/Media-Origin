# Implementation plan | AI-generated image and video detection

Build a single-user, offline Streamlit demo on Python 3.12. The estimated six weeks are part-time milestones for one student. The [PRD](prd.md) sets the product requirements and experimental targets. Track execution in [logs/progress.md](logs/progress.md) and problems in [problem.md](problem.md).

## Phases

| Phase | Work | Success criteria |
| --- | --- | --- |
| **1. Prepare the environment and data · Week 1** | Pin dependencies. Record sources, usage terms, checksums, generator families and split groups. Partition by original and known related assets before decoding variants. | Setup and validation run on the laptop. Every evaluation asset has provenance and a checksum. No original, known related group or exact duplicate crosses a split. Target at least 30 test originals per class per modality. |
| **2. Train the image baseline · Week 2** | Cache embeddings from a pinned, frozen CLIP ViT-B/32 CPU vision encoder. Train logistic regression and tune thresholds on validation data. | A repeat run produces identical findings on fixed development fixtures. The model artifact records encoder, preprocessing and policy versions and scores a new image offline. |
| **3. Add video scoring · Week 3** | Sample up to eight timestamped frames. Compare mean and median frame-score aggregation on video validation clips using balanced accuracy at the classifier midpoint, breaking ties in favor of median. Tune clip thresholds on validation clips. | Ordinary, short and variable-frame-rate clips produce valid timestamps. Corrupt clips produce actionable errors. Conflicting high- and low-scoring frames yield Inconclusive. Clip evaluation counts one outcome per original clip. |
| **4. Build the local demo · Week 4** | Share inference between the CLI and Streamlit. Show findings, limitations, frame previews and JSON download. Keep user media in memory during processing. | Analyze one image and one clip with networking disabled after setup. Verify exported results match the screen. Exercise format, size, decode error and clear-result behavior. |
| **5. Evaluate a frozen bundle · Week 5** | Record the bundle digest before first test evaluation. Evaluate original assets and paired recompressions separately. | One command regenerates the evaluation with counts, Wilson intervals, runtime, hardware and PRD target outcomes. Document errors and whether generators were held out. |
| **6. Package the portfolio demo · Week 6** | Provide a README, model card, maintenance commands and versioned release. Verify in a clean environment. | A fresh environment verifies the model, passes tests and produces reports for rights-cleared samples. Reports identify the model version. |

If the still-trained frame baseline fails on held-out clips, archive that result and fit a separate logistic classifier on pooled frame embeddings. Compare pooled appearance with appearance plus adjacent-frame changes on video validation data. Use fresh action groups for the second held-out evaluation. Report video recall, false flags and coverage for both experiments.

## MLOps

- Track code, testing configuration, dependency lock and the dataset manifest with Git. Store source media, cached embeddings, downloaded weights and experiment databases locally.
- Use local MLflow tracking for training and evaluation runs. Record configuration, seed, source revision when available, dataset and model digests, thresholds and metrics. Cache embeddings by asset checksum, encoder digest and preprocessing version.
- Use a JSON model bundle with logistic coefficients and the inference policy. Retain validated prior bundles for rollback. Run CPU-only fixture tests in CI and run full training and evaluation explicitly on the laptop.

## Project layout

- `media_origin/` contains inference, dataset validation and command-line tools.
- `tests/` contains fixtures and tests. `.github/workflows/` contains CI.
- `data/` contains dataset source notes and the manifest. Downloaded media lives under `data/media/`.
- `artifacts/` holds the encoder, embedding cache, model bundles and reports.
- `logs/` holds progress notes, command output and local MLflow tracking. The root contains the Streamlit entry point and documentation.
