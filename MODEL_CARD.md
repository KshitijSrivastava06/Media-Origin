# Media Origin model card

## Intended use

Media Origin is an offline student demonstration for screening still images and short clips. Its results are cues for further review. Use independent provenance evidence to verify an asset. The evaluated classes are fully generated visuals and camera-origin media.

## Model

A frozen, quantized CLIP ViT-B/32 vision encoder produces a 512-dimensional feature vector. Logistic regression fits a still-image classifier. The baseline used the image classifier on up to eight video frames and aggregated their scores. The follow-up trains a video-specific logistic classifier and compares pooled embeddings with pooled embeddings plus adjacent-frame changes. Separate image and video thresholds map the scores to Strong, Weak or Inconclusive. The video policy returns Inconclusive when the image classifier produces both high and low frame scores.

The encoder hash, preprocessing, manifest hash, fitted coefficients and decision rules are stored in the bundle. Git records the source and dependency lock. MLflow records the local training and evaluation runs.

## Benchmark and limitations

- Still-image results come from a small OpenFake subset with a common JPEG encoding. The camera-image source differs between development and test. Content, resolution and source can correlate with labels.
- The clip benchmark uses normalized three-second DeepAction excerpts of people performing everyday actions. Its held-out video-generator result describes this subset and encoding. Frame aggregation can miss temporal artifacts or a short generated insert.
- The decision thresholds are based on validation scores. Scores are internal and the labels describe evidence rather than calibrated probabilities.
- Face swaps, partial edits, CGI, audio and unfamiliar distribution channels require their own evaluation.

See the pinned source revisions and terms in the [dataset documentation](data/README.md).

## Baseline held-out results

| Media | Generated recall | Camera false flags | Conclusive coverage, camera / generated |
| --- | --- | --- | --- |
| Still images | 16/30 · 53.3% | 0/30 · 0% | 29/30 and 23/30 |
| Videos | 0/30 · 0% | 0/30 · 0% | 29/30 and 30/30 |

The baseline assigned Weak to all 30 generated test clips. For example, the generated clip `deepaction-45-stablediffusion` and still `openfake-b6d6c513d0cad99dd60f622315a66a8b` both received Weak. The full baseline report includes confidence intervals, per-file outcomes and a matched recompression check. [Baseline evaluation](artifacts/releases/0.1.0/evaluation.json)

## Active release 0.2.0

The selected video classifier uses mean-pooled CLIP embeddings, regularization parameter C = 10 and clip thresholds of 0.55 and 0.60. It was fit on 50 clips and selected using 20 validation clips. The following results are from the frozen model on 60 stills and 60 short video excerpts. The image cohort stayed fixed. The follow-up video cohort contains 30 previously unused action groups.

| Media | Generated recall and 95% interval | Camera false flags and 95% interval | Conclusive coverage, camera / generated |
| --- | --- | --- | --- |
| Still images | 16/30 · 53.3% [36.1%, 69.8%] | 0/30 · 0% [0%, 11.4%] | 29/30 and 23/30 |
| Videos | 20/30 · 66.7% [48.8%, 80.8%] | 2/30 · 6.7% [1.8%, 21.3%] | 26/30 and 28/30 |

Both modalities missed the 70% recall target. Video recall fell to 15/30 after matched recompression. On the same fresh video cohort, the frozen still-trained baseline flagged 0/30 generated clips and 0/30 camera clips. The follow-up falsely flagged camera clips `deepaction-02-pexels` and `deepaction-79-pexels`. [Active evaluation](artifacts/evaluation.json) · [Baseline on the same fresh clips](artifacts/releases/0.1.0/fresh-video-comparison.json)

Median local inference was about 40 ms per test image and 237 ms per three-second clip, including decoding. Full model SHA-256 is `a52eae06cce871641809ba85808c3e8f7c7184a7a98af4ddd41ee85e732ce7d8`. [Freeze record](artifacts/frozen.json)
