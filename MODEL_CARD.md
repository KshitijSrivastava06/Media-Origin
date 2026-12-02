# Media Origin model card

## Intended use

Media Origin is an offline student demonstration for screening still images and short clips. Its results are cues for further review. Use independent provenance evidence to verify an asset. The evaluated classes are fully generated visuals and camera-origin media.

## Model

A frozen, quantized CLIP ViT-B/32 vision encoder produces a 512-dimensional feature vector. Logistic regression fits a still-image classifier. The video path uses the image classifier on up to eight decoded frames and combines their scores. The training command compares mean and median aggregation on video validation clips. Separate image and video thresholds map the scores to Strong, Weak or Inconclusive. Low-resolution media and conflicting frame findings can result in an inconclusive result.

The encoder hash, preprocessing, manifest hash, fitted coefficients and decision rules are stored in the bundle. Git records the source and dependency lock. MLflow records the local training and evaluation runs.

## Benchmark and limitations

- Still-image results come from a small OpenFake subset. The camera-image source differs between development and test. Content, resolution and source can correlate with labels.
- The clip benchmark uses normalized three-second DeepAction excerpts of people performing everyday actions. Its held-out video-generator result describes this subset and encoding. Frame aggregation can miss temporal artifacts or a short generated insert.
- The decision thresholds are based on validation scores. Scores are internal and the labels describe evidence rather than calibrated probabilities.
- Face swaps, partial edits, CGI, audio and unfamiliar distribution channels require their own evaluation.

See the pinned source revisions and terms in the [dataset documentation](data/README.md).
