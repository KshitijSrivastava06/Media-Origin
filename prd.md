# Product requirements | AI-generated image and video detection

One student builds a local portfolio demo that analyzes still images and short clips on a laptop. Classmates or portfolio reviewers can try a rights-cleared sample, interpret the detector's finding and inspect a reproducible evaluation. The development sequence is in the [implementation plan](implementation%20plan.md).

## Scope

Detect fully AI-generated stills and videos against camera-origin media such as ordinarily cropped or recompressed photographs and footage. Document creation history and usage rights in the evaluation manifest. Partial generative edits, face swaps, conventional CGI and audio are outside the evaluated scope. Video sampling may miss short generated inserts.

| ID | Requirement | Acceptance criterion |
| --- | --- | --- |
| R1 | Analyze one local file at a time. | Accept JPEG and PNG up to 10 MiB and 20 megapixels, and H.264 MP4 up to 50 MiB, 30 seconds and 1920 × 1080 pixels in either orientation. Give actionable errors for unsupported, oversized, animated still or unreadable files. |
| R2 | Explain the finding. | Display the finding, model version, media dimensions and any measured limitations. Video results include the sampled frames and decoded timestamps. |
| R3 | Keep the demo local. | After setup, run analysis offline on CPU. Release media and decoded frames when the user clears the result. Save a report only through explicit JSON export. |
| R4 | Make the demo reproducible. | A documented command validates the data, another trains the detector, and another evaluates a frozen bundle. A clean setup can score one rights-cleared sample of each type. |

## Findings

| Finding | Meaning |
| --- | --- |
| Strong generation signal | The model score reaches the high threshold. Seek independent evidence about the asset's creation history. |
| Weak generation signal | The model found little generation evidence in the assessed content. Use independent verification to establish provenance. |
| Inconclusive | The score falls between thresholds, media quality is insufficient, or video samples conflict. Show the applicable reason. |

## Success criteria

A working offline demo, a versioned model, a reproducible evaluation and a model card complete the student project. The following are exploratory targets. Report misses as part of the project results.

| Metric | Target per modality |
| --- | --- |
| Generated-media recall | At least 70% of fully generated originals receive Strong. |
| Camera-origin false flag rate | At most 10% of camera-origin originals receive Strong. |
| Conclusive coverage | At least 75% of eligible originals in each class receive Strong or Weak. |

Count inconclusive findings and processing errors in the denominators. Use one outcome per original, report 95% Wilson intervals with counts and record CPU runtime on the tested laptop. Document generator coverage and inspection of representative errors. Evaluate recompressed variants as paired examples.
