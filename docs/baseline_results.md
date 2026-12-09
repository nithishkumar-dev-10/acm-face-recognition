# Custom LFW 1:N evaluation

Seed 74219. Exactly one enrollment photo per selected known identity; no retries. Held-out identities were not used to choose thresholds. Failed enrollments and unusable probes remain in the denominators.

| Requested / usable anchors | Threshold | Genuine / unknown probes | FPIR | FNIR | Rank-1 | Known wrong | Unknown rejection |
|---|---:|---:|---:|---:|---:|---:|---:|
| 25 / 20 | 0.334875 | 92 / 713 | 0.00% | 23.91% | 78.26% | 0.00% | 100.00% |
| 100 / 81 | 0.334576 | 352 / 713 | 0.14% | 27.84% | 75.85% | 0.00% | 99.86% |
| 250 / 211 | 0.334576 | 785 / 713 | 0.14% | 25.61% | 76.18% | 0.13% | 99.86% |

| Requested | Known correct / wrong / rejected | Unknown assigned / rejected | Unusable probes (either class) | Mean / p95 match time (ms) |
|---:|---:|---:|---:|---:|
| 25 | 70 / 0 / 22 | 0 / 713 | 114 | 0.053 / 0.061 |
| 100 | 254 / 0 / 98 | 1 / 712 | 159 | 0.024 / 0.064 |
| 250 | 584 / 1 / 200 | 1 / 712 | 233 | 0.038 / 0.081 |

### Same probes across gallery sizes

Holding the smallest gallery's genuine probe cohort and all unknown probes fixed gives a like-for-like scaling comparison. Each row uses its own calibration-frozen threshold.

| Requested | Genuine / unknown probes | Rank-1 | FNIR | FPIR |
|---:|---:|---:|---:|---:|
| 25 | 92 / 713 | 78.26% | 23.91% | 0.00% |
| 100 | 92 / 713 | 78.26% | 23.91% | 0.14% |
| 250 | 92 / 713 | 78.26% | 23.91% | 0.14% |

## Largest gallery: sources of genuine misses

- no enrolled anchor: 72
- unusable probe, anchor available: 111
- wrong or rejected after matching: 18

Acquisition failures across distinct final images (including gallery): multiple_faces: 267, no_face: 5.

## Offline CPU timings

| Stage | Samples | Mean (ms) | p95 (ms) |
|---|---:|---:|---:|
| detection_ms | 1748 | 11.22 | 11.59 |
| embedding_ms | 1476 | 9.10 | 9.43 |
| file_to_feature_ms | 1748 | 19.51 | 21.47 |

Detection only: 89.1 offline images/s. File-to-feature includes local file read, checksum, decoding and quality checks. Embedding and matching times cover only images reaching those stages. These are still-image timings, not measured webcam FPS or frame-to-result latency.

## Interpretation

Rank-1 is before rejection. FNIR includes both wrong IDs and genuine rejections. FPIR counts unknown probes assigned any enrolled identity. Quality failures reject unknowns too. Galleries are nested; genuine probe composition changes with size. These are empirical per-image rates, not guarantees or an official LFW score. LFW does not establish robustness to controlled facial-hair, haircut or multi-year changes, hostel demographics, or presentation attacks. Pretraining identity overlap is not ruled out.
