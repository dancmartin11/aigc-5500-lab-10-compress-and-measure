# Model Card - Pruned INT8 Digits Classifier

## Model and Intended Use

This model classifies isolated 8 × 8 grayscale images into digits 0 through 9. It was developed as an educational benchmark for comparing model compression on a CPU.

The original `64 → 1024 → 1024 → 10` MLP was pruned to `64 → 256 → 256 → 10` by ranking hidden units by incoming weight norm. The pruned network was fine-tuned for 20 epochs and then quantized using dynamic INT8 with the `onednn` backend.

## Data and Evaluation

The scikit-learn digits dataset was split into 1,438 training images and 359 test images. The same split was used for all configurations and training seeds. The model takes 64 pixel features per image and produces scores for ten classes.

| Training seed | Full-width FP32 test accuracy | Pruned INT8 test accuracy |
| ---: | ---: | ---: |
| 0 | 98.61% | 98.61% |
| 1 | 98.33% | 98.33% |
| 2 | 98.61% | 98.61% |

Digit 1 had the lowest accuracy for both models at every seed, with **34 of 35 correct (97.14%)**. Per-class accuracy matched across all 30 digit and seed pairs. See the [per-class figure](figures/per_class_accuracy.png).

## Inference Costs

The seed 0 model occupied **89.82 KB** on disk and used **6.39 MB** of extra resident memory at batch size 256. Latency was measured on one CPU thread using 30 warm-up passes and 300 timed passes per run.

| Batch size | Run 1 p50 (ms) | Run 1 p95 (ms) | Run 2 p50 (ms) | Run 2 p95 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4036 | 0.7070 | 0.2372 | 0.6384 |
| 32 | 0.2496 | 0.6049 | 0.2589 | 0.6186 |

The pruned INT8 model had the smallest serialized file of the four configurations. The pruned FP32 model had lower latency at both batch sizes and used less extra resident memory. See the [full comparison](README.md#combined-compression-and-trade-offs).

## Limitations

Accuracy was measured on one test split, with 27 to 44 images per digit. A single additional error on digit 1 would change that class's accuracy by about 2.86 percentage points. Inference costs describe one CPU environment and two timing runs. Performance on external handwriting datasets, scanned forms, and images containing multiple digits remains untested.