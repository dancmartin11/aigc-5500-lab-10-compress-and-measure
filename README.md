# AIGC-5500 Lab 10 - Compress and Measure

**Student:** Daniel Alejandro Castillo Martin  
**Student ID:** N10019284  
**Course:** Advanced Deep Learning (AIGC-5500-0NA)  
**Professor:** Hossein Pourmodheji

---

Lab 10 submission for **Advanced Deep Learning (AIGC-5500)** in the Artificial Intelligence with Machine Learning postgraduate program at Humber Polytechnic.

This lab measures how model compression affects a classifier trained on the scikit-learn 8 × 8 digits dataset. The experiments compare test accuracy, CPU inference latency, size on disk, and extra memory across the uncompressed baseline and compressed models. A per-class evaluation will show whether changes in individual digit classes are visible in the overall accuracy.

## Setup

From the repository root, create a Python 3.14 environment. On Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Select `.venv\Scripts\python.exe` as the kernel for the [lab notebook](daniel_alejandro_castillo_martin_LAB10.ipynb).

## Run

Run the unmodified [starter script](scripts/lab10_starter.py) to verify the environment.

```powershell
.\.venv\Scripts\python.exe scripts\lab10_starter.py
```

Open the notebook from the repository root and run Sections 1 through 2.2. Run the second latency cell at a different time with the same kernel open so it uses the same trained model, inputs, and settings.

| Lab piece | Experiment | Status |
| --- | --- | --- |
| 1 | Train the baseline for three seeds and measure the seed 0 model's inference costs. | Complete |
| 2 | Apply 8-bit post-training quantization and repeat the measurements. | Next |
| 3 | Evaluate pruning or distillation. | Planned |
| 4 | Combine the two compression methods and compare all configurations. | Planned |
| 5 | Evaluate per-class accuracy and document the model in a model card. | Planned |

The baseline architecture and training loop are in [src/baseline.py](src/baseline.py). The shared latency measurement function is in [src/evaluation.py](src/evaluation.py). The [lab instructions](docs/AIGC5500_Lab10.pdf) describe the full measurement protocol.

## Hardware and Versions

The starter and baseline ran on Windows with Python **3.14.6** and PyTorch **2.15.0+cpu**. Inference latency was measured on one CPU thread. Package versions are recorded in [requirements.txt](requirements.txt).

## Starter Check

The untrained network verified that the dataset loader and measurement helpers ran successfully.

```text
train (1438, 64) test (359, 64)
untrained accuracy 0.100 (about 0.1 is expected)
batch 1: median 0.178 ms, 95th percentile 0.248 ms
batch 32: median 3.166 ms, 95th percentile 4.315 ms
size on disk 4404 KB
extra memory with a batch of 256: 9.0 MB
```

## Results

### Baseline Training

The baseline is a `64 → 1024 → 1024 → 10` MLP with ReLU activations after both hidden layers and **1,126,410 parameters**. I trained a fresh model for each seed for 60 epochs using Adam, a learning rate of `0.003`, and a batch size of `64`. All runs used the same split of 1,438 training images and 359 test images.

| Training seed | Test accuracy |
| ---: | ---: |
| 0 | 98.61% |
| 1 | 98.33% |
| 2 | 98.61% |

The accuracy spread was **0.28 percentage points**, equivalent to one image on the test set. All three models are retained for seed-by-seed accuracy comparisons. Seed 0 is used for the cost measurements.

### Baseline Cost Measurements

The seed 0 model occupied **4,404.38 KB** on disk and used **8.98 MB** of extra resident memory when loaded and evaluated at batch size 256. Each latency measurement used one CPU thread, 30 warm-up passes, and 300 timed forward passes.

| Timing run | Batch size | p50 latency (ms) | p95 latency (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 0.4056 | 0.9415 |
| 1 | 32 | 2.3108 | 4.4164 |
| 2 | 1 | 0.3763 | 0.7518 |
| 2 | 32 | 2.4052 | 4.4715 |

Batch 1 p95 showed the largest run-to-run difference, changing by **0.1897 ms** with the same model and settings. This provides a reference for interpreting latency differences in the compression experiments.

### Dynamic INT8 Quantization

Post-training dynamic quantization converted all three linear layers to INT8 using the `onednn` CPU backend. The implementation is in [src/quantization.py](src/quantization.py).

| Training seed | FP32 test accuracy | INT8 test accuracy |
| ---: | ---: | ---: |
| 0 | 98.61% | 98.61% |
| 1 | 98.33% | 98.33% |
| 2 | 98.61% | 98.61% |

Per-class accuracy also matched for all 30 digit and seed pairs.

The seed 0 quantized model occupied **1,111.32 KB** on disk, about **75% less** than the FP32 baseline. Extra resident memory at batch size 256 increased from **8.98 MB** to **11.86 MB**.

| Timing run | Batch size | INT8 p50 (ms) | INT8 p95 (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 0.6220 | 1.4850 |
| 1 | 32 | 1.5709 | 2.4963 |
| 2 | 1 | 0.7823 | 1.5391 |
| 2 | 32 | 1.2979 | 2.8751 |

In both timing runs, INT8 increased p50 and p95 latency at batch size 1 and reduced both at batch size 32. The memory measurement covers model loading and inference together, so the source of the increase could not be isolated.

## Structured Pruning Prediction

Both hidden layers will be reduced from 1,024 units to 768, 512, or 256. At each width, the units with the largest incoming weight norms will be retained, and the resulting network will be fine-tuned.

The 768-unit model is expected to stay closest to the baseline accuracy. The 256-unit model is expected to have the largest accuracy drop because it removes the most units. Fine-tuning is expected to recover some of the accuracy lost after pruning.

Serialized size is expected to decrease with each reduction in width because the smaller layers store fewer weights. CPU latency is also expected to decrease, with a clearer difference at batch size 32, where the forward pass performs more matrix work. At batch size 1, a small improvement may be harder to distinguish from the run-to-run variation observed in the baseline.

### Structured Pruning

Structured pruning reduced both hidden layers from 1,024 units to 768, 512, or 256 using incoming weight norms. Each pruned model was fine-tuned for 20 epochs. The full-width models received the same extra training as a control, and their test accuracies stayed at 98.61%, 98.33%, and 98.61% for seeds 0, 1, and 2. The pruning implementation is in [src/pruning.py](src/pruning.py).

| Hidden width | Parameters | Seed 0 before → after | Seed 1 before → after | Seed 2 before → after |
| ---: | ---: | ---: | ---: | ---: |
| 768 | 648,202 | 98.33% → 98.61% | 98.05% → 98.61% | 98.61% → 98.61% |
| 512 | 301,066 | 97.49% → 98.61% | 97.21% → 98.61% | 96.38% → 98.61% |
| 256 | 85,002 | 90.81% → 98.61% | 95.26% → 98.33% | 84.40% → 98.61% |

The 256-unit model had the largest accuracy loss immediately after pruning, as predicted. Fine-tuning brought it back to the full-width control accuracy for every seed, so the initial loss did not persist.

| Hidden width | Disk size (KB) | Extra memory at batch 256 (MB) |
| ---: | ---: | ---: |
| 768 | 2,536.38 | 6.39 |
| 512 | 1,180.38 | 4.88 |
| 256 | 336.38 | 2.64 |

| Hidden width | Batch size | Run 1 p50 (ms) | Run 1 p95 (ms) | Run 2 p50 (ms) | Run 2 p95 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 768 | 1 | 0.0654 | 0.1850 | 0.0651 | 0.1860 |
| 768 | 32 | 0.4127 | 0.8328 | 0.4801 | 1.4527 |
| 512 | 1 | 0.0289 | 0.0759 | 0.0318 | 0.0449 |
| 512 | 32 | 0.2010 | 0.2630 | 0.2232 | 0.3327 |
| 256 | 1 | 0.0225 | 0.0560 | 0.0271 | 0.0296 |
| 256 | 32 | 0.0714 | 0.1029 | 0.0856 | 0.1078 |

Disk size and extra memory fell as the layers narrowed. All three widths recorded lower latency than the baseline at both batch sizes in both runs. The 256-unit model is selected for the combined INT8 experiment because it had the lowest measured costs and matched the full-width accuracy for all three seeds.

## Decision Rule

- **Accuracy.** A difference is considered clear only when the minimum-to-maximum test accuracy ranges across seeds 0, 1, and 2 do not overlap. Ranges that touch are treated as overlapping.
- **Latency.** Compare p50 and p95 separately at each batch size. A model is considered faster only if it is faster in both timing runs and the smaller of the two gaps exceeds the larger of the two models' absolute run-to-run changes.
- **Disk size and extra memory.** Report the measured disk sizes directly. Treat extra memory differences below 1 MB as measurement noise.

