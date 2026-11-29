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