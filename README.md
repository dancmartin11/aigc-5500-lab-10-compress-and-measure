# AIGC-5500 Lab 10 - Compress and Measure

**Student:** Daniel Alejandro Castillo Martin  
**Student ID:** N10019284  
**Course:** Advanced Deep Learning (AIGC-5500-0NA)  
**Professor:** Hossein Pourmodheji

---

Lab 10 submission for **Advanced Deep Learning (AIGC-5500)** in the Artificial Intelligence with Machine Learning postgraduate program at Humber Polytechnic.

This lab measures how model compression affects a classifier trained on the scikit-learn 8 × 8 digits dataset. The experiments compare test accuracy, CPU inference latency, disk size, and extra resident memory across an uncompressed baseline, dynamic INT8 quantization, structured pruning, and a combination of pruning and quantization. The per-class evaluation checks whether overall accuracy hides changes for individual digits.

## Setup

Create a Python 3.14 environment from the repository root using Windows PowerShell.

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

Open the notebook from the repository root and execute the code cells in order through Section 6.2. For each configuration, run the second latency measurement at a different time with the same kernel open so it uses the same trained model, inputs, and settings. Sections 5.4 and 6.2 generate the two figures in `figures/`.

| Lab piece | Notebook sections | Experiment | Status |
| --- | --- | --- | --- |
| 1 | 2.1–2.2 | Train the baseline for three seeds and measure the seed 0 model's inference costs. | Complete |
| 2 | 3.1–3.3 | Apply dynamic INT8 quantization and repeat the accuracy and cost measurements. | Complete |
| 3 | 4.1–4.3 | Prune both hidden layers to three widths, fine-tune the models, and measure their accuracy and inference costs. | Complete |
| 4 | 5.1–5.4 | Quantize the fine-tuned 256-unit model and compare the four configurations. | Complete |
| 5 | 6.1–6.3 | Compare per-class accuracy for the baseline and the most compressed model and document the results in a model card. | Complete |

The source modules contain the [baseline architecture and training loop](src/baseline.py), [dynamic INT8 conversion](src/quantization.py), [structured pruning](src/pruning.py), and [shared latency and per-class evaluation helpers](src/evaluation.py). The [lab instructions](docs/AIGC5500_Lab10.pdf) describe the full measurement protocol.

## Hardware and Versions

The experiments ran on Windows with Python **3.14.6** and PyTorch **2.15.0+cpu**. Inference latency was measured on one CPU thread. Dynamic INT8 quantization used the `onednn` CPU backend. Package versions are recorded in [requirements.txt](requirements.txt).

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

## Structured Pruning Prediction

Both hidden layers will be reduced from 1,024 units to 768, 512, or 256. At each width, the units with the largest incoming weight norms will be retained, and the resulting network will be fine-tuned.

The 768-unit model is expected to stay closest to the baseline accuracy. The 256-unit model is expected to have the largest accuracy drop because it removes the most units. Fine-tuning is expected to recover some of the accuracy lost after pruning.

Serialized size is expected to decrease with each reduction in width because the smaller layers store fewer weights. CPU latency is also expected to decrease, with a clearer difference at batch size 32, where the forward pass performs more matrix work. At batch size 1, a small improvement may be harder to distinguish from the run-to-run variation observed in the baseline.

## Decision Rule

- **Accuracy.** A difference is considered clear only when the minimum-to-maximum test accuracy ranges across seeds 0, 1, and 2 do not overlap. Ranges that touch are treated as overlapping.
- **Latency.** Compare p50 and p95 separately at each batch size. A model is considered faster only if it is faster in both timing runs and the smaller of the two gaps exceeds the larger of the two models' absolute run-to-run changes.
- **Disk size and extra memory.** Report the measured disk sizes directly. Treat extra memory differences below 1 MB as measurement noise.

## Results

### Baseline Training

The baseline is a `64 -> 1024 -> 1024 -> 10` MLP with ReLU activations after both hidden layers and **1,126,410 parameters**. A fresh model was trained for each seed for 60 epochs using Adam, a learning rate of `0.003`, and a batch size of `64`. All runs used the same split of 1,438 training images and 359 test images.

| Training seed | Test accuracy |
| ---: | ---: |
| 0 | 98.61% |
| 1 | 98.33% |
| 2 | 98.61% |

The accuracy spread was **0.28 percentage points**, equivalent to one image on the test set. All three models were retained for seed-by-seed accuracy comparisons. Seed 0 was used for the cost measurements.

### Baseline Cost Measurements

The seed 0 model occupied **4,404.38 KB** on disk and used **8.98 MB** of extra resident memory when loaded and evaluated at batch size 256. Each latency measurement used one CPU thread, 30 warm-up passes, and 300 timed forward passes.

| Timing run | Batch size | p50 latency (ms) | p95 latency (ms) |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 0.4056 | 0.9415 |
| 1 | 32 | 2.3108 | 4.4164 |
| 2 | 1 | 0.3763 | 0.7518 |
| 2 | 32 | 2.4052 | 4.4715 |

Batch 1 p95 showed the largest run-to-run difference, changing by **0.1897 ms** with the same model and settings.

### Dynamic INT8 Quantization

Post-training dynamic quantization converted all three linear layers to INT8 using the `onednn` CPU backend. The linear layers store INT8 weights and quantize activations at inference time for integer matrix multiplication. Layer inputs and outputs, biases, and standalone ReLU operations use floating point.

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

In both timing runs, INT8 increased p50 and p95 latency at batch size 1 and reduced both at batch size 32. The extra memory measurement combines model loading and inference, which leaves the source of the increase unresolved.

### Structured Pruning

Structured pruning reduced both hidden layers from 1,024 units to 768, 512, or 256 using incoming weight norms. Each pruned model was fine-tuned for 20 epochs using Adam, a learning rate of `0.001`, and a batch size of `64`. Copies of the full-width models received the same extra training as a control. Their test accuracies stayed at 98.61%, 98.33%, and 98.61% for seeds 0, 1, and 2.

| Hidden width | Parameters | Seed 0 before -> after | Seed 1 before -> after | Seed 2 before -> after |
| ---: | ---: | ---: | ---: | ---: |
| 768 | 648,202 | 98.33% -> 98.61% | 98.05% -> 98.61% | 98.61% -> 98.61% |
| 512 | 301,066 | 97.49% -> 98.61% | 97.21% -> 98.61% | 96.38% -> 98.61% |
| 256 | 85,002 | 90.81% -> 98.61% | 95.26% -> 98.33% | 84.40% -> 98.61% |

The 256-unit model had the largest accuracy loss immediately after pruning, as predicted. Fine-tuning restored it to the full-width control accuracy for every seed.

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

Disk size and extra memory fell as the layers narrowed. All three widths recorded lower latency than the baseline at both batch sizes in both runs. The 256-unit model was selected for the combined INT8 experiment because it had the lowest measured costs among the pruned widths and matched the full-width accuracy for all three seeds.

### Combined Compression and Trade-Offs

Dynamic INT8 quantization was applied to the fine-tuned 256-unit models. All four configurations achieved the same test accuracy for each training seed. Disk size, extra resident memory, and latency were measured using seed 0. Each latency cell shows Run 1 / Run 2.

| Model | Seed 0 | Seed 1 | Seed 2 | Size (KB) | Extra memory at batch 256 (MB) | Batch 1 p50 (ms) | Batch 1 p95 (ms) | Batch 32 p50 (ms) | Batch 32 p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-width FP32 | 98.61% | 98.33% | 98.61% | 4,404.38 | 8.98 | 0.4056 / 0.3763 | 0.9415 / 0.7518 | 2.3108 / 2.4052 | 4.4164 / 4.4715 |
| Full-width INT8 | 98.61% | 98.33% | 98.61% | 1,111.32 | 11.86 | 0.6220 / 0.7823 | 1.4850 / 1.5391 | 1.5709 / 1.2979 | 2.4963 / 2.8751 |
| Pruned FP32 | 98.61% | 98.33% | 98.61% | 336.38 | 2.64 | 0.0225 / 0.0271 | 0.0560 / 0.0296 | 0.0714 / 0.0856 | 0.1029 / 0.1078 |
| Pruned INT8 | 98.61% | 98.33% | 98.61% | 89.82 | 6.39 | 0.4036 / 0.2372 | 0.7070 / 0.6384 | 0.2496 / 0.2589 | 0.6049 / 0.6186 |

All four accuracy ranges overlapped. Under the decision rule, **pruned FP32** was faster than every other configuration for both p50 and p95 at both batch sizes. **Pruned INT8** was faster than full-width FP32 at batch size 32. The batch size 1 comparison between those two models was unresolved.

Quantizing the pruned model reduced disk size from **336.38 KB** to **89.82 KB** and increased extra resident memory from **2.64 MB** to **6.39 MB**. Pruned INT8 had the smallest file, while pruned FP32 had the lowest measured latency and extra memory.

![Test accuracy versus p50 latency for the four model configurations](figures/accuracy_vs_latency.png)

Each marker shows the mean test accuracy across three seeds and the average of the two seed 0 p50 measurements. The horizontal bars span the two timing runs, and the vertical bars span the minimum and maximum seed accuracies.

### Per-Class Evaluation

The table reports per-class accuracy for the full-width FP32 baseline and pruned INT8 model. Both models achieved the displayed score for each digit and seed.

| Digit | Test samples | Seed 0 | Seed 1 | Seed 2 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 27 | 100.00% | 100.00% | 100.00% |
| 1 | 35 | 97.14% | 97.14% | 97.14% |
| 2 | 36 | 100.00% | 100.00% | 100.00% |
| 3 | 29 | 100.00% | 100.00% | 100.00% |
| 4 | 30 | 100.00% | 100.00% | 100.00% |
| 5 | 40 | 97.50% | 97.50% | 97.50% |
| 6 | 44 | 97.73% | 97.73% | 97.73% |
| 7 | 39 | 100.00% | 97.44% | 100.00% |
| 8 | 38 | 97.37% | 97.37% | 97.37% |
| 9 | 41 | 97.56% | 97.56% | 97.56% |

Accuracy matched for all **30 digit and seed pairs**. Digit 1 remained the lowest-accuracy class across all three seeds, with **34 of 35 correct (97.14%)** for both models. Overall accuracy matched at each seed. The per-class results show which digit had the lowest accuracy.

![Seed 0 per-class accuracy for the full-width FP32 and pruned INT8 models](figures/per_class_accuracy.png)

## Conclusion

Structured pruning reduced disk size and measured latency as predicted. The largest immediate accuracy loss occurred at width 256. The before-and-after evaluation showed that fine-tuning restored the 256-unit model to the full-width control accuracy for all three seeds.

The preferred configuration depends on the cost that matters. Pruned FP32 had the lowest latency and extra resident memory. Pruned INT8 used about **98% less disk space** than the full-width FP32 baseline and matched its overall and per-class accuracy on the fixed split. Adding INT8 to the pruned model increased latency at both tested batch sizes, showing that a smaller serialized model can take longer to run.

The benchmarks measured model loading and inference together on one CPU environment. Operator-level profiling and testing on other CPU backends would be needed to separate the causes of the latency and memory differences. Accuracy was measured on one 359-image test split, with 27 to 44 images per digit. Reading multi-digit fields from scanned forms falls outside the evaluated use case.

## Model Card

The [model card](MODEL_CARD.md) documents the pruned INT8 model's intended use, evaluation data, accuracy, inference costs, and limitations.