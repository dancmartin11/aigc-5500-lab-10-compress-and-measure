# AIGC-5500 Lab 10 - Compress and Measure

**Student:** Daniel Alejandro Castillo Martin  
**Student ID:** N10019284  
**Course:** Advanced Deep Learning (AIGC-5500-0NA)  
**Professor:** Hossein Pourmodheji

---

Lab 10 submission for **Advanced Deep Learning (AIGC-5500)** in the Artificial Intelligence with Machine Learning postgraduate program at Humber Polytechnic.

This lab measures how model compression affects a classifier trained on the scikit-learn 8 × 8 digits dataset. The experiments compare a baseline, an 8-bit post-training quantized model, a model compressed through pruning or distillation, and a model that combines both methods. The comparison covers test accuracy, CPU inference latency, size on disk, and extra memory. A per-class evaluation checks whether the overall accuracy hides a drop for individual digits.

## Setup

From the repository root, create a Python 3.14 environment. On Windows PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Select `.venv\Scripts\python.exe` as the kernel for the [lab notebook](daniel_alejandro_castillo_martin_LAB10.ipynb).

## Run

Run the unmodified [starter script](scripts/lab10_starter.py) from the repository root to verify the environment:

```powershell
.\.venv\Scripts\python.exe scripts\lab10_starter.py
```

The [lab instructions](docs/AIGC5500_Lab10.pdf) define the five experiments and the measurement protocol.

## Starter Check

The starter ran on Windows with CPU PyTorch. It used one CPU thread, 30 warm-up passes, and 300 timed passes for each batch size. The output below is from the untrained network used to verify the setup.

```text
train (1438, 64) test (359, 64)
untrained accuracy 0.100 (about 0.1 is expected)
batch 1: median 0.178 ms, 95th percentile 0.248 ms
batch 32: median 3.166 ms, 95th percentile 4.315 ms
size on disk 4404 KB
extra memory with a batch of 256: 9.0 MB
```