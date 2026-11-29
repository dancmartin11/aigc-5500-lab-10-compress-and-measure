'''
Evaluation functions
'''

# Import the required libraries
import torch
from scripts import lab10_starter as starter


# Measure median and p95 latency for each batch size
def measure_latency(model, X, *, batch_sizes, threads, warmup, repeats):
    latency = {}

    for batch_size in batch_sizes:
        p50, p95 = starter.time_model(
            model,
            X[:batch_size],
            threads = threads,
            warmup = warmup,
            repeats = repeats,
        )
        latency[batch_size] = {'p50_ms': p50, 'p95_ms': p95}

    return latency


# Count correct predictions and test samples for each digit
@torch.no_grad()
def per_class_results(model, X, y):
    model.eval()
    predictions = model(X).argmax(dim = 1)
    results = {}

    for digit in y.unique().tolist():
        mask = y == digit
        results[digit] = {
            'correct': (predictions[mask] == y[mask]).sum().item(),
            'total': mask.sum().item(),
        }

    return results