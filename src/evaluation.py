'''
Evaluation functions
'''

# Import the required libraries
from scripts import lab10_starter as starter

# Measure the latency of the model
def measure_latency(model, X, *, batch_sizes, threads, warmup, repeats):
    latency = {}

    # Measure median and p95 latency for each batch size
    for batch_size in batch_sizes:
        p50, p95 = starter.time_model(
            model,
            X[:batch_size],
            threads = threads,
            warmup = warmup,
            repeats = repeats
            )
        latency[batch_size] = {'p50_ms': p50, 'p95_ms': p95}

    return latency