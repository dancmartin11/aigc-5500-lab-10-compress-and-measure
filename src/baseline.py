'''
Baseline model and training functions
'''

# Import the required libraries
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Build the baseline MLP
def build_baseline():
    return nn.Sequential(
        nn.Linear(64, 1024),
        nn.ReLU(),
        nn.Linear(1024, 1024),
        nn.ReLU(),
        nn.Linear(1024, 10)
        )

# Train a fresh baseline for one seed
def train_baseline(X, y, *, seed, epochs, learning_rate, batch_size):
    # Initialize the model, optimizer, and loss
    torch.manual_seed(seed)
    model = build_baseline()

    return fit_model(
        model,
        X,
        y,
        seed = seed,
        epochs = epochs,
        learning_rate = learning_rate,
        batch_size = batch_size
        )

# Fit a model starting from its current weights
def fit_model(model, X, y, *, seed, epochs, learning_rate, batch_size):
    optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate)
    criterion = nn.CrossEntropyLoss()

    # Shuffle the training batches reproducibly
    loader = DataLoader(
        TensorDataset(X, y),
        batch_size = batch_size,
        shuffle = True,
        generator = torch.Generator().manual_seed(seed)
        )

    # Update the model using the training split
    model.train()
    for _ in range(epochs):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

    return model.eval()