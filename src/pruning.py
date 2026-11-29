'''
Pruning hidden layers of a MLP model.
'''

# Import required libraries
import torch
from torch import nn

# Build a narrower MLP using the highest-ranked units in each hidden layer
@torch.no_grad()
def prune_hidden_layers(model, width):
    first, _, second, _, output = model

    # Select hidden units by incoming weight norm
    first_indices = first.weight.norm(dim = 1).topk(width).indices.sort().values
    second_indices = second.weight.norm(dim = 1).topk(width).indices.sort().values

    pruned = nn.Sequential(
        nn.Linear(first.in_features, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, output.out_features)
        )

    # Copy the retained units and their connections
    pruned[0].weight.copy_(first.weight.index_select(0, first_indices))
    pruned[0].bias.copy_(first.bias.index_select(0, first_indices))

    second_weights = second.weight.index_select(0, second_indices)
    pruned[2].weight.copy_(second_weights.index_select(1, first_indices))
    pruned[2].bias.copy_(second.bias.index_select(0, second_indices))

    pruned[4].weight.copy_(output.weight.index_select(1, second_indices))
    pruned[4].bias.copy_(output.bias)

    return pruned.eval()