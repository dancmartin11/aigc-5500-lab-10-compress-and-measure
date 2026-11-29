import torch
from torch import nn
from torch.ao.quantization import quantize_dynamic


# Convert the linear layers of a trained CPU model to dynamic INT8
def quantize_int8(model):
    return quantize_dynamic(model, qconfig_spec = {nn.Linear}, dtype = torch.qint8, inplace = False)