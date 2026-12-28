import torch
import numpy as np
from crack_cnn import build, to_input, _decode

net = build("M5", "leaky")
net.load_state_dict(torch.load("weights/M5_leaky_42_aug.pt", map_location="cpu"))
x = torch.tensor(_decode("positive_example.jpg")).permute(2, 0, 1)[None]    # resized to 128x128 RGB
print("P(crack) =", np.round(torch.sigmoid(net.eval()(to_input(x))).item(), 8))