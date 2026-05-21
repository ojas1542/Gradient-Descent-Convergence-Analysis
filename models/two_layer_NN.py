import torch
import torch.nn as nn


class TwoLayerNN(nn.Module):

    ACTIVATIONS = ("relu","quadratic")

    def __init__(self, d, m,activation="quadratic",seed=100):
        super(TwoLayerNN, self).__init__()

        self.d = d
        self.m = m
        self.activation = activation

        torch.manual_seed(seed)
        self.U = nn.Parameter(torch.randn(d,m))


        self.scale = (m ** 0.5)*d


    def forward(self, X):

        z = X @ self.U
        s = (z**2) if self.activation == "quadratic" else torch.relu(z)

        return s.sum(dim=1) / self.scale



    def extra_repr(self) -> str:
        return (f"d={self.d}, m={self.m}, "
                f"activation={self.activation}")
        

