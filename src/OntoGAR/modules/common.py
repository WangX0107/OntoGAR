"""Small neural building blocks shared by OntoGAR model variants."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm(nn.Module):

    def __init__(self, ndim: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(inputs, self.weight.shape, self.weight, self.bias, 1e-05)

class ProteinProjection(nn.Module):
    """Project pretrained protein states into the decoder hidden width."""

    def __init__(self, config):
        super().__init__()
        hidden_dim = (config.protein_embedding_dim + config.n_embd) // 2
        self.projection = nn.Sequential(nn.Linear(config.protein_embedding_dim, hidden_dim, bias=config.bias), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(hidden_dim, config.n_embd, bias=config.bias), nn.Dropout(config.dropout))

    def forward(self, protein_embeddings: torch.Tensor) -> torch.Tensor:
        return self.projection(protein_embeddings)
__all__ = ['LayerNorm', 'ProteinProjection']
