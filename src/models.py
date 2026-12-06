from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class NodeClassifier(nn.Module):
    def __init__(
        self,
        kind: str,
        input_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.3,
        heads: int = 4,
    ):
        super().__init__()
        self.kind = kind.lower()
        self.dropout = dropout

        if self.kind == "gcn":
            self.conv1 = GCNConv(input_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, 1)
        elif self.kind == "sage":
            self.conv1 = SAGEConv(input_dim, hidden_dim)
            self.conv2 = SAGEConv(hidden_dim, 1)
        elif self.kind == "gat":
            self.conv1 = GATConv(input_dim, hidden_dim, heads=heads, dropout=dropout)
            self.conv2 = GATConv(
                hidden_dim * heads, 1, heads=1, concat=False, dropout=dropout
            )
        else:
            raise ValueError(f"Unknown GNN model: {kind}")

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        if self.kind == "gcn":
            x = self.conv1(x, edge_index, edge_weight=edge_weight)
        else:
            x = self.conv1(x, edge_index)

        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        if self.kind == "gcn":
            return self.conv2(x, edge_index, edge_weight=edge_weight).squeeze(-1)
        return self.conv2(x, edge_index).squeeze(-1)


class TimeAwareResidualGAT(nn.Module):
    """GAT variant using diagnosis recency and gated residual connections."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.kind = "temporal_resgat"
        self.dropout = dropout

        self.attn1 = GATConv(
            input_dim,
            hidden_dim,
            heads=heads,
            concat=False,
            edge_dim=2,
            dropout=dropout,
        )
        self.skip1 = nn.Linear(input_dim, hidden_dim)
        self.gate1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.attn2 = GATConv(
            hidden_dim,
            hidden_dim,
            heads=heads,
            concat=False,
            edge_dim=2,
            dropout=dropout,
        )
        self.skip2 = nn.Linear(hidden_dim, hidden_dim)
        self.gate2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, 1)

    def _block(self, x, edge_index, edge_attr, attention, skip, gate, norm):
        message = attention(x, edge_index, edge_attr=edge_attr)
        residual = skip(x)
        gate_value = torch.sigmoid(gate(torch.cat([message, residual], dim=-1)))
        return F.elu(norm(gate_value * message + (1.0 - gate_value) * residual))

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        if edge_attr is None:
            raise ValueError("TimeAwareResidualGAT requires edge_attr")

        x = self._block(
            x,
            edge_index,
            edge_attr,
            self.attn1,
            self.skip1,
            self.gate1,
            self.norm1,
        )
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self._block(
            x,
            edge_index,
            edge_attr,
            self.attn2,
            self.skip2,
            self.gate2,
            self.norm2,
        )
        return self.classifier(x).squeeze(-1)


def make_model(kind: str, input_dim: int, **kwargs):
    if kind.lower() == "temporal_resgat":
        return TimeAwareResidualGAT(input_dim=input_dim, **kwargs)
    return NodeClassifier(kind, input_dim, **kwargs)
