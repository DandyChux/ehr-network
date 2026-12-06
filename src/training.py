from __future__ import annotations

import copy
import random

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from models import make_model


def train_gnn(
    kind,
    graph,
    labels,
    train_indices,
    val_indices,
    seed=42,
    hidden_dim=64,
    learning_rate=1e-3,
    weight_decay=1e-4,
    dropout=0.3,
    max_epochs=100,
    patience=12,
    device="cpu",
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    graph = graph.to(device)
    y = torch.tensor(labels, dtype=torch.float32, device=device)
    train_idx = torch.tensor(train_indices, dtype=torch.long, device=device)
    val_idx = torch.tensor(val_indices, dtype=torch.long, device=device)

    positives = float(y[train_idx].sum())
    negatives = float(len(train_idx) - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("Training split must contain both classes.")

    model = make_model(
        kind,
        input_dim=graph.x.shape[1],
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negatives / positives], device=device)
    )

    best_score = -float("inf")
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()

        edge_weight = graph.edge_weight if kind.lower() == "gcn" else None
        edge_attr = getattr(graph, "edge_attr", None)
        logits = model(
            graph.x,
            graph.edge_index,
            edge_weight=edge_weight,
            edge_attr=edge_attr,
        )
        loss = loss_fn(logits[train_idx], y[train_idx])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(
                graph.x,
                graph.edge_index,
                edge_weight=edge_weight,
                edge_attr=edge_attr,
            )
            val_probs = logits[val_idx].sigmoid().cpu().numpy()

        val_y = labels[np.asarray(val_indices)]
        val_ap = average_precision_score(val_y, val_probs)
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(loss.detach().item()),
                "val_auprc": val_ap,
            }
        )

        if val_ap > best_score:
            best_score = val_ap
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a best model state.")

    model.load_state_dict(best_state)
    return model, history, best_epoch


def predict_probabilities(model, graph, device="cpu"):
    model.eval()
    graph = graph.to(device)
    with torch.no_grad():
        edge_weight = graph.edge_weight if model.kind == "gcn" else None
        edge_attr = getattr(graph, "edge_attr", None)
        logits = model(
            graph.x,
            graph.edge_index,
            edge_weight=edge_weight,
            edge_attr=edge_attr,
        )
        return logits[: graph.patient_count].sigmoid().cpu().numpy()
