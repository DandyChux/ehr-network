from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import log

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data


def build_graph(
    samples,
    train_indices,
    feature_builder,
    include_cooccurrence: bool = True,
    min_pmi: float = 0.0,
    weight_mode: str = "binary",
    rewire_cooccurrence: bool = False,
    use_time_features: bool = True,
    lookback_days: int = 730,
) -> Data:
    if weight_mode not in {"binary", "pmi"}:
        raise ValueError("weight_mode must be 'binary' or 'pmi'")

    patient_x = feature_builder.transform(samples)
    num_patients = len(samples)
    vocab = feature_builder.vocabulary
    vocab_index = {code: i for i, code in enumerate(vocab)}
    num_diagnoses = len(vocab)

    # Diagnosis nodes use a one-hot identity feature in the diagnosis columns.
    diagnosis_x = np.zeros((num_diagnoses, patient_x.shape[1]), dtype=np.float32)
    for i in range(num_diagnoses):
        diagnosis_x[i, 2 + i] = 1.0

    x = np.vstack([patient_x, diagnosis_x])

    if lookback_days <= 0:
        raise ValueError("lookback_days must be positive")

    # Edges are source -> destination. Patient-history edges point from
    # diagnosis to patient so held-out patient nodes cannot update the shared
    # diagnosis graph. No future outcome edges are added.
    sources, targets, weights, edge_attrs = [], [], [], []

    for patient_index, sample in samples.iterrows():
        prior_events = sample.get("prior_events")
        if prior_events is None:
            prior_events = [(code, 0) for code in sample["prior_concepts"]]

        for code, gap_days in prior_events:
            diagnosis_index = vocab_index.get(str(code))
            if diagnosis_index is not None:
                gap_days = max(int(gap_days), 0)
                time_feature = (
                    float(np.log1p(gap_days) / np.log1p(lookback_days))
                    if use_time_features
                    else 0.0
                )
                sources.append(num_patients + diagnosis_index)
                targets.append(patient_index)
                weights.append(1.0)
                edge_attrs.append([1.0, time_feature])

    # Make diagnosis co-occurrence counts from training patients only.
    train_patient_sets = []
    diagnosis_counts = Counter()
    pair_counts = Counter()

    for index in train_indices:
        codes = set(samples.iloc[index]["prior_concepts"]) & set(vocab)
        train_patient_sets.append(codes)
        diagnosis_counts.update(codes)
        pair_counts.update(combinations(sorted(codes), 2))

    cooc_graph = nx.Graph()
    cooc_graph.add_nodes_from(range(num_diagnoses))
    pmi_by_pair = {}

    total = max(len(train_patient_sets), 1)
    if include_cooccurrence:
        for (left_code, right_code), pair_count in pair_counts.items():
            left_count = diagnosis_counts[left_code]
            right_count = diagnosis_counts[right_code]
            pmi = log((pair_count * total) / (left_count * right_count))

            if pmi >= min_pmi:
                left = vocab_index[left_code]
                right = vocab_index[right_code]
                cooc_graph.add_edge(left, right)
                pmi_by_pair[(min(left, right), max(left, right))] = max(pmi, 1e-6)

    if rewire_cooccurrence and cooc_graph.number_of_edges() >= 2:
        try:
            nx.double_edge_swap(
                cooc_graph,
                nswap=max(1, 5 * cooc_graph.number_of_edges()),
                max_tries=max(20, 20 * cooc_graph.number_of_edges()),
                seed=42,
            )
            pmi_by_pair = {}  # rewired null edges are unweighted
        except nx.NetworkXAlgorithmError:
            raise ValueError(
                "Could not rewire this graph; it may be too small or sparse."
            )

    cooc_sources, cooc_targets, cooc_edge_attrs = [], [], []
    for left, right in cooc_graph.edges():
        pair = (min(left, right), max(left, right))
        pmi = pmi_by_pair.get(pair, 1.0)
        edge_weight = pmi if weight_mode == "pmi" else 1.0

        left_node = num_patients + left
        right_node = num_patients + right

        # Co-occurrence graph is undirected, represented by two directed edges.
        cooc_sources.extend([left_node, right_node])
        cooc_targets.extend([right_node, left_node])
        weights.extend([edge_weight, edge_weight])
        cooc_edge_attrs.extend([[0.0, 0.0], [0.0, 0.0]])

    sources.extend(cooc_sources)
    targets.extend(cooc_targets)
    edge_attrs.extend(cooc_edge_attrs)

    edge_index = (
        torch.tensor([sources, targets], dtype=torch.long)
        if sources
        else torch.empty((2, 0), dtype=torch.long)
    )

    graph = Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        edge_weight=torch.tensor(weights, dtype=torch.float32),
        edge_attr=torch.tensor(edge_attrs, dtype=torch.float32).reshape(-1, 2),
    )
    graph.patient_count = num_patients
    graph.diagnosis_offset = num_patients
    graph.diagnosis_ids = vocab
    graph.cooc_edge_index = (
        torch.tensor([cooc_sources, cooc_targets], dtype=torch.long)
        if cooc_sources
        else torch.empty((2, 0), dtype=torch.long)
    )

    return graph
