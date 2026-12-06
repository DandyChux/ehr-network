Below is a **reference scaffold**, not code I’ve added to your repository. It assumes the candidate task is _future CKD diagnosis among women with prior diabetes_; the diabetes and target concept IDs must come from your data and be passed in. Check the positive-case counts and follow-up first—if the task is too sparse, choose another Project 1-motivated target.

The scaffold uses patient-level features and a diagnosis co-occurrence graph built from **training patients only**. Held-out patients’ graph inputs are limited to their own pre-index diagnoses. It is research code, not a clinical prediction tool, and I have not run or validated it.

## 1. `src/task_definition.py`

Build one prediction example per patient. This version requires a full year of recorded follow-up, using the last recorded visit or condition date as a proxy because the repository has no observation-period table.

```python
from __future__ import annotations

import pandas as pd


def build_examples(
    tables: dict[str, pd.DataFrame],
    diabetes_ids: set[str],
    target_ids: set[str],
    exclude_from_features: set[str] | None = None,
    lookback_days: int = 730,
    horizon_days: int = 365,
) -> pd.DataFrame:
    """
    Return one row per eligible patient.

    Required output fields:
      patient_id, index_date, label, age, subgroup, prior_concepts

    The patient_id stays in memory for grouping/split checks. Do not export it.
    """
    person = tables["person"].copy()
    conditions = tables["condition_occurrence"].copy()
    visits = tables["visit_occurrence"].copy()
    deaths = tables["death"].copy()

    required = {
        "person": {"person_id", "gender_concept_id", "year_of_birth",
                   "race_concept_id", "ethnicity_concept_id"},
        "condition_occurrence": {
            "person_id", "condition_concept_id", "condition_start_DATE"
        },
        "visit_occurrence": {"person_id", "visit_start_DATE", "visit_end_DATE"},
        "death": {"person_id", "death_DATE"},
    }
    for name, columns in required.items():
        missing = columns - set(tables[name].columns)
        if missing:
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")

    person["person_id"] = person["person_id"].astype("string")
    conditions["person_id"] = conditions["person_id"].astype("string")
    visits["person_id"] = visits["person_id"].astype("string")
    deaths["person_id"] = deaths["person_id"].astype("string")

    conditions["condition_concept_id"] = (
        conditions["condition_concept_id"].astype("string")
    )
    conditions["date"] = pd.to_datetime(
        conditions["condition_start_DATE"], errors="coerce"
    )
    visits["start"] = pd.to_datetime(visits["visit_start_DATE"], errors="coerce")
    visits["end"] = pd.to_datetime(visits["visit_end_DATE"], errors="coerce")
    visits["end"] = visits["end"].fillna(visits["start"])
    deaths["death_date"] = pd.to_datetime(deaths["death_DATE"], errors="coerce")

    diabetes_ids = {str(value) for value in diabetes_ids}
    target_ids = {str(value) for value in target_ids}
    excluded_ids = target_ids | {
        str(value) for value in (exclude_from_features or set())
    }

    # This dataset/project is already female-focused. Keep the cohort consistent
    # with Project 1. Confirm the concept ID against your OMOP vocabulary.
    female = person[
        person["gender_concept_id"].astype("string").eq("8532")
    ].drop_duplicates("person_id")

    conditions = conditions[
        conditions["person_id"].isin(female["person_id"])
        & conditions["date"].notna()
        & conditions["condition_concept_id"].notna()
    ]
    visits = visits[
        visits["person_id"].isin(female["person_id"])
        & visits["start"].notna()
    ]

    # Follow-up proxy: last date recorded in the available visits/conditions.
    observed_dates = pd.concat(
        [
            conditions[["person_id", "date"]].rename(columns={"date": "observed"}),
            visits[["person_id", "end"]].rename(columns={"end": "observed"}),
        ],
        ignore_index=True,
    ).dropna(subset=["observed"])
    last_observed = observed_dates.groupby("person_id")["observed"].max()

    death_date = deaths.dropna(subset=["death_date"]).groupby("person_id")[
        "death_date"
    ].min()

    conditions_by_patient = {
        pid: group.sort_values("date")
        for pid, group in conditions.groupby("person_id")
    }
    visits_by_patient = {
        pid: group.sort_values("start")
        for pid, group in visits.groupby("person_id")
    }

    people = female.set_index("person_id", drop=False)
    examples = []

    for patient_id, person_row in people.iterrows():
        patient_conditions = conditions_by_patient.get(patient_id)
        patient_visits = visits_by_patient.get(patient_id)

        if patient_conditions is None or patient_visits is None:
            continue

        diabetes_dates = patient_conditions.loc[
            patient_conditions["condition_concept_id"].isin(diabetes_ids), "date"
        ]
        if diabetes_dates.empty:
            continue

        first_diabetes_date = diabetes_dates.min()
        candidate_dates = sorted(
            date
            for date in patient_visits["start"].dropna().unique()
            if date > first_diabetes_date
        )

        for index_date in candidate_dates:
            outcome_end = index_date + pd.Timedelta(days=horizon_days)

            # Once the target was recorded by index time, this patient is not
            # an incident-case prediction example.
            prior_target = patient_conditions[
                patient_conditions["condition_concept_id"].isin(target_ids)
                & (patient_conditions["date"] <= index_date)
            ]
            if not prior_target.empty:
                break

            # Require a full outcome horizon. Death within the horizon is
            # excluded here rather than incorrectly treated as a negative.
            if last_observed.get(patient_id, pd.NaT) < outcome_end:
                continue
            if death_date.get(patient_id, pd.NaT) <= outcome_end:
                continue

            history_start = index_date - pd.Timedelta(days=lookback_days)
            history = patient_conditions[
                (patient_conditions["date"] >= history_start)
                & (patient_conditions["date"] < index_date)
            ]

            prior_diabetes = history[
                history["condition_concept_id"].isin(diabetes_ids)
            ]
            if prior_diabetes.empty:
                continue

            future_target = patient_conditions[
                patient_conditions["condition_concept_id"].isin(target_ids)
                & (patient_conditions["date"] > index_date)
                & (patient_conditions["date"] <= outcome_end)
            ]

            year_of_birth = pd.to_numeric(
                pd.Series([person_row["year_of_birth"]]), errors="coerce"
            ).iloc[0]
            age = (
                float(index_date.year - year_of_birth)
                if pd.notna(year_of_birth)
                else float("nan")
            )

            examples.append(
                {
                    "patient_id": patient_id,
                    "index_date": index_date,
                    "label": int(not future_target.empty),
                    "age": age,
                    "subgroup": (
                        f"race={person_row['race_concept_id']};"
                        f"ethnicity={person_row['ethnicity_concept_id']}"
                    ),
                    # These are strictly pre-index records.
                    "prior_concepts": sorted(
                        set(history["condition_concept_id"].astype(str))
                        - excluded_ids
                    ),
                }
            )
            break  # one index date per patient

    result = pd.DataFrame(examples)
    if result.empty:
        raise ValueError(
            "No eligible examples. Check concept IDs, dates, eligibility, "
            "and follow-up rules."
        )
    if result["patient_id"].duplicated().any():
        raise AssertionError("Expected at most one example per patient.")
    return result.reset_index(drop=True)
```

The target code list matters. `concept.csv` may help identify concepts, but the repository doesn’t include a concept hierarchy table; provide equivalent/descendant codes explicitly if needed and document the list.

## 2. `src/features.py`

Fit vocabulary and age scaling on the training examples only. Race/ethnicity is retained for subgroup reporting, not used as a predictive feature here.

```python
from __future__ import annotations

from collections import Counter

import numpy as np


class FeatureBuilder:
    def __init__(self, min_count: int = 2, max_features: int = 2000,
                 include_age: bool = True):
        self.min_count = min_count
        self.max_features = max_features
        self.include_age = include_age
        self.vocabulary: list[str] = []
        self.age_mean = 0.0
        self.age_std = 1.0

    def fit(self, samples, train_indices):
        counts = Counter()
        for index in train_indices:
            counts.update(set(samples.iloc[index]["prior_concepts"]))

        self.vocabulary = [
            code for code, count in counts.most_common(self.max_features)
            if count >= self.min_count
        ]

        ages = samples.iloc[train_indices]["age"].to_numpy(dtype=float)
        finite_ages = ages[np.isfinite(ages)]
        self.age_mean = float(finite_ages.mean()) if len(finite_ages) else 0.0
        std = float(finite_ages.std()) if len(finite_ages) else 1.0
        self.age_std = std if std > 0 else 1.0
        return self

    @property
    def feature_names(self):
        return ["age_z", "age_missing"] + [
            f"condition_{code}" for code in self.vocabulary
        ]

    def transform(self, samples):
        vocab_index = {code: i for i, code in enumerate(self.vocabulary)}
        matrix = np.zeros(
            (len(samples), 2 + len(self.vocabulary)), dtype=np.float32
        )

        for row, (_, sample) in enumerate(samples.iterrows()):
            age = float(sample["age"])
            missing = not np.isfinite(age)

            if self.include_age and not missing:
                matrix[row, 0] = (age - self.age_mean) / self.age_std
            matrix[row, 1] = float(missing) if self.include_age else 0.0

            for code in set(sample["prior_concepts"]):
                column = vocab_index.get(str(code))
                if column is not None:
                    matrix[row, 2 + column] = 1.0

        return matrix
```

## 3. `src/temporal_graph.py`

Patient-to-diagnosis edges point **from diagnosis nodes to patient nodes**. That lets each patient receive messages from their own history without allowing held-out patient nodes to update the shared diagnosis graph. Diagnosis co-occurrence edges and their PMI values come from training patients only.

```python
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
) -> Data:
    if weight_mode not in {"binary", "pmi"}:
        raise ValueError("weight_mode must be 'binary' or 'pmi'")

    patient_x = feature_builder.transform(samples)
    num_patients = len(samples)
    vocab = feature_builder.vocabulary
    vocab_index = {code: i for i, code in enumerate(vocab)}
    num_diagnoses = len(vocab)

    # Diagnosis nodes use a one-hot identity feature in the diagnosis columns.
    diagnosis_x = np.zeros(
        (num_diagnoses, patient_x.shape[1]), dtype=np.float32
    )
    for i in range(num_diagnoses):
        diagnosis_x[i, 2 + i] = 1.0

    x = np.vstack([patient_x, diagnosis_x])

    # Graph edges are stored source -> destination. Patient-history edges are
    # one-way: diagnosis -> patient. No future outcome edges are added.
    sources, targets, weights = [], [], []

    for patient_index, sample in samples.iterrows():
        for code in set(sample["prior_concepts"]):
            diagnosis_index = vocab_index.get(str(code))
            if diagnosis_index is not None:
                sources.append(num_patients + diagnosis_index)
                targets.append(patient_index)
                weights.append(1.0)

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

    cooc_sources, cooc_targets = [], []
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

    sources.extend(cooc_sources)
    targets.extend(cooc_targets)

    edge_index = torch.tensor(
        [sources, targets], dtype=torch.long
    ) if sources else torch.empty((2, 0), dtype=torch.long)

    graph = Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        edge_weight=torch.tensor(weights, dtype=torch.float32),
    )
    graph.patient_count = num_patients
    graph.diagnosis_offset = num_patients
    graph.diagnosis_ids = vocab
    graph.cooc_edge_index = torch.tensor(
        [cooc_sources, cooc_targets], dtype=torch.long
    ) if cooc_sources else torch.empty((2, 0), dtype=torch.long)

    return graph
```

## 4. `src/models.py`

The primary model comparison uses an unweighted graph so the three GNNs receive the same edges. The GCN can also consume PMI weights for the weighted-edge ablation.

```python
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class NodeClassifier(nn.Module):
    def __init__(self, kind: str, input_dim: int, hidden_dim: int = 64,
                 dropout: float = 0.3, heads: int = 4):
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
            self.conv1 = GATConv(
                input_dim, hidden_dim, heads=heads, dropout=dropout
            )
            self.conv2 = GATConv(
                hidden_dim * heads, 1, heads=1, concat=False, dropout=dropout
            )
        else:
            raise ValueError(f"Unknown GNN model: {kind}")

    def forward(self, x, edge_index, edge_weight=None):
        if self.kind == "gcn":
            x = self.conv1(x, edge_index, edge_weight=edge_weight)
        else:
            x = self.conv1(x, edge_index)

        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        if self.kind == "gcn":
            return self.conv2(x, edge_index, edge_weight=edge_weight).squeeze(-1)
        return self.conv2(x, edge_index).squeeze(-1)


def make_model(kind: str, input_dim: int, **kwargs):
    return NodeClassifier(kind, input_dim, **kwargs)
```

## 5. `src/training.py`

```python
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
        logits = model(graph.x, graph.edge_index, edge_weight=edge_weight)
        loss = loss_fn(logits[train_idx], y[train_idx])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(graph.x, graph.edge_index, edge_weight=edge_weight)
            val_probs = logits[val_idx].sigmoid().cpu().numpy()

        val_y = labels[np.asarray(val_indices)]
        val_ap = average_precision_score(val_y, val_probs)
        history.append({"epoch": epoch, "train_loss": float(loss), "val_auprc": val_ap})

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
        logits = model(graph.x, graph.edge_index, edge_weight=edge_weight)
        return logits[: graph.patient_count].sigmoid().cpu().numpy()
```

## 6. `src/evaluation.py`

```python
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_threshold(y_true, probabilities):
    # Tune only on validation predictions, never on test labels.
    candidates = np.linspace(0.05, 0.95, 19)
    scores = [
        f1_score(y_true, probabilities >= threshold, zero_division=0)
        for threshold in candidates
    ]
    return float(candidates[int(np.argmax(scores))])


def classification_metrics(y_true, probabilities, threshold):
    predictions = probabilities >= threshold
    result = {
        "auprc": float(average_precision_score(y_true, probabilities)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "threshold": float(threshold),
        "positive_rate": float(np.mean(y_true)),
    }
    result["auroc"] = (
        float(roc_auc_score(y_true, probabilities))
        if len(np.unique(y_true)) == 2 else float("nan")
    )
    return result


def bootstrap_auprc_ci(y_true, probabilities, seed=42, n_bootstrap=1000):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    scores = []

    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(y_true), size=len(y_true))
        sampled_y = y_true[indices]
        if len(np.unique(sampled_y)) < 2:
            continue
        scores.append(average_precision_score(sampled_y, probabilities[indices]))

    if not scores:
        return float("nan"), float("nan")

    low, high = np.quantile(scores, [0.025, 0.975])
    return float(low), float(high)
```

## 7. `src/ablations.py`

These are configurations to run with the same patient splits and seeds as the main model comparison.

```python
FEATURE_VARIANTS = [
    {"name": "diagnoses_and_age", "include_age": True},
    {"name": "diagnoses_only", "include_age": False},
]

GRAPH_VARIANTS = [
    {
        "name": "cooccurrence_binary",
        "include_cooccurrence": True,
        "weight_mode": "binary",
        "rewire_cooccurrence": False,
    },
    {
        "name": "cooccurrence_pmi_gcn",
        "include_cooccurrence": True,
        "weight_mode": "pmi",
        "rewire_cooccurrence": False,
    },
    {
        "name": "patient_history_only",
        "include_cooccurrence": False,
        "weight_mode": "binary",
        "rewire_cooccurrence": False,
    },
    {
        "name": "degree_preserving_null",
        "include_cooccurrence": True,
        "weight_mode": "binary",
        "rewire_cooccurrence": True,
    },
]

PMI_THRESHOLDS = [0.0, 0.25, 0.5]
TRAIN_FRACTIONS = [0.25, 0.5, 1.0]
```

Run `cooccurrence_pmi_gcn` with GCN; the scaffold’s GraphSAGE and GAT models do not consume edge weights. For the primary comparison, use `cooccurrence_binary` for all three GNNs. For model ablations, vary hidden dimension, depth, or attention heads while keeping the data and split fixed.

## 8. `project2.py`

This is the entry point. It separates patients before fitting features or graph statistics, then runs a logistic-regression baseline and the three GNNs. This is the **core comparison**, not the full ablation runner yet.

```python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evaluation import (
    bootstrap_auprc_ci,
    choose_threshold,
    classification_metrics,
)
from features import FeatureBuilder
from task_definition import build_examples
from temporal_graph import build_graph
from training import predict_probabilities, train_gnn


def parse_ids(value):
    return {item.strip() for item in value.split(",") if item.strip()}


def split_indices(labels, seed):
    indices = np.arange(len(labels))
    if min(np.bincount(labels.astype(int))) < 5:
        raise ValueError(
            "Too few examples in one class for stratified train/validation/test "
            "splits. Reconsider the target or split protocol."
        )

    train_val, test = train_test_split(
        indices, test_size=0.15, random_state=seed, stratify=labels
    )
    train, val = train_test_split(
        train_val, test_size=0.1765, random_state=seed, stratify=labels[train_val]
    )

    return train, val, test


def read_tables(data_dir):
    return {
        "person": pd.read_csv(data_dir / "person.csv", dtype={"person_id": "string"}),
        "condition_occurrence": pd.read_csv(
            data_dir / "condition_occurrence.csv",
            dtype={"person_id": "string", "condition_concept_id": "string"},
        ),
        "visit_occurrence": pd.read_csv(
            data_dir / "visit_occurrence.csv", dtype={"person_id": "string"}
        ),
        "death": pd.read_csv(
            data_dir / "death.csv", dtype={"person_id": "string"}
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "project2")
    parser.add_argument("--diabetes-ids", required=True,
                        help="Comma-separated OMOP concept IDs")
    parser.add_argument("--target-ids", required=True,
                        help="Comma-separated target and equivalent concept IDs")
    parser.add_argument("--exclude-from-features", default="",
                        help="Comma-separated target descendants/related codes")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", default="42,43,44")
    args = parser.parse_args()

    tables = read_tables(args.data_dir)
    target_ids = parse_ids(args.target_ids)

    samples = build_examples(
        tables=tables,
        diabetes_ids=parse_ids(args.diabetes_ids),
        target_ids=target_ids,
        exclude_from_features=parse_ids(args.exclude_from_features),
    )
    labels = samples["label"].to_numpy(dtype=np.int64)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_rows = []

    for seed in [int(value) for value in args.seeds.split(",")]:
        train_idx, val_idx, test_idx = split_indices(labels, seed)

        # Each split is patient-disjoint: one example per patient.
        patient_ids = samples["patient_id"].to_numpy()
        assert not (set(patient_ids[train_idx]) & set(patient_ids[test_idx]))
        assert not (set(patient_ids[val_idx]) & set(patient_ids[test_idx]))

        feature_builder = FeatureBuilder().fit(samples, train_idx)
        graph = build_graph(
            samples=samples,
            train_indices=train_idx,
            feature_builder=feature_builder,
            include_cooccurrence=True,
            min_pmi=0.0,
            weight_mode="binary",
        )
        patient_x = graph.x[: graph.patient_count].cpu().numpy()

        if seed == int(args.seeds.split(",")[0]):
            # Do not include patient_id in any exported artifact.
            pd.DataFrame({
                "sample_index": np.arange(len(samples)),
                "split": [
                    "train" if i in set(train_idx)
                    else "validation" if i in set(val_idx)
                    else "test"
                    for i in range(len(samples))
                ],
                "label": labels,
            }).to_csv(args.output_dir / "split_manifest.csv", index=False)

            np.savez_compressed(
                args.output_dir / "graph_features.npz",
                features=graph.x.cpu().numpy(),
                edge_index=graph.edge_index.cpu().numpy(),
                edge_weight=graph.edge_weight.cpu().numpy(),
            )

        for model_name in ["logistic", "gcn", "sage", "gat"]:
            if model_name == "logistic":
                model = LogisticRegression(
                    class_weight="balanced", max_iter=2000, random_state=seed
                )
                model.fit(patient_x[train_idx], labels[train_idx])
                val_probs = model.predict_proba(patient_x[val_idx])[:, 1]
                test_probs = model.predict_proba(patient_x[test_idx])[:, 1]
            else:
                model, history, best_epoch = train_gnn(
                    kind=model_name,
                    graph=graph,
                    labels=labels,
                    train_indices=train_idx,
                    val_indices=val_idx,
                    seed=seed,
                    device=args.device,
                )
                val_all = predict_probabilities(model, graph, args.device)
                val_probs = val_all[val_idx]
                test_probs = val_all[test_idx]

                pd.DataFrame(history).to_csv(
                    args.output_dir / f"history_{model_name}_seed{seed}.csv",
                    index=False,
                )

            threshold = choose_threshold(labels[val_idx], val_probs)
            metrics = classification_metrics(
                labels[test_idx], test_probs, threshold
            )
            ci_low, ci_high = bootstrap_auprc_ci(
                labels[test_idx], test_probs, seed=seed
            )

            run_rows.append({
                "model": model_name,
                "seed": seed,
                **metrics,
                "auprc_ci_low": ci_low,
                "auprc_ci_high": ci_high,
            })

    runs = pd.DataFrame(run_rows)
    runs.to_csv(args.output_dir / "model_runs.csv", index=False)

    summary = runs.groupby("model").agg(["mean", "std"])
    summary.to_csv(args.output_dir / "model_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
```

The split-manifest comprehension creates sets repeatedly; for a large dataset, calculate the three index sets once before building that table. Also, save the `best_epoch` or model checkpoint if you want a reproducible record of the selected model.

## 9. Tests: `tests/test_temporal_graph.py`

A small test should verify that held-out patients do not create diagnosis co-occurrence edges.

```python
import pandas as pd

from features import FeatureBuilder
from temporal_graph import build_graph


def test_cooccurrence_edges_are_training_only():
    samples = pd.DataFrame([
        {"prior_concepts": ["A"], "age": 50.0},
        {"prior_concepts": ["B"], "age": 60.0},
        {"prior_concepts": ["A", "B"], "age": 55.0},
    ])

    # Vocabulary is learned from training samples 0 and 1.
    builder = FeatureBuilder(min_count=1).fit(samples, [0, 1])
    graph = build_graph(samples, [0, 1], builder)

    # A and B co-occur only in sample 2, which is held out.
    assert graph.cooc_edge_index.shape[1] == 0
```

You’ll also want tests for: target diagnoses on or before the index date being excluded, post-index diagnoses never appearing in `prior_concepts`, and each patient appearing in only one split.

## 10. Dependencies and supporting files

Add the ML dependencies to `requirements.txt` (install PyTorch according to the version and platform instructions for your machine):

```text
scikit-learn
torch
torch-geometric
pytest
```

Keep the existing packages already listed there.

For `README.md`, add a Project 2 section documenting the task, exact concept ID lists, follow-up proxy, split protocol, leakage safeguards, command to run, and output files. A command could look like:

```bash
python project2.py \
  --diabetes-ids ID1,ID2 \
  --target-ids ID3,ID4 \
  --exclude-from-features ID3,ID4,ID5
```

For `Project2_Analysis.ipynb`, keep it as a results notebook rather than a second implementation. Include cells for cohort counts and class balance, model metrics, training curves, PR/ROC curves, confusion matrices, and subgroup results. Read generated outputs from `outputs/project2/`; don’t tune models on test results.

For `report/outline.md`, start with:

```markdown
# Project 2 Report

## 1. Introduction

- Clinical question and prediction target
- Connection to actual Project 1 findings
- Contributions

## 2. Related Work

- At least five relevant, recent studies
- Compare each study to this task and graph design

## 3. Graph Construction

- Cohort, code lists, index date, lookback, and outcome horizon
- Node/edge meaning and training-only graph statistics
- Feature construction and leakage statement

## 4. Model Details

- GCN, GraphSAGE, GAT, and logistic-regression baseline
- Split, tuning, early stopping, and seeds

## 5. Results

- Class balance and model metrics
- Confidence intervals and subgroup results

## 6. Experimental Analysis

- Feature, graph, null-model, model, scale, and subgroup experiments

## 7. Interpretation and Conclusion

- Recorded-care associations, not causal claims
- Limitations, biases, and future directions
```

The brief’s extra-credit text says to choose one option and that the options cannot be combined for additional credit. You can still ask to complete both, but get the grading policy confirmed before spending time on the larger-benchmark option.

# EXTRA CREDIT

**Option A—a project-specific GNN variant—is the lower-effort choice.** Option B depends on access to a larger EHR benchmark, which this repository doesn’t contain. I’d implement a **Time-Aware Residual GAT**: it adds the recency of each patient’s prior diagnoses to the attention edges and uses residual gates to combine graph messages with each node’s original features.

This is a custom variant built from established ideas—not a claim that the architecture is globally novel. The snippets below are **not saved or tested**; they show what to add to the scaffold from my previous message.

## 1. Add diagnosis recency in `src/task_definition.py`

The current `prior_concepts` feature loses when each diagnosis was recorded. Keep it for the existing models, and add `prior_events` for the new model.

Immediately before `examples.append(...)`, replace the existing construction of `prior_concepts` with:

```python
latest_date_by_code = history.groupby("condition_concept_id")["date"].max()

prior_events = [
    (str(code), int((index_date - diagnosis_date).days))
    for code, diagnosis_date in latest_date_by_code.items()
    if str(code) not in excluded_ids
]

prior_concepts = sorted(code for code, _ in prior_events)
```

Then add the new field in the example dictionary:

```python
examples.append(
    {
        "patient_id": patient_id,
        "index_date": index_date,
        "label": int(not future_target.empty),
        "age": age,
        "subgroup": (
            f"race={person_row['race_concept_id']};"
            f"ethnicity={person_row['ethnicity_concept_id']}"
        ),
        "prior_concepts": prior_concepts,
        "prior_events": prior_events,
    }
)
```

Each entry is `(concept_id, days_before_index)`. It uses the most recent pre-index occurrence of each diagnosis; no post-index diagnosis is included.

## 2. Add edge attributes in `src/temporal_graph.py`

Extend the graph builder’s signature:

```python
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
```

Alongside `sources`, `targets`, and `weights`, initialize an edge-attribute list:

```python
edge_attrs = []
```

Replace the patient-history edge loop with:

```python
for patient_index, sample in samples.iterrows():
    for code, gap_days in sample["prior_events"]:
        diagnosis_index = vocab_index.get(str(code))
        if diagnosis_index is None:
            continue

        # Feature 0 marks a patient-diagnosis edge.
        # Feature 1 encodes recency in [0, 1] approximately.
        time_feature = (
            np.log1p(gap_days) / np.log1p(lookback_days)
            if use_time_features
            else 0.0
        )

        sources.append(num_patients + diagnosis_index)
        targets.append(patient_index)
        weights.append(1.0)
        edge_attrs.append([1.0, float(time_feature)])
```

When adding each diagnosis–diagnosis co-occurrence edge pair, add neutral edge attributes:

```python
# These are diagnosis co-occurrence edges, not temporal patient-history edges.
cooc_edge_attrs.extend([[0.0, 0.0], [0.0, 0.0]])
```

Initialize `cooc_edge_attrs = []` with the other co-occurrence lists. After building the co-occurrence edges, extend the main edge attributes alongside `sources`, `targets`, and `weights`:

```python
sources.extend(cooc_sources)
targets.extend(cooc_targets)
edge_attrs.extend(cooc_edge_attrs)
```

Finally, when creating the PyG `Data` object, add:

```python
graph = Data(
    x=torch.tensor(x, dtype=torch.float32),
    edge_index=edge_index,
    edge_weight=torch.tensor(weights, dtype=torch.float32),
    edge_attr=torch.tensor(edge_attrs, dtype=torch.float32).reshape(-1, 2),
)
```

Keep co-occurrence statistics built from `train_indices` only, as in the earlier graph scaffold. The two edge attributes mean:

1. `1` for a patient–diagnosis history edge, `0` for a diagnosis–diagnosis edge.
2. Normalized diagnosis recency for patient-history edges; `0` for co-occurrence edges.

## 3. Add the model in `src/models.py`

Add this class alongside the existing GCN, GraphSAGE, and GAT models. It uses edge-aware attention and a learnable gate to blend each layer’s graph message with its residual connection.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class TimeAwareResidualGAT(nn.Module):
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

    def _residual_attention_block(
        self, x, edge_index, edge_attr, attention, skip, gate, norm
    ):
        graph_message = attention(x, edge_index, edge_attr=edge_attr)
        residual = skip(x)

        gate_value = torch.sigmoid(
            gate(torch.cat([graph_message, residual], dim=-1))
        )
        combined = gate_value * graph_message + (1.0 - gate_value) * residual

        return F.elu(norm(combined))

    def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
        if edge_attr is None:
            raise ValueError("TimeAwareResidualGAT requires graph.edge_attr")

        x = self._residual_attention_block(
            x, edge_index, edge_attr,
            self.attn1, self.skip1, self.gate1, self.norm1,
        )
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self._residual_attention_block(
            x, edge_index, edge_attr,
            self.attn2, self.skip2, self.gate2, self.norm2,
        )

        return self.classifier(x).squeeze(-1)
```

Update your existing `NodeClassifier.forward` signature to accept the same optional arguments, even though the original three models don’t use `edge_attr`:

```python
def forward(self, x, edge_index, edge_weight=None, edge_attr=None):
    # Keep the existing GCN / SAGE / GAT body here.
    ...
```

Then route the new name in `make_model`:

```python
def make_model(kind: str, input_dim: int, **kwargs):
    if kind.lower() == "temporal_resgat":
        return TimeAwareResidualGAT(input_dim=input_dim, **kwargs)
    return NodeClassifier(kind, input_dim, **kwargs)
```

## 4. Pass edge attributes through `src/training.py`

At **both** model-call sites—during training/validation and in `predict_probabilities`—pass `edge_attr`:

```python
logits = model(
    graph.x,
    graph.edge_index,
    edge_weight=edge_weight,
    edge_attr=getattr(graph, "edge_attr", None),
)
```

For `predict_probabilities`, use:

```python
with torch.no_grad():
    edge_weight = graph.edge_weight if model.kind == "gcn" else None
    logits = model(
        graph.x,
        graph.edge_index,
        edge_weight=edge_weight,
        edge_attr=getattr(graph, "edge_attr", None),
    )
    return logits[: graph.patient_count].sigmoid().cpu().numpy()
```

The temporal model ignores `edge_weight` and uses `edge_attr`; the standard GCN can still use its graph weights.

## 5. Include it in `project2.py`

When building the graph, keep time features enabled:

```python
graph = build_graph(
    samples=samples,
    train_indices=train_idx,
    feature_builder=feature_builder,
    include_cooccurrence=True,
    min_pmi=0.0,
    weight_mode="binary",
    use_time_features=True,
)
```

Add the variant to the model list:

```python
for model_name in [
    "logistic",
    "gcn",
    "sage",
    "gat",
    "temporal_resgat",
]:
    ...
```

Run it using the **same task, patient-level split, node features, and seeds** as the required models. Tune its hyperparameters using validation data only.

## 6. Add the extra-credit ablation in `src/ablations.py`

This checks whether the recency signal helps, rather than just reporting the new architecture’s score:

```python
TEMPORAL_GAT_VARIANTS = [
    {
        "name": "temporal_resgat_with_recency",
        "use_time_features": True,
    },
    {
        "name": "temporal_resgat_without_recency",
        "use_time_features": False,
    },
]

TEMPORAL_GAT_HEAD_COUNTS = [2, 4, 8]
```

Run both variants on the same split and report the same metrics. The second version zeros the time feature while retaining the edge-type feature.

## What to say in the report

Describe the model as a **project-specific time-aware residual GAT variant**. Explain that attention can use both edge type and diagnosis recency, while residual gates preserve a path for the original node features. Don’t claim that the design is novel in the whole research literature; explain which combination or adaptation is your contribution and whether the recency ablation supports it.

For model background, relevant starting points include GAT (Veličković et al., 2018), GraphSAGE (Hamilton et al., 2017), GCNII/residual GNNs (Chen et al., 2020), and temporal graph networks (Rossi et al., 2020). The project brief also asks for at least five relevant, recent studies in the report, so add directly related clinical/EHR graph-prediction papers and verify their bibliographic details before citing them.

No need to re-paste the project-description images. One important organization point: the attached `ehrshot_network_analysis.py` is the Project 1 pipeline. I recommend **leaving it unchanged** and adding a Project 2 notebook plus a matching Python companion script, so the descriptive analysis and the predictive experiment remain reproducible independently.

The following README and report assume the **candidate** task is future CKD diagnosis among women with prior diabetes. Confirm the target code list and event counts before treating that as final.

## 1. README updates

Append or adapt this section in `README.md`. The files listed here are proposed; document them as implemented only after you’ve created and tested them.

````markdown
## Project 2: Predictive Modeling with Graph Neural Networks

Project 2 extends the Project 1 diagnosis-network analysis with a
leakage-controlled prediction experiment. The proposed task is to predict a
newly recorded CKD diagnosis within 12 months among women with a prior recorded
diabetes diagnosis. The exact OMOP concept IDs and eligibility criteria must
be confirmed from the supplied concept vocabulary and feasibility counts before
finalizing the task.

This is a retrospective research exercise. A predicted recorded diagnosis is
not a claim about disease onset, treatment effect, or causation.

### Proposed Project 2 files

```text
├── src/
│   ├── task_definition.py
│   ├── features.py
│   ├── temporal_graph.py
│   ├── models.py
│   ├── training.py
│   ├── evaluation.py
│   └── ablations.py
├── project2.py
├── EHRShot_Project2_Predictive_Modeling.ipynb
└── outputs/
    └── project2/
```
````

The Project 1 script and notebook remain separate and unchanged.

### Prediction protocol

- **Population:** female patients with a diabetes diagnosis before the index
  date, using the same female concept definition as Project 1.
- **Index date:** an eligible visit after the first recorded diabetes
  diagnosis. The prediction task uses only records dated before the index date.
- **Lookback:** the two years before the index date.
- **Outcome:** a target CKD concept recorded in the 365 days after the index
  date. The target concept and its clinically equivalent codes are excluded
  from input features.
- **Follow-up:** require a recorded observation date at or after the end of the
  outcome window. The latest available visit or condition date is only a
  follow-up proxy; it does not establish continuous observation.
- **Censoring:** patients with a recorded death during the outcome window are
  excluded from this binary task. This choice and its limitations must be
  reported.
- **Splits:** patient-disjoint, stratified training, validation, and test sets.
  Use the same split for every model and fixed seeds for repeated runs.
- **Models:** logistic-regression non-graph baseline, GCN, GraphSAGE, GAT, and
  the extra-credit Time-Aware Residual GAT.
- **Primary metric:** AUPRC. Also report AUROC, precision, recall, F1, class
  balance, and confidence intervals. Choose classification thresholds using
  validation data only.

If a target diagnosis is too rare for reliable splits or evaluation, select a
different Project 1-motivated outcome and update this protocol before training
models.

### Leakage safeguards

The prediction features contain only pre-index records. Fit the diagnosis
vocabulary, feature transformations, and any data-derived graph statistics
using training patients only. Construct diagnosis co-occurrence edges from
training patients only. Do not add target or future-outcome edges to the input
graph. Keep patient-level identifiers out of exported deliverables.

The Project 1 graph currently includes all-time diagnosis co-occurrences and a
mortality node based on recorded death status. It is a descriptive artifact,
not a leakage-safe Project 2 training graph.

### Running Project 2

Install PyTorch using instructions appropriate for your operating system and
Python environment, then install the remaining dependencies:

```bash
pip install scikit-learn torch-geometric
```

Run the Project 2 pipeline from the repository root, supplying the verified
OMOP concept IDs:

```bash
python project2.py \
  --diabetes-ids ID1,ID2 \
  --target-ids ID3,ID4 \
  --exclude-from-features ID3,ID4,ID5
```

Replace the example IDs with the reviewed concept IDs and equivalent or
descendant codes used by the final task definition.

### Project 2 outputs

The pipeline writes results under `outputs/project2/`, including model-run
metrics, aggregated metrics, training histories, a split manifest, and graph
and feature artifacts. Do not export patient identifiers. Treat patient-level
feature matrices and graph artifacts as potentially sensitive; follow the
dataset’s access and sharing rules.

The notebook is for inspection and reporting. The Python modules and
`project2.py` are the canonical implementation.

### Extra credit: Time-Aware Residual GAT

The selected extra-credit option is a project-specific GNN variant: a
Time-Aware Residual GAT. Its patient–diagnosis edges encode diagnosis recency,
and gated residual connections combine attention messages with original node
features. Compare it with all required models on the same task and split, and
include a temporal-feature ablation that zeros the recency signal.

This is a custom adaptation of established graph-attention, residual, and
temporal-graph ideas; do not claim it is globally novel. Cite the source papers
that motivate the architecture and report whether the temporal edge features
improve results. The extra-credit options in the project description cannot be
combined for additional credit; this README describes Option A only.

### Data and interpretation limitations

The available repository tables include people, conditions, visits, death, and
concept metadata. No medication, laboratory, or observation-period table is
present in this repository. Results therefore reflect recorded condition
codes, the available observation proxy, and the selected cohort. They should
not be interpreted as causal effects or clinical recommendations.

````

Also add the new files to the existing **Project structure** section after implementing them. Avoid advertising a command that does not yet work.

## 2. Project 2 notebook updates

I’d add a new `EHRShot_Project2_Predictive_Modeling.ipynb` rather than changing the existing Project 1 notebook. The cells below are the notebook content in readable Python form. A matching pure-Python version follows.

### Notebook Markdown cell: purpose and protocol

```markdown
# Project 2 — Predictive Modeling with Graph Neural Networks

This notebook evaluates whether pre-index diagnosis history and diagnosis
relationships improve prediction of a future recorded diagnosis.

**Candidate task:** among women with a prior recorded diabetes diagnosis and
no CKD diagnosis before the index date, predict a newly recorded CKD diagnosis
in the following 365 days.

The target concept list and cohort size must be verified before interpreting
any results. This is a research experiment using recorded-care associations,
not a clinical decision tool or causal analysis.

The prediction graph is built without future outcomes. Shared diagnosis
co-occurrence edges and learned preprocessing statistics are derived from
training patients only. Each patient's input history is restricted to
pre-index records.
````

### Code cell: setup and task configuration

```python
# %%
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

PROJECT_ROOT = Path.cwd()
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "project2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

sys.path.insert(0, str(PROJECT_ROOT))

from project2 import read_tables, parse_ids
from task_definition import build_examples

# Fill these with verified concept IDs from the supplied vocabulary.
# Include clinically equivalent target codes in TARGET_IDS.
DIABETES_IDS = set()
TARGET_IDS = set()
EXCLUDE_FROM_FEATURES = set()

assert DIABETES_IDS, "Set DIABETES_IDS after reviewing the concept vocabulary."
assert TARGET_IDS, "Set TARGET_IDS after reviewing the concept vocabulary."

# Always exclude target codes from features.
EXCLUDE_FROM_FEATURES |= TARGET_IDS
```

### Code cell: construct examples and inspect feasibility

```python
# %%
tables = read_tables(DATA_DIR)

samples = build_examples(
    tables=tables,
    diabetes_ids={str(code) for code in DIABETES_IDS},
    target_ids={str(code) for code in TARGET_IDS},
    exclude_from_features={str(code) for code in EXCLUDE_FROM_FEATURES},
    lookback_days=730,
    horizon_days=365,
)

print(f"Eligible patients: {len(samples):,}")
print(f"Positive cases: {int(samples['label'].sum()):,}")
print(f"Positive rate: {samples['label'].mean():.3%}")
print("\nLabel counts:")
display(samples["label"].value_counts().rename(index={0: "negative", 1: "positive"}))

print("\nExamples by subgroup:")
display(
    samples.groupby("subgroup")["label"]
    .agg(["size", "sum", "mean"])
    .rename(columns={"size": "patients", "sum": "positive_cases",
                     "mean": "positive_rate"})
    .sort_values("patients", ascending=False)
)
```

**Do not proceed automatically if the positive count is too small.** Decide whether to change the target, outcome horizon, or task before model training; document any change.

### Code cell: run the core comparison

```python
# %%
import sys
from project2 import main as run_project2

cli_args = [
    "project2.py",
    "--data-dir", str(DATA_DIR),
    "--output-dir", str(OUTPUT_DIR),
    "--diabetes-ids", ",".join(sorted(DIABETES_IDS)),
    "--target-ids", ",".join(sorted(TARGET_IDS)),
    "--exclude-from-features", ",".join(sorted(EXCLUDE_FROM_FEATURES)),
    "--seeds", "42,43,44",
    "--device", "cpu",
]

# The pipeline parses command-line arguments. Set them explicitly in the notebook.
old_argv = sys.argv
try:
    sys.argv = cli_args
    run_project2()
finally:
    sys.argv = old_argv
```

The pipeline needs to write `test_predictions.csv` if the notebook is to plot test-set PR/ROC curves and confusion matrices. Add this inside `project2.py`, near the existing `run_rows` initialization:

```python
prediction_rows = []
```

After test metrics are computed for a model and seed, add:

```python
for sample_index, probability in zip(test_idx, test_probs):
    prediction_rows.append({
        "model": model_name,
        "seed": seed,
        "sample_index": int(sample_index),
        "label": int(labels[sample_index]),
        "probability": float(probability),
        "threshold": float(threshold),
    })
```

After the model loops, save predictions **without patient IDs**:

```python
pd.DataFrame(prediction_rows).to_csv(
    args.output_dir / "test_predictions.csv",
    index=False,
)
```

### Code cell: performance table and plot

```python
# %%
runs = pd.read_csv(OUTPUT_DIR / "model_runs.csv")

metric_columns = ["auprc", "auroc", "precision", "recall", "f1"]
summary = runs.groupby("model")[metric_columns].agg(["mean", "std"])
display(summary)

mean_auprc = runs.groupby("model")["auprc"].mean().sort_values()
std_auprc = runs.groupby("model")["auprc"].std().reindex(mean_auprc.index)

ax = mean_auprc.plot.bar(
    yerr=std_auprc,
    capsize=4,
    ylabel="Test AUPRC",
    title="Test AUPRC across seeds",
    ylim=(0, 1),
)
ax.set_xlabel("Model")
plt.tight_layout()
plt.show()
```

### Code cell: training curves

```python
# %%
history_paths = sorted(OUTPUT_DIR.glob("history_*_seed*.csv"))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for path in history_paths:
    history = pd.read_csv(path)
    label = path.stem.replace("history_", "")

    axes[0].plot(history["epoch"], history["train_loss"], label=label)
    axes[1].plot(history["epoch"], history["val_auprc"], label=label)

axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
axes[1].set(title="Validation AUPRC", xlabel="Epoch", ylabel="AUPRC")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()
```

### Code cell: PR and ROC plots

Use one fixed seed for the displayed curves. Do not concatenate predictions from different seeds as if they were independent test examples.

```python
# %%
predictions = pd.read_csv(OUTPUT_DIR / "test_predictions.csv")
plot_seed = 42
seed_predictions = predictions[predictions["seed"] == plot_seed]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for model_name, group in seed_predictions.groupby("model"):
    PrecisionRecallDisplay.from_predictions(
        group["label"],
        group["probability"],
        name=model_name,
        ax=axes[0],
    )
    if group["label"].nunique() == 2:
        RocCurveDisplay.from_predictions(
            group["label"],
            group["probability"],
            name=model_name,
            ax=axes[1],
        )

axes[0].set_title(f"Test precision–recall curves, seed {plot_seed}")
axes[1].set_title(f"Test ROC curves, seed {plot_seed}")
plt.tight_layout()
plt.show()
```

### Code cell: confusion matrices and subgroup results

```python
# %%
fig, axes = plt.subplots(
    1, seed_predictions["model"].nunique(),
    figsize=(4 * seed_predictions["model"].nunique(), 4),
    squeeze=False,
)

for ax, (model_name, group) in zip(
    axes[0], seed_predictions.groupby("model")
):
    threshold = float(group["threshold"].iloc[0])
    ConfusionMatrixDisplay.from_predictions(
        group["label"],
        group["probability"] >= threshold,
        display_labels=["No recorded CKD", "Recorded CKD"],
        ax=ax,
        colorbar=False,
    )
    ax.set_title(model_name)

plt.tight_layout()
plt.show()

# Join subgroup labels in memory only; don't export patient identifiers.
subgroup_lookup = samples[["subgroup"]].reset_index(names="sample_index")
subgroup_predictions = seed_predictions.merge(
    subgroup_lookup, on="sample_index", how="left"
)

subgroup_counts = (
    subgroup_predictions.groupby(["model", "subgroup"])["label"]
    .agg(patients="size", positive_cases="sum", positive_rate="mean")
    .reset_index()
)
display(subgroup_counts)
```

Treat subgroup estimates with very small counts as unstable; report those counts and avoid over-interpreting differences.

### Code cell: extra-credit recency ablation

```python
# %%
# Run the same train/validation/test splits for both variants.
# The project2 pipeline/ablation runner must save this file after running:
#   temporal_resgat_with_recency
#   temporal_resgat_without_recency
#
# These variants should differ only in whether normalized time-gap edge
# features are provided to the Time-Aware Residual GAT.

ablation_path = OUTPUT_DIR / "temporal_recency_ablation.csv"
if ablation_path.exists():
    display(pd.read_csv(ablation_path))
else:
    print(
        "Run the temporal recency ablation and save its metrics to "
        f"{ablation_path}."
    )
```

### Suggested final notebook Markdown cell

```markdown
## Interpretation checklist

- Did any GNN improve over logistic regression on the same split and features?
- Was the ranking stable across seeds?
- Did performance change when diagnosis co-occurrence edges were removed or
  rewired?
- Did temporal edge features improve the Time-Aware Residual GAT over its
  time-disabled version?
- Which age or race/ethnicity subgroup counts were too small for reliable
  interpretation?
- Interpret all findings as recorded-care associations, not causal effects.
```

### Pure-Python companion

To mirror the notebook without replacing Project 1’s `ehrshot_network_analysis.py`, put the same setup and pipeline call in a new file named, for example, `ehrshot_project2_analysis.py`:

```python
# %%
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "project2"

# Replace with reviewed OMOP concept IDs before running.
DIABETES_IDS = set()
TARGET_IDS = set()
EXCLUDE_FROM_FEATURES = set()

assert DIABETES_IDS, "Set DIABETES_IDS after reviewing the concept vocabulary."
assert TARGET_IDS, "Set TARGET_IDS after reviewing the concept vocabulary."

EXCLUDE_FROM_FEATURES |= TARGET_IDS
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from project2 import main as run_project2

cli_args = [
    "project2.py",
    "--data-dir", str(DATA_DIR),
    "--output-dir", str(OUTPUT_DIR),
    "--diabetes-ids", ",".join(sorted(DIABETES_IDS)),
    "--target-ids", ",".join(sorted(TARGET_IDS)),
    "--exclude-from-features", ",".join(sorted(EXCLUDE_FROM_FEATURES)),
    "--seeds", "42,43,44",
    "--device", "cpu",
]

old_argv = sys.argv
try:
    sys.argv = cli_args
    run_project2()
finally:
    sys.argv = old_argv


# %%
import matplotlib.pyplot as plt
import pandas as pd

runs = pd.read_csv(OUTPUT_DIR / "model_runs.csv")
predictions = pd.read_csv(OUTPUT_DIR / "test_predictions.csv")

print(runs.groupby("model")[["auprc", "auroc", "precision", "recall", "f1"]]
      .agg(["mean", "std"]))

runs.groupby("model")["auprc"].mean().sort_values().plot.bar(
    ylabel="Test AUPRC",
    title="Test AUPRC across seeds",
)
plt.tight_layout()
plt.show()
```

The companion assumes the `src/` modules and `project2.py` from the earlier scaffold exist. It does **not** replace or modify the Project 1 script.

## 3. Report draft in Markdown

This draft includes methods and interpretation language, but **does not invent cohort counts, findings, or scores**. Replace every bracketed item after running the experiment. You can use the project-description images already provided; no need to re-paste them.

```markdown
# Leakage-Safe Prediction of Future Recorded Diagnoses with Graph Neural Networks

## Abstract

Electronic health records contain longitudinal diagnosis histories and
relationships among recorded conditions. This project extends a descriptive
Project 1 diagnosis-network analysis into a leakage-controlled prediction
experiment. The candidate task is to predict a newly recorded chronic kidney
disease (CKD) diagnosis within 12 months among women with a prior recorded
diabetes diagnosis and no CKD code at the prediction time.

We compare logistic regression with a graph convolutional network (GCN),
GraphSAGE, a graph attention network (GAT), and a project-specific Time-Aware
Residual GAT. Inputs are restricted to pre-index diagnosis history and
available age information. Diagnosis co-occurrence statistics and shared
diagnosis-network edges are constructed using training patients only. Models
are evaluated with patient-disjoint train, validation, and test splits and
repeated random seeds. AUPRC is the primary metric because [insert observed
class balance]. The main result was [insert result after evaluation]. These
results describe associations in recorded care and do not establish disease
onset, causation, or clinical utility.

## 1. Introduction

Electronic health records (EHRs) provide longitudinal records of diagnoses
and visits. Diagnosis events are not independent: conditions can co-occur
within visits, recur over time, and connect otherwise distinct parts of a
patient population’s diagnosis network. A conventional tabular model can use
patient-level diagnosis features, while a graph neural network (GNN) can also
aggregate information over relationships represented in a graph.

Project 1 constructed diagnosis co-occurrence networks for female demographic
cohorts and compared their structure. The prediction task in this project is
motivated by [insert a specific Project 1 result after reviewing the actual
outputs—for example, a prominent condition community, a bridge diagnosis, or
a between-cohort network difference]. We do not assume that a central or
frequent diagnosis is causal or predictive; it motivates the question to be
tested.

The candidate research question is:

> Among women with a recorded diabetes diagnosis and no CKD diagnosis before
> the index date, can pre-index diagnosis history and graph structure improve
> prediction of a newly recorded CKD diagnosis within the following 12 months,
> compared with logistic regression using the same patient-level features?

The prediction target is a future **recorded code**, not the biological onset
of CKD. The experiment compares GCN, GraphSAGE, GAT, and a custom
Time-Aware Residual GAT against a non-graph logistic-regression baseline.
The goal is to determine whether graph structure or diagnosis recency adds
predictive value under a patient-disjoint evaluation protocol.

The contributions are:

1. A temporal, leakage-conscious prediction task derived from the available
   OMOP condition, person, and visit tables.
2. A common patient-level split and feature pipeline for comparing graph and
   non-graph models.
3. A project-specific time-aware residual attention model and controlled
   ablations of its temporal input.
4. An analysis of model performance, graph design, and limitations in the
   context of recorded-care associations.

## 2. Related Work

Graph learning has been used to represent relationships among diseases,
patients, visits, and medical concepts in EHR data. Lu, Han, and Ning propose
a context-aware health-event prediction framework built around dynamic
disease graphs and transition functions. Their work motivates evaluating
disease relationships as potentially useful prediction context, while also
highlighting that disease representations can change over time
([Lu et al., 2022](https://doi.org/10.1609/aaai.v36i4.20380)).

Xu et al. study hypergraph-based EHR prediction and reasoning. Their work is
relevant because a visit may contain higher-order combinations of codes that
are not fully represented by pairwise diagnosis edges
([Xu et al., 2022](https://proceedings.mlr.press/v193/xu22a/xu22a.pdf)).
The present project uses a simpler pairwise co-occurrence representation,
which is easier to construct from the available tables but may omit
higher-order relationships.

SeqCare uses an external medical knowledge graph in a sequential diagnosis
prediction framework and addresses noise and label imbalance in graph-based
clinical prediction ([Xu et al., 2023](https://doi.org/10.1145/3543507.3583543)).
Unlike that approach, this project’s shared disease relationships are
estimated from the available training patients rather than from a separate
external knowledge graph. This makes training-only edge construction and
evaluation leakage safeguards central to the design.

Recent reviews describe the range of graph neural network applications and
validation challenges in EHR risk prediction. Boll et al. survey clinical
risk-prediction GNN research and report recurring concerns related to
heterogeneous EHR data, interpretability, and validation
([Boll et al., 2024](https://doi.org/10.1016/j.jbi.2024.104616)). Lu and Uddin
review graph machine learning for disease prediction using electronic health
data, including node-classification and link-prediction formulations
([Lu and Uddin, 2023](https://doi.org/10.3390/healthcare11071031)). These
reviews motivate comparing against a non-graph model rather than assuming
that graph structure is beneficial.

The EHRSHOT benchmark defines longitudinal clinical prediction tasks and
provides an example of a reproducible EHR evaluation protocol
([Wornow et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d42db1f74df54cb992b3956eb7f15a6f-Abstract.html)).
The present experiment uses the data available in this repository and does
not claim to reproduce the full benchmark or its canonical tasks.

CKD-specific graph prediction work also provides domain context. Rao et al.
compare graph and tabular approaches for CKD progression prediction
([Rao et al., 2023](https://doi.org/10.3390/diagnostics13121981)). Their work
supports including both graph and non-graph comparisons, but differences in
data, CKD definition, features, and evaluation make direct performance
comparisons inappropriate.

The project-specific model draws on attention-based message passing and
temporal edge information. Its contribution is the implementation and
evaluation of a recency-aware residual attention variant for this task, not a
claim that temporal graph attention or residual connections are new in
general. The model’s value is assessed empirically through a time-feature
ablation and comparison against the required baselines.

## 3. Graph Construction

### 3.1 Data and cohort

The analysis uses the repository’s OMOP tables: `person.csv`,
`condition_occurrence.csv`, `visit_occurrence.csv`, `death.csv`, and
`concept.csv` where available. The cohort is restricted to patients meeting
the Project 1 female concept definition and having a diabetes diagnosis
recorded before the prediction time.

The final diabetes and CKD concept lists are
[insert reviewed concept IDs, concept names, and code-selection rationale].
Equivalent and descendant target codes are
[insert how they were identified]. The analysis excludes patients with a
target CKD code recorded before or on the index date.

### 3.2 Index date, lookback, and outcome

The index date is [insert precise definition, matching the implemented
pipeline]. Features use condition records from the
[insert implemented lookback window] before the index date. The outcome is a
target CKD code recorded in the [insert implemented prediction horizon] after
the index date.

The negative class requires evidence of observation through the end of the
prediction horizon. Because the available repository has no explicit
observation-period table, the last available visit or condition date is used
as a follow-up proxy. Patients with recorded death during the outcome window
are [insert the implemented policy]. This proxy does not prove continuous
observation and can introduce selection bias.

### 3.3 Nodes, features, and edges

The prediction graph contains patient nodes and diagnosis nodes. Patient
features include pre-index diagnosis indicators and age at the index date,
where available. Race and ethnicity are retained for subgroup reporting, not
used as prediction features in the primary experiment.

Patient–diagnosis links represent diagnoses recorded in the patient’s
pre-index history. Diagnosis–diagnosis edges represent co-occurrence among
training patients’ pre-index histories. The graph’s concept vocabulary,
co-occurrence counts, PMI values, edge filters, and any structural features
are fitted or computed from training patients only.

Patient-history edges for validation and test patients use only each
patient’s own pre-index history. They do not contribute to shared
diagnosis–diagnosis co-occurrence statistics. No future diagnosis, target
label, or post-index edge is used as a model input.

The Project 1 graph is descriptive and is not directly used as the predictive
graph: it was constructed from all available records and includes a mortality
node based on recorded death status.

### 3.4 Leakage safeguards

The prediction time, input window, and outcome window are fixed before
training. Patient splits are disjoint. Diagnosis vocabularies and
preprocessing transformations are fitted on training patients only. Model
selection and threshold selection use validation data only. The test set is
used for final evaluation only.

For target-code prediction, target and equivalent codes are removed from
input features. For graph construction, no future target edges are included.
The same task definition, splits, and patient-level features are used for the
required model comparisons.

## 4. Model Details

### 4.1 Models

The non-graph baseline is logistic regression trained on the patient-level
feature matrix. The graph baselines are GCN, GraphSAGE, and GAT. All required
models use the same outcome definition, train/validation/test split, and
patient-level feature construction. The GNNs are evaluated on the same graph
construction for the primary comparison.

The extra-credit Time-Aware Residual GAT uses edge attributes to distinguish
patient–diagnosis history edges from diagnosis co-occurrence edges and to
encode the recency of each prior diagnosis. Gated residual connections
combine attention-derived messages with projected original node features.
Its time-disabled version sets the edge-recency feature to zero while
retaining the rest of the model and experiment.

This architecture is a project-specific adaptation inspired by
time-aware/graph-attention methods. It is not presented as a globally novel
architecture.

### 4.2 Training and validation

Patients are split into training, validation, and test sets using a
patient-disjoint, stratified protocol of
[insert actual percentages and split implementation]. All models use seeds
[insert seeds]. Hyperparameters are selected using validation performance;
early stopping monitors validation AUPRC. The final classification threshold
is selected on validation data and then held fixed on test data.

The reported hyperparameter search includes
[insert actual optimizer, learning-rate, hidden-dimension, dropout, layer,
head, and weight-decay search]. The selected settings are
[insert best settings for each model]. Training logs and curves are saved
with the experiment outputs.

## 5. Results

### 5.1 Cohort and class balance

After applying the cohort definition and follow-up requirements, the analysis
included **[N]** patients: **[N-positive]** positive and **[N-negative]**
negative, for a positive rate of **[x%]**. The train, validation, and test
sets contained **[counts]** patients and **[positive counts]** positive
cases, respectively.

| Split      | Patients | Positive cases | Positive rate |
| ---------- | -------: | -------------: | ------------: |
| Train      |      [ ] |            [ ] |           [ ] |
| Validation |      [ ] |            [ ] |           [ ] |
| Test       |      [ ] |            [ ] |           [ ] |

### 5.2 Main model comparison

AUPRC is the primary metric because the test outcome prevalence is
[insert prevalence and justification]. AUROC, precision, recall, and F1 are
reported as secondary metrics. Values are mean ± standard deviation over
[insert number] runs.

| Model                   | AUPRC | AUROC | Precision | Recall |  F1 |
| ----------------------- | ----: | ----: | --------: | -----: | --: |
| Logistic regression     |   [ ] |   [ ] |       [ ] |    [ ] | [ ] |
| GCN                     |   [ ] |   [ ] |       [ ] |    [ ] | [ ] |
| GraphSAGE               |   [ ] |   [ ] |       [ ] |    [ ] | [ ] |
| GAT                     |   [ ] |   [ ] |       [ ] |    [ ] | [ ] |
| Time-Aware Residual GAT |   [ ] |   [ ] |       [ ] |    [ ] | [ ] |

The strongest test AUPRC was observed for **[model]**. Relative to logistic
regression, **[describe measured change, including uncertainty]**. These
results [do/do not] suggest that the evaluated graph representation adds
predictive value beyond the non-graph baseline. They do not establish that
graph information would improve clinical decisions.

### 5.3 Uncertainty and visualizations

Report the confidence-interval method and show its results:
[insert bootstrap method, interval level, and AUPRC interval]. Include
training-loss and validation-AUPRC curves, test PR and ROC curves, and
confusion matrices at thresholds selected on validation data. Explain class
balance and any metric limitations.

## 6. Experimental Analysis

### 6.1 Feature ablation

Compare diagnosis-only features with diagnosis plus age. The measured change
was **[insert result]**. The available repository does not include medication
or laboratory tables, so those feature ablations are not available here.

### 6.2 Graph-structure ablation

Compare the patient-history graph with and without diagnosis co-occurrence
edges, and evaluate the selected edge threshold or weighting. The measured
changes were **[insert results]**. Describe which other settings were held
fixed.

### 6.3 Structure null model

Compare the real diagnosis co-occurrence graph with a shuffled or
degree-preserving rewired graph. The null model produced **[insert results]**.
This experiment tests whether the observed topology carries predictive
information beyond the selected null structure; it does not establish a
clinical mechanism.

### 6.4 Model ablation and extra-credit recency analysis

Vary GNN depth, aggregation, or GAT attention heads while holding other
choices fixed. The best model configuration was **[insert result]**.

For the extra-credit model, compare the Time-Aware Residual GAT with its
time-recency feature enabled and disabled:

| Variant                | AUPRC | AUROC | Interpretation |
| ---------------------- | ----: | ----: | -------------- |
| Time features enabled  |   [ ] |   [ ] | [ ]            |
| Time features disabled |   [ ] |   [ ] | [ ]            |

A performance change of **[insert result]** indicates
[describe the observed effect, without claiming a mechanism unsupported by
the experiment].

### 6.5 Scale and subgroup experiments

Compare training subsets of **[insert fractions]** and report performance
across available age or race/ethnicity subgroups where counts allow. Include
subgroup sizes and positive counts. Results for small groups are unstable and
should not be interpreted as definitive evidence of performance parity or
disparity.

## 7. Interpretation and Conclusion

This experiment evaluates whether pre-index recorded diagnoses and
training-derived diagnosis relationships help predict a subsequent recorded
CKD code. The main finding was **[insert actual, uncertainty-aware summary]**.
The graph [did/did not] improve performance beyond the non-graph baseline
under the tested split and feature set. The time-recency ablation
[did/did not] improve the Time-Aware Residual GAT.

The outcome is a recorded diagnosis, not a verified date of biological onset.
The analysis is observational and does not support causal claims or clinical
recommendations. Relevant limitations include code completeness, cohort
selection, the follow-up proxy, potentially sparse labels, the absence of
medication and laboratory inputs, and evaluation on a single available data
source. Future work could validate the task on an independently accessed
benchmark, refine the observation-period definition, and assess whether the
findings replicate under another cohort and split protocol.

## References

1. Lu, C. H., Han, T., & Ning, Y. (2022). _Context-Aware Health Event
   Prediction via Transition Functions on Dynamic Disease Graphs_.
   Proceedings of AAAI. https://doi.org/10.1609/aaai.v36i4.20380

2. Xu, R., Yu, Y., Zhang, C., Ali, M. K., Ho, J. C., & Yang, C. (2022).
   _Counterfactual and Factual Reasoning over Hypergraphs for Interpretable
   Clinical Predictions on EHR_. Machine Learning for Health.
   https://proceedings.mlr.press/v193/xu22a/xu22a.pdf

3. Xu, Y., Chu, X., Yang, K., Wang, Z., et al. (2023). _SeqCare: Sequential
   Training with External Medical Knowledge Graph for Diagnosis Prediction
   in Healthcare Data_. The Web Conference.
   https://doi.org/10.1145/3543507.3583543

4. Wornow, M., Thapa, R., Steinberg, E., Fries, J. A., & Shah, N. H. (2023).
   _EHRSHOT: An EHR Benchmark for Few-Shot Evaluation of Foundation Models_.
   NeurIPS Datasets and Benchmarks.
   https://proceedings.neurips.cc/paper_files/paper/2023/hash/d42db1f74df54cb992b3956eb7f15a6f-Abstract.html

5. Boll, H. O., et al. (2024). _Graph neural networks for clinical risk
   prediction based on electronic health records: A survey_. Journal of
   Biomedical Informatics. https://doi.org/10.1016/j.jbi.2024.104616

6. Rao, P. K., et al. (2023). _Fusion of Graph and Tabular Deep Learning
   Models for Predicting Chronic Kidney Disease_. Diagnostics.
   https://doi.org/10.3390/diagnostics13121981

7. Lu, H., & Uddin, S. (2023). _Disease Prediction Using Graph Machine
   Learning Based on Electronic Health Data: A Review of Approaches and
   Trends_. Healthcare. https://doi.org/10.3390/healthcare11071031
```

Before submitting, verify the target concept list, confirm the exact bibliographic details and relevance of each citation, replace every bracketed placeholder with measured results, and make sure the report describes the code you actually ran.
