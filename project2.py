from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
)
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

DEFAULT_DIABETES_IDS = "201826,4193704"
DEFAULT_TARGET_IDS = (
    "46271022,443614,443601,443597,45763854,45763855,443612,"
    "443611,43531578,44782429,44782690,44784621,44782728,43021852"
)
DEFAULT_EXCLUDE_IDS = DEFAULT_TARGET_IDS + ",45768812,443731,192279,200687,198124,0"

# Hyperparameter search grid required by Section 9 Task 4c
GNN_HP_GRID = {
    "hidden_dim": [32, 64],
    "learning_rate": [1e-3, 3e-3],
    "dropout": [0.2, 0.4],
    "weight_decay": [1e-4],
    "layers": [2],
    "optimizer": ["Adam"],
    "batch_size": ["full_graph"],
}

LOGISTIC_C_GRID = [0.1, 1.0, 10.0]


def parse_ids(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def split_indices(labels: np.ndarray, seed: int):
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


def read_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "person": pd.read_csv(data_dir / "person.csv", dtype={"person_id": "string"}),
        "condition_occurrence": pd.read_csv(
            data_dir / "condition_occurrence.csv",
            dtype={"person_id": "string", "condition_concept_id": "string"},
            low_memory=False,
        ),
        "visit_occurrence": pd.read_csv(
            data_dir / "visit_occurrence.csv", dtype={"person_id": "string"}
        ),
        "death": pd.read_csv(data_dir / "death.csv", dtype={"person_id": "string"}),
    }


def export_graph_artifacts(
    graph,
    feature_builder: FeatureBuilder,
    samples: pd.DataFrame,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    output_dir: Path,
    thresholds_metadata: dict,
) -> None:
    """Save node list, edge list, feature matrices, and construction thresholds."""
    train_set, val_set = set(train_idx.tolist()), set(val_idx.tolist())
    splits = [
        "train" if i in train_set else "validation" if i in val_set else "test"
        for i in range(len(samples))
    ]

    # 1. Split manifest (de-identified sample indices only)
    pd.DataFrame(
        {
            "sample_index": np.arange(len(samples)),
            "split": splits,
            "label": labels,
            "subgroup": samples["subgroup"].to_numpy(),
        }
    ).to_csv(output_dir / "split_manifest.csv", index=False)

    # 2. Node list (patient nodes + training-vocabulary diagnosis nodes)
    node_rows = []
    for i in range(graph.patient_count):
        node_rows.append(
            {
                "node_index": i,
                "node_id": f"PATIENT_{i}",
                "node_type": "patient",
                "split": splits[i],
                "condition_concept_id": pd.NA,
            }
        )
    for diag_offset, code in enumerate(graph.diagnosis_ids):
        node_idx = graph.diagnosis_offset + diag_offset
        node_rows.append(
            {
                "node_index": node_idx,
                "node_id": f"CONDITION_{code}",
                "node_type": "condition",
                "split": "train_vocabulary",
                "condition_concept_id": str(code),
            }
        )
    pd.DataFrame(node_rows).to_csv(output_dir / "nodes.csv", index=False)

    # 3. Edge list with edge types, weights, and recency attributes
    assert graph.x is not None
    assert graph.edge_index is not None
    assert graph.edge_weight is not None
    assert graph.edge_attr is not None
    edge_index_np = graph.edge_index.cpu().numpy()
    edge_weight_np = graph.edge_weight.cpu().numpy()
    edge_attr_np = graph.edge_attr.cpu().numpy()
    edge_rows = []
    for e_idx in range(edge_index_np.shape[1]):
        src = int(edge_index_np[0, e_idx])
        dst = int(edge_index_np[1, e_idx])
        is_patient_edge = float(edge_attr_np[e_idx, 0]) == 1.0
        edge_rows.append(
            {
                "source_index": src,
                "target_index": dst,
                "edge_type": (
                    "diagnosis_to_patient_history"
                    if is_patient_edge
                    else "diagnosis_cooccurrence_train_only"
                ),
                "weight": float(edge_weight_np[e_idx]),
                "is_patient_edge": float(edge_attr_np[e_idx, 0]),
                "normalized_log_recency": float(edge_attr_np[e_idx, 1]),
            }
        )
    pd.DataFrame(edge_rows).to_csv(output_dir / "edges.csv", index=False)

    # 4. Feature matrices & feature names
    features_np = graph.x.cpu().numpy()
    np.savez_compressed(
        output_dir / "graph_features.npz",
        features=features_np,
        patient_features=features_np[: graph.patient_count],
        edge_index=edge_index_np,
        edge_weight=edge_weight_np,
        edge_attr=edge_attr_np,
    )
    pd.DataFrame(
        {
            "feature_index": np.arange(len(feature_builder.feature_names)),
            "feature_name": feature_builder.feature_names,
        }
    ).to_csv(output_dir / "feature_names.csv", index=False)

    # 5. Graph construction thresholds & metadata JSON
    thresholds_metadata = {
        **thresholds_metadata,
        "total_nodes": int(features_np.shape[0]),
        "patient_nodes": int(graph.patient_count),
        "diagnosis_nodes": len(graph.diagnosis_ids),
        "total_directed_edges": int(edge_index_np.shape[1]),
        "cooccurrence_directed_edges": int(graph.cooc_edge_index.shape[1]),
        "feature_dimension": int(features_np.shape[1]),
    }
    with open(output_dir / "graph_construction_thresholds.json", "w") as f:
        json.dump(thresholds_metadata, f, indent=2)


def run_ablations(
    samples: pd.DataFrame,
    labels: np.ndarray,
    seeds: list[int],
    best_hps: dict[str, dict],
    output_dir: Path,
    device: str,
) -> None:
    """Execute required Section 8 / Section 6 ablations and save CSV summaries."""
    experiments: list[tuple[str, str, str, dict[str, Any], dict[str, Any]]] = [
        ("A. Node Features", "diagnoses_and_age", "sage", {"include_age": True}, {}),
        ("A. Node Features", "diagnoses_only", "sage", {"include_age": False}, {}),
        (
            "B. Graph Structure",
            "cooccurrence_binary",
            "gcn",
            {"include_age": True},
            {"include_cooccurrence": True, "weight_mode": "binary"},
        ),
        (
            "B. Graph Structure",
            "cooccurrence_pmi_gcn",
            "gcn",
            {"include_age": True},
            {"include_cooccurrence": True, "weight_mode": "pmi"},
        ),
        (
            "B. Graph Structure",
            "patient_history_only",
            "gcn",
            {"include_age": True},
            {"include_cooccurrence": False, "weight_mode": "binary"},
        ),
        (
            "B. Threshold Sensitivity",
            "pmi_threshold_0.25",
            "gcn",
            {"include_age": True},
            {"include_cooccurrence": True, "min_pmi": 0.25},
        ),
        (
            "B. Threshold Sensitivity",
            "pmi_threshold_0.50",
            "gcn",
            {"include_age": True},
            {"include_cooccurrence": True, "min_pmi": 0.50},
        ),
        (
            "C. Scale Sensitivity",
            "train_fraction_0.50",
            "sage",
            {"include_age": True},
            {"train_fraction": 0.50},
        ),
        (
            "D. Null-Model Structure",
            "degree_preserving_null",
            "gcn",
            {"include_age": True},
            {"include_cooccurrence": True, "rewire_cooccurrence": True},
        ),
        (
            "E. Extra-Credit Recency",
            "temporal_resgat_with_recency",
            "temporal_resgat",
            {"include_age": True},
            {"use_time_features": True},
        ),
        (
            "E. Extra-Credit Recency",
            "temporal_resgat_without_recency",
            "temporal_resgat",
            {"include_age": True},
            {"use_time_features": False},
        ),
    ]

    rows = []
    for seed in seeds:
        train_idx, val_idx, test_idx = split_indices(labels, seed)
        for category, variant_name, kind, feat_kw, graph_kw in experiments:
            g_kw: dict[str, Any] = dict(graph_kw)
            frac = float(g_kw.pop("train_fraction", 1.0))
            if frac < 1.0:
                rng = np.random.default_rng(seed)
                pos = train_idx[labels[train_idx] == 1]
                neg = train_idx[labels[train_idx] == 0]
                sub_train = np.concatenate(
                    [
                        rng.choice(
                            pos, size=max(2, int(len(pos) * frac)), replace=False
                        ),
                        rng.choice(
                            neg, size=max(2, int(len(neg) * frac)), replace=False
                        ),
                    ]
                )
            else:
                sub_train = train_idx

            fb = FeatureBuilder(**feat_kw).fit(samples, sub_train)
            graph = build_graph(samples, sub_train, fb, **g_kw)
            hp = best_hps.get(
                kind, {"hidden_dim": 64, "learning_rate": 1e-3, "dropout": 0.3}
            )
            model, _, best_epoch = train_gnn(
                kind=kind,
                graph=graph,
                labels=labels,
                train_indices=sub_train,
                val_indices=val_idx,
                seed=seed,
                hidden_dim=int(hp["hidden_dim"]),
                learning_rate=float(hp["learning_rate"]),
                dropout=float(hp["dropout"]),
                device=device,
            )
            probs = predict_probabilities(model, graph, device=device)
            thresh = choose_threshold(labels[val_idx], probs[val_idx])
            metrics = classification_metrics(labels[test_idx], probs[test_idx], thresh)
            rows.append(
                {
                    "category": category,
                    "variant": variant_name,
                    "model": kind,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    **metrics,
                }
            )

    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(output_dir / "ablation_runs.csv", index=False)
    ablation_summary = ablation_df.groupby(
        ["category", "variant", "model"], sort=False
    )[["auprc", "auroc", "precision", "recall", "f1"]].agg(["mean", "std"])
    ablation_summary.to_csv(output_dir / "ablation_summary.csv")


def save_visualizations(output_dir: Path, plot_seed: int) -> None:
    """Save training curves, PR/ROC curves, and confusion matrices."""
    preds_path = output_dir / "test_predictions.csv"
    if not preds_path.exists():
        return

    preds = pd.read_csv(preds_path)
    seed_preds = preds[preds["seed"] == plot_seed]

    # 1. Training Loss & Validation AUPRC Curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)
    for path in sorted(output_dir.glob(f"history_*_seed{plot_seed}.csv")):
        h = pd.read_csv(path)
        label = path.stem.replace("history_", "").replace(f"_seed{plot_seed}", "")
        axes[0].plot(h["epoch"], h["train_loss"], label=label)
        axes[1].plot(h["epoch"], h["val_auprc"], label=label)
    axes[0].set(
        title=f"Training Loss (Seed {plot_seed})",
        xlabel="Epoch",
        ylabel="Weighted BCE Loss",
    )
    axes[1].set(
        title=f"Validation AUPRC (Seed {plot_seed})",
        xlabel="Epoch",
        ylabel="AUPRC",
    )
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(
        output_dir / f"training_curves_seed{plot_seed}.png", bbox_inches="tight"
    )
    plt.close(fig)

    # 2. Test PR and ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    for model_name, grp in seed_preds.groupby("model"):
        PrecisionRecallDisplay.from_predictions(
            grp["label"], grp["probability"], name=model_name, ax=axes[0]
        )
        if grp["label"].nunique() == 2:
            RocCurveDisplay.from_predictions(
                grp["label"], grp["probability"], name=model_name, ax=axes[1]
            )
    axes[0].set_title(f"Test Precision-Recall Curves (Seed {plot_seed})")
    axes[1].set_title(f"Test ROC Curves (Seed {plot_seed})")
    fig.tight_layout()
    fig.savefig(output_dir / f"pr_roc_curves_seed{plot_seed}.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Confusion Matrices
    models = list(seed_preds.groupby("model"))
    fig, axes = plt.subplots(
        1, len(models), figsize=(3.6 * len(models), 3.6), dpi=300, squeeze=False
    )
    for ax, (model_name, grp) in zip(axes[0], models):
        thr = float(grp["threshold"].iloc[0])
        ConfusionMatrixDisplay.from_predictions(
            grp["label"],
            grp["probability"] >= thr,
            display_labels=["No CKD", "CKD"],
            ax=ax,
            colorbar=False,
        )
        ax.set_title(f"{model_name}\n(thr={thr:.2f})")
    fig.tight_layout()
    fig.savefig(
        output_dir / f"confusion_matrices_seed{plot_seed}.png", bbox_inches="tight"
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "project2"
    )
    parser.add_argument("--diabetes-ids", default=DEFAULT_DIABETES_IDS)
    parser.add_argument("--target-ids", default=DEFAULT_TARGET_IDS)
    parser.add_argument("--exclude-from-features", default=DEFAULT_EXCLUDE_IDS)
    parser.add_argument("--lookback-days", type=int, default=730)
    parser.add_argument("--horizon-days", type=int, default=365)
    parser.add_argument("--min-concept-count", type=int, default=2)
    parser.add_argument("--max-features", type=int, default=2000)
    parser.add_argument("--min-pmi", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--skip-ablations", action="store_true")
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(",")]
    tables = read_tables(args.data_dir)
    diabetes_ids = parse_ids(args.diabetes_ids)
    target_ids = parse_ids(args.target_ids)
    exclude_ids = parse_ids(args.exclude_from_features) | target_ids

    samples = build_examples(
        tables=tables,
        diabetes_ids=diabetes_ids,
        target_ids=target_ids,
        exclude_from_features=exclude_ids,
        lookback_days=args.lookback_days,
        horizon_days=args.horizon_days,
    )
    labels = samples["label"].to_numpy(dtype=np.int64)

    positive_count = int(labels.sum())
    if positive_count < 50:
        warnings.warn(
            f"Only {positive_count} positive examples are available. "
            "Split-level model metrics and subgroup estimates may be unstable.",
            RuntimeWarning,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    thresholds_metadata = {
        "diabetes_concept_ids": sorted(diabetes_ids),
        "target_ckd_concept_ids": sorted(target_ids),
        "excluded_feature_concept_ids": sorted(exclude_ids),
        "lookback_days": args.lookback_days,
        "horizon_days": args.horizon_days,
        "min_concept_patient_count_train": args.min_concept_count,
        "max_vocabulary_features": args.max_features,
        "min_pmi_threshold": args.min_pmi,
        "default_weight_mode": "binary",
        "use_time_features": True,
        "random_seeds": seeds,
    }

    # Step 1: Hyperparameter tuning on the canonical primary seed validation split
    primary_seed = seeds[0]
    train_0, val_0, test_0 = split_indices(labels, primary_seed)
    fb_0 = FeatureBuilder(
        min_count=args.min_concept_count, max_features=args.max_features
    ).fit(samples, train_0)
    graph_0 = build_graph(
        samples=samples,
        train_indices=train_0,
        feature_builder=fb_0,
        include_cooccurrence=True,
        min_pmi=args.min_pmi,
        weight_mode="binary",
        use_time_features=True,
        lookback_days=args.lookback_days,
    )
    export_graph_artifacts(
        graph=graph_0,
        feature_builder=fb_0,
        samples=samples,
        labels=labels,
        train_idx=train_0,
        val_idx=val_0,
        test_idx=test_0,
        output_dir=args.output_dir,
        thresholds_metadata=thresholds_metadata,
    )

    assert graph_0.x is not None
    patient_x_0 = graph_0.x[: graph_0.patient_count].cpu().numpy()
    hp_records = []
    best_hps: dict[str, dict] = {}

    # Tune Logistic Regression C on validation AUPRC
    best_log_score = -1.0
    for c_val in LOGISTIC_C_GRID:
        clf = LogisticRegression(
            C=c_val, class_weight="balanced", max_iter=2000, random_state=primary_seed
        )
        clf.fit(patient_x_0[train_0], labels[train_0])
        val_probs = clf.predict_proba(patient_x_0[val_0])[:, 1]
        val_ap = float(average_precision_score(labels[val_0], val_probs))
        hp_records.append(
            {
                "model": "logistic",
                "seed": primary_seed,
                "C": c_val,
                "hidden_dim": pd.NA,
                "learning_rate": pd.NA,
                "dropout": pd.NA,
                "weight_decay": pd.NA,
                "layers": 1,
                "optimizer": "lbfgs",
                "batch_size": "full_batch",
                "best_epoch": 1,
                "val_auprc": val_ap,
            }
        )
        if val_ap > best_log_score:
            best_log_score = val_ap
            best_hps["logistic"] = {"C": c_val, "val_auprc": val_ap}

    # Tune each GNN over GNN_HP_GRID on validation AUPRC
    for model_name in ["gcn", "sage", "gat", "temporal_resgat"]:
        best_score = -1.0
        for h_dim, lr, drop in itertools.product(
            GNN_HP_GRID["hidden_dim"],
            GNN_HP_GRID["learning_rate"],
            GNN_HP_GRID["dropout"],
        ):
            _, history, best_epoch = train_gnn(
                kind=model_name,
                graph=graph_0,
                labels=labels,
                train_indices=train_0,
                val_indices=val_0,
                seed=primary_seed,
                hidden_dim=h_dim,
                learning_rate=lr,
                dropout=drop,
                device=args.device,
            )
            val_ap = float(max(row["val_auprc"] for row in history))
            hp_records.append(
                {
                    "model": model_name,
                    "seed": primary_seed,
                    "C": pd.NA,
                    "hidden_dim": h_dim,
                    "learning_rate": lr,
                    "dropout": drop,
                    "weight_decay": 1e-4,
                    "layers": 2,
                    "optimizer": "Adam",
                    "batch_size": "full_graph",
                    "best_epoch": int(best_epoch),
                    "val_auprc": val_ap,
                }
            )
            if val_ap > best_score:
                best_score = val_ap
                best_hps[model_name] = {
                    "hidden_dim": h_dim,
                    "learning_rate": lr,
                    "dropout": drop,
                    "weight_decay": 1e-4,
                    "layers": 2,
                    "optimizer": "Adam",
                    "batch_size": "full_graph",
                    "best_epoch": int(best_epoch),
                    "val_auprc": val_ap,
                }

    pd.DataFrame(hp_records).to_csv(
        args.output_dir / "hyperparameter_records.csv", index=False
    )
    with open(args.output_dir / "best_hyperparameters.json", "w") as f:
        json.dump(best_hps, f, indent=2)

    # Step 2: Evaluate best configuration across all random seeds and save checkpoints + logs
    run_rows = []
    prediction_rows = []
    training_log_rows = []

    for seed in seeds:
        train_idx, val_idx, test_idx = split_indices(labels, seed)
        patient_ids = samples["patient_id"].to_numpy()
        assert not (set(patient_ids[train_idx]) & set(patient_ids[test_idx]))
        assert not (set(patient_ids[val_idx]) & set(patient_ids[test_idx]))

        feature_builder = FeatureBuilder(
            min_count=args.min_concept_count, max_features=args.max_features
        ).fit(samples, train_idx)
        graph = build_graph(
            samples=samples,
            train_indices=train_idx,
            feature_builder=feature_builder,
            include_cooccurrence=True,
            min_pmi=args.min_pmi,
            weight_mode="binary",
            use_time_features=True,
            lookback_days=args.lookback_days,
        )
        assert graph.x is not None
        patient_x = graph.x[: graph.patient_count].cpu().numpy()

        for model_name in ["logistic", "gcn", "sage", "gat", "temporal_resgat"]:
            if model_name == "logistic":
                best_c = float(best_hps["logistic"]["C"])
                model = LogisticRegression(
                    C=best_c,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=seed,
                )
                model.fit(patient_x[train_idx], labels[train_idx])
                val_probs = model.predict_proba(patient_x[val_idx])[:, 1]
                test_probs = model.predict_proba(patient_x[test_idx])[:, 1]
                best_epoch = 1

                with open(
                    checkpoint_dir / f"logistic_seed{seed}.pkl", "wb"
                ) as ckpt_file:
                    pickle.dump(model, ckpt_file)
            else:
                hp = best_hps[model_name]
                model, history, best_epoch = train_gnn(
                    kind=model_name,
                    graph=graph,
                    labels=labels,
                    train_indices=train_idx,
                    val_indices=val_idx,
                    seed=seed,
                    hidden_dim=int(hp["hidden_dim"]),
                    learning_rate=float(hp["learning_rate"]),
                    dropout=float(hp["dropout"]),
                    device=args.device,
                )
                val_all = predict_probabilities(model, graph, args.device)
                val_probs = val_all[val_idx]
                test_probs = val_all[test_idx]

                pd.DataFrame(history).to_csv(
                    args.output_dir / f"history_{model_name}_seed{seed}.csv",
                    index=False,
                )
                for row in history:
                    training_log_rows.append(
                        {
                            "model": model_name,
                            "seed": seed,
                            "hidden_dim": int(hp["hidden_dim"]),
                            "learning_rate": float(hp["learning_rate"]),
                            "dropout": float(hp["dropout"]),
                            "selected_best_epoch": int(best_epoch),
                            **row,
                        }
                    )

                torch.save(
                    {
                        "model_name": model_name,
                        "seed": seed,
                        "best_epoch": int(best_epoch),
                        "hyperparameters": hp,
                        "state_dict": model.state_dict(),
                    },
                    checkpoint_dir / f"{model_name}_seed{seed}.pt",
                )

            threshold = choose_threshold(labels[val_idx], val_probs)
            metrics = classification_metrics(labels[test_idx], test_probs, threshold)
            ci_low, ci_high = bootstrap_auprc_ci(
                labels[test_idx], test_probs, seed=seed
            )

            run_rows.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "best_epoch": int(best_epoch),
                    **metrics,
                    "auprc_ci_low": ci_low,
                    "auprc_ci_high": ci_high,
                }
            )
            prediction_rows.extend(
                {
                    "model": model_name,
                    "seed": seed,
                    "sample_index": int(sample_index),
                    "label": int(labels[sample_index]),
                    "probability": float(probability),
                    "threshold": float(threshold),
                }
                for sample_index, probability in zip(test_idx, test_probs)
            )

    runs = pd.DataFrame(run_rows)
    runs.to_csv(args.output_dir / "model_runs.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        args.output_dir / "test_predictions.csv", index=False
    )
    pd.DataFrame(training_log_rows).to_csv(
        args.output_dir / "training_logs.csv", index=False
    )

    summary = runs.groupby("model")[
        ["auprc", "auroc", "precision", "recall", "f1"]
    ].agg(["mean", "std"])
    summary.to_csv(args.output_dir / "model_summary.csv")
    print("=== Main Model Comparison Summary ===")
    print(summary.to_string())

    if not args.skip_ablations:
        run_ablations(
            samples=samples,
            labels=labels,
            seeds=seeds,
            best_hps=best_hps,
            output_dir=args.output_dir,
            device=args.device,
        )
        print("\n=== Ablation Summary ===")
        print(
            pd.read_csv(
                args.output_dir / "ablation_summary.csv",
                index_col=[0, 1, 2],
                header=[0, 1],
            ).to_string()
        )

    save_visualizations(args.output_dir, plot_seed=primary_seed)


if __name__ == "__main__":
    main()
