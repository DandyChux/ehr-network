# EHRShot Women's Health Network Analysis & Graph Machine Learning

This repository contains two connected clinical network informatics workflows built on the EHRShot OMOP Common Data Model (OMOP-CDM) tables:

1. **Project 1 — Descriptive Comorbidity Network Analysis:** Builds and compares condition co-occurrence networks and recorded mortality associations across female racial and ethnic cohorts (`ehrshot_network_analysis.py`).
2. **Project 2 — Leakage-Safe Predictive Modeling with Graph Neural Networks (GNNs):** Extends the Project 1 cardio-renal-metabolic findings into a temporally bounded node classification experiment predicting newly recorded Chronic Kidney Disease (CKD) within 12 months among female patients with prior Type 2 Diabetes Mellitus (`project2.py`).

> **Research use only:** All analyses and model outputs reflect observational associations in recorded clinical care and billing codes, not causal effects, biological disease onset, or clinical decision-support recommendations.

---

## Project structure

```text
ehrshot-network/
├── data/
│   ├── person.csv
│   ├── condition_occurrence.csv
│   ├── visit_occurrence.csv
│   ├── death.csv
│   └── concept.csv
├── outputs/
│   ├── nodes*.csv
│   ├── edges*.csv
│   ├── *_network.png
│   ├── demographic_comparison.graphml
│   ├── modularity_permutation_test.csv
│   ├── top_diagnosis_jaccard_overlap.csv
│   ├── node_mapping.csv
│   └── project2/
│       ├── nodes.csv
│       ├── edges.csv
│       ├── graph_features.npz
│       ├── feature_names.csv
│       ├── graph_construction_thresholds.json
│       ├── split_manifest.csv
│       ├── hyperparameter_records.csv
│       ├── best_hyperparameters.json
│       ├── training_logs.csv
│       ├── history_<model>_seed<seed>.csv
│       ├── model_runs.csv
│       ├── model_summary.csv
│       ├── ablation_runs.csv
│       ├── ablation_summary.csv
│       ├── test_predictions.csv
│       ├── training_curves_seed42.png
│       ├── pr_roc_curves_seed42.png
│       ├── confusion_matrices_seed42.png
│       └── checkpoints/
│           ├── logistic_seed<seed>.pkl
│           └── <gnn_model>_seed<seed>.pt
├── src/
│   ├── cohort.py
│   ├── graph.py
│   ├── network_metrics.py
│   ├── plot_network.py
│   ├── task_definition.py
│   ├── features.py
│   ├── temporal_graph.py
│   ├── models.py
│   ├── training.py
│   ├── evaluation.py
│   └── ablations.py
├── tests/
│   └── test_temporal_graph.py
├── EHRShot_Network_Analysis.ipynb
├── ehrshot_network_analysis.py
├── ehrshot_project2_analysis.py
├── project2.py
├── requirements.txt
└── Pipfile
```

---

## Requirements & installation

- Python 3.10 or later (tested with Python 3.12)
- Core dependencies in `requirements.txt`, plus `torch`, `torch-geometric`, `scikit-learn`, and `pytest` for Project 2

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install torch scikit-learn torch-geometric pytest
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

---

## Input data

Place the following OMOP-CDM CSV files in `data/`:

| File                       | Purpose                                                                                |
| -------------------------- | -------------------------------------------------------------------------------------- |
| `person.csv`               | Patient gender, year of birth, race, and ethnicity concepts                            |
| `condition_occurrence.csv` | Recorded condition concepts, condition start dates, and visit identifiers              |
| `visit_occurrence.csv`     | Patient-to-visit associations and visit start/end dates                                |
| `death.csv`                | Patient identifiers and death dates used for mortality linkage and censoring           |
| `concept.csv`              | OMOP concept metadata used to map concept IDs to human-readable SNOMED condition names |

---

## Project 1: Descriptive Condition Network Analysis

### Running Project 1

Run the complete Project 1 descriptive pipeline from the project root:

```bash
python ehrshot_network_analysis.py
```

Or explore the cells interactively in `EHRShot_Network_Analysis.ipynb`.

### Project 1 workflow

1. **Cohort construction (`src/cohort.py`):** Selects female patients (`gender_concept_id = 8532`) and builds four demographic cohorts: Black females, Hispanic females, Asian females, and Non-Hispanic White females. Conditions observed in fewer than 10 distinct patients within a cohort are excluded by default.
2. **Condition network construction (`src/graph.py`):** Builds an undirected co-occurrence graph per cohort where condition concepts recorded during the same visit are connected and weighted by Pointwise Mutual Information (PMI). A terminal mortality node (`NODE_DEATH`) is connected to conditions observed in deceased patients.
3. **Network metrics & comparison (`src/network_metrics.py`, `src/plot_network.py`):** Computes degree centrality, PMI-weighted degree, betweenness centrality, Louvain modularity, case-fatality co-occurrence ratios, pairwise Top-20 hub Jaccard overlap, and modularity permutation tests, saving exports and visualizations to `outputs/`.

---

## Project 2: Leakage-Safe Predictive Modeling with Graph Neural Networks

### Clinical task & prediction protocol

Motivated by Project 1's identification of Chronic Kidney Disease (CKD) as a high-betweenness bridge connecting Type 2 Diabetes Mellitus and cardiovascular disease to mortality, Project 2 formulates a temporally bounded binary node classification task:

- **Target population:** Female patients (`gender_concept_id = 8532`) with a prior recorded standard SNOMED diagnosis of Type 2 Diabetes Mellitus (`201826`, `4193704`).
- **Index date ($t_0$):** The earliest visit start date strictly after the patient's initial Type 2 Diabetes diagnosis where the patient has no prior recorded CKD on or before $t_0$ and at least one diabetes record inside the lookback window. Each eligible patient contributes at most one prediction example ($N = 381$ patients: $29$ incident CKD positives, $352$ negative controls, $7.61\%$ positive rate).
- **Observation (lookback) window:** $[t_0 - 730\text{ days}, t_0)$ (24 months strictly prior to $t_0$).
- **Outcome horizon:** $(t_0, t_0 + 365\text{ days}]$ (newly recorded diagnosis among 14 standard SNOMED CKD concepts within 12 months after $t_0$).
- **Follow-up & censoring rules:** Requires observable follow-up at or beyond $t_0 + 365\text{ days}$ (using the latest recorded visit or condition timestamp as a follow-up proxy) and excludes patients with a recorded death date on or before $t_0 + 365\text{ days}$.

### Leakage prevention safeguards

1. **Strict temporal separation:** Input features and patient–diagnosis edges use only pre-index records ($t < t_0$); labels come strictly from $(t_0, t_0 + 365\text{ days}]$. The all-time Project 1 graph and `NODE_DEATH` are never used as predictive inputs.
2. **Patient-disjoint stratified splits:** Patients are partitioned into disjoint training ($266$), validation ($57$), and test ($58$) sets across fixed random seeds (`42, 43, 44`).
3. **Training-only preprocessing and graph topology:** Diagnosis vocabulary selection ($712$ concepts with `min_count >= 2` in training patients), age standardization ($\mu_{\text{train}}, \sigma_{\text{train}}$), and diagnosis–diagnosis PMI co-occurrence edges ($74,436$ directed edges) are estimated **exclusively from training patients** (`tests/test_temporal_graph.py`).
4. **One-way patient history edges:** Patient history edges ($5,857$ directed edges) point strictly from diagnosis nodes to patient nodes ($\text{diagnosis} \to \text{patient}$) so held-out test patients aggregate comorbidity context without passing messages back into shared diagnosis nodes.
5. **Target & proxy code exclusion:** All 14 target CKD concepts, 5 related renal disorder concepts (`45768812`, `443731`, `192279`, `200687`, `198124`), and the unmapped placeholder concept `0` are excluded from input features.

### Implemented models & Extra Credit (Option A)

All models are trained and evaluated on the exact same patient splits and 714-dimensional feature matrix (`src/models.py`, `src/training.py`):

- **`logistic`:** Class-balanced $L_2$-regularized Logistic Regression non-graph baseline trained on patient node features.
- **`gcn`:** 2-layer Graph Convolutional Network (`GCNConv`).
- **`sage`:** 2-layer inductive GraphSAGE network (`SAGEConv`) with separate self and neighbor projections.
- **`gat`:** 2-layer multi-head Graph Attention Network (`GATConv`, 4 attention heads).
- **`temporal_resgat` (Extra Credit Option A — `TimeAwareResidualGAT`):** A custom 2-layer edge-attributed residual GAT (`edge_dim = 2`) that incorporates edge type ($\mathbb{I}_{\text{diagnosis}\to\text{patient}}$) and log-normalized pre-index diagnosis recency ($\log(1 + \Delta t) / \log(1 + 730)$) into multi-head attention logits, paired with a learnable sigmoid residual gate and `LayerNorm` to prevent oversmoothing.

### Running Project 2

Run the complete Project 2 workflow (cohort construction, hyperparameter grid search, 3-seed baseline and extra-credit evaluation, all 5 experimental ablation categories, checkpoint saving, and figure generation) with a single command:

```bash
python project2.py
```

You can also customize parameters via CLI flags if needed:

```bash
python project2.py \
  --seeds 42,43,44 \
  --lookback-days 730 \
  --horizon-days 365 \
  --min-pmi 0.0 \
  --device cpu
```

Run the leakage-prevention unit test with:

```bash
PYTHONPATH=src pytest tests/test_temporal_graph.py -v
```

### Project 2 deliverables written to `outputs/project2/`

- `nodes.csv` and `edges.csv` — Complete Project 2 graph node list ($1,093$ nodes) and directed edge list ($80,293$ edges) with weights and recency attributes.
- `graph_features.npz` and `feature_names.csv` — Compressed feature matrices and 714 feature column names.
- `graph_construction_thresholds.json` — Verified OMOP concept ID lists, lookback/horizon windows, PMI thresholds, and graph dimensions.
- `split_manifest.csv` — De-identified sample indices, train/validation/test assignments, labels, and demographic subgroup keys.
- `hyperparameter_records.csv` and `best_hyperparameters.json` — Full validation grid search results and best selected configuration per model.
- `training_logs.csv` and `history_<model>_seed<seed>.csv` — Epoch-by-epoch training loss, validation AUPRC, and early-stopping epochs.
- `checkpoints/` — Saved PyTorch model checkpoints (`.pt`) and pickled Logistic Regression models (`.pkl`) for every model and seed.
- `model_runs.csv` and `model_summary.csv` — Per-seed and aggregated (`mean ± std`) test metrics and 95% bootstrap confidence intervals.
- `ablation_runs.csv` and `ablation_summary.csv` — Controlled experiments covering (A) Node Features, (B) Graph Structure & PMI Thresholds, (C) Training Scale, (D) Degree-Preserving Rewired Null Models, and (E) Extra-Credit Temporal Recency.
- `training_curves_seed42.png`, `pr_roc_curves_seed42.png`, and `confusion_matrices_seed42.png` — Publication-ready evaluation plots.
