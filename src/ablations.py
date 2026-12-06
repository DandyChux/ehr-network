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
