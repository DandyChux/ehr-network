import pandas as pd

from features import FeatureBuilder
from temporal_graph import build_graph


def test_cooccurrence_edges_are_training_only():
    samples = pd.DataFrame(
        [
            {"prior_concepts": ["A"], "age": 50.0},
            {"prior_concepts": ["B"], "age": 60.0},
            {"prior_concepts": ["A", "B"], "age": 55.0},
        ]
    )

    # Vocabulary is learned from training samples 0 and 1.
    builder = FeatureBuilder(min_count=1).fit(samples, [0, 1])
    graph = build_graph(samples, [0, 1], builder)

    # A and B co-occur only in sample 2, which is held out.
    assert graph.cooc_edge_index.shape[1] == 0
