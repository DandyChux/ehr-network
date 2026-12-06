from __future__ import annotations

from collections import Counter

import numpy as np


class FeatureBuilder:
    def __init__(
        self, min_count: int = 2, max_features: int = 2000, include_age: bool = True
    ):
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
            code
            for code, count in counts.most_common(self.max_features)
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
        matrix = np.zeros((len(samples), 2 + len(self.vocabulary)), dtype=np.float32)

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
