"""The one and only preprocessing + model definition.

Training, batch scoring, the API and the registry all use the Pipeline built
here, so preprocessing cannot differ between training and serving.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as cfg


def build_preprocessor(drop_first: bool = False, scale: bool = True) -> ColumnTransformer:
    """OneHotEncoder on Geography/Gender, StandardScaler on the six continuous
    columns, binary flags passed through unchanged.

    handle_unknown="error": an unseen category must fail loudly, never silently
    become a row of zeros (that was the original training-serving skew bug).
    """
    categories = [list(cfg.CATEGORIES[c]) for c in cfg.CATEGORICAL_FEATURES]
    return ColumnTransformer(
        transformers=[
            (
                "onehot",
                OneHotEncoder(categories=categories, drop="first" if drop_first else None, handle_unknown="error"),
                cfg.CATEGORICAL_FEATURES,
            ),
            ("scale", StandardScaler() if scale else "passthrough", cfg.NUMERIC_FEATURES),
            ("binary", "passthrough", cfg.BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_classifier(
    C: float = 1.0,
    penalty: str = "l2",
    class_weight=None,
    max_iter: int = 1000,
    random_state: int = cfg.RANDOM_SEED,
) -> LogisticRegression:
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    return LogisticRegression(
        C=C, penalty=penalty, class_weight=class_weight, solver=solver, max_iter=max_iter, random_state=random_state
    )


def build_pipeline(drop_first: bool = False, scale: bool = True, **classifier_kwargs) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(drop_first=drop_first, scale=scale)),
            ("classifier", build_classifier(**classifier_kwargs)),
        ]
    )


def encoded_feature_names(pipeline: Pipeline) -> list[str]:
    return list(pipeline.named_steps["preprocess"].get_feature_names_out())
