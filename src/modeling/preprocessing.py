"""Single source of truth for feature preprocessing across all models and the lakehouse."""
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.modeling.splits import NUM_FEATURES


def build_preprocessor(
    features_or_num: list[str],
    cat_features: list[str] | None = None,
) -> ColumnTransformer:
    """Build the shared ColumnTransformer (StandardScaler + OneHotEncoder).

    Can be called either as:
    - `build_preprocessor(feature_cols)` -> splits into numeric/categorical using `NUM_FEATURES`
    - `build_preprocessor(num_features, cat_features)` -> uses the explicit lists directly
    """
    if cat_features is None:
        num_features = [c for c in NUM_FEATURES if c in features_or_num]
        cat_features = [c for c in features_or_num if c not in num_features]
    else:
        num_features = list(features_or_num)

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), cat_features),
        ],
        remainder="passthrough",
    )
