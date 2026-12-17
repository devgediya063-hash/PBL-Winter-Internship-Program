"""Preprocessing transformers for transaction features."""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler

from config import PCA_FEATURES, SCALED_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """
    Create a ColumnTransformer that scales Time and Amount with RobustScaler
    while passing through PCA features V1-V28 unchanged.

    RobustScaler uses median and IQR, making it resilient to extreme transaction
    amount outliers without leaking test statistics when placed inside a Pipeline.
    """
    return ColumnTransformer(
        transformers=[
            ("scale_time_amount", RobustScaler(), SCALED_FEATURES),
            ("passthrough_pca", "passthrough", PCA_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
