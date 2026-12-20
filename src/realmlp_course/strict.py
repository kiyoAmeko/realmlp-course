"""Train-only numeric preprocessor for the official RTDL baseline."""

from typing import Self

import numpy as np
import pytabkit
from pytabkit.models.utils import TabrQuantileTransformer


class NumericMLP:
    """Fit the identical TabR transform only on the training partition.

    Upstream PyTabKit 1.0.0 SklearnSubSplitInterface.fit fits the
    numerical transformer on train + validation and seeds its Gaussian
    jitter with None. Keep both the validation split and test unseen.
    """

    def __init__(self, **kwargs: object) -> None:
        self.transformer = TabrQuantileTransformer(
            random_state=kwargs["random_state"]
        )
        self.inner = pytabkit.MLP_RTDL_D_Classifier(tfms=[], **kwargs)

    def get_config(self) -> dict:
        """Report both outer and inner transforms."""
        return dict(
            self.inner.get_config(),
            outer_transform="TabrQuantileTransformer",
            fit_scope="train",
            transform_args=self.transformer.get_params(),
        )

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        X_val: np.ndarray,
        y_val: np.ndarray,
        cat_indicator: list[bool],
    ) -> Self:
        """Fit on training inputs, transform the held-out validation set."""
        if any(cat_indicator):
            raise ValueError("Numeric columns only")
        self.transformer.fit(x)
        self.inner.fit(
            self.transformer.transform(x),
            y,
            X_val=self.transformer.transform(X_val),
            y_val=y_val,
            cat_indicator=cat_indicator,
        )
        self.classes_ = self.inner.classes_
        self.alg_interface_ = self.inner.alg_interface_
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Apply the saved normalizer and evaluate the classifier."""
        return self.inner.predict_proba(self.transformer.transform(x))
