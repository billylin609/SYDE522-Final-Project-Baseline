# Licensed under the MIT License.
# Copyright (c) Microsoft Corporation.

import numpy as np

from sklearn.linear_model import RidgeCV

from batteryml.builders import MODELS
from batteryml.models.sklearn_model import SklearnModel


@MODELS.register()
class RidgeCVRULPredictor(SklearnModel):
    def __init__(self, *args, workspace: str = None,
                 log_alpha_min: float = -3, log_alpha_max: float = 5,
                 n_alphas: int = 50, **kwargs):
        SklearnModel.__init__(self, workspace)
        alphas = np.logspace(log_alpha_min, log_alpha_max, n_alphas)
        self.model = RidgeCV(alphas=alphas, **kwargs)
