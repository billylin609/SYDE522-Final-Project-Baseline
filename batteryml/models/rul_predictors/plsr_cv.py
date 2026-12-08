# Licensed under the MIT License.
# Copyright (c) Microsoft Corporation.

from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GridSearchCV, KFold

from batteryml.builders import MODELS
from batteryml.models.sklearn_model import SklearnModel


@MODELS.register()
class PLSRCVRULPredictor(SklearnModel):
    def __init__(self, *args, workspace: str = None,
                 n_components_grid: list = None, cv: int = 4,
                 scale: bool = False, **kwargs):
        SklearnModel.__init__(self, workspace)
        grid = n_components_grid or [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 20]
        self.model = GridSearchCV(
            PLSRegression(scale=scale), {'n_components': list(grid)},
            cv=KFold(cv), scoring='neg_mean_squared_error', refit=True,
            **kwargs)
