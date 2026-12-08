# Licensed under the MIT License.
# Copyright (c) Microsoft Corporation.

from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline

from batteryml.builders import MODELS
from batteryml.models.sklearn_model import SklearnModel


@MODELS.register()
class PCRCVRULPredictor(SklearnModel):
    def __init__(self, *args, workspace: str = None,
                 n_components_grid: list = None, cv: int = 4, **kwargs):
        SklearnModel.__init__(self, workspace)
        grid = n_components_grid or [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 20]
        pipe = make_pipeline(PCA(svd_solver='full'), LinearRegression())
        self.model = GridSearchCV(
            pipe, {'pca__n_components': list(grid)}, cv=KFold(cv),
            scoring='neg_mean_squared_error', refit=True, **kwargs)
