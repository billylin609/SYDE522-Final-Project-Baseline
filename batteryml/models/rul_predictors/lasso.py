# Licensed under the MIT License.
# Copyright (c) Microsoft Corporation.

from sklearn.linear_model import LassoCV

from batteryml.builders import MODELS
from batteryml.models.sklearn_model import SklearnModel


@MODELS.register()
class LassoRULPredictor(SklearnModel):
    def __init__(self, *args, workspace: str = None, **kwargs):
        SklearnModel.__init__(self, workspace)
        self.model = LassoCV(**kwargs)
