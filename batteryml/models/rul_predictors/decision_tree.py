# Single CART regression tree (scikit-learn DecisionTreeRegressor) wrapped
# in BatteryML's SklearnModel interface, mirroring random_forest.py.

from sklearn.tree import DecisionTreeRegressor

from batteryml.builders import MODELS
from batteryml.models.sklearn_model import SklearnModel


@MODELS.register()
class DecisionTreeRULPredictor(SklearnModel):
    def __init__(self, *args, workspace: str = None, **kwargs):
        SklearnModel.__init__(self, workspace)
        # Any keyword under `model:` in the yaml (max_depth, min_samples_leaf,
        # ccp_alpha, ...) is passed straight to DecisionTreeRegressor.
        self.model = DecisionTreeRegressor(*args, **kwargs)
