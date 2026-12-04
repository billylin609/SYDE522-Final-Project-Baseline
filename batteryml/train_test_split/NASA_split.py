# Licensed under the MIT License.
# Copyright (c) Microsoft Corporation.

from pathlib import Path
from typing import List

from batteryml.builders import TRAIN_TEST_SPLITTERS
from batteryml.train_test_split.base import BaseTrainTestSplitter


def _cell_name(path) -> str:
    return Path(path).stem


@TRAIN_TEST_SPLITTERS.register()
class NASATrainTestSplitter(BaseTrainTestSplitter):
    """Fixed train/test split of the NASA PCoE cells.

    Cells are named by file stem, e.g. ``NASA_B0005``. Every cell that is not
    in ``test_ids`` goes to training, unless ``train_ids`` is given. Cells
    without a valid label (e.g. that never reach end of life) are dropped
    later by the task, so listing all cells here is safe.
    """

    DEFAULT_TEST_IDS = ['NASA_B0006', 'NASA_B0018']

    def __init__(self,
                 cell_data_path: str,
                 test_ids: List[str] = None,
                 train_ids: List[str] = None):
        BaseTrainTestSplitter.__init__(self, cell_data_path)
        self.test_ids = list(test_ids or self.DEFAULT_TEST_IDS)
        self.train_ids = list(train_ids) if train_ids is not None else None

    def split(self):
        names = {_cell_name(p): str(p) for p in self._file_list}
        missing = [c for c in self.test_ids + (self.train_ids or [])
                   if c not in names]
        assert not missing, f'Cells not found: {missing}'

        test = [names[c] for c in sorted(self.test_ids)]
        if self.train_ids is None:
            train = [p for c, p in sorted(names.items())
                     if c not in self.test_ids]
        else:
            train = [names[c] for c in sorted(self.train_ids)]
        return train, test


@TRAIN_TEST_SPLITTERS.register()
class CrossDatasetTrainTestSplitter(BaseTrainTestSplitter):
    """Train on every cell of one dataset and test on another, e.g. train on
    MATR and test on NASA to measure transfer to a new chemistry.

    ``train_ids`` / ``test_ids`` optionally restrict either side to the
    listed cell names (file stems).
    """

    def __init__(self,
                 train_cell_data_path,
                 test_cell_data_path,
                 train_ids: List[str] = None,
                 test_ids: List[str] = None):
        BaseTrainTestSplitter.__init__(self, train_cell_data_path)
        self._train_files = self._file_list
        BaseTrainTestSplitter.__init__(self, test_cell_data_path)
        self._test_files = self._file_list
        self._file_list = self._train_files + self._test_files
        self.train_ids = train_ids
        self.test_ids = test_ids

    @staticmethod
    def _select(files, ids):
        files = sorted(str(p) for p in files)
        if ids is None:
            return files
        selected = [p for p in files if _cell_name(p) in set(ids)]
        assert len(selected) == len(ids), \
            f'Cells not found: {set(ids) - {_cell_name(p) for p in files}}'
        return selected

    def split(self):
        return (self._select(self._train_files, self.train_ids),
                self._select(self._test_files, self.test_ids))
