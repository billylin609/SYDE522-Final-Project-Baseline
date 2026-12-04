# Licensed under the MIT License.
# Copyright (c) Microsoft Corporation.

import torch

from tqdm import tqdm

from batteryml.builders import (
    FEATURE_EXTRACTORS,
    LABEL_ANNOTATORS,
    TRAIN_TEST_SPLITTERS,
    DATA_TRANSFORMATIONS
)
from batteryml.data import BatteryData, DataBundle
from batteryml.data.transformation.base import BaseDataTransformation


class LazyCellList:
    """List-like view over battery data files that loads each cell from disk
    only when it is accessed, so at most one cell is held in memory while
    iterating."""

    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return LazyCellList(self.paths[idx])
        return BatteryData.load(self.paths[idx])

    def __iter__(self):
        for path in self.paths:
            yield BatteryData.load(path)


class Task:
    def __init__(self,
                 train_test_splitter: dict,
                 feature_extractor: dict,
                 label_annotator: dict,
                 feature_transformation: BaseDataTransformation = None,
                 label_transformation: BaseDataTransformation = None):
        if isinstance(train_test_splitter, dict):
            train_test_splitter = \
                TRAIN_TEST_SPLITTERS.build(train_test_splitter, 'raise')
        if isinstance(feature_extractor, dict):
            feature_extractor = FEATURE_EXTRACTORS.build(feature_extractor)
        if isinstance(label_annotator, dict):
            label_annotator = LABEL_ANNOTATORS.build(label_annotator)
        if isinstance(feature_transformation, dict):
            feature_transformation = DATA_TRANSFORMATIONS.build(
                feature_transformation)
        if isinstance(label_transformation, dict):
            label_transformation = DATA_TRANSFORMATIONS.build(
                label_transformation)

        self.train_test_splitter = train_test_splitter
        self.feature_extractor = feature_extractor
        self.label_annotator = label_annotator
        self.feature_transformation = feature_transformation
        self.label_transformation = label_transformation

    def _extract(self, paths, desc):
        # Stream cells one at a time: a fully loaded cell can take ~1 GB of
        # RAM, so holding every cell in memory at once causes OOM.
        # Cells without a valid label are skipped before feature extraction:
        # they would be dropped anyway, and very short cells (e.g. some NASA
        # cells) do not have the cycles the feature extractor needs.
        features, labels, kept = [], [], []
        for path in tqdm(paths, desc=desc):
            cell = BatteryData.load(path)
            label = self.label_annotator([cell])
            if not torch.isnan(label).all():
                features.append(self.feature_extractor([cell]))
                labels.append(label)
                kept.append(cell.cell_id)
            del cell
        assert len(kept) > 0, f'{desc}: no cell has a valid label'
        return torch.cat(features), torch.cat(labels), kept

    def build(self) -> DataBundle:
        train_list, test_list = self.train_test_splitter.split()

        # Raw cells are loaded lazily from disk on access (e.g. for plots).
        self.train_cells = LazyCellList(train_list)
        self.test_cells = LazyCellList(test_list)

        # Extracting features and labels
        train_features, train_labels, self.train_cell_ids = self._extract(
            train_list, 'Processing train data')
        test_features, test_labels, self.test_cell_ids = self._extract(
            test_list, 'Processing test data')

        # Omit NaN label cells
        train_mask = ~torch.isnan(train_labels)
        test_mask = ~torch.isnan(test_labels)
        train_features = train_features[train_mask]
        test_features = test_features[test_mask]
        train_labels = train_labels[train_mask]
        test_labels = test_labels[test_mask]

        dataset = DataBundle(
            train_features, train_labels, test_features, test_labels,
            feature_transformation=self.feature_transformation,
            label_transformation=self.label_transformation
        )

        return dataset

    def get_raw_data(self):
        return self.train_cells, self.test_cells
