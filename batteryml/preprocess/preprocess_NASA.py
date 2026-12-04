# Licensed under the MIT License.
# Copyright (c) Microsoft Corporation.

"""Preprocessor for the NASA PCoE Li-ion Battery Aging dataset
(B. Saha and K. Goebel, "Battery Data Set", NASA Prognostics Data Repository).

Expected input is the Kaggle CSV version of the dataset
(``patrickfleith/nasa-battery-dataset``): ``archive.zip`` or the extracted
``cleaned_dataset/`` folder (``metadata.csv`` + ``data/NNNNN.csv``).

NASA logs charge, discharge and impedance tests as separate records. One
BatteryML cycle = one discharge test, together with the charge test that
preceded it. The most recent impedance test gives the internal resistance
(``Re``) of the cycle.
"""

import zipfile
import numpy as np
import pandas as pd

from tqdm import tqdm
from typing import List
from pathlib import Path
from scipy.interpolate import interp1d

from batteryml import CycleData, BatteryData, CyclingProtocol
from batteryml.builders import PREPROCESSORS
from batteryml.preprocess.base import BasePreprocessor


RATED_CAPACITY_IN_AH = 2.0
MAX_VOLTAGE_IN_V = 4.2

# Discharge cut-off voltage of each cell, from the NASA README files.
CUTOFF_VOLTAGE_IN_V = {
    'B0005': 2.7, 'B0006': 2.5, 'B0007': 2.2, 'B0018': 2.5,
    'B0025': 2.0, 'B0026': 2.2, 'B0027': 2.5, 'B0028': 2.7,
    'B0029': 2.0, 'B0030': 2.2, 'B0031': 2.5, 'B0032': 2.7,
    'B0033': 2.0, 'B0034': 2.2, 'B0036': 2.7,
    'B0038': 2.2, 'B0039': 2.5, 'B0040': 2.7,
    'B0041': 2.0, 'B0042': 2.2, 'B0043': 2.5, 'B0044': 2.7,
    'B0045': 2.0, 'B0046': 2.2, 'B0047': 2.5, 'B0048': 2.7,
    'B0049': 2.0, 'B0050': 2.2, 'B0051': 2.5, 'B0052': 2.7,
    'B0053': 2.0, 'B0054': 2.2, 'B0055': 2.5, 'B0056': 2.7,
}

# Qdlin (discharge capacity as a function of voltage) is interpolated on the
# same voltage window for every cell so that features are comparable across
# cells. Every cell's loaded discharge curve covers roughly 2.7 V - 3.9 V.
QDLIN_MIN_V, QDLIN_MAX_V, QDLIN_DIMS = 2.7, 3.9, 1000


@PREPROCESSORS.register()
class NASAPreprocessor(BasePreprocessor):
    def __init__(self,
                 output_dir: str,
                 silent: bool = False,
                 drop_outliers: bool = True,
                 outlier_window: int = 9,
                 outlier_tolerance: float = 0.15,
                 min_valid_capacity_in_Ah: float = 0.5):
        """
        Args:
            drop_outliers: drop discharge cycles whose capacity deviates more
                than ``outlier_tolerance`` (relative) from the rolling median
                of the cell's capacity. NASA notes several runs with
                unexplained, very low capacity; they would otherwise trigger
                a false end of life.
            min_valid_capacity_in_Ah: drop discharge cycles below this
                capacity before the rolling-median filter. Some cells log
                runs of 20-30 consecutive cycles at ~0.08 Ah (a logging
                glitch, capacity jumps back afterwards); such runs are
                longer than the rolling window and would survive it.
        """
        super().__init__(output_dir, silent)
        self.drop_outliers = drop_outliers
        self.outlier_window = outlier_window
        self.outlier_tolerance = outlier_tolerance
        self.min_valid_capacity_in_Ah = min_valid_capacity_in_Ah

    def process(self, parentdir, **kwargs) -> List[BatteryData]:
        datadir = _locate_dataset(Path(parentdir), self.silent)
        meta = pd.read_csv(datadir / 'metadata.csv')
        meta = meta.sort_values(['battery_id', 'test_id'])

        cell_ids = sorted(meta.battery_id.unique())
        pbar = cell_ids if self.silent else tqdm(
            cell_ids, desc='Processing NASA cells')

        process_batteries_num, skip_batteries_num = 0, 0
        for cell_id in pbar:
            cell_name = f'NASA_{cell_id}'
            if self.check_processed_file(cell_name):
                skip_batteries_num += 1
                continue
            records = meta[meta.battery_id == cell_id]
            battery = self.organize_cell(datadir, cell_id, records)
            if battery is None:
                skip_batteries_num += 1
                continue
            self.dump_single_file(battery)
            process_batteries_num += 1

        return process_batteries_num, skip_batteries_num

    def organize_cell(self, datadir, cell_id, records):
        cycles, capacities = [], []
        last_charge, last_re, last_rct = None, np.nan, np.nan

        for _, rec in records.iterrows():
            if rec.type == 'impedance':
                re, rct = _to_float(rec.Re), _to_float(rec.Rct)
                last_re = re if np.isfinite(re) else last_re
                last_rct = rct if np.isfinite(rct) else last_rct
                continue
            if rec.type == 'charge':
                last_charge = pd.read_csv(datadir / 'data' / rec.filename)
                continue

            # Discharge: build one cycle from (previous charge, discharge)
            capacity = _to_float(rec.Capacity)
            discharge = pd.read_csv(datadir / 'data' / rec.filename)
            if not np.isfinite(capacity) or len(discharge) < 3:
                last_charge = None
                continue
            cycles.append(self.build_cycle(
                last_charge, discharge, last_re, last_rct,
                capacity, float(rec.ambient_temperature)))
            capacities.append(capacity)
            last_charge = None

        if len(cycles) == 0:
            return None

        if self.drop_outliers:
            capacities = np.array(capacities)
            valid = capacities >= self.min_valid_capacity_in_Ah
            cycles = [c for c, k in zip(cycles, valid) if k]
            keep = _outlier_mask(capacities[valid],
                                 self.outlier_window, self.outlier_tolerance)
            cycles = [c for c, k in zip(cycles, keep) if k]
            if len(cycles) == 0:
                return None
        for i, cycle in enumerate(cycles):
            cycle.cycle_number = i + 1

        return BatteryData(
            cell_id=f'NASA_{cell_id}',
            cycle_data=cycles,
            form_factor='cylindrical_18650',
            nominal_capacity_in_Ah=RATED_CAPACITY_IN_AH,
            max_voltage_limit_in_V=MAX_VOLTAGE_IN_V,
            min_voltage_limit_in_V=CUTOFF_VOLTAGE_IN_V.get(cell_id),
            charge_protocol=[CyclingProtocol(
                current_in_A=1.5, voltage_in_V=MAX_VOLTAGE_IN_V,
                start_soc=0.0, end_soc=1.0)],
            discharge_protocol=[CyclingProtocol(
                end_voltage_in_V=CUTOFF_VOLTAGE_IN_V.get(cell_id),
                start_soc=1.0, end_soc=0.0)],
            reference='B. Saha and K. Goebel (2007). "Battery Data Set", '
                      'NASA Prognostics Data Repository, NASA Ames Research '
                      'Center, Moffett Field, CA',
            description='NASA PCoE Li-ion battery aging dataset',
        )

    def build_cycle(self, charge, discharge, re, rct, capacity, ambient_T):
        I_d = discharge.Current_measured.to_numpy(dtype=float)
        V_d = discharge.Voltage_measured.to_numpy(dtype=float)
        T_d = discharge.Temperature_measured.to_numpy(dtype=float)
        t_d = discharge.Time.to_numpy(dtype=float)
        Qd_d = calc_Q(I_d, t_d, is_charge=False)

        if charge is not None and len(charge) > 1:
            I_c = charge.Current_measured.to_numpy(dtype=float)
            V_c = charge.Voltage_measured.to_numpy(dtype=float)
            T_c = charge.Temperature_measured.to_numpy(dtype=float)
            t_c = charge.Time.to_numpy(dtype=float)
            Qc_c = calc_Q(I_c, t_c, is_charge=True)
        else:
            I_c = V_c = T_c = t_c = Qc_c = np.zeros(0)

        # Charge segment first, then discharge; times are made continuous.
        offset = t_c[-1] if len(t_c) else 0.
        qc_end = Qc_c[-1] if len(Qc_c) else 0.
        return CycleData(
            cycle_number=0,
            voltage_in_V=np.concatenate([V_c, V_d]).tolist(),
            current_in_A=np.concatenate([I_c, I_d]).tolist(),
            temperature_in_C=np.concatenate([T_c, T_d]).tolist(),
            time_in_s=np.concatenate([t_c, t_d + offset]).tolist(),
            charge_capacity_in_Ah=np.concatenate(
                [Qc_c, np.full(len(I_d), qc_end)]).tolist(),
            discharge_capacity_in_Ah=np.concatenate(
                [np.zeros(len(I_c)), Qd_d]).tolist(),
            internal_resistance_in_ohm=float(re),
            Rct=float(rct),
            nasa_capacity_in_Ah=float(capacity),
            ambient_temperature_in_C=ambient_T,
            Qdlin=calc_Qdlin(I_d, V_d, Qd_d).tolist(),
        )


def calc_Q(I, t, is_charge):  # noqa
    """Cumulative charge (Ah) of the charging (I > 0) or discharging
    (I < 0) part of a test."""
    dt = np.diff(t, prepend=t[0])
    if is_charge:
        dq = np.where(I > 0, I, 0.) * dt / 3600
    else:
        dq = np.where(I < 0, -I, 0.) * dt / 3600
    return np.cumsum(dq)


def calc_Qdlin(I, V, Qd):  # noqa
    """Discharge capacity on a fixed voltage grid, ordered from high to low
    voltage like the precomputed MATR Qdlin."""
    mask = I < -0.1
    if mask.sum() <= 2:
        return np.full(QDLIN_DIMS, np.nan)
    func = interp1d(V[mask], Qd[mask], bounds_error=False)
    grid = np.linspace(QDLIN_MIN_V, QDLIN_MAX_V, QDLIN_DIMS)
    return func(grid)[::-1]


def _outlier_mask(capacity, window, tolerance):
    median = pd.Series(capacity).rolling(
        window, center=True, min_periods=1).median().to_numpy()
    return np.abs(capacity - median) <= tolerance * median


def _to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


def _locate_dataset(parentdir: Path, silent: bool) -> Path:
    for candidate in [parentdir, parentdir / 'cleaned_dataset']:
        if (candidate / 'metadata.csv').exists():
            return candidate
    archive = parentdir / 'archive.zip'
    if archive.exists():
        if not silent:
            print(f'Unzip {archive}')
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(parentdir)
        return parentdir / 'cleaned_dataset'
    raise FileNotFoundError(
        f'No NASA metadata.csv or archive.zip found in {parentdir}')
