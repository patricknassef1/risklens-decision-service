'''Drift check: compare a reference sample with a deliberately shifted current sample.

PSI (Population Stability Index) and the two-sample KS test, one numeric feature at a time, with a
status per feature. Run from the project root: python -m monitoring.drift_check
'''

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import load_config
from src.data import feature_columns, load_data

PSI_LIMIT = 0.2
KS_P_LIMIT = 0.01
SHIFT_FEATURE = 'euribor3m'
SHIFT_FACTOR = 1.4
FRESH_SEED = 7
EPSILON = 1e-6


def psi(reference, current, bins: int = 10) -> float:
    '''Population Stability Index of current against reference, bin edges from the reference only.'''
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    _, edges = np.histogram(reference, bins=bins)
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = ref_counts / len(reference) + EPSILON
    cur_pct = cur_counts / len(current) + EPSILON
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks_pvalue(reference, current) -> float:
    '''p-value of the two-sample Kolmogorov-Smirnov test.'''
    return float(ks_2samp(reference, current).pvalue)


def drift_status(psi_value: float, ks_p: float) -> str:
    '''DRIFT when PSI >= 0.2 or the KS p-value < 0.01, otherwise OK.'''
    return 'DRIFT' if (psi_value >= PSI_LIMIT or ks_p < KS_P_LIMIT) else 'OK'


def main() -> None:
    cfg = load_config()
    df = load_data(cfg)
    numeric = cfg['features']['numeric']
    reference = df[numeric].sample(n=5000, random_state=cfg['data']['seed'])

    shifted = reference.copy()
    shifted[SHIFT_FEATURE] = shifted[SHIFT_FEATURE] * SHIFT_FACTOR   # simulated drift
    fresh = reference.sample(n=len(reference), replace=True, random_state=FRESH_SEED)

    print(f'reference: {len(reference)} rows from the training data')
    print(f'shifted:   {SHIFT_FEATURE} multiplied by {SHIFT_FACTOR}')
    print(f'{"feature":<16}{"status":<8}{"PSI":>8}{"KS p-value":>14}')
    for name in numeric:
        p = psi(reference[name], shifted[name])
        k = ks_pvalue(reference[name], shifted[name])
        print(f'{name:<16}{drift_status(p, k):<8}{p:>8.3f}{k:>14.4f}')
    print('\nunchanged fresh sample (should be OK):')
    for name in numeric:
        p = psi(reference[name], fresh[name])
        k = ks_pvalue(reference[name], fresh[name])
        print(f'{name:<16}{drift_status(p, k):<8}{p:>8.3f}{k:>14.4f}')


if __name__ == '__main__':
    main()
