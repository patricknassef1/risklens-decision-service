'''The drift rule and the two statistics.'''

import numpy as np

from monitoring.drift_check import drift_status, ks_pvalue, psi


def test_shifted_feature_is_drift():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 1000)
    shifted = reference * 1.4 + 1.0
    assert drift_status(psi(reference, shifted), ks_pvalue(reference, shifted)) == 'DRIFT'


def test_unchanged_sample_is_ok():
    rng = np.random.default_rng(1)
    reference = rng.normal(0, 1, 1000)
    fresh = rng.normal(0, 1, 1000)
    assert drift_status(psi(reference, fresh), ks_pvalue(reference, fresh)) == 'OK'


def test_psi_is_finite_and_non_negative():
    reference = np.linspace(0, 1, 200)
    current = np.linspace(0.1, 1.1, 200)
    value = psi(reference, current)
    assert np.isfinite(value) and value >= 0


def test_status_edges():
    assert drift_status(0.2, 1.0) == 'DRIFT'      # PSI exactly at the limit
    assert drift_status(0.0, 0.01) == 'OK'        # KS p-value exactly at the limit is not a drift
    assert drift_status(0.0, 0.009) == 'DRIFT'
