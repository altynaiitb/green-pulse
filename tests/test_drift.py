import numpy as np
import pandas as pd

from green_pulse.drift import PSI_ALERT, degrade, ks, psi, rolling_monitor


def test_psi_near_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=5000), rng.normal(size=5000)) < 0.02


def test_psi_and_ks_detect_shift():
    rng = np.random.default_rng(1)
    ref, cur = rng.normal(size=3000), rng.normal(0.8, 1, size=3000)
    assert psi(ref, cur) > PSI_ALERT
    stat, p = ks(ref, cur)
    assert stat > 0.2 and p < 1e-6


def test_degrade_gain_only_after_start():
    idx = pd.date_range("2016-01-01", periods=100)
    s = pd.Series(100.0, index=idx)
    out = degrade(s, idx[50], "gain", rate_per_day=0.01, floor=0.4)
    assert (out[:50] == 100).all()
    assert out.iloc[50] == 100 and out.iloc[60] == 90 and out.iloc[-1] >= 40


def test_rolling_monitor_alarms_on_step_change():
    rng = np.random.default_rng(2)
    idx = pd.date_range("2016-01-01", periods=400)
    vals = rng.normal(0, 0.1, 400)
    vals[300:] -= 0.5  # sensor suddenly reads 40% low
    mon = rolling_monitor(pd.Series(vals, index=idx), psi_thr=1.0, ks_thr=0.5)
    assert not mon[mon.date < idx[300]].alarm.any()
    assert mon[mon.date >= idx[300]].alarm.any()
