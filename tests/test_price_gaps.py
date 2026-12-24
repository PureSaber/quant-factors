import pandas as pd

from quant_factors.core import compute_factors


def test_observed_prices_only():
    close = [float(i) for i in range(100, 140)]
    close[5] = None
    data = pd.DataFrame(
        {"symbol": "A", "date": pd.date_range("2025-01-01", periods=len(close)), "close": close}
    )
    names = ["momentum_5d", "reversal_5d", "volatility_10d", "downside_vol_20d"]
    values = compute_factors(data, factors=names)
    assert values.loc[10, names].isna().all()
    assert pd.isna(values.loc[20, "downside_vol_20d"])
    assert values.loc[27, names].notna().all()
    assert values.loc[27, "momentum_5d"] == -values.loc[27, "reversal_5d"]
