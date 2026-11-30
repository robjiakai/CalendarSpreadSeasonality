import numpy as np
import pandas as pd
from futspread.universe import POINT_VALUE

from .backtest import C


def add_z(df, min_years=8):
    """Normalized spread x, its seasonal norm m, s from EARLIER instances only, and z.

    df: output of backtest.add_dte (one row per instance and date).
    """
    df = df.copy()
    # futspread uses nullable dtypes (missing = pd.NA, which can't be used in `if`);
    # plain float64 turns missing values into np.nan, where comparisons are just False
    cols = ['settlement', 'l1_settlement', 'l2_settlement']
    df[cols] = df[cols].astype('float64')
    df['legs'] = df['l1_settlement'].abs() + df['l2_settlement'].abs()
    df['x'] = df['settlement'] / df['legs']

    X = df.pivot_table(index='instance', columns='dte', values='x')   # rows: years, cols: tau
    past = X.shift(1)                     # row y now holds year y-1, so y never sees itself
    m = past.expanding(min_periods=min_years).mean()   # mean over all years < y (NaNs skipped)
    s = past.expanding(min_periods=min_years).std()

    norm = pd.DataFrame({'m': m.stack(), 's': s.stack()})   # index (instance, dte)
    df = df.join(norm, on=['instance', 'dte'])
    df['z'] = (df['x'] - df['m']) / df['s']

    g = df.groupby('instance')            # previous day's values, within the same year (R3)
    df['z_prev'] = g['z'].shift(1)
    df['gap_prev'] = (df['x'] - df['m']).groupby(df['instance']).shift(1)
    df['legs_prev'] = g['legs'].shift(1)
    return df


def scan(df, code, z_in=2.0, min_gap=0.0, tau_lo=-80, tau_hi=-20, tau_exit=-5,
         notional=1_000_000):
    """One spread: at most one trade per instance.

    Entry: first day with tau in [tau_lo, tau_hi] and |z_{t-1}| > z_in (and |x - m| > min_gap),
           direction d = -sign(z_{t-1}).
    Exit:  first later day where z_{t-1} has crossed zero, or the first day with tau >= tau_exit.
    """
    P = POINT_VALUE[df['ticker'].iloc[0]]
    trades = []
    for y, g in df[df['dte'] >= tau_lo].groupby('instance'):
        entry = None
        for r in g.itertuples():
            if entry is None:
                if (r.dte <= tau_hi and abs(r.z_prev) > z_in
                        and abs(r.gap_prev) > min_gap):        # NaN comparisons are False
                    entry = r
                continue
            crossed = r.z_prev * entry.z_prev <= 0             # NaN -> False, so no exit on NaN
            if crossed or r.dte >= tau_exit:
                d = -int(np.sign(entry.z_prev))
                lots = notional / (entry.legs_prev * P)        # sized on t-1 prices (R3)
                trades.append(dict(
                    combo=code, year=y, entry=entry.date, exit=r.date, dir=d, lots=lots,
                    z_entry=entry.z_prev, exit_reason='norm' if crossed else 'time',
                    days=r.dte - entry.dte,
                    gross=d * lots * (r.settlement - entry.settlement) * P,
                    cost=C * lots * P * (entry.legs + r.legs)))
                break
    return trades


def run(zcombos, start, end, **kw):
    """All spreads. zcombos: {code: add_z(add_dte(df))}. Keeps trades with entry and exit in [start, end]."""
    rows = []
    for code, df in zcombos.items():
        rows += scan(df, code, **kw)
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t = t[(t['entry'] >= start) & (t['exit'] <= end)].sort_values('entry').reset_index(drop=True)
    t['net'] = t['gross'] - t['cost']
    return t