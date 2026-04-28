#!/usr/bin/env python3
"""
OLS analysis: Risk disclosure text quality vs. post-publication liquidity & trading activity.

This script complements `4.ols_analysis.py` (volatility) by adding liquidity proxies computed
from daily market data around each disclosure date.

Inputs (defaults):
- processed_data/one_report/riskfactors_en_simple.csv (symbol, as_of_year, update_date, risk_text)
- processed_data/metrics/riskfactors_metrics.csv (symbol, as_of_year, risk_density, novelty_prev, concreteness_mean, ...)
- processed_data/market/daily_ohlcv_metrics.csv (date, symbol, volume, dollar_volume, amihud, ...)
- processed_data/market/fundamentals_summary.csv (symbol, report_date, sector, industry, market_cap, ...)

Outputs:
- processed_data/analysis/ols_2023_liquidity_dataset.csv
- outputs/ols_2023_liq_*_summary.txt
- processed_data/analysis/ols_2023_liq_*_coefs.csv

Run: `python 5.liquidity_ols_analysis.py`
Optional:
- LIQ_WINSORIZE_PCT=0.01 (winsorize DVs at [q, 1-q])
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

BASE = Path("processed_data")
RF_TEXT_PATH = BASE / "one_report" / "riskfactors_en_simple.csv"
RF_METRICS_PATH = BASE / "metrics" / "riskfactors_metrics.csv"
OHLCV_PATH = BASE / "market" / "daily_ohlcv_metrics.csv"
FUND_PATH = BASE / "market" / "fundamentals_summary.csv"

ANALYSIS_OUT_DIR = BASE / "analysis"
OUTPUTS_DIR = Path("outputs")

DATASET_OUT = ANALYSIS_OUT_DIR / "ols_2023_liquidity_dataset.csv"

WINDOWS = (30, 60)
MIN_VALID_SHARE = 0.60
AMIHUD_EPS = 1e-12  # avoid log(0)


def _ensure_dirs() -> None:
    ANALYSIS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def load_events_with_metrics() -> pd.DataFrame:
    """Load risk factor events with metrics and update_date.

    Dedupes any (symbol, as_of_year) duplicates by taking the latest update_date.
    """
    df_text = pd.read_csv(RF_TEXT_PATH, parse_dates=["update_date"])
    cols_needed = {"symbol", "as_of_year", "update_date"}
    if not cols_needed.issubset(df_text.columns):
        missing = cols_needed - set(df_text.columns)
        raise SystemExit(f"riskfactors_en_simple missing columns: {sorted(missing)}")

    df_metrics = pd.read_csv(RF_METRICS_PATH)
    m_needed = {"symbol", "as_of_year", "risk_density", "novelty_prev", "concreteness_mean"}
    if not m_needed.issubset(df_metrics.columns):
        missing = m_needed - set(df_metrics.columns)
        raise SystemExit(f"riskfactors_metrics missing columns: {sorted(missing)}")

    df_text = df_text[["symbol", "as_of_year", "update_date"]].dropna(subset=["symbol", "as_of_year"]).copy()
    df_text.sort_values(["symbol", "as_of_year", "update_date"], inplace=True)
    df_text = df_text.groupby(["symbol", "as_of_year"], as_index=False).agg({"update_date": "max"})

    events = (
        df_metrics.merge(df_text, on=["symbol", "as_of_year"], how="left")
        .dropna(subset=["update_date"])
        .copy()
    )
    events["update_year"] = pd.to_datetime(events["update_date"]).dt.year
    events = events.query("as_of_year in [2022, 2023]").sort_values(["symbol", "as_of_year"]).reset_index(drop=True)
    return events


def load_prices() -> pd.DataFrame:
    df = pd.read_csv(OHLCV_PATH, parse_dates=["date"])
    needed = {"date", "symbol", "volume", "dollar_volume", "amihud"}
    if not needed.issubset(df.columns):
        missing = needed - set(df.columns)
        raise SystemExit(f"daily_ohlcv_metrics missing columns: {sorted(missing)}")
    cols = ["date", "symbol", "volume", "dollar_volume", "amihud"]
    df = df[cols].copy()
    df.sort_values(["symbol", "date"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def load_fundamentals() -> pd.DataFrame:
    df = pd.read_csv(FUND_PATH, parse_dates=["report_date"])
    needed = {"symbol", "report_date", "sector", "industry", "market_cap"}
    if not needed.issubset(df.columns):
        missing = needed - set(df.columns)
        raise SystemExit(f"fundamentals_summary missing columns: {sorted(missing)}")
    df = (
        df[["symbol", "report_date", "sector", "industry", "market_cap"]]
        .drop_duplicates(subset=["symbol", "report_date"], keep="last")
        .sort_values(["symbol", "report_date"])
        .reset_index(drop=True)
    )
    return df


def attach_fundamentals(events: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    e = events.dropna(subset=["update_date"]).copy()
    e["update_date"] = pd.to_datetime(e["update_date"], errors="coerce")
    f = fund.dropna(subset=["report_date"]).copy()
    f["report_date"] = pd.to_datetime(f["report_date"], errors="coerce")

    e = e.sort_values(["update_date", "symbol"]).reset_index(drop=True)
    f = f.sort_values(["report_date", "symbol"]).reset_index(drop=True)

    merged = pd.merge_asof(
        e,
        f,
        by="symbol",
        left_on="update_date",
        right_on="report_date",
        direction="backward",
        allow_exact_matches=True,
    )

    miss = merged["market_cap"].isna()
    if miss.any():
        merged_fwd = pd.merge_asof(
            e.loc[miss, :],
            f,
            by="symbol",
            left_on="update_date",
            right_on="report_date",
            direction="forward",
            allow_exact_matches=True,
        )
        for col in ["sector", "industry", "market_cap", "report_date"]:
            if col in merged_fwd.columns:
                merged.loc[miss, col] = merged_fwd[col].values

    merged["log_mktcap"] = np.log(pd.to_numeric(merged["market_cap"], errors="coerce"))
    return merged


def _min_valid_n(window: int) -> int:
    return max(5, int(MIN_VALID_SHARE * window))


def compute_post_window_mean(
    prices: pd.DataFrame,
    events: pd.DataFrame,
    window: int,
    col: str,
) -> pd.Series:
    """Mean of a daily metric over the next N trading days after update_date (exclusive)."""
    out = pd.Series(index=events.index, dtype=float)

    for sym, grp_events in events.groupby("symbol"):
        grp_prices = prices.loc[prices["symbol"] == sym, ["date", col]].reset_index(drop=True)
        if grp_prices.empty:
            continue
        dates = grp_prices["date"].values

        for idx, row in grp_events.iterrows():
            upd: pd.Timestamp = row["update_date"]
            start_idx = np.searchsorted(dates, np.datetime64(upd), side="right")  # strictly after
            end_idx = start_idx + window
            if start_idx >= len(grp_prices) or end_idx > len(grp_prices):
                out.loc[idx] = math.nan
                continue
            w = pd.to_numeric(grp_prices.loc[start_idx:end_idx - 1, col], errors="coerce").dropna()
            if len(w) < _min_valid_n(window):
                out.loc[idx] = math.nan
                continue
            out.loc[idx] = float(w.mean())

    out.name = f"{col}_{window}d_mean"
    return out


def zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mu = s.mean()
    sd = s.std(ddof=0)
    if sd == 0 or np.isnan(sd):
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mu) / sd


def winsorize_series(s: pd.Series, q: float) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    if not (0.0 < q < 0.5):
        return s
    lo = s.quantile(q)
    hi = s.quantile(1 - q)
    return s.clip(lower=lo, upper=hi)


def fit_ols(df: pd.DataFrame, dv_col: str) -> Tuple[sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame, dict]:
    X = pd.DataFrame(index=df.index)
    X["risk_density_z"] = zscore(df["risk_density"])
    X["novelty_z"] = zscore(df["novelty_prev"])
    X["concrete_z"] = zscore(df["concreteness_mean"])
    X["log_mktcap"] = df["log_mktcap"]

    if "sector" in df.columns:
        sector_dum = pd.get_dummies(df["sector"], prefix="sector", drop_first=True)
        X = pd.concat([X, sector_dum], axis=1)

    X = sm.add_constant(X, has_constant="add")
    y = pd.to_numeric(df[dv_col], errors="coerce")

    mask = (~X.isna().any(axis=1)) & (~y.isna())
    X_clean = X.loc[mask].astype(float)
    y_clean = y.loc[mask].astype(float)

    model = sm.OLS(y_clean, X_clean)
    res = model.fit(cov_type="HC1")

    params = (
        pd.DataFrame(
            {
                "term": res.params.index,
                "coef": res.params.values,
                "std_err": res.bse.values,
                "t": res.tvalues.values,
                "p_value": res.pvalues.values,
            }
        )
        .sort_values("term")
        .reset_index(drop=True)
    )
    model_stats = {
        "nobs": int(res.nobs),
        "rsquared": float(res.rsquared),
        "rsquared_adj": float(res.rsquared_adj),
    }
    return res, params, model_stats


def _log1p_safe(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    return np.log1p(s.where(s >= 0))


def _log_safe(s: pd.Series, eps: float = 0.0) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    return np.log(s + eps)


def main() -> None:
    _ensure_dirs()

    print("Loading events and metrics …")
    events = load_events_with_metrics()
    events = events.loc[events["as_of_year"] == 2023].copy()
    print(f"Events (2023): {len(events)} rows; symbols: {events['symbol'].nunique()}")

    print("Loading daily market metrics …")
    prices = load_prices()
    print(f"Daily rows: {len(prices):,}; symbols: {prices['symbol'].nunique()}")

    # Compute liquidity/volume proxies over post-publication windows
    for w in WINDOWS:
        print(f"Computing post-window means (w={w}) …")
        events[f"dollar_volume_{w}"] = compute_post_window_mean(prices, events, window=w, col="dollar_volume")
        events[f"volume_{w}"] = compute_post_window_mean(prices, events, window=w, col="volume")
        events[f"amihud_{w}"] = compute_post_window_mean(prices, events, window=w, col="amihud")

        # Log transforms (more stable)
        events[f"log1p_dollar_volume_{w}"] = _log1p_safe(events[f"dollar_volume_{w}"])
        events[f"log1p_volume_{w}"] = _log1p_safe(events[f"volume_{w}"])
        events[f"log_amihud_{w}"] = _log_safe(events[f"amihud_{w}"], eps=AMIHUD_EPS)

    print("Loading fundamentals and attaching controls …")
    fund = load_fundamentals()
    data = attach_fundamentals(events, fund)

    # Save dataset
    data.to_csv(DATASET_OUT, index=False)
    print(f"Saved dataset: {DATASET_OUT} ({len(data)} rows)")

    # Winsorization for DVs (optional)
    winsor_pct_env = os.getenv("LIQ_WINSORIZE_PCT", "").strip()
    winsor_q = 0.0
    if winsor_pct_env:
        try:
            winsor_q = float(winsor_pct_env)
        except ValueError:
            winsor_q = 0.0
        if not (0.0 < winsor_q < 0.5):
            print(f"Ignored LIQ_WINSORIZE_PCT={winsor_pct_env} (must be between 0 and 0.5)")
            winsor_q = 0.0

    # Fit OLS models for each DV
    dvs: List[str] = []
    for w in WINDOWS:
        dvs.extend(
            [
                f"log1p_dollar_volume_{w}",
                f"log1p_volume_{w}",
                f"log_amihud_{w}",
            ]
        )

    for dv in dvs:
        dv_use = dv
        if winsor_q:
            dv_w = f"{dv}_w"
            data[dv_w] = winsorize_series(data[dv], winsor_q)
            dv_use = dv_w

        print(f"\n=== OLS for {dv_use} ===")
        res, coef, model_stats = fit_ols(data, dv_use)
        print(res.summary())

        coef_out = ANALYSIS_OUT_DIR / f"ols_2023_liq_{dv_use}_coefs.csv"
        coef.to_csv(coef_out, index=False)
        stats_out = ANALYSIS_OUT_DIR / f"ols_2023_liq_{dv_use}_stats.csv"
        pd.DataFrame([model_stats]).to_csv(stats_out, index=False)
        with open(OUTPUTS_DIR / f"ols_2023_liq_{dv_use}_summary.txt", "w", encoding="utf-8") as f:
            f.write(str(res.summary()))
        print(f"Saved: {coef_out}")
        print(f"Saved: {stats_out}")


if __name__ == "__main__":
    main()
