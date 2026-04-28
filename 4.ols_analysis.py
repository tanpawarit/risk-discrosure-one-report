#!/usr/bin/env python3
"""
Pooled OLS analysis for Risk Factors disclosure quality vs. post-publication volatility.

Inputs (defaults):
- processed_data/one_report/riskfactors_en_simple.csv (symbol, as_of_year, update_date, risk_text)
- processed_data/metrics/riskfactors_metrics.csv (symbol, as_of_year, risk_density, novelty_prev, concreteness_mean, ...)
- processed_data/market/daily_ohlcv_metrics.csv (date, symbol, log_ret, ...)
- processed_data/market/fundamentals_summary.csv (symbol, report_date, sector, industry, market_cap, ...)

Outputs:
- processed_data/analysis/ols_2023_dataset.csv (merged, ready-to-model dataset for 2023)
- outputs/ols_2023_rv30_summary.txt, outputs/ols_2023_rv60_summary.txt (statsmodels summaries)

Run: `python 4.ols_analysis.py`
"""

from __future__ import annotations

import math
from pathlib import Path
import os
from typing import List, Optional, Tuple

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


def _ensure_dirs() -> None:
    ANALYSIS_OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def load_events_with_metrics() -> pd.DataFrame:
    """Load risk factor events with metrics and update_date.

    Dedupes any (symbol, as_of_year) duplicates by taking the latest update_date.
    """
    df_text = pd.read_csv(RF_TEXT_PATH, parse_dates=["update_date"])  # update_date as datetime
    cols_needed = {"symbol", "as_of_year", "update_date"}
    if not cols_needed.issubset(df_text.columns):
        missing = cols_needed - set(df_text.columns)
        raise SystemExit(f"riskfactors_en_simple missing columns: {sorted(missing)}")

    df_metrics = pd.read_csv(RF_METRICS_PATH)
    m_needed = {"symbol", "as_of_year", "risk_density", "novelty_prev", "concreteness_mean"}
    if not m_needed.issubset(df_metrics.columns):
        missing = m_needed - set(df_metrics.columns)
        raise SystemExit(f"riskfactors_metrics missing columns: {sorted(missing)}")

    # Reduce text df to necessary cols; keep latest update_date per (symbol, as_of_year)
    df_text = df_text[["symbol", "as_of_year", "update_date"]].dropna(subset=["symbol", "as_of_year"]).copy()
    df_text.sort_values(["symbol", "as_of_year", "update_date"], inplace=True)
    df_text = df_text.groupby(["symbol", "as_of_year"], as_index=False).agg({"update_date": "max"})

    # Join metrics with update_date
    events = (
        df_metrics.merge(df_text, on=["symbol", "as_of_year"], how="left")
        .dropna(subset=["update_date"])  # ensure we have a date for windowing
        .copy()
    )

    # Basic sanity
    events["update_year"] = pd.to_datetime(events["update_date"]).dt.year
    events = events.query("as_of_year in [2022, 2023]")
    events.sort_values(["symbol", "as_of_year"], inplace=True)
    return events


def load_prices() -> pd.DataFrame:
    df = pd.read_csv(OHLCV_PATH, parse_dates=["date"])
    needed = {"date", "symbol", "log_ret"}
    if not needed.issubset(df.columns):
        missing = needed - set(df.columns)
        raise SystemExit(f"daily_ohlcv_metrics missing columns: {sorted(missing)}")
    # Keep only necessary cols to limit memory
    return df[["date", "symbol", "log_ret"]].sort_values(["symbol", "date"]).reset_index(drop=True)


def load_fundamentals() -> pd.DataFrame:
    df = pd.read_csv(FUND_PATH, parse_dates=["report_date"])  # annual snapshot
    needed = {"symbol", "report_date", "sector", "industry", "market_cap"}
    if not needed.issubset(df.columns):
        missing = needed - set(df.columns)
        raise SystemExit(f"fundamentals_summary missing columns: {sorted(missing)}")
    # Deduplicate per (symbol, report_date)
    df = (
        df[["symbol", "report_date", "sector", "industry", "market_cap"]]
        .drop_duplicates(subset=["symbol", "report_date"], keep="last")
        .sort_values(["symbol", "report_date"])  # required for merge_asof
        .reset_index(drop=True)
    )
    return df


def compute_realized_volatility(
    prices: pd.DataFrame,
    events: pd.DataFrame,
    window: int,
) -> pd.Series:
    """Compute post-event realized volatility over next N trading days per event.

    Uses std of log returns over the next N rows after update_date within each symbol.
    Returns a Series aligned to events.index.
    """
    vol = pd.Series(index=events.index, dtype=float)

    for sym, grp_events in events.groupby("symbol"):
        grp_prices = prices.loc[prices["symbol"] == sym, ["date", "log_ret"]].reset_index(drop=True)
        if grp_prices.empty:
            continue
        dates = grp_prices["date"].values

        # Pre-compute to speed up lookup
        for idx, row in grp_events.iterrows():
            upd: pd.Timestamp = row["update_date"]
            # first index strictly after update_date
            start_idx = np.searchsorted(dates, np.datetime64(upd), side="right")
            end_idx = start_idx + window
            if start_idx >= len(grp_prices) or end_idx > len(grp_prices):
                vol.loc[idx] = math.nan
                continue
            window_rets = grp_prices.loc[start_idx:end_idx - 1, "log_ret"].astype(float)
            # drop NaNs in returns; require sufficient data
            window_rets = window_rets.dropna()
            if len(window_rets) < max(5, int(0.6 * window)):
                vol.loc[idx] = math.nan
                continue
            vol.loc[idx] = float(window_rets.std(ddof=1))  # realized volatility (non-annualized)

    vol.name = f"rv{window}"
    return vol


def attach_fundamentals(events: pd.DataFrame, fund: pd.DataFrame) -> pd.DataFrame:
    """Attach sector/industry and market_cap via asof-join.

    Strategy: match (symbol, update_date) to nearest fundamentals report on or before
    update_date; if none, fallback to the next after (forward). Ensures keys sorted.
    """
    # Ensure datetime and drop missing keys
    e = events.dropna(subset=["update_date"]).copy()
    e["update_date"] = pd.to_datetime(e["update_date"], errors="coerce")
    f = fund.dropna(subset=["report_date"]).copy()
    f["report_date"] = pd.to_datetime(f["report_date"], errors="coerce")

    # Sort by key then 'by' to satisfy merge_asof's global monotonic requirement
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

    # Fallback forward where still missing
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


def zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mu = s.mean()
    sd = s.std(ddof=0)
    if sd == 0 or np.isnan(sd):
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - mu) / sd


def winsorize_series(s: pd.Series, q: float) -> pd.Series:
    """Symmetric winsorization at quantiles [q, 1-q] ignoring NaNs."""
    s = pd.to_numeric(s, errors="coerce")
    if not (0.0 < q < 0.5):
        return s
    lo = s.quantile(q)
    hi = s.quantile(1 - q)
    return s.clip(lower=lo, upper=hi)


def fit_ols(df: pd.DataFrame, dv_col: str) -> Tuple[sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame, dict]:
    # Build design matrix: core metrics (z-scored) + controls
    X = pd.DataFrame(index=df.index)
    X["risk_density_z"] = zscore(df["risk_density"])  # density of risk words
    X["novelty_z"] = zscore(df["novelty_prev"])       # novelty vs previous year
    X["concrete_z"] = zscore(df["concreteness_mean"]) # concreteness
    X["log_mktcap"] = df["log_mktcap"]

    # FE: sector (and year if multiple years present)
    # Sector dummies (drop first to avoid collinearity)
    if "sector" in df.columns:
        sector_dum = pd.get_dummies(df["sector"], prefix="sector", drop_first=True)
        X = pd.concat([X, sector_dum], axis=1)
    # Year FE only if more than one unique year in the sample
    if "as_of_year" in df.columns and pd.Series(df["as_of_year"]).nunique() > 1:
        year_dum = pd.get_dummies(df["as_of_year"].astype(int), prefix="year", drop_first=True)
        X = pd.concat([X, year_dum], axis=1)

    X = sm.add_constant(X, has_constant="add")
    y = pd.to_numeric(df[dv_col], errors="coerce")

    # Drop rows with missing
    mask = (~X.isna().any(axis=1)) & (~y.isna())
    X_clean = X.loc[mask].astype(float)
    y_clean = y.loc[mask].astype(float)

    if len(y_clean) < 30:
        print(f"[WARN] Too few observations for {dv_col}: {len(y_clean)} usable rows")

    model = sm.OLS(y_clean, X_clean)
    res = model.fit(cov_type="HC1")  # heteroskedasticity-robust SEs

    # Tidy coefficients
    params = (
        pd.DataFrame({
            "term": res.params.index,
            "coef": res.params.values,
            "std_err": res.bse.values,
            "t": res.tvalues.values,
            "p_value": res.pvalues.values,
        })
        .sort_values("term")
        .reset_index(drop=True)
    )
    model_stats = {
        "nobs": int(res.nobs),
        "rsquared": float(res.rsquared),
        "rsquared_adj": float(res.rsquared_adj),
    }
    return res, params, model_stats


def main() -> None:
    _ensure_dirs()

    print("Loading events and metrics …")
    events = load_events_with_metrics()
    print(f"Events: {len(events)} rows; symbols: {events['symbol'].nunique()}")

    print("Loading prices …")
    prices = load_prices()
    print(f"Prices: {len(prices):,} rows; symbols: {prices['symbol'].nunique()}")

    # Focus scope: 2023-only cross-section (novelty comparable vs 2022)
    events = events.loc[events["as_of_year"] == 2023].copy()
    print(f"Filtering to 2023-only: {len(events)} events")

    print("Computing realized volatility windows (30, 60 days) …")
    events["rv30"] = compute_realized_volatility(prices, events, window=30)
    events["rv60"] = compute_realized_volatility(prices, events, window=60)

    # Optional DV winsorization via env var (e.g., OLS_WINSORIZE_PCT=0.01)
    winsor_pct_env = os.getenv("OLS_WINSORIZE_PCT", "").strip()
    dv_cols = ["rv30", "rv60"]
    use_cols = dv_cols
    if winsor_pct_env:
        try:
            q = float(winsor_pct_env)
        except ValueError:
            q = 0.0
        if 0.0 < q < 0.5:
            print(f"Applying winsorization to DVs at q={q}")
            for c in dv_cols:
                events[f"{c}_w"] = winsorize_series(events[c], q)
            use_cols = [f"{c}_w" for c in dv_cols]
        else:
            print(f"Ignored OLS_WINSORIZE_PCT={winsor_pct_env} (must be between 0 and 0.5)")

    print("Loading fundamentals and attaching controls …")
    fund = load_fundamentals()
    data = attach_fundamentals(events, fund)

    # Save the analysis dataset for transparency
    out_csv = ANALYSIS_OUT_DIR / "ols_2023_dataset.csv"
    data.to_csv(out_csv, index=False)
    print(f"Saved analysis dataset: {out_csv} ({len(data)} rows)")

    # Fit OLS for rv30 and rv60
    # Choose DV columns (raw or winsorized if present)
    dv_list = use_cols
    for dv in dv_list:
        print(f"\n=== OLS for {dv} ===")
        res, coef, model_stats = fit_ols(data, dv)
        print(res.summary())

        # Save artifacts
        coef_out = ANALYSIS_OUT_DIR / f"ols_2023_{dv}_coefs.csv"
        coef.to_csv(coef_out, index=False)
        stats_out = ANALYSIS_OUT_DIR / f"ols_2023_{dv}_stats.csv"
        pd.DataFrame([model_stats]).to_csv(stats_out, index=False)
        with open(OUTPUTS_DIR / f"ols_2023_{dv}_summary.txt", "w", encoding="utf-8") as f:
            f.write(str(res.summary()))
        print(f"Saved: {coef_out}")
        print(f"Saved: {stats_out}")


if __name__ == "__main__":
    main()
