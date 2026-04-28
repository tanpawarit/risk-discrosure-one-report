#!/usr/bin/env python3
"""
Fetch daily market data and firm fundamentals from Yahoo Finance.

Outputs mirror the previous EODHD pipeline while removing the API dependency:
- Daily OHLCV + computed metrics for each SET symbol (default suffix ".BK").
- Combined history across all symbols.
- Optional benchmark series.
- Yearly fundamentals summary with size/ROA/leverage proxies.

Configuration uses environment variables (or `.env`) to keep the workflow simple:
- `YF_START_DATE` / `YF_END_DATE` (or `YF_YEARS=2022,2023`).
- `YF_SUFFIX` for ticker suffix (default `.BK`).
- `YF_FETCH_DAILY`, `YF_FETCH_FUNDAMENTALS`, `YF_BENCHMARK`, `YF_SYMBOLS_FILE`,
  `YF_SLEEP`, `YF_DRY_RUN`, etc.
Run with: `python fetch_market_data.py`.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except Exception as exc:  # pragma: no cover - import guard
    raise SystemExit("yfinance is required. Install via 'pip install yfinance'.") from exc

try:
    from dotenv import load_dotenv  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    load_dotenv = None


BASE_DIR = Path(__file__).resolve().parent
RISK_CSV = BASE_DIR / "processed_data" / "one_report" / "riskfactors_en_simple.csv"
OUT_ROOT = BASE_DIR / "processed_data" / "market"
FUNDAMENTALS_SUMMARY = OUT_ROOT / "fundamentals_summary.csv"


# ------------------------------ Helpers ------------------------------------


def _fallback_load_dotenv() -> None:
    for candidate in [
        Path.cwd() / ".env",
        Path(__file__).resolve().parent / ".env",
        Path(__file__).resolve().parent.parent / ".env",
    ]:
        if candidate.exists():
            try:
                for raw in candidate.read_text(encoding="utf-8").splitlines():
                    line = raw.strip()
                    if not line or line.startswith("#"):
                        continue
                    if line.lower().startswith("export "):
                        line = line[7:].lstrip()
                    if "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("'\"")
                    if key and key not in os.environ:
                        os.environ[key] = val
            except Exception:
                pass
            break


def _ensure_out_dirs(save_per_symbol: bool) -> Tuple[Path, Optional[Path]]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    per_symbol = OUT_ROOT / "per_symbol"
    if save_per_symbol:
        per_symbol.mkdir(parents=True, exist_ok=True)
        return OUT_ROOT, per_symbol
    return OUT_ROOT, None


def _read_symbols_from_risk_csv(path: Path = RISK_CSV) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Missing risk CSV: {path}")
    df = pd.read_csv(path)
    syms = (
        df["symbol"].astype(str).str.strip().replace({"nan": ""}).loc[lambda s: s != ""].unique().tolist()
    )
    syms.sort()
    return syms


def _date_range_from_years(years: Iterable[int]) -> Tuple[str, str]:
    years = list(sorted(set(int(y) for y in years)))
    if not years:
        raise ValueError("Empty years for date range")
    start = f"{years[0]}-01-01"
    end = f"{years[-1]}-12-31"
    return start, end


def _to_float(val: object) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in {"na", "n/a", "none", "null"}:
            return float("nan")
        s = s.replace(",", "")
        if s.endswith("%"):
            try:
                return float(s[:-1]) / 100.0
            except ValueError:
                return float("nan")
        try:
            return float(s)
        except ValueError:
            return float("nan")
    if isinstance(val, (pd.Series, np.ndarray)):
        try:
            return _to_float(val.item())
        except Exception:
            return float("nan")
    return float("nan")


def _year_from_label(label: object) -> Optional[int]:
    if isinstance(label, pd.Timestamp):
        return int(label.year)
    if hasattr(label, "year"):
        try:
            return int(label.year)
        except Exception:
            return None
    try:
        ts = pd.to_datetime(label, errors="coerce")
    except Exception:
        ts = None
    if ts is not None and not pd.isna(ts):
        return int(ts.year)
    try:
        return int(str(label)[:4])
    except Exception:
        return None


def _label_to_datestr(label: object) -> Optional[str]:
    try:
        ts = pd.to_datetime(label, errors="coerce")
    except Exception:
        return None
    if ts is None or pd.isna(ts):
        return None
    return ts.date().isoformat()


def _norm_index_map(df: pd.DataFrame) -> Dict[str, str]:
    return {str(idx).strip().lower(): str(idx) for idx in df.index}


def _extract_value(df: Optional[pd.DataFrame], col: object, candidates: Iterable[str]) -> float:
    if df is None or df.empty:
        return float("nan")
    if col not in df.columns:
        return float("nan")
    idx_map = _norm_index_map(df)
    for cand in candidates:
        key = cand.strip().lower()
        if key in idx_map:
            raw = df.loc[idx_map[key], col]
            return _to_float(raw)
    return float("nan")


# --------------------------- Metrics & Fetch --------------------------------


def _compute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    px = df["adj_close"].astype(float)
    df["ret"] = px.pct_change()
    with np.errstate(divide="ignore", invalid="ignore"):
        df["log_ret"] = np.log1p(df["ret"].astype(float))
    vol = df["volume"].fillna(0).astype(float)
    dpx = px.fillna(df["close"].astype(float))
    df["dollar_volume"] = dpx * vol
    with np.errstate(divide="ignore", invalid="ignore"):
        df["amihud"] = df["ret"].abs() / df["dollar_volume"].replace({0.0: np.nan})
    df.replace([np.inf, -np.inf], pd.NA, inplace=True)
    return df


def _fetch_history(symbol: str, cfg: "FetchConfig") -> pd.DataFrame:
    ticker = f"{symbol}{cfg.suffix}" if cfg.suffix else symbol
    tk = yf.Ticker(ticker)
    hist = tk.history(start=cfg.start, end=cfg.end, interval="1d", auto_adjust=False)
    if hist.empty:
        raise ValueError("No historical data returned")
    hist = hist.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    })
    hist.reset_index(inplace=True)
    if "Date" in hist.columns:
        hist.rename(columns={"Date": "date"}, inplace=True)
    hist["date"] = pd.to_datetime(hist["date"], errors="coerce").dt.date
    hist["symbol"] = symbol
    return hist[["date", "open", "high", "low", "close", "adj_close", "volume", "symbol"]]


def _fetch_benchmark(ticker: str, cfg: "FetchConfig") -> Optional[pd.DataFrame]:
    tk = yf.Ticker(ticker)
    hist = tk.history(start=cfg.start, end=cfg.end, interval="1d", auto_adjust=False)
    if hist.empty:
        return None
    hist = hist.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    })
    hist.reset_index(inplace=True)
    if "Date" in hist.columns:
        hist.rename(columns={"Date": "date"}, inplace=True)
    hist["date"] = pd.to_datetime(hist["date"], errors="coerce").dt.date
    return hist[["date", "open", "high", "low", "close", "adj_close", "volume"]]


def fetch_and_save_symbols(symbols: List[str], cfg: "FetchConfig") -> Tuple[List[pd.DataFrame], Path]:
    out_dir, per_symbol_dir = _ensure_out_dirs(cfg.save_per_symbol)
    combined: List[pd.DataFrame] = []

    for i, sym in enumerate(symbols, 1):
        per_path: Optional[Path] = None
        if cfg.save_per_symbol and per_symbol_dir is not None:
            per_path = per_symbol_dir / f"{sym}.csv"
            if per_path.exists() and not cfg.overwrite:
                try:
                    df = pd.read_csv(per_path, parse_dates=["date"], dtype={"symbol": str})
                    combined.append(df)
                    print(f"[{i}/{len(symbols)}] ✓ Cached {sym} -> {per_path}")
                    continue
                except Exception:
                    pass

        if cfg.dry_run:
            print(f"[{i}/{len(symbols)}] ⏭️  Dry-run skip history fetch for {sym}")
            continue

        try:
            df = _fetch_history(sym, cfg)
        except Exception as e:
            print(f"[{i}/{len(symbols)}] ⚠️  History fetch failed for {sym}: {e}")
            continue

        df = _compute_metrics(df)
        if cfg.save_per_symbol and per_path is not None:
            df.to_csv(per_path, index=False)
        combined.append(df)
        print(f"[{i}/{len(symbols)}] ✓ Fetched {sym} ({len(df)} rows)")
        time.sleep(cfg.sleep)

    if cfg.save_per_symbol:
        map_path = out_dir / "symbols_mapping.csv"
        with open(map_path, "w", encoding="utf-8", newline="") as f:
            f.write("symbol,ticker\n")
            for sym in symbols:
                ticker = f"{sym}{cfg.suffix}" if cfg.suffix else sym
                f.write(f"{sym},{ticker}\n")

    combined_path = out_dir / "daily_ohlcv_metrics.csv"
    if combined:
        all_df = pd.concat(combined, ignore_index=True)
        all_df.to_csv(combined_path, index=False)
    else:
        all_df = pd.DataFrame()
    return [all_df], out_dir


# --------------------------- Fundamentals ----------------------------------


def _extract_fundamental_rows(symbol: str, tk: "yf.Ticker") -> List[Dict[str, object]]:
    try:
        info = tk.get_info()  # type: ignore[attr-defined]
    except Exception:
        info = {}

    sector = info.get("sector") or info.get("sectorDisp")
    industry = info.get("industry") or info.get("industryDisp")
    country = info.get("country") or info.get("countryDisp")
    currency = info.get("financialCurrency") or info.get("currency")
    market_cap = _to_float(info.get("marketCap"))
    shares_out = _to_float(info.get("sharesOutstanding"))

    try:
        bs = tk.balance_sheet
    except Exception:
        bs = None
    try:
        inc = tk.financials
    except Exception:
        inc = None

    columns = []
    if bs is not None and not bs.empty:
        columns.extend(list(bs.columns))
    if inc is not None and not inc.empty:
        columns.extend(list(inc.columns))

    rows: List[Dict[str, object]] = []
    if not columns:
        rows.append(
            {
                "symbol": symbol,
                "report_date": None,
                "fiscal_year": float("nan"),
                "sector": sector,
                "industry": industry,
                "country": country,
                "currency": currency,
                "market_cap": market_cap,
                "shares_outstanding": shares_out,
                "total_assets": float("nan"),
                "total_equity": float("nan"),
                "total_liabilities": float("nan"),
                "total_debt": float("nan"),
                "net_income": float("nan"),
                "roa": float("nan"),
                "leverage": float("nan"),
            }
        )
        return rows

    seen_cols = []
    for col in columns:
        if col in seen_cols:
            continue
        seen_cols.append(col)
        fiscal_year = _year_from_label(col)
        report_date = _label_to_datestr(col)

        total_assets = _extract_value(
            bs,
            col,
            ["total assets", "totalassets", "totalassetsusdmrq", "total assetsusd"],
        )
        total_equity = _extract_value(
            bs,
            col,
            [
                "total stockholder equity",
                "total stockholders equity",
                "totalshareholderequity",
                "total equity",
            ],
        )
        total_liabilities = _extract_value(
            bs,
            col,
            ["total liabilities", "totalliabilities"],
        )
        total_debt = _extract_value(
            bs,
            col,
            ["long term debt", "total debt", "longtermdebt", "totaldebt"],
        )
        net_income = _extract_value(
            inc,
            col,
            ["net income", "netincome", "netincometoshares"],
        )

        roa = float("nan")
        if not np.isnan(total_assets) and total_assets != 0 and not np.isnan(net_income):
            roa = net_income / total_assets

        leverage = float("nan")
        if not np.isnan(total_equity) and total_equity != 0 and not np.isnan(total_debt):
            leverage = total_debt / total_equity

        rows.append(
            {
                "symbol": symbol,
                "report_date": report_date,
                "fiscal_year": fiscal_year,
                "sector": sector,
                "industry": industry,
                "country": country,
                "currency": currency,
                "market_cap": market_cap,
                "shares_outstanding": shares_out,
                "total_assets": total_assets,
                "total_equity": total_equity,
                "total_liabilities": total_liabilities,
                "total_debt": total_debt,
                "net_income": net_income,
                "roa": roa,
                "leverage": leverage,
            }
        )

    return rows


def fetch_and_save_fundamentals(symbols: List[str], cfg: "FetchConfig") -> Optional[pd.DataFrame]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict[str, object]] = []

    for i, sym in enumerate(symbols, 1):
        tk: Optional[yf.Ticker] = None

        if cfg.dry_run:
            print(f"[{i}/{len(symbols)}] ⏭️  Dry-run skip fundamentals fetch for {sym}")
            continue

        ticker = f"{sym}{cfg.suffix}" if cfg.suffix else sym
        tk = yf.Ticker(ticker)

        try:
            rows = _extract_fundamental_rows(sym, tk)
        except Exception as e:
            print(f"[{i}/{len(symbols)}] ⚠️  Fundamentals extraction failed for {sym}: {e}")
            continue

        summary_rows.extend(rows)
        print(f"[{i}/{len(symbols)}] ✓ Fetched fundamentals {sym}")
        time.sleep(cfg.sleep)

    if summary_rows:
        df = pd.DataFrame(summary_rows)
        sort_cols = [c for c in ["symbol", "fiscal_year", "report_date"] if c in df.columns]
        if sort_cols:
            df.sort_values(sort_cols, inplace=True)
        df.to_csv(FUNDAMENTALS_SUMMARY, index=False)
        print(f"✓ Fundamentals summary saved: {FUNDAMENTALS_SUMMARY} ({len(df)} rows)")
        return df

    print("⚠️  No fundamentals summary data collected.")
    return None


# ----------------------------- Config & Run --------------------------------


def _load_env() -> None:
    if load_dotenv is not None:
        try:
            load_dotenv()
        except Exception:
            pass
    else:
        _fallback_load_dotenv()


def _str_to_bool(val: Optional[str], default: bool) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass
class FetchConfig:
    start: str
    end: str
    suffix: str = ".BK"
    sleep: float = 0.2
    timeout: int = 30  # retained for compatibility, unused for yfinance
    overwrite: bool = False
    benchmark: Optional[str] = None
    fetch_daily: bool = True
    fetch_fundamentals: bool = True
    symbols_file: Optional[Path] = None
    dry_run: bool = False
    save_per_symbol: bool = False


def load_config() -> FetchConfig:
    _load_env()

    start = os.getenv("YF_START_DATE")
    end = os.getenv("YF_END_DATE")

    years_env = os.getenv("YF_YEARS")
    if not (start and end):
        if years_env:
            try:
                years = [int(y.strip()) for y in years_env.split(",") if y.strip()]
            except ValueError:
                years = [2022, 2023]
        else:
            years = [2022, 2023]
        start, end = _date_range_from_years(years)

    suffix = os.getenv("YF_SUFFIX", ".BK")
    sleep = float(os.getenv("YF_SLEEP", "0.2"))
    overwrite = _str_to_bool(os.getenv("YF_OVERWRITE"), False)
    benchmark = os.getenv("YF_BENCHMARK")

    fetch_daily = _str_to_bool(os.getenv("YF_FETCH_DAILY"), True)
    fetch_fundamentals = _str_to_bool(os.getenv("YF_FETCH_FUNDAMENTALS"), True)
    dry_run = _str_to_bool(os.getenv("YF_DRY_RUN"), False)
    save_per_symbol = _str_to_bool(os.getenv("YF_SAVE_PER_SYMBOL"), False)

    symbols_file_env = os.getenv("YF_SYMBOLS_FILE")
    symbols_file = Path(symbols_file_env).expanduser() if symbols_file_env else None

    return FetchConfig(
        start=start,
        end=end,
        suffix=suffix,
        sleep=sleep,
        overwrite=overwrite,
        benchmark=benchmark,
        fetch_daily=fetch_daily,
        fetch_fundamentals=fetch_fundamentals,
        symbols_file=symbols_file,
        dry_run=dry_run,
        save_per_symbol=save_per_symbol,
    )


def _resolve_symbols(cfg: FetchConfig) -> List[str]:
    if cfg.symbols_file:
        path = cfg.symbols_file
        if not path.exists():
            raise FileNotFoundError(f"Symbols file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            symbols = [line.strip() for line in f if line.strip()]
        if not symbols:
            raise ValueError(f"Symbols file {path} is empty")
        return sorted(set(s.upper() for s in symbols))
    return _read_symbols_from_risk_csv()


def run() -> int:
    cfg = load_config()

    try:
        symbols = _resolve_symbols(cfg)
    except Exception as e:
        print(f"❌ Could not resolve symbols: {e}")
        return 2

    print(
        "Planned fetch",
        {
            "symbols": len(symbols),
            "start": cfg.start,
            "end": cfg.end,
            "suffix": cfg.suffix,
            "fetch_daily": cfg.fetch_daily,
            "fetch_fundamentals": cfg.fetch_fundamentals,
            "benchmark": cfg.benchmark,
            "dry_run": cfg.dry_run,
            "save_per_symbol": cfg.save_per_symbol,
        },
    )

    if cfg.fetch_daily:
        fetch_and_save_symbols(symbols, cfg)
    else:
        print("Skipping daily price fetch (YF_FETCH_DAILY=0).")

    if cfg.benchmark:
        if cfg.dry_run:
            print("Dry run enabled. Skipping benchmark fetch.")
        else:
            try:
                bench_df = _fetch_benchmark(cfg.benchmark, cfg)
                if bench_df is not None:
                    out_dir, _ = _ensure_out_dirs(cfg.save_per_symbol)
                    out_path = out_dir / "benchmark.csv"
                    bench_df = _compute_metrics(bench_df.assign(symbol=cfg.benchmark))
                    bench_df.to_csv(out_path, index=False)
                    print(f"✓ Benchmark saved: {out_path} ({len(bench_df)} rows)")
                else:
                    print(f"⚠️  Benchmark fetch returned no data: {cfg.benchmark}")
            except Exception as e:
                print(f"⚠️  Benchmark fetch failed for {cfg.benchmark}: {e}")

    if cfg.fetch_fundamentals:
        fetch_and_save_fundamentals(symbols, cfg)
    else:
        print("Skipping fundamentals fetch (YF_FETCH_FUNDAMENTALS=0).")

    print("✅ Market data tasks completed. Outputs under processed_data/market/")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
