#!/usr/bin/env python3
"""
Simple, readable metrics for One Report Risk Factors (EN):

Outputs per (symbol, as_of_year):
- risk_density: share of tokens in Loughran–McDonald Negative/Uncertainty/Litigious
- novelty_prev: 1 - cosine(BM25_t, BM25_{t-1}) within the same symbol
- concreteness_mean/coverage: lexicon-based concreteness using Brysbaert et al. human ratings

Run: just `python 3.lm_metrics.py` (no CLI args). Uses fixed default paths.

Inputs (defaults):
- processed_data/one_report/riskfactors_en_simple.csv (symbol, company_id, as_of_year, update_date, risk_text)
- resource/Loughran-McDonald_MasterDictionary_1993-2024.csv

Output:
- processed_data/metrics/riskfactors_metrics.csv
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd
from rank_bm25 import BM25Okapi


# Fixed paths and small knobs (no argparse)
BASE_DIR = Path(__file__).resolve().parent
ONE_REPORT_DIR = BASE_DIR / "processed_data" / "one_report"
METRICS_DIR = BASE_DIR / "processed_data" / "metrics"
RESOURCE_DIR = BASE_DIR / "resource"

INPUT_PATH = ONE_REPORT_DIR / "riskfactors_en_simple.csv"
LMD_PATH = RESOURCE_DIR / "Loughran-McDonald_MasterDictionary_1993-2024.csv"
CONCRETENESS_PATH = RESOURCE_DIR / "Concreteness_ratings_Brysbaert_et_al_BRM.xlsx"
OUTPUT_PATH = METRICS_DIR / "riskfactors_metrics.csv"

DEDUP_ON_SYMBOL_YEAR = True


# -------------------------- Text preprocessing ---------------------------

TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[a-zA-Z']+")


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = TAG_RE.sub(" ", text)
    s = WS_RE.sub(" ", s)
    return s.strip()


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


# ----------------------- Loughran–McDonald dictionary ---------------------

RISK_COLS = ("Negative", "Uncertainty", "Litigious")


def load_lmd_risk_words(path: Path) -> Set[str]:
    df = pd.read_csv(path)
    needed = {"Word", *RISK_COLS}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"LMD dictionary missing columns: {sorted(missing)}")
    for c in RISK_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    sel = (df[list(RISK_COLS)] > 0).any(axis=1)
    return set(df.loc[sel, "Word"].astype(str).str.lower())


# ------------------------------- Metrics ---------------------------------

def compute_risk_density(tokens: Sequence[str], risk_words: Set[str]) -> Tuple[int, int, float]:
    total = len(tokens)
    if total == 0:
        return 0, 0, 0.0
    risk_count = sum(1 for t in tokens if t in risk_words)
    return risk_count, total, risk_count / total


def load_concreteness_lexicon(path: Path) -> Dict[str, float]:
    df = pd.read_excel(path)
    if "Word" not in df.columns:
        raise ValueError("Concreteness lexicon missing 'Word' column")
    conc_col = None
    for candidate in ("Conc.M", "ConcMean", "Concreteness"):
        if candidate in df.columns:
            conc_col = candidate
            break
    if conc_col is None:
        raise ValueError("Concreteness lexicon missing mean score column (expected one of Conc.M, ConcMean, Concreteness)")

    lex = (
        df[["Word", conc_col]]
        .dropna()
        .assign(Word=lambda d: d["Word"].astype(str).str.lower())
        .drop_duplicates(subset="Word", keep="first")
    )
    return dict(zip(lex["Word"], lex[conc_col].astype(float)))


def compute_concreteness_from_lexicon(tokens: Sequence[str], lexicon: Dict[str, float]) -> Tuple[int, float, float]:
    total = len(tokens)
    if total == 0:
        return 0, 0.0, float("nan")
    scores = [lexicon[t] for t in tokens if t in lexicon]
    matched = len(scores)
    if matched == 0:
        return 0, 0.0, float("nan")
    coverage = matched / total
    mean_score = sum(scores) / matched
    return matched, coverage, mean_score


# Novelty (BM25 + cosine) against previous year within symbol


def _bm25_vectors(prev_tokens: Sequence[str], cur_tokens: Sequence[str]) -> Tuple[Dict[str, float], Dict[str, float]]:
    bm25 = BM25Okapi([list(prev_tokens), list(cur_tokens)])
    vocab = set(prev_tokens) | set(cur_tokens)
    if not vocab:
        return {}, {}
    weights_prev: Dict[str, float] = {}
    weights_cur: Dict[str, float] = {}
    for term in vocab:
        scores = bm25.get_scores([term])
        weights_prev[term] = float(scores[0])
        weights_cur[term] = float(scores[1])
    return weights_prev, weights_cur


def _cosine(w1: Dict[str, float], w2: Dict[str, float]) -> float:
    if not w1 or not w2:
        return float("nan")
    keys = set(w1) | set(w2)
    dot = sum(w1.get(t, 0.0) * w2.get(t, 0.0) for t in keys)
    n1 = math.sqrt(sum(v * v for v in w1.values()))
    n2 = math.sqrt(sum(v * v for v in w2.values()))
    if n1 == 0.0 or n2 == 0.0:
        return float("nan")
    return dot / (n1 * n2)


def compute_novelty_prev_year_bm25(df: pd.DataFrame, text_col: str) -> pd.Series:
    novelty = pd.Series(index=df.index, dtype=float)
    for sym, grp in df.groupby("symbol", sort=False):
        grp = grp.sort_values("as_of_year")
        prev_text: Optional[str] = None
        for idx, row in grp.iterrows():
            cur = str(row[text_col] or "")
            if prev_text is None:
                novelty.loc[idx] = math.nan
            else:
                # Tokenize both docs
                t_prev = tokenize(prev_text)
                t_cur = tokenize(cur)
                if not t_prev or not t_cur:
                    novelty.loc[idx] = math.nan
                else:
                    w_prev, w_cur = _bm25_vectors(t_prev, t_cur)
                    sim = _cosine(w_prev, w_cur)
                    novelty.loc[idx] = 1.0 - sim if not math.isnan(sim) else math.nan
            prev_text = cur
    novelty.name = "novelty_prev"
    return novelty


# ------------------------------- Pipeline --------------------------------

def load_texts(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["risk_text"] = df["risk_text"].fillna("")
    cols = [c for c in ["symbol", "company_id", "as_of_year", "update_date", "risk_text"] if c in df.columns]
    return df[cols].copy()


def build_metrics(df: pd.DataFrame, risk_words: Set[str], concreteness_lexicon: Dict[str, float]) -> pd.DataFrame:
    # Clean and tokenize
    df["clean_text"] = df["risk_text"].map(clean_text)
    df["tokens"] = df["clean_text"].map(tokenize)

    # Risk density
    rd = df["tokens"].map(lambda toks: compute_risk_density(toks, risk_words))
    df[["risk_tokens", "total_tokens", "risk_density"]] = pd.DataFrame(rd.tolist(), index=df.index)

    # Concreteness via lexicon
    conc = df["tokens"].map(lambda toks: compute_concreteness_from_lexicon(toks, concreteness_lexicon))
    df[["lexicon_matches", "concreteness_coverage", "concreteness_mean"]] = pd.DataFrame(conc.tolist(), index=df.index)

    # Novelty vs previous year within symbol
    df["novelty_prev"] = compute_novelty_prev_year_bm25(df, "clean_text")

    out_cols = [
        "symbol",
        "as_of_year",
        "total_tokens",
        "risk_tokens",
        "risk_density",
        "novelty_prev",
        "lexicon_matches",
        "concreteness_coverage",
        "concreteness_mean",
    ]
    return df[out_cols].copy()


def run() -> None:
    if not INPUT_PATH.exists():
        raise SystemExit(f"Input not found: {INPUT_PATH}")
    if not LMD_PATH.exists():
        raise SystemExit(f"Dictionary not found: {LMD_PATH}")
    if not CONCRETENESS_PATH.exists():
        raise SystemExit(f"Concreteness lexicon not found: {CONCRETENESS_PATH}")

    print(f"Loading texts: {INPUT_PATH}")
    df = load_texts(INPUT_PATH)

    print(f"Loading LMD risk words: {LMD_PATH}")
    risk_words = load_lmd_risk_words(LMD_PATH)
    print(f"Risk words loaded: {len(risk_words)}")

    print(f"Loading concreteness lexicon: {CONCRETENESS_PATH}")
    conc_lexicon = load_concreteness_lexicon(CONCRETENESS_PATH)
    print(f"Concreteness entries loaded: {len(conc_lexicon)}")

    print("Computing metrics …")
    out = build_metrics(df, risk_words, conc_lexicon)

    if DEDUP_ON_SYMBOL_YEAR:
        before = len(out)
        out = out.drop_duplicates(subset=["symbol", "as_of_year"], keep="first")
        after = len(out)
        if after != before:
            print(f"Deduplicated rows: {before - after} dropped")

    out.sort_values(["symbol", "as_of_year"], inplace=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved: {OUTPUT_PATH} ({len(out)} rows)")


if __name__ == "__main__":
    run()
