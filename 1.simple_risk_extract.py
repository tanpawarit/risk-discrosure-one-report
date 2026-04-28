#!/usr/bin/env python3
"""
Simple EN Risk Factors Extractor (no arguments)

What it does:
- Auto-detects years from `raw_data/one-report-YYYY.zip`.
- Reads each `header.csv` inside the archive.
- Opens nested `one-report_YYYY_<companyId>_en_0.zip` (only EN zips).
- Extracts EN risk texts from `*_RISKFACTORS_*.json` with filtering:
  - Keeps only real text fields (description/title/text/content/topic/riskName...)
  - Drops labels/categories (e.g., infoCategory) and boolean/flags
  - Removes tokens like OPERATIONAL_RISK, FINANCIAL_RISK, and bare Y/N
- (Optional) Writes per-year CSV to `processed_data/one_report/<year>/riskfactors_en_simple.csv` when `RISK_WRITE_PER_YEAR=1`
- Always writes combined CSV to `processed_data/one_report/riskfactors_en_simple.csv`
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "raw_data"
OUT_DIR = BASE_DIR / "processed_data" / "one_report"
WRITE_PER_YEAR = os.getenv("RISK_WRITE_PER_YEAR", "").strip().lower() in {"1", "true", "yes", "y", "on"}


# ------------------------------- Utilities ---------------------------------

def ensure_outdir(year: int) -> Path:
    year_dir = OUT_DIR / str(year)
    year_dir.mkdir(parents=True, exist_ok=True)
    return year_dir


def list_year_archives(data_dir: Path = DATA_DIR) -> List[int]:
    years: List[int] = []
    for p in data_dir.glob("one-report-*.zip"):
        m = re.search(r"one-report-(\d{4})\.zip$", p.name)
        if m:
            years.append(int(m.group(1)))
    return sorted(set(years))


def normalize_lang(lang: Optional[str]) -> str:
    lang = (lang or "").strip().upper()
    if lang in {"TH", "T"}:
        return "TH"
    if lang in {"EN", "E"}:
        return "EN"
    if lang in {"BOTH", "B"}:
        return "BOTH"
    return lang or "EN"


def read_header_from_zip(z: zipfile.ZipFile, year: int) -> List[dict]:
    """Read `header.csv` (pipe-delimited) as list of dicts with UPPER keys."""
    name = f"{year}/header.csv"
    with z.open(name) as bf:
        tf = io.TextIOWrapper(bf, encoding="utf-8")
        rdr = csv.DictReader(tf, delimiter="|")
        rows: List[dict] = []
        for row in rdr:
            rowU = { (k or "").strip().upper(): (v if v is not None else "") for k, v in row.items() }
            rows.append(rowU)
        return rows


# -------------------------- Text collection/filter -------------------------

def collect_risk_text(struct: dict, lang_hint: Optional[str] = None) -> str:
    """Collect concatenated risk text from a language section structure.

    - Traverses dicts/lists and collects strings from likely text fields only.
    - If `lang_hint` provided ('EN' or 'TH'), avoid cross-language keys.
    - Drops labels/flags and token-like strings.
    """
    texts: List[str] = []

    # Text-like keys (whitelist)
    ALLOWED_RE = re.compile(
        r"(desc|descrip|content|text|title|heading|sub\s*title|measure|topic|risk\s*(name|title|desc|description))",
        re.I,
    )

    # Keys to always ignore
    BLACKLIST_KEYS = {
        "risktype",
        "holderrisk",
        "foreignrisk",
        "code",
        "choice",
        "symbol",
        "language",
        "infocategory",
        "category",
        "riskcategory",
        "material",
        "materialflag",
        "uploadfilenameen",
        "uploadfilenameth",
        "datastructurefilenameen",
        "datastructurefilenameth",
    }

    def is_allowed_key(k: str) -> bool:
        kl = (k or "").lower()
        if kl in BLACKLIST_KEYS:
            return False
        # boolean/flag-ish prefixes
        if re.match(r"^(is|has)[a-z]", kl):
            return False
        return bool(ALLOWED_RE.search(k))

    def lang_key_ok(k: str) -> bool:
        if not lang_hint:
            return True
        kl = (k or "").lower()
        if lang_hint.upper() == "EN" and kl.endswith("th"):
            return False
        if lang_hint.upper() == "TH" and kl.endswith("en"):
            return False
        return True

    TAG_RE = re.compile(r"<[^>]+>")
    LETTER_RE = re.compile(r"[A-Za-zก-๙]")

    def add_text(s: str):
        if not isinstance(s, str):
            return
        s = TAG_RE.sub(" ", s)
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            return
        if not LETTER_RE.search(s):
            return
        # Drop labels/flags
        us = s.upper()
        if us in {"Y", "N", "YES", "NO"}:
            return
        if re.fullmatch(r"[A-Z0-9_]{2,}", us):  # e.g., OPERATIONAL_RISK
            return
        texts.append(s)

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                allowed = is_allowed_key(k) and lang_key_ok(k)
                if isinstance(v, str):
                    if allowed:
                        add_text(v)
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    if isinstance(struct, dict):
        rf = struct.get("riskFactors")
        walk(rf if rf is not None else struct)

    return "\n".join(texts)


# ------------------------------- Extraction --------------------------------

@dataclass
class Row:
    symbol: str
    company_id: int
    as_of_year: int
    update_date: str
    update_year: str
    update_month: str
    risk_text: str


def extract_en_text_from_nested_zip(outer_zip: zipfile.ZipFile, nested_rel_path: str) -> str:
    """Return concatenated EN text from matching RISKFACTORS JSON files in the nested zip.
    Returns empty string if none.
    """
    try:
        with outer_zip.open(nested_rel_path) as f:
            with zipfile.ZipFile(io.BytesIO(f.read())) as inner:
                texts: List[str] = []
                for name in inner.namelist():
                    if "RISKFACTORS" not in name or not name.lower().endswith(".json"):
                        continue
                    try:
                        obj = json.loads(inner.read(name))
                    except Exception:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    sec = obj.get("en")
                    if isinstance(sec, dict):
                        t = collect_risk_text(sec, "EN")
                        if t:
                            texts.append(t)
                return "\n".join(texts)
    except KeyError:
        return ""
    except Exception:
        return ""


def build_rows_for_year(year: int) -> List[Row]:
    zip_path = DATA_DIR / f"one-report-{year}.zip"
    if not zip_path.exists():
        print(f"❌ Missing archive: {zip_path}")
        return []

    rows: List[Row] = []
    with zipfile.ZipFile(zip_path, "r") as z:
        header = read_header_from_zip(z, year)
        for r in header:
            lang = normalize_lang(r.get("LANGUAGE"))
            filename = (r.get("FILENAME") or "").strip()
            if not filename:
                continue
            # Process only EN language entries
            if lang != "EN" and "_en_" not in filename.lower():
                continue
            nested = f"{year}/{filename}"
            text = extract_en_text_from_nested_zip(z, nested)
            if not text:
                continue
            symbol = (r.get("SYMBOL") or "").strip()
            company_id_str = (r.get("COMPANY_ID") or "").strip()
            try:
                company_id = int(company_id_str) if company_id_str else -1
            except Exception:
                company_id = -1
            update_date = (r.get("UPDATE_DATE") or "").strip()
            # Derive year/month strings from update_date if present
            uy = um = ""
            m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", update_date)
            if m:
                uy, um = m.group(1), m.group(2)
            rows.append(Row(symbol=symbol, company_id=company_id, as_of_year=year, update_date=update_date, update_year=uy, update_month=um, risk_text=text))
    return rows


def write_simple_csv(path: Path, rows: List[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "company_id", "as_of_year", "update_date", "update_year", "update_month", "risk_text"])
        for r in rows:
            w.writerow([r.symbol, r.company_id, r.as_of_year, r.update_date, r.update_year, r.update_month, r.risk_text])


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(BASE_DIR))
    except ValueError:
        return str(path)


def main() -> None:
    years = list_year_archives()
    if not years:
        print(f"No one-report-YYYY.zip found under {display_path(DATA_DIR)}/")
        sys.exit(1)

    combined: List[Row] = []
    for y in years:
        year_rows = build_rows_for_year(y)
        if WRITE_PER_YEAR:
            write_simple_csv(ensure_outdir(y) / "riskfactors_en_simple.csv", year_rows)
        combined.extend(year_rows)

    combined_path = OUT_DIR / "riskfactors_en_simple.csv"
    write_simple_csv(combined_path, combined)

    print("Simple EN extraction complete. Outputs:")
    if WRITE_PER_YEAR:
        for y in years:
            print(f"  - {display_path(OUT_DIR / str(y) / 'riskfactors_en_simple.csv')}")
    else:
        print("  - per-year CSVs skipped (set RISK_WRITE_PER_YEAR=1 to enable)")
    print(f"  - {display_path(combined_path)}")


if __name__ == "__main__":
    main()
