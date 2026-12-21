"""Refresh the stored data: World Bank snapshot, country list and indicator catalog
(with definitions), the IMF DataMapper indicator and country lists, and the copy of
the popular FRED series (uses FRED_API_KEY when set).

    python scripts/refresh_data.py                 # downloads the WDI bulk file (~300 MB)
    python scripts/refresh_data.py path/to/WDI_CSV.zip

Run weekly by .github/workflows/refresh-data.yml. The snapshot comes from the
WDI bulk file, which is far more reliable than the API; the API is only a
fallback. Anything that fails keeps its previous copy, so a bad day at the
World Bank never empties the site.
"""

import datetime as dt
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from econlab import bls  # noqa: E402
from econlab import fred  # noqa: E402
from econlab import imf  # noqa: E402
from econlab import oecd  # noqa: E402
from econlab import worldbank as wb  # noqa: E402


def lists(failures: list):
    for name, download, path in (("countries", wb.download_countries, wb.COUNTRIES_FILE),
                                 ("indicator catalog", wb.download_indicator_catalog,
                                  wb.CATALOG_FILE),
                                 ("IMF indicators", imf.download_indicators, imf.INDICATORS_FILE),
                                 ("IMF countries", imf.download_countries, imf.COUNTRIES_FILE)):
        try:
            download().to_csv(path, index=False)
            print(f"{name}: saved {path.name}")
        except Exception as err:
            failures.append(name)
            print(f"{name}: failed ({err}); keeping the old file")


def from_bulk(zip_arg: str | None) -> pd.DataFrame | None:
    try:
        if zip_arg:
            return wb.snapshot_from_bulk(Path(zip_arg))
        with tempfile.TemporaryDirectory() as tmp:
            print("Downloading the WDI bulk file ...")
            path = wb.download_bulk(Path(tmp) / "WDI_CSV.zip")
            return wb.snapshot_from_bulk(path)
    except Exception as err:
        print(f"Bulk file failed ({err}); falling back to the API.")
        return None


def from_api(codes: list[str], failures: list) -> list[pd.DataFrame]:
    frames = []
    for code in codes:
        try:
            frames.append(wb.build_snapshot(indicators=[code]))
        except Exception as err:
            failures.append(code)
            print(f"  {code}: failed ({err})")
    return frames


def fred_snapshot(failures: list):
    """The popular FRED series; series that fail keep their old rows."""
    try:
        new = fred.build_snapshot()
    except Exception as err:
        failures.append("FRED")
        print(f"FRED: failed ({err}); keeping the old file")
        return
    old = fred.load_snapshot()
    if old is not None:
        kept = old[~old["code"].astype(str).isin(set(new["code"].astype(str)))]
        new = pd.concat([new.astype({"code": str}), kept.astype({"code": str})], ignore_index=True)
    new["code"] = new["code"].astype("category")
    new.to_parquet(fred.SNAPSHOT, index=False, compression="zstd")
    fred.SNAPSHOT.with_suffix(".txt").write_text(dt.date.today().isoformat(), encoding="utf-8")
    print(f"FRED: {new['code'].nunique()} series, {len(new):,} rows")


def _merge_keep(new: pd.DataFrame, old, col: str) -> pd.DataFrame:
    """New rows, plus old rows for any series the download missed."""
    if old is None:
        return new
    kept = old[~old[col].astype(str).isin(set(new[col].astype(str)))]
    return pd.concat([new, kept], ignore_index=True)


def oecd_snapshot(failures: list):
    """The curated OECD series (slow on purpose: the OECD blocks bursts of requests)."""
    try:
        new, failed = oecd.build_snapshot()
    except Exception as err:
        failures.append("OECD")
        print(f"OECD: failed ({err}); keeping the old file")
        return
    for f in failed:
        print(f"  OECD {f}")
    new = _merge_keep(new, oecd.load_snapshot(), "code")
    new.to_parquet(oecd.SNAPSHOT, index=False, compression="zstd")
    oecd.SNAPSHOT.with_suffix(".txt").write_text(dt.date.today().isoformat(), encoding="utf-8")
    print(f"OECD: {new['code'].nunique()} series, {len(new):,} rows")


def bls_snapshot(failures: list):
    """Popular BLS series and state panels (about 12 of the 25 daily requests without a
    key; set BLS_API_KEY to also store participation, employment rates and payrolls)."""
    try:
        new, missing = bls.build_snapshot()
    except Exception as err:
        failures.append("BLS")
        print(f"BLS: failed ({err}); keeping the old file")
        return
    for m in missing:
        print(f"  BLS {m}")
    new = _merge_keep(new, bls.load_snapshot(), "series_id")
    new.to_parquet(bls.SNAPSHOT, index=False, compression="zstd")
    bls.SNAPSHOT.with_suffix(".txt").write_text(dt.date.today().isoformat(), encoding="utf-8")
    print(f"BLS: {new['series_id'].nunique()} series, {len(new):,} rows")


def main() -> int:
    wb.DATA_DIR.mkdir(exist_ok=True)
    failures: list[str] = []
    lists(failures)
    fred_snapshot(failures)
    oecd_snapshot(failures)
    bls_snapshot(failures)

    codes = list(wb.POPULAR_INDICATORS)
    bulk = from_bulk(sys.argv[1] if len(sys.argv) > 1 else None)
    frames = [bulk] if bulk is not None else []
    got = set(bulk["indicator"].unique()) if bulk is not None else set()
    missing = [c for c in codes if c not in got]
    if missing:
        print(f"{len(missing)} indicator(s) not in the bulk file; trying the API.")
        frames += from_api(missing, failures)

    old = wb.load_snapshot()
    if old is not None:  # keep old rows for anything we could not get this time
        have = set().union(*[set(f["indicator"].astype(str).unique()) for f in frames]) if frames else set()
        kept = old[old["indicator"].astype(str).isin([c for c in codes if c not in have])]
        if len(kept):
            print(f"Keeping old data for {kept['indicator'].nunique()} indicator(s).")
            frames.append(kept)
    if not frames:
        print("Nothing downloaded; snapshot unchanged.")
        return 1

    snap = pd.concat([f.astype({"iso3": str, "country": str, "indicator": str,
                                "indicator_name": str}) for f in frames], ignore_index=True)
    snap = snap.dropna(subset=["value"]).drop_duplicates(["iso3", "indicator", "year"])
    for c in ("iso3", "country", "indicator", "indicator_name"):
        snap[c] = snap[c].astype("category")
    snap["year"] = snap["year"].astype("int16")
    snap = snap.sort_values(["indicator", "iso3", "year"]).reset_index(drop=True)
    snap.to_parquet(wb.SNAPSHOT, index=False, compression="zstd")
    wb.SNAPSHOT.with_suffix(".txt").write_text(dt.date.today().isoformat(), encoding="utf-8")
    size = wb.SNAPSHOT.stat().st_size / 1e6
    print(f"snapshot: {len(snap):,} rows, {snap['indicator'].nunique()} of {len(codes)} "
          f"indicators, {size:.1f} MB")
    if failures:
        print("Failed this time (old data kept where there was any):", ", ".join(failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
