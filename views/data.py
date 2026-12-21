import datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import streamlit as st

from econlab import codegen as cg
from econlab import describe as dsc
from econlab import dictionary as dct
from econlab import fred, imf, ui
from econlab import worldbank as wb
from econlab.data import (TRANSFORMS, UPLOAD_TYPES, Dataset, excel_sheets, merge_data, prepare,
                          read_upload, to_csv_bytes, to_excel_bytes, to_long, transform)

ui.header("Get data", "Pull indicators from the World Bank, the IMF and FRED, or upload your own "
          "file. Combine sources, and download everything again.",
          image="card_data.png", eyebrow="Data")

THIS_YEAR = dt.date.today().year

GROUPS = {
    "ECOWAS (West Africa)": ["BEN", "BFA", "CPV", "CIV", "GMB", "GHA", "GIN", "GNB", "LBR",
                             "MLI", "NER", "NGA", "SEN", "SLE", "TGO"],
    "G7": ["CAN", "FRA", "DEU", "ITA", "JPN", "GBR", "USA"],
    "BRICS": ["BRA", "RUS", "IND", "CHN", "ZAF"],
    "East Africa (EAC)": ["BDI", "COD", "KEN", "RWA", "SSD", "TZA", "UGA", "SOM"],
    "South Asia": ["AFG", "BGD", "BTN", "IND", "MDV", "NPL", "PAK", "LKA"],
    "Latin America (large)": ["ARG", "BRA", "CHL", "COL", "MEX", "PER"],
}

EXAMPLES = {
    "Remittances and crises: The Gambia, Ghana, Nigeria (1990 to now)": {
        "countries": ["GMB", "GHA", "NGA"],
        "indicators": ["BX.TRF.PWKR.CD.DT", "BX.TRF.PWKR.DT.GD.ZS", "NY.GDP.MKTP.KD.ZG",
                       "NY.GDP.PCAP.KD", "PA.NUS.FCRF", "FP.CPI.TOTL.ZG", "NE.TRD.GNFS.ZS"],
        "years": (1990, THIS_YEAR - 1),
    },
    "Growth panel: ECOWAS, 15 countries (1995 to now)": {
        "countries": GROUPS["ECOWAS (West Africa)"],
        "indicators": ["NY.GDP.MKTP.KD.ZG", "NY.GDP.PCAP.KD", "NE.GDI.TOTL.ZS",
                       "NE.TRD.GNFS.ZS", "FP.CPI.TOTL.ZG", "BX.TRF.PWKR.DT.GD.ZS",
                       "BX.KLT.DINV.WD.GD.ZS"],
        "years": (1995, THIS_YEAR - 1),
    },
    "Long time series: United States (1960 to now)": {
        "countries": ["USA"],
        "indicators": ["NY.GDP.PCAP.KD", "NE.CON.PRVT.KD", "FP.CPI.TOTL.ZG", "FR.INR.RINR",
                       "NE.GDI.TOTL.ZS", "SL.UEM.TOTL.ZS"],
        "years": (1960, THIS_YEAR - 1),
    },
}


@st.cache_data(ttl=7 * 86400, show_spinner=False)
def countries() -> pd.DataFrame:
    return wb.fetch_countries()


@st.cache_data(ttl=7 * 86400, show_spinner=False)
def catalog() -> pd.DataFrame:
    return wb.fetch_indicator_catalog()


@st.cache_resource(show_spinner=False)
def snapshot():
    """Loaded once per server and shared by every visitor."""
    return wb.load_snapshot()


@st.cache_data(ttl=86400, show_spinner=False, max_entries=500)
def live_indicator(codes: tuple, code: str, start: int, end: int) -> pd.DataFrame:
    """One indicator from the API, cached on its own so changing the selection
    only downloads what is new."""
    return wb.fetch_indicator(list(codes), code, start, end)


def get_long(codes, indicators, start, end) -> pd.DataFrame:
    snap = snapshot()
    stored = set(snap["indicator"].cat.categories) if snap is not None else set()
    local = [c for c in indicators if c in stored]
    remote = [c for c in indicators if c not in stored]
    frames = [wb.from_snapshot(snap, list(codes), local, start, end)] if local else []
    if remote:
        bar = st.progress(0.0, text=f"Downloading {len(remote)} indicator(s) from the World Bank...")
        done = 0
        with ThreadPoolExecutor(min(6, len(remote))) as ex:
            futures = {ex.submit(live_indicator, tuple(codes), c, start, end): c for c in remote}
            errors = []
            for f in as_completed(futures):
                done += 1
                bar.progress(done / len(remote), text=f"Downloaded {done} of {len(remote)}")
                try:
                    frames.append(f.result())
                except Exception as err:
                    errors.append(str(err))
        bar.empty()
        if errors:
            st.warning("Some indicators could not be downloaded:\n\n- " + "\n- ".join(errors))
    if not frames:
        raise wb.WorldBankError("Nothing could be loaded.")
    return pd.concat(frames, ignore_index=True)


@st.cache_data(ttl=86400, show_spinner=False, max_entries=200)
def imf_indicator(code: str) -> pd.DataFrame:
    return imf.fetch_indicator(code)


@st.cache_data(ttl=86400, show_spinner=False, max_entries=200)
def fred_data(codes: tuple, start, end, freq, how, key):
    return fred.fetch(list(codes), start, end, freq, how, key)


def fred_key() -> str | None:
    try:
        secret = st.secrets.get("FRED_API_KEY")
    except Exception:
        secret = None
    return fred.api_key(st.session_state.get("fred_key") or secret)


def combine_choice(prefix: str) -> str:
    """Replace the current data, or add the new columns to it."""
    cur = ui.get_dataset()
    if cur is None:
        return "replace"
    return st.radio("Your current data", ["replace", "left", "outer"], horizontal=True,
                    key=f"{prefix}_combine",
                    format_func={"replace": "Replace it",
                                 "left": "Add these variables to it",
                                 "outer": "Add, and keep extra years/units too"}.get,
                    help="Adding matches rows by country (ISO3 code) and year. Series without "
                         "countries (e.g. US data from FRED) are matched by year, so every "
                         "country gets the same value: handy for global variables such as "
                         "oil prices or US interest rates.")


def deliver(df, time, entity, labels, meta, source, fetch_code, mode, origin_source,
            fetch_new=None):
    """Make freshly downloaded data the current data, or add it to the current data."""
    if mode == "replace":
        ui.set_dataset(Dataset(df, time=time, entity=entity, labels=labels, source=source,
                               meta=meta),
                       origin={"source": origin_source, "time": time, "entity": entity,
                               "labels": labels, "fetch": fetch_code})
        st.success(f"Loaded {len(df):,} rows and {len(labels)} variable(s) from {source}.")
        return
    cur = ui.get_dataset()
    try:
        new_ds, msg = merge_data(cur, df, time, entity, labels, meta, how=mode, source=source)
    except Exception as err:
        st.error(f"Could not add the data: {err}")
        return
    ui.set_dataset(new_ds, step=cg.merge_step(fetch_new or "# (download step not recorded)",
                                              time, entity, mode, source),
                   note=f"Added data from {source}: {msg}")
    st.success(msg)


def load_wdi(codes, indicators, start, end, source, mode="replace", groups=False):
    try:
        long = get_long(codes, indicators, start, end)
    except Exception as err:
        st.error(f"The download failed: {err}")
        return
    if long.empty or long["value"].notna().sum() == 0:
        st.warning("The World Bank returned no values for that selection. Try other years "
                   "or indicators.")
        return
    wide, labels = wb.to_wide(long)
    try:
        meta = wb.indicator_meta(list(labels), catalog())
    except Exception:
        meta = {}
    if groups:
        wide = wide.merge(wb.country_info(), on="iso3", how="left")
        labels = {**labels, "region": "World Bank region", "income": "World Bank income group"}
        meta = {**meta, "region": {"source": "World Bank country classification"},
                "income": {"source": "World Bank country classification (current)"}}
    empty = [c for c in labels if c in wide and wide[c].notna().sum() == 0]
    deliver(wide, "year", "country", labels, meta, source,
            cg.wdi_fetch(codes, indicators, start, end, groups), mode,
            f"World Bank, World Development Indicators ({source})",
            cg.wdi_fetch(codes, indicators, start, end, groups, target="new"))
    if empty:
        st.warning("No data for: " + ", ".join(labels[c] for c in empty))


tab_wb, tab_imf, tab_fred, tab_up, tab_ex = st.tabs([
    ":material/public: World Bank", ":material/account_balance: IMF",
    ":material/show_chart: FRED", ":material/upload_file: Upload a file",
    ":material/bolt: Examples"])

# --- World Bank -------------------------------------------------------------------
with tab_wb:
    try:
        ctry = countries()
    except Exception as err:
        st.error(f"Could not load the World Bank country list: {err}")
        st.stop()

    show_agg = st.toggle("Include regions and income groups (aggregates)", value=False)
    pool = ctry if show_agg else ctry[~ctry["aggregate"]]
    names = dict(zip(ctry["iso3"], ctry["name"]))

    def apply_group():
        g = st.session_state.get("wb_group")
        if g in GROUPS:
            st.session_state["wb_countries"] = [c for c in GROUPS[g] if c in names]

    c1, c2 = st.columns([3, 1])
    with c2:
        st.selectbox("Quick select", ["(choose a group)", *GROUPS], key="wb_group",
                     on_change=apply_group)
    with c1:
        st.multiselect("Countries", list(pool["iso3"]), key="wb_countries",
                       format_func=lambda c: f"{names.get(c, c)} ({c})",
                       placeholder="Type a country name")

    try:
        cat = catalog()
        ind_names = dict(zip(cat["code"], cat["name"]))
        ind_opts = list(wb.POPULAR_INDICATORS) + [c for c in cat["code"]
                                                  if c not in wb.POPULAR_INDICATORS]
    except Exception:
        st.caption("The full indicator list could not be loaded; showing popular indicators. "
                   "You can still type any WDI code below.")
        ind_names, ind_opts = dict(wb.POPULAR_INDICATORS), list(wb.POPULAR_INDICATORS)
    ind_names = {**wb.POPULAR_INDICATORS, **ind_names}

    snap = snapshot()
    instant = set(snap["indicator"].cat.categories) if snap is not None else set()
    chosen = st.multiselect("Indicators (popular ones first; type to search all of WDI)", ind_opts,
                            key="wb_indicators",
                            format_func=lambda c: f"{'⚡ ' if c in instant else ''}"
                                                  f"{ind_names.get(c, c)}  ·  {c}",
                            placeholder="e.g. GDP growth, inflation, remittances")
    if instant:
        asof = wb.snapshot_date()
        st.caption(f"⚡ = stored on this site, loads instantly"
                   + (f" (World Bank data as of {asof})" if asof else "")
                   + ". Others are downloaded live from the World Bank and can be slower.")
    extra = st.text_input("Other WDI codes (optional, comma-separated)",
                          placeholder="e.g. SI.POV.GINI, EG.ELC.ACCS.ZS")
    years = st.slider("Years", 1960, THIS_YEAR, (1990, THIS_YEAR - 1))
    groups = st.checkbox("Add region and income-group columns",
                         help="Text columns you can group by in Explore, or turn into dummies "
                              "on the Clean page.")
    mode = combine_choice("wb")

    codes = list(dict.fromkeys(chosen + [c.strip() for c in extra.split(",") if c.strip()]))
    if st.button("Download data", type="primary", icon=":material/download:",
                 disabled=not (st.session_state.get("wb_countries") and codes)):
        load_wdi(st.session_state["wb_countries"], codes, *years, "World Bank WDI", mode, groups)

    with st.expander("Browse the indicator catalog"):
        if "cat" in dir():
            q = st.text_input("Search indicators", placeholder="e.g. poverty, electricity, debt")
            hits = cat if not q else cat[cat["name"].str.contains(q, case=False, na=False) |
                                         cat["code"].str.contains(q, case=False, na=False) |
                                         cat["topic"].str.contains(q, case=False, na=False)]
            st.dataframe(hits, hide_index=True, width="stretch", height=300)
            st.caption("Copy a code into the box above.")

# --- IMF -----------------------------------------------------------------------------------
with tab_imf:
    st.caption("World Economic Outlook and other IMF datasets, by country and year. WEO series "
               "include IMF projections for the coming years (marked in the data dictionary).")
    try:
        imf_ind, imf_ctry = imf.indicators(), imf.countries()
    except Exception as err:
        st.error(f"Could not load the IMF lists: {err}")
        imf_ind = imf_ctry = None
    if imf_ind is not None:
        inames = dict(zip(imf_ctry["iso3"], imf_ctry["name"]))

        def imf_group():
            g = st.session_state.get("imf_group")
            if g in GROUPS:
                st.session_state["imf_countries"] = [c for c in GROUPS[g] if c in inames]

        if "imf_countries" not in st.session_state and st.session_state.get("wb_countries"):
            st.session_state["imf_countries"] = [c for c in st.session_state["wb_countries"]
                                                 if c in inames]
        c1, c2 = st.columns([3, 1])
        c2.selectbox("Quick select", ["(choose a group)", *GROUPS], key="imf_group",
                     on_change=imf_group)
        c1.multiselect("Countries", list(imf_ctry["iso3"]), key="imf_countries",
                       format_func=lambda c: f"{inames.get(c, c)} ({c})",
                       placeholder="Type a country name")
        info = imf_ind.set_index("code")
        opts = [c for c in imf.POPULAR if c in info.index] + \
               [c for c in imf_ind["code"] if c not in imf.POPULAR]
        icodes = st.multiselect(
            "Indicators (World Economic Outlook first)", opts, key="imf_indicators",
            format_func=lambda c: f"{info.loc[c, 'name']} · {info.loc[c, 'unit']}"
                                  f" · {info.loc[c, 'dataset']}",
            placeholder="e.g. real GDP growth, inflation, government debt")
        iyears = st.slider("Years", 1980, THIS_YEAR + 6, (1990, THIS_YEAR - 1), key="imf_years",
                           help="Years after the latest WEO edition are IMF projections.")
        imode = combine_choice("imf")
        if st.button("Download IMF data", type="primary", icon=":material/download:",
                     disabled=not (st.session_state.get("imf_countries") and icodes)):
            ctry_sel = st.session_state["imf_countries"]
            with st.spinner("Downloading from the IMF..."):
                try:
                    wide, labels, meta, problems = imf.fetch(icodes, ctry_sel, *iyears,
                                                             fetch_one=imf_indicator)
                except Exception as err:
                    st.error(f"The download failed: {err}")
                    wide = None
            if wide is not None:
                if problems:
                    st.warning("Some indicators could not be downloaded:\n\n- " + "\n- ".join(problems))
                deliver(wide, "year", "country", labels, meta, "IMF DataMapper",
                        cg.imf_fetch(icodes, ctry_sel, *iyears), imode, "IMF DataMapper",
                        cg.imf_fetch(icodes, ctry_sel, *iyears, target="new"))

# --- FRED ----------------------------------------------------------------------------------
with tab_fred:
    st.caption("Federal Reserve Economic Data (St. Louis Fed): US macro and financial series, "
               "commodity prices and exchange rates.")
    key = fred_key()
    with st.expander("FRED API key (optional)" + (": in use ✓" if key else "")):
        asof = fred.snapshot_date()
        st.write("Without a key, the popular series in the list load instantly from a weekly "
                 "copy" + (f" (updated {asof})" if asof else "") + "; other series come from "
                 "FRED's public download links, which can take about 10 seconds each. A free key "
                 "([get one here](https://fred.stlouisfed.org/docs/api/api_key.html)) makes "
                 "every series fast and current, and adds search, descriptions and units. It "
                 "stays in your session only. Site owners can set `FRED_API_KEY` in the "
                 "Streamlit secrets.")
        st.text_input("API key", type="password", key="fred_key")
    if key:
        q = st.text_input("Search FRED", placeholder="e.g. Nigeria exchange rate, oil price, CPI")
        if q:
            try:
                hits = fred.search(q, key)
                st.dataframe(hits, hide_index=True, width="stretch", height=240)
                st.caption("Copy a code into the box below.")
            except Exception as err:
                st.warning(f"Search failed: {err}")
    fcodes = st.multiselect("Series", list(fred.POPULAR), key="fred_codes",
                            format_func=lambda c: f"{fred.POPULAR[c][0]}  ·  {c}",
                            placeholder="e.g. oil price, federal funds rate")
    fextra = st.text_input("Other FRED codes (comma-separated)", placeholder="e.g. DEXNGUS, GDP",
                           key="fred_extra")
    c1, c2, c3 = st.columns(3)
    freq = c1.selectbox("Frequency", list(fred.FREQUENCIES), format_func=fred.FREQUENCIES.get,
                        key="fred_freq", help="Annual data merge with World Bank and IMF data.")
    how = c2.selectbox("Aggregate by", list(fred.AGGREGATIONS), format_func=fred.AGGREGATIONS.get,
                       key="fred_how", disabled=freq == "native")
    fstart = c3.number_input("From year", 1900, THIS_YEAR, 1990, key="fred_start")
    fmode = combine_choice("fred")
    if freq != "A" and fmode != "replace":
        st.caption("To add FRED data to annual country data, choose the annual frequency.")
    all_codes = list(dict.fromkeys(fcodes + [c.strip().upper() for c in fextra.split(",") if c.strip()]))
    if st.button("Download FRED data", type="primary", icon=":material/download:",
                 disabled=not all_codes):
        with st.spinner("Downloading from FRED..."):
            try:
                wide, labels, meta, problems = fred_data(tuple(all_codes), f"{int(fstart)}-01-01",
                                                         None, freq, how, key)
            except Exception as err:
                st.error(f"The download failed: {err}")
                wide = None
        if wide is not None:
            if problems:
                st.warning("Some series could not be downloaded:\n\n- " + "\n- ".join(problems))
            t = "year" if freq == "A" else "date"
            st.caption("The latest period may be incomplete (e.g. an average of the months so far).")
            deliver(wide, t, None, labels, meta, "FRED",
                    cg.fred_fetch(all_codes, f"{int(fstart)}-01-01", None, freq, how), fmode,
                    "FRED, Federal Reserve Bank of St. Louis",
                    cg.fred_fetch(all_codes, f"{int(fstart)}-01-01", None, freq, how, target="new"))

# --- Upload -----------------------------------------------------------------------
with tab_up:
    up = st.file_uploader("CSV, Excel (.xlsx) or Stata (.dta)", type=UPLOAD_TYPES)
    st.caption("Best layout: one row per unit and period, one column per variable "
               "(e.g. country, year, gdp, inflation). A single time series or a cross-section "
               "works too. Stata variable and value labels are kept.")
    if up is not None:
        sheet = None
        if up.name.lower().endswith((".xlsx", ".xlsm")):
            try:
                sheets = excel_sheets(up.getvalue())
            except Exception as err:
                st.error(f"Could not open the workbook: {err}")
                st.stop()
            if len(sheets) > 1:
                sheet = st.selectbox("Sheet", sheets, key="up_sheet")
        try:
            raw, up_labels, up_meta = read_upload(up.name, up.getvalue(), sheet)
        except Exception as err:
            st.error(f"Could not read the file: {err}")
            st.stop()
        st.dataframe(raw.head(20), width="stretch")
        st.caption(f"{len(raw):,} rows × {raw.shape[1]} columns"
                   + (f" · {len(up_labels)} variable labels found" if up_labels else ""))
        cols = list(raw.columns)
        guess_t = next((c for c in cols if str(c).lower() in ("year", "date", "time", "period", "t")), None)
        guess_e = next((c for c in cols if str(c).lower() in
                        ("country", "iso3", "id", "entity", "state", "firm", "region", "code")), None)
        c1, c2 = st.columns(2)
        none = "(none)"
        t_col = c1.selectbox("Time column", [none, *cols],
                             index=cols.index(guess_t) + 1 if guess_t else 0)
        e_col = c2.selectbox("Unit / entity column (for panel data)", [none, *cols],
                             index=cols.index(guess_e) + 1 if guess_e else 0)
        umode = combine_choice("up")
        if st.button("Use this data", type="primary"):
            t_col = None if t_col == none else t_col
            e_col = None if e_col == none else e_col
            if t_col and e_col and t_col == e_col:
                st.error("The time and unit columns must be different.")
            else:
                df = prepare(raw, t_col, e_col)
                meta = {c: {**m, "source": f"Uploaded file: {up.name}"} for c, m in up_meta.items()}
                for c in df.columns:
                    meta.setdefault(c, {"source": f"Uploaded file: {up.name}"})
                if umode == "replace":
                    ui.set_dataset(Dataset(df, time=t_col, entity=e_col, labels=up_labels,
                                           source=up.name, meta=meta),
                                   origin={"source": f"Uploaded file: {up.name}", "time": t_col,
                                           "entity": e_col, "labels": up_labels, "fetch": None})
                    st.success(f"Loaded {up.name}: {len(df):,} rows.")
                else:
                    deliver(df, t_col, e_col, up_labels, meta, up.name, None, umode, up.name,
                            f"# Put {up.name} next to this script.\n"
                            "from econlab.data import read_upload\n"
                            f"new, new_labels, _ = read_upload({up.name!r}, (HERE / {up.name!r})"
                            f".read_bytes(), {sheet!r})\n"
                            f"new = prepare(new, {t_col!r}, {e_col!r})")

# --- Examples ---------------------------------------------------------------------
with tab_ex:
    st.write("Ready-made datasets from the World Bank, one click each.")
    for title, spec in EXAMPLES.items():
        c1, c2 = st.columns([4, 1])
        c1.markdown(f"**{title}**  \n{len(spec['countries'])} countries · "
                    f"{len(spec['indicators'])} indicators · {spec['years'][0]}–{spec['years'][1]}")
        if c2.button("Load", key=f"ex_{title}", width="stretch"):
            load_wdi(spec["countries"], spec["indicators"], *spec["years"], title, "replace")

# --- The current dataset ----------------------------------------------------------
ds = ui.get_dataset()
if ds is None:
    ui.footer()
    st.stop()

st.divider()
st.subheader("Your data")
ui.dataset_badge(ds)

view, summ, new, dl = st.tabs(["Table", "Summary", "Create variables", "Download"])
st.page_link("views/dictionary.py", label="Data dictionary: what every variable is, its source "
             "and unit (editable)", icon=":material/menu_book:")

with view:
    st.dataframe(ds.df, width="stretch", height=380, hide_index=True,
                 column_config={c: st.column_config.NumberColumn(ds.labels.get(c, c), help=c)
                                for c in ds.variables()})

with summ:
    vars_ = ds.variables()
    if vars_:
        desc = dsc.summary(ds.df, vars_, ds.labels)
        desc.insert(1, "Missing", ds.df[vars_].isna().sum().values)
        if ds.time:
            desc["First period"] = [ds.df.loc[ds.df[c].notna(), ds.time].min() for c in vars_]
            desc["Last period"] = [ds.df.loc[ds.df[c].notna(), ds.time].max() for c in vars_]
        st.dataframe(ui.fmt_table(desc, 3), width="stretch")
        st.page_link("views/explore.py", label="More statistics, distributions and correlations "
                     "in Explore", icon=":material/monitoring:")
    if ds.entity:
        cover = ds.df.groupby(ds.entity)[vars_].count()
        st.markdown("**Observations per unit**")
        st.dataframe(cover.rename(columns=lambda c: ds.labels.get(c, c)), width="stretch")

with new:
    st.write("New variables are computed within each unit and in time order, so lags never "
             "cross from one country into the next.")
    c1, c2, c3 = st.columns([3, 2, 1])
    src = c1.multiselect("From", ds.variables(), format_func=ds.label, key="tf_src")
    kind = c2.selectbox("Transformation", list(TRANSFORMS), format_func=TRANSFORMS.get)
    k = c3.number_input("k", 1, 20, 1, disabled=kind not in ("lag", "lead"))
    if st.button("Add variables", disabled=not src):
        df, labels = ds.df.copy(), dict(ds.labels)
        added = []
        for col in src:
            values, name, label = transform(ds, col, kind, int(k))
            df[name], labels[name] = values, label
            added.append(label)
        ui.set_dataset(Dataset(df, ds.time, ds.entity, labels, ds.source, meta=ds.meta),
                       step="\n".join(cg.transform_step(col, kind, int(k)) for col in src),
                       note="Created " + "; ".join(added) + ".")
        st.success("Added: " + "; ".join(added))
        st.rerun()

    drop = st.multiselect("Remove variables", ds.variables(), format_func=ds.label, key="tf_drop")
    if st.button("Remove", disabled=not drop):
        ui.set_dataset(Dataset(ds.df.drop(columns=drop), ds.time, ds.entity,
                               {k: v for k, v in ds.labels.items() if k not in drop}, ds.source),
                       step=cg.drop_step(drop),
                       note="Removed " + ", ".join(ds.labels.get(c, c) for c in drop) + ".")
        st.rerun()

with dl:
    stamp = dt.date.today().isoformat()
    meta = dct.build(ds)
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇ CSV (one column per variable)", to_csv_bytes(ds.df),
                       f"econlab_data_{stamp}.csv", "text/csv", width="stretch")
    c2.download_button("⬇ CSV (long format)", to_csv_bytes(to_long(ds)),
                       f"econlab_data_long_{stamp}.csv", "text/csv", width="stretch")
    c3.download_button("⬇ Excel (data + dictionary)",
                       to_excel_bytes({"data": ds.df, "dictionary": meta}),
                       f"econlab_data_{stamp}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       width="stretch")
    cites = {"World Bank": "World Bank, World Development Indicators (CC BY 4.0)",
             "IMF": "International Monetary Fund, World Economic Outlook / IMF DataMapper",
             "FRED": "Federal Reserve Bank of St. Louis, FRED"}
    srcs = " ".join(str(v) for v in meta["Source"]) + " " + ds.source
    used = [v for k, v in cites.items() if k in srcs] or \
           (["World Bank, World Development Indicators (CC BY 4.0)"]
            if ds.source.startswith(("Remittances", "Growth", "Long")) else [])
    if used:
        st.caption("Sources: " + "; ".join(used) + ". Please cite them when you use the data.")
    st.dataframe(meta[["Column", "Label", "Unit", "Source"]], hide_index=True, width="stretch")

ui.footer()
