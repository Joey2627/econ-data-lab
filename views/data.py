import datetime as dt
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import streamlit as st

from econlab import codegen as cg
from econlab import ui
from econlab import worldbank as wb
from econlab.data import (TRANSFORMS, Dataset, prepare, read_table, to_csv_bytes,
                          to_excel_bytes, to_long, transform)

ui.header("Get data", "Pull indicators from the World Bank, or upload your own file. "
          "Everything you load can be downloaded again.",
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


def load_wdi(codes, indicators, start, end, source):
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
    empty = [c for c in labels if wide[c].notna().sum() == 0]
    ui.set_dataset(Dataset(wide, time="year", entity="country", labels=labels, source=source),
                   origin={"source": f"World Bank, World Development Indicators ({source})",
                           "time": "year", "entity": "country", "labels": labels,
                           "fetch": cg.wdi_fetch(codes, indicators, start, end)})
    st.success(f"Loaded {len(wide):,} country-years and {len(labels)} indicators.")
    if empty:
        st.warning("No data for: " + ", ".join(labels[c] for c in empty))


tab_wb, tab_up, tab_ex = st.tabs([":material/public: World Bank",
                                  ":material/upload_file: Upload a file",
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

    codes = list(dict.fromkeys(chosen + [c.strip() for c in extra.split(",") if c.strip()]))
    if st.button("Download data", type="primary", icon=":material/download:",
                 disabled=not (st.session_state.get("wb_countries") and codes)):
        load_wdi(st.session_state["wb_countries"], codes, *years, "World Bank WDI")

    with st.expander("Browse the indicator catalog"):
        if "cat" in dir():
            q = st.text_input("Search indicators", placeholder="e.g. poverty, electricity, debt")
            hits = cat if not q else cat[cat["name"].str.contains(q, case=False, na=False) |
                                         cat["code"].str.contains(q, case=False, na=False) |
                                         cat["topic"].str.contains(q, case=False, na=False)]
            st.dataframe(hits, hide_index=True, width="stretch", height=300)
            st.caption("Copy a code into the box above.")

# --- Upload -----------------------------------------------------------------------
with tab_up:
    up = st.file_uploader("CSV, Excel (.xlsx) or Stata (.dta)", type=["csv", "txt", "xlsx", "xlsm", "dta"])
    st.caption("Best layout: one row per unit and period, one column per variable "
               "(e.g. country, year, gdp, inflation). A single time series or a cross-section works too.")
    if up is not None:
        try:
            raw = read_table(up.name, up.getvalue())
        except Exception as err:
            st.error(f"Could not read the file: {err}")
            st.stop()
        st.dataframe(raw.head(20), width="stretch")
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
        if st.button("Use this data", type="primary"):
            t_col = None if t_col == none else t_col
            e_col = None if e_col == none else e_col
            if t_col and e_col and t_col == e_col:
                st.error("The time and unit columns must be different.")
            else:
                df = prepare(raw, t_col, e_col)
                ui.set_dataset(Dataset(df, time=t_col, entity=e_col, source=up.name),
                               origin={"source": f"Uploaded file: {up.name}", "time": t_col,
                                       "entity": e_col, "labels": {}, "fetch": None})
                st.success(f"Loaded {up.name}: {len(df):,} rows.")

# --- Examples ---------------------------------------------------------------------
with tab_ex:
    st.write("Ready-made datasets from the World Bank, one click each.")
    for title, spec in EXAMPLES.items():
        c1, c2 = st.columns([4, 1])
        c1.markdown(f"**{title}**  \n{len(spec['countries'])} countries · "
                    f"{len(spec['indicators'])} indicators · {spec['years'][0]}–{spec['years'][1]}")
        if c2.button("Load", key=f"ex_{title}", width="stretch"):
            load_wdi(spec["countries"], spec["indicators"], *spec["years"], title)

# --- The current dataset ----------------------------------------------------------
ds = ui.get_dataset()
if ds is None:
    ui.footer()
    st.stop()

st.divider()
st.subheader("Your data")
ui.dataset_badge(ds)

view, summ, new, dl = st.tabs(["Table", "Summary", "Create variables", "Download"])

with view:
    st.dataframe(ds.df, width="stretch", height=380, hide_index=True,
                 column_config={c: st.column_config.NumberColumn(ds.labels.get(c, c), help=c)
                                for c in ds.variables()})

with summ:
    vars_ = ds.variables()
    if vars_:
        desc = ds.df[vars_].describe().T
        desc.insert(0, "Variable", [ds.labels.get(c, c) for c in desc.index])
        desc["missing"] = ds.df[vars_].isna().sum()
        if ds.time:
            desc["first period"] = [ds.df.loc[ds.df[c].notna(), ds.time].min() for c in vars_]
            desc["last period"] = [ds.df.loc[ds.df[c].notna(), ds.time].max() for c in vars_]
        st.dataframe(ui.fmt_table(desc, 3), width="stretch")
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
        ui.set_dataset(Dataset(df, ds.time, ds.entity, labels, ds.source),
                       step="\n".join(cg.transform_step(col, kind, int(k)) for col in src))
        st.success("Added: " + "; ".join(added))
        st.rerun()

    drop = st.multiselect("Remove variables", ds.variables(), format_func=ds.label, key="tf_drop")
    if st.button("Remove", disabled=not drop):
        ui.set_dataset(Dataset(ds.df.drop(columns=drop), ds.time, ds.entity,
                               {k: v for k, v in ds.labels.items() if k not in drop}, ds.source),
                       step=cg.drop_step(drop))
        st.rerun()

with dl:
    stamp = dt.date.today().isoformat()
    meta = pd.DataFrame({"column": ds.variables(),
                         "description": [ds.labels.get(c, c) for c in ds.variables()]})
    c1, c2, c3 = st.columns(3)
    c1.download_button("⬇ CSV (one column per variable)", to_csv_bytes(ds.df),
                       f"econlab_data_{stamp}.csv", "text/csv", width="stretch")
    c2.download_button("⬇ CSV (long format)", to_csv_bytes(to_long(ds)),
                       f"econlab_data_long_{stamp}.csv", "text/csv", width="stretch")
    c3.download_button("⬇ Excel (data + variable list)",
                       to_excel_bytes({"data": ds.df, "variables": meta}),
                       f"econlab_data_{stamp}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       width="stretch")
    if ds.source.startswith(("World Bank", "Remittances", "Growth", "Long")):
        st.caption("Source: World Bank, World Development Indicators (CC BY 4.0). "
                   "Please cite it when you use the data.")
    st.dataframe(meta, hide_index=True, width="stretch")

ui.footer()
