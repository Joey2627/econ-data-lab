import datetime as dt

import streamlit as st

from econlab import codegen as cg
from econlab import dictionary as dct
from econlab import ui
from econlab.data import to_csv_bytes, to_excel_bytes

ui.header("Data dictionary", "What every variable is, where it comes from, its unit and its "
          "coverage. Edit the descriptions, then export a codebook for your appendix.",
          image="card_data.png", eyebrow="Data")
ds = ui.require_dataset()
ui.dataset_badge(ds)

book = dct.build(ds)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Columns", len(book))
c2.metric("Numeric variables", len(ds.variables()))
c3.metric("With a description", int((book["Description"].str.len() > 0).sum()))
c4.metric("With a unit", int((book["Unit"].str.len() > 0).sum()))

st.markdown("#### Variables")
st.caption("Labels, descriptions, units, sources and notes can be edited: click a cell. "
           "Labels are used on every page, in tables and in figures.")
q = st.text_input("Filter", placeholder="Search names, labels or descriptions", key="dict_q")
shown = book if not q else book[book.apply(lambda r: q.lower() in " ".join(map(str, r)).lower(), axis=1)]
edited = st.data_editor(
    shown, hide_index=True, width="stretch", height=min(640, 80 + 36 * len(shown)),
    disabled=[c for c in shown.columns if c not in dct.EDITABLE], key="dict_editor",
    column_config={
        "Column": st.column_config.TextColumn(pinned=True),
        "Description": st.column_config.TextColumn(width="large"),
        "% missing": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
        "Source": st.column_config.TextColumn(width="medium"),
    })
labels, meta, changed = dct.apply_edits(ds, edited)
if changed:
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    if c1.button(f"Save changes ({len(changed)})", type="primary", icon=":material/save:"):
        import dataclasses
        new = dataclasses.replace(ds, labels=labels, meta=meta)
        upd = {c: labels[c] for c in changed if c in labels}
        ui.set_dataset(new, step=(f"ds.labels.update({cg.lit(upd)})" if upd else
                                  "# (data dictionary edited: descriptions only)"))
        st.session_state.pop("dict_editor", None)
        st.toast("Data dictionary saved.", icon="✅")
        st.rerun()
    c2.caption("Unsaved edits: " + ", ".join(changed))

st.markdown("#### Export")
stamp = dt.date.today().isoformat()
d1, d2, d3, d4 = st.columns(4)
d1.download_button("⬇ Excel", to_excel_bytes({"dictionary": book}), f"data_dictionary_{stamp}.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                   width="stretch")
d2.download_button("⬇ CSV", to_csv_bytes(book), f"data_dictionary_{stamp}.csv", "text/csv",
                   width="stretch")
d3.download_button("⬇ Markdown", dct.to_markdown(book).encode("utf-8"),
                   f"data_dictionary_{stamp}.md", "text/markdown", width="stretch")
d4.download_button("⬇ Codebook (HTML, printable)",
                   dct.codebook_html(book, f"Codebook: {ds.source}").encode("utf-8"),
                   f"codebook_{stamp}.html", "text/html", width="stretch")

with st.expander("Preview the codebook"):
    st.html(dct.codebook_html(book.head(30), f"Codebook: {ds.source}"))
    if len(book) > 30:
        st.caption(f"Showing the first 30 of {len(book)} variables; the download has all of them.")

ui.footer()
