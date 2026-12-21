"""US states (FIPS code, postal code, name), shared by the BLS, BEA and Census sources so
their state panels merge on identical names."""

from __future__ import annotations

import pandas as pd

STATES = {
    "01": ("AL", "Alabama"), "02": ("AK", "Alaska"), "04": ("AZ", "Arizona"),
    "05": ("AR", "Arkansas"), "06": ("CA", "California"), "08": ("CO", "Colorado"),
    "09": ("CT", "Connecticut"), "10": ("DE", "Delaware"), "11": ("DC", "District of Columbia"),
    "12": ("FL", "Florida"), "13": ("GA", "Georgia"), "15": ("HI", "Hawaii"),
    "16": ("ID", "Idaho"), "17": ("IL", "Illinois"), "18": ("IN", "Indiana"),
    "19": ("IA", "Iowa"), "20": ("KS", "Kansas"), "21": ("KY", "Kentucky"),
    "22": ("LA", "Louisiana"), "23": ("ME", "Maine"), "24": ("MD", "Maryland"),
    "25": ("MA", "Massachusetts"), "26": ("MI", "Michigan"), "27": ("MN", "Minnesota"),
    "28": ("MS", "Mississippi"), "29": ("MO", "Missouri"), "30": ("MT", "Montana"),
    "31": ("NE", "Nebraska"), "32": ("NV", "Nevada"), "33": ("NH", "New Hampshire"),
    "34": ("NJ", "New Jersey"), "35": ("NM", "New Mexico"), "36": ("NY", "New York"),
    "37": ("NC", "North Carolina"), "38": ("ND", "North Dakota"), "39": ("OH", "Ohio"),
    "40": ("OK", "Oklahoma"), "41": ("OR", "Oregon"), "42": ("PA", "Pennsylvania"),
    "44": ("RI", "Rhode Island"), "45": ("SC", "South Carolina"), "46": ("SD", "South Dakota"),
    "47": ("TN", "Tennessee"), "48": ("TX", "Texas"), "49": ("UT", "Utah"),
    "50": ("VT", "Vermont"), "51": ("VA", "Virginia"), "53": ("WA", "Washington"),
    "54": ("WV", "West Virginia"), "55": ("WI", "Wisconsin"), "56": ("WY", "Wyoming"),
}
PUERTO_RICO = {"72": ("PR", "Puerto Rico")}


def state_name(fips) -> str | None:
    f = str(fips).zfill(2)[:2]
    return (STATES.get(f) or PUERTO_RICO.get(f) or (None, None))[1]


def add_state_columns(df: pd.DataFrame, fips_col: str = "fips") -> pd.DataFrame:
    """Insert `state` (name) and `state_abbr` next to a 2-digit FIPS column."""
    f = df[fips_col].astype(str).str.zfill(2)
    allst = {**STATES, **PUERTO_RICO}
    out = df.copy()
    out[fips_col] = f
    out.insert(0, "state", f.map(lambda x: allst.get(x, (None, None))[1]))
    out.insert(1, "state_abbr", f.map(lambda x: allst.get(x, (None, None))[0]))
    return out
