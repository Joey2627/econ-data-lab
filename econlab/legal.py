"""Legal pages: privacy policy, terms of use, cookie policy, and data sources and licences.

The text describes what the app actually does (checked against the code): no accounts, no
analytics or advertising, no cookies set by EconLab, uploads kept in memory only. If a feature
changes how data is handled (storage, analytics, a new external service), update this file and
bump UPDATED.
"""

from __future__ import annotations

import streamlit as st

SITE = "EconLab"
URL = "https://econlab27.streamlit.app"
OPERATOR = "Joseph Afolabi"
# Public contact for privacy and legal requests. Leave empty to point people to GitHub issues.
CONTACT_EMAIL = ""
REPO = "https://github.com/Joey2627/econ-data-lab"
UPDATED = "23 December 2026"
LAW = "the State of Kansas, United States"

PAGES = {
    "privacy": "views/privacy.py",
    "terms": "views/terms.py",
    "cookies": "views/cookies.py",
    "licences": "views/licences.py",
}

# Notices that the data providers' API terms require apps to display.
REQUIRED_NOTICES = [
    "This product uses the FRED® API but is not endorsed or certified by the Federal Reserve "
    "Bank of St. Louis.",
    "This product uses the Bureau of Economic Analysis (BEA) Data API but is not endorsed or "
    "certified by BEA.",
    "This product uses the Census Bureau Data API but is not endorsed or certified by the "
    "Census Bureau.",
    "BLS.gov cannot vouch for the data or analyses derived from these data after the data have "
    "been retrieved from BLS.gov.",
]


def contact() -> str:
    """How to reach the operator, as Markdown."""
    if CONTACT_EMAIL:
        return f"[{CONTACT_EMAIL}](mailto:{CONTACT_EMAIL})"
    return f"an issue on [GitHub]({REPO}/issues) (public; don't include personal details there)"


def _intro():
    st.caption(f"Last updated: {UPDATED}")


def privacy():
    _intro()
    st.markdown(f"""
**In short:** {SITE} has no accounts, no advertising and no analytics of its own, and sets no
cookies of its own. Files you upload are processed in the server's memory for your session and
are not saved. We do not sell or share personal information.

### 1. Who runs {SITE}
{SITE} ({URL}) is a free, non-commercial, open-source project run by {OPERATOR} ("we", "us").
Contact: {contact()}.

### 2. What we process, and why

**Files and data you upload.** We read them in the server's memory to run the analyses you ask
for. They are not written to a database or kept after your session ends (closing the tab, or the
app restarting, clears them). Two exceptions, both short-lived and on the server only:
- When you build a replication package, your data and the generated script are written to a
  temporary folder so the script can be run; the folder is deleted as soon as it finishes.
- A summary of a dataset's columns (types, missing values) may stay in the server's memory cache
  until it is replaced or the app restarts. Other visitors cannot see it.

**Text you type** (research questions, notes, variable descriptions) stays in your session in
the same way.

**API keys you enter** (FRED, BLS, BEA, Census) are kept in your session's memory and sent only
to the agency that issued them, to fetch the data you request.

**Public data requests.** When you load data from the World Bank, IMF, OECD, FRED, BLS, BEA or
the Census Bureau, our server sends that provider the codes you chose (countries, indicators,
years). Your IP address is not passed on; the request comes from our server.

**AI features (Claude), when switched on.** Two optional buttons ("Suggest questions" and "Write
the polished version") send information to Anthropic's Claude API: the text you typed, your
variables' names, labels and descriptions, summary facts about them (type, share missing), your
research question, a description of the sample (units, years, number of observations), model
settings, test results and the draft text. Your data rows are not sent. Nothing is sent unless
you press one of these buttons. Under [Anthropic's commercial terms](https://www.anthropic.com/legal/commercial-terms)
Anthropic does not train its models on this content; see also its
[privacy policy](https://www.anthropic.com/legal/privacy). Do not type personal information
into these boxes.

**Hosting and technical data.** {SITE} runs on Streamlit Community Cloud, a service of Snowflake
Inc. When you visit, Snowflake receives your IP address, browser details and request logs, and
the page that surrounds the app on streamlit.app may load Snowflake's own analytics tools. We do
not control or receive this information. It is covered by the
[Streamlit / Snowflake privacy notice](https://streamlit.io/privacy-policy).

**If you contact us,** we use your email address and message only to reply, and delete them when
they are no longer needed.

The site's fonts and images are served by the site itself, so your browser does not contact
Google Fonts or other third parties for them.

### 3. Legal bases (EU and UK visitors)
We process information to provide the tool you ask to use (performance of a contract, or our
legitimate interest in running a free research tool), and to reply to you (legitimate interest).
The AI features are used only when you choose to press their buttons.

### 4. Sharing
We do not sell, rent or share personal information for advertising. Information is passed only
to the services named above (Snowflake as host, the data providers, and Anthropic when you use an
AI feature) to do what you ask, or where the law requires it.

### 5. How long we keep information
Session data: until your session ends or the app restarts. Emails: until your question is
resolved, normally no longer than 12 months. Hosting logs: as set by Snowflake.

### 6. Your rights
Depending on where you live (for example under the GDPR, UK GDPR or California law), you may ask
to access, correct or delete personal information, object to or restrict its use, or complain to
your data protection authority. Because we keep almost nothing, most requests can be met at once;
contact {contact()}. For hosting data, contact Snowflake. We do not sell or "share" personal
information as California law defines those terms.

### 7. Children
{SITE} is meant for students, teachers and researchers. It is not directed at children under 13,
and we do not knowingly collect information from them.

### 8. Security
The site is served over HTTPS and keeps no long-term store of your data. No system is perfectly
secure, so do not upload data that identifies people, or confidential or sensitive data, unless
you are allowed to and it is necessary.

### 9. Where information is processed
The servers are in the United States. If you visit from elsewhere, your information is processed
there.

### 10. Changes
If this policy changes, the new version will appear on this page with a new date.
""")


def terms():
    _intro()
    st.markdown(f"""
These terms apply to your use of {SITE} ({URL}), run by {OPERATOR}. By using the site you agree
to them. If you do not agree, please do not use it.

### 1. The service
{SITE} is a free, non-commercial tool for downloading public economic data and running
statistical and econometric analyses. We may change, suspend or stop any part of it at any time,
without notice.

### 2. Not professional advice
{SITE} is for education and research. Its results, interpretations, recommendations and
generated text are not financial, investment, legal, policy or other professional advice. You
are responsible for checking results before you rely on them, publish them or make decisions
with them.

### 3. Accuracy
Results depend on the data and on the choices you make. Data come from third parties and may be
revised, incomplete or wrong. Software can have errors. Text written by the AI features can be
inaccurate. We do not guarantee that anything on the site is accurate, complete or up to date.

### 4. Your content
You keep all rights to the files and text you provide. You give us only the permission needed to
process them to provide the service, as described in the privacy policy. You are
responsible for having the right to use what you upload. Do not upload personal data about
identifiable people, or confidential or sensitive data, unless you are legally allowed to and it
is necessary for your work.

### 5. Acceptable use
You agree not to: use the site for anything unlawful; try to disrupt, overload or gain
unauthorised access to it or its host; use automated tools to make large numbers of requests or
to bulk-download data through it; use it to break the terms of the data providers; or present
data from the site as endorsed by those providers.

### 6. Third-party data and services
Data loaded through {SITE} remain subject to their providers' terms and licences, which you must
follow when you reuse them (see Data sources and licences). Some series, such as certain FRED
series, are copyrighted by third parties. Links to other sites are provided for convenience; we
are not responsible for them.

### 7. Intellectual property
{SITE}'s source code is released under the [MIT License]({REPO}/blob/main/LICENSE). The name
{SITE} and its logo identify this project; please do not use them in a way that suggests we
endorse you. Tables, figures and text you produce with {SITE} are yours to use, subject to the
data providers' terms.

### 8. No warranty
THE SITE IS PROVIDED "AS IS" AND "AS AVAILABLE", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, ACCURACY AND
NON-INFRINGEMENT, TO THE FULLEST EXTENT THE LAW ALLOWS.

### 9. Limitation of liability
TO THE FULLEST EXTENT THE LAW ALLOWS, {OPERATOR.upper()} WILL NOT BE LIABLE FOR ANY INDIRECT,
INCIDENTAL, SPECIAL, CONSEQUENTIAL OR PUNITIVE DAMAGES, OR FOR LOSS OF DATA, PROFITS, GRADES,
PUBLICATIONS OR OPPORTUNITIES, ARISING FROM YOUR USE OF THE SITE OR ITS RESULTS. BECAUSE THE SITE
IS FREE, OUR TOTAL LIABILITY FOR ANY CLAIM IS LIMITED TO US$50. Some places do not allow these
limits, so they may not all apply to you; nothing here limits rights that cannot be limited by
law.

### 10. Indemnity
You agree to cover any claims, losses and costs (including reasonable legal fees) brought
against {OPERATOR} that arise from your misuse of the site or your breach of these terms.

### 11. Ending use
You may stop using the site at any time. We may block access for anyone who breaks these terms.

### 12. Governing law
These terms are governed by the laws of {LAW}, and disputes go to the state or federal courts
located in Kansas, unless the law of the country where you live as a consumer requires otherwise.

### 13. Changes and other terms
We may update these terms; the new version applies from the date shown above. If a part of these
terms cannot be enforced, the rest still applies. Questions: {contact()}.
""")


def cookies():
    _intro()
    st.markdown(f"""
**In short:** {SITE} itself sets no advertising or analytics cookies and does not store anything
in your browser's local storage.

### Cookies the app needs to work
{SITE} is built with Streamlit. To keep your session connected and protect forms against
cross-site attacks, Streamlit may set a strictly necessary security cookie (for example
`_streamlit_xsrf`) for the length of your visit. These are needed for the site to work, so they
do not require consent and cannot be switched off in the site.

### Cookies and tools from our hosting provider
The site is hosted on Streamlit Community Cloud (Snowflake Inc.). The page that surrounds the app
on streamlit.app can set Snowflake's own cookies (for example for signed-in Streamlit users) and
load Snowflake's analytics tools. We do not control these and receive no information from them.
See the [Streamlit / Snowflake privacy notice](https://streamlit.io/privacy-policy).

### What we do not use
No advertising cookies, no tracking pixels, no third-party analytics of our own, and no
third-party fonts or embedded content that track you.

### Your choices
You can block or delete cookies in your browser settings, or use a content blocker for the
hosting provider's analytics. Blocking the strictly necessary cookie may stop the site working.

Questions: {contact()}.
""")


def licences():
    _intro()
    st.markdown("""
Data you load through EconLab stay subject to their providers' terms. Please follow them, and
cite the provider, when you reuse or publish the data.

### Required notices
""")
    for n in REQUIRED_NOTICES:
        st.markdown(f"- {n}")
    st.markdown("""
### Data providers

| Provider | Licence or terms | How to cite |
|---|---|---|
| World Bank, World Development Indicators | [CC BY 4.0](https://datacatalog.worldbank.org/public-licenses) (most World Bank datasets): credit the World Bank and say if you changed the data | World Bank, World Development Indicators |
| International Monetary Fund (DataMapper) | [IMF copyright and usage](https://www.imf.org/en/About/copyright-and-terms): reuse with accurate attribution; the IMF does not allow use of its content to train large language models without permission | Source: International Monetary Fund, database name, link |
| OECD | [OECD terms and conditions](https://www.oecd.org/en/about/terms-conditions.html); check each dataset's licence | OECD, dataset name |
| FRED (Federal Reserve Bank of St. Louis) | [FRED API Terms of Use](https://fred.stlouisfed.org/docs/api/terms_of_use.html) and [FRED legal notices](https://fred.stlouisfed.org/legal/). Each series is marked public domain or copyrighted; some third-party series need the owner's permission before reuse | Source agency, series name, retrieved from FRED |
| US Bureau of Labor Statistics | Public domain ([BLS copyright information](https://www.bls.gov/opub/copyright-information.htm)); [API terms](https://www.bls.gov/developers/termsOfService.htm) | US Bureau of Labor Statistics, series ID, date accessed |
| US Bureau of Economic Analysis | [BEA API terms of service](https://apps.bea.gov/API/_pdf/bea_api_tos.pdf) | US Bureau of Economic Analysis, table name |
| US Census Bureau | [Census Data API terms of service](https://www.census.gov/data/developers/about/terms-of-service.html); data may not be used to identify individuals | US Census Bureau, dataset name |

Data shown "from a stored copy" were downloaded from the same providers on the date shown next
to them.

### Software
EconLab's code is open source under the [MIT License](https://github.com/Joey2627/econ-data-lab/blob/main/LICENSE).
It uses open-source libraries, including Streamlit, pandas, NumPy, SciPy, statsmodels,
linearmodels, Plotly, rdrobust and rddensity, each under its own licence (see `requirements.txt`
in the repository). The Inter typeface is used under the SIL Open Font License 1.1.
""")


def links():
    """Links to the legal pages, for the footer. st.page_link keeps the visitor's session."""
    cols = st.columns(4)
    cols[0].page_link(PAGES["privacy"], label="Privacy policy", icon=":material/shield_person:")
    cols[1].page_link(PAGES["terms"], label="Terms of use", icon=":material/gavel:")
    cols[2].page_link(PAGES["cookies"], label="Cookie policy", icon=":material/cookie:")
    cols[3].page_link(PAGES["licences"], label="Data sources and licences",
                      icon=":material/license:")
