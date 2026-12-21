"""Stata and R code for the advanced estimators (dynamic panel GMM, panel ARDL, staggered
DiD, regression discontinuity, synthetic control, VECM).

Each function gets the model's spec, `n` (name map: EconLab column -> safe name), and the
safe entity / time names, and returns lines of code. Used by econlab.statar.
"""

from __future__ import annotations

R_PACKAGES = {
    "pardl": ["fixest", "car"],
    "dpanel": ["plm"],
    "staggered": ["did", "fixest", "bacondecomp"],
    "rdd": ["rdrobust", "rddensity"],
    "synth": ["Synth"],
    "vecm": ["urca", "vars", "tsDyn"],
}


def _lags(var: str, k: int, diff: bool = True) -> str:
    """Stata: L(1/k)D.var, or '' when k < 1."""
    if k < 1:
        return ""
    pre = "D." if diff else ""
    return f"L(1/{k}){pre}{var}" if k > 1 else f"L{pre}{var}" if not diff else f"LD.{var}"


# --- panel ARDL ----------------------------------------------------------------------------

def stata_pardl(spec, n, ent, tim) -> list[str]:
    y, xs = n(spec["y"]), [n(x) for x in spec["xs"]]
    p, q = int(spec["p"]), int(spec["q"])
    sr = [s for s in [_lags(y, p - 1)] if s]
    if q >= 1:
        sr += [f"D.{x}" for x in xs]
        sr += [s for s in (_lags(x, q - 1) for x in xs) if s]
    est = spec.get("estimator", "pmg")
    lines = [f"xtset id {tim}",
             "capture which xtpmg",
             "if _rc ssc install xtpmg, replace",
             "* xtpmg (Blackburne & Frank 2007): D.y on short-run terms, long run in lr().",
             f"xtpmg D.{y} {' '.join(sr)}, lr(L.{y} {' '.join(xs)}) ec(ec) replace pmg",
             "estimates store pmg",
             f"xtpmg D.{y} {' '.join(sr)}, lr(L.{y} {' '.join(xs)}) ec(ec) replace mg",
             "estimates store mg",
             f"xtpmg D.{y} {' '.join(sr)}, lr(L.{y} {' '.join(xs)}) ec(ec) replace dfe"
             + (" cluster(id)" if spec.get("cov", "clustered") == "clustered" else ""),
             "estimates store dfe",
             "hausman mg pmg, sigmamore   // H0: common long run (PMG efficient)",
             "hausman mg dfe, sigmamore   // H0: common long run (DFE efficient)",
             f"estimates restore {est}",
             "estimates store m_pardl",
             "* EconLab's PMG is exact maximum likelihood on the full sample; xtpmg drops each",
             "* unit's first max(1, p, q) periods inside its likelihood, so its PMG long run can",
             "* differ in the 5th-6th digit. MG and DFE match exactly."]
    return lines


def r_pardl(spec, n, ent, tim) -> list[str]:
    y, xs = n(spec["y"]), [n(x) for x in spec["xs"]]
    p, q = int(spec["p"]), int(spec["q"])
    lines = [f"d <- d[order(d${ent}, d${tim}), ]",
             f"lagv <- function(v, k = 1) ave(v, d${ent}, FUN = function(z) c(rep(NA, k), head(z, -k)))",
             f"d$dy <- d${y} - lagv(d${y})", f"d$ly <- lagv(d${y})"]
    sr = []
    for j in range(1, p):
        lines.append(f"d$ld{j}_y <- lagv(d$dy, {j})")
        sr.append(f"ld{j}_y")
    for x in xs:
        if q >= 1:
            lines.append(f"d$d_{x} <- d${x} - lagv(d${x})")
            sr.append(f"d_{x}")
            for j in range(1, q):
                lines.append(f"d$ld{j}_{x} <- lagv(d$d_{x}, {j})")
                sr.append(f"ld{j}_{x}")
    rhs = " + ".join(["ly", *xs, *sr])
    lines += [
        "# Dynamic fixed effects (DFE): pooled error-correction model with unit effects.",
        f"m_dfe <- feols(dy ~ {rhs} | {ent}, data = d, cluster = ~{ent})",
        "summary(m_dfe)",
        "b <- coef(m_dfe)",
        "lr <- sapply(c(" + ", ".join(f'"{x}"' for x in xs) + "), function(x)",
        "  car::deltaMethod(m_dfe, paste0(\"-\", x, \"/ly\"), parameterNames = names(b)))",
        "print(lr)  # DFE long-run coefficients",
        "# Mean group (MG): the same regression unit by unit, coefficients averaged.",
        f"mg <- t(sapply(split(d, d${ent}), function(u) {{",
        f"  m <- lm(dy ~ {rhs}, data = u)",
        "  bb <- coef(m)",
        "  c(ect = unname(bb['ly']), " + ", ".join(f"{x} = unname(-bb['{x}'] / bb['ly'])" for x in xs)
        + ")",
        "}))",
        "mg_est <- colMeans(mg, na.rm = TRUE)",
        "mg_se <- apply(mg, 2, sd, na.rm = TRUE) / sqrt(nrow(mg))",
        "print(cbind(MG = mg_est, se = mg_se))",
        'save_coefs("pardl_mg", cbind(mg_est, mg_se))',
        "# Pooled mean group (PMG) has no maintained R package; use Stata's xtpmg (analysis.do)",
        "# or EconLab (analysis.py) for PMG.",
    ]
    return lines


# --- dynamic panel GMM ----------------------------------------------------------------------

def stata_dpanel(spec, n, ent, tim) -> list[str]:
    y, xs = n(spec["y"]), [n(x) for x in spec["xs"]]
    endog = [n(x) for x in spec.get("endogenous") or []]
    pred = [n(x) for x in spec.get("predetermined") or []]
    exog = [x for x in xs if x not in endog + pred]
    lags = int(spec.get("lags", 1))
    hi = spec.get("gmm_lags", [2, None])[1]
    xhi = spec.get("x_max_lag")
    L = lambda a, b: f"lag({a} {'.' if b is None else b})"
    coll = " collapse" if spec.get("collapse", True) else ""
    sysm = spec.get("method", "system") == "system"
    te = spec.get("time_effects", True)
    rhs = [f"L(1/{lags}).{y}" if lags > 1 else f"L.{y}", *xs] + (["yr*"] if te else [])
    opts = [f"gmm({y}, {L(2, hi)}{coll})"]
    if endog:
        opts.append(f"gmm({' '.join(endog)}, {L(2, xhi)}{coll})")
    if pred:
        opts.append(f"gmm({' '.join(pred)}, {L(1, xhi)}{coll})")
    if exog:
        opts.append(f"iv({' '.join(exog)})")
    if te:
        opts.append("iv(yr*, eq(level))" if sysm else "iv(yr*)")
    opts.append("robust")
    if spec.get("steps", "two") == "two":
        opts.append("twostep")
    if not sysm:
        opts.append("noleveleq")
    lines = [f"xtset id {tim}",
             "capture which xtabond2",
             "if _rc ssc install xtabond2, replace"]
    if te:
        lines.append(f"quietly tabulate {tim}, generate(yr)")
    lines += [f"xtabond2 {y} {' '.join(rhs)}, {' '.join(opts)}",
              "estimates store m_dpanel",
              "* gmm(y, lag(2 .)) rather than gmm(L.y) matches EconLab exactly when the panel has",
              "* gaps. Which period dummy xtabond2 drops is arbitrary; other coefficients agree."]
    return lines


def r_dpanel(spec, n, ent, tim) -> list[str]:
    y, xs = n(spec["y"]), [n(x) for x in spec["xs"]]
    endog = [n(x) for x in spec.get("endogenous") or []]
    pred = [n(x) for x in spec.get("predetermined") or []]
    exog = [x for x in xs if x not in endog + pred]
    lags = int(spec.get("lags", 1))
    hi = spec.get("gmm_lags", [2, None])[1] or 99
    xhi = spec.get("x_max_lag") or 99
    gmm = [f"lag({y}, 2:{hi})"] + [f"lag({x}, 2:{xhi})" for x in endog] + \
          [f"lag({x}, 1:{xhi})" for x in pred]
    f = (f"{y} ~ lag({y}, 1:{lags}) + {' + '.join(xs)} | {' + '.join(gmm)}"
         + (f" | {' + '.join(exog)}" if exog else ""))
    return [f'pd <- pdata.frame(d, index = c("{ent}", "{tim}"))',
            f"m_dpanel <- pgmm({f}, data = pd,",
            f'                 effect = "{"twoways" if spec.get("time_effects", True) else "individual"}", '
            f'model = "{"twosteps" if spec.get("steps", "two") == "two" else "onestep"}",',
            f'                 transformation = "{"ld" if spec.get("method", "system") == "system" else "d"}", '
            f'collapse = {"TRUE" if spec.get("collapse", True) else "FALSE"})',
            "summary(m_dpanel, robust = TRUE)  # Windmeijer-corrected for two-step",
            'save_coefs("dpanel", summary(m_dpanel, robust = TRUE)$coefficients)',
            "# pgmm handles time dummies and the levels-equation instruments slightly differently",
            "# from xtabond2, so estimates can differ a little; analysis.do matches EconLab exactly."]


# --- staggered DiD -------------------------------------------------------------------------

def _q(s) -> str:
    return '"' + str(s).replace('"', "'") + '"'


def stata_staggered(spec, n, ent, tim) -> list[str]:
    y, t = n(spec["y"]), n(spec["tcol"])
    covs = " ".join(n(c) for c in spec.get("covariates") or [])
    lines = []
    if spec.get("treat_kind") == "treat_col":
        lines += [f"bysort id: egen gvar = min(cond({t} == 1, {tim}, .))",
                  "replace gvar = 0 if missing(gvar)"]
    else:
        lines += [f"generate gvar = {t}", "replace gvar = 0 if missing(gvar)"]
    lines += ["foreach p in csdid drdid {", "    capture which `p'", "    if _rc ssc install `p', replace", "}",
              f"csdid {y} {covs}, ivar(id) time({tim}) gvar(gvar)"
              + (" method(dripw)" if covs else "")
              + (" notyet" if spec.get("control") == "notyet" else " nevertreated")
              + " varying analytical pointwise",
              "* The pre-trends test (H0: parallel trends) is printed below the ATT(g,t) table.",
              "estat simple      // overall ATT",
              "estat event       // event study",
              "* EconLab uses analytic (influence-function) standard errors and a varying base",
              "* period, as set above; csdid's defaults differ between versions.",
              "* Goodman-Bacon decomposition of the TWFE estimate (needs a balanced panel):",
              "capture which bacondecomp", "if _rc ssc install bacondecomp, replace",
              "generate byte D_ = gvar > 0 & " + tim + " >= gvar",
              f"xtset id {tim}",
              f"capture noisily bacondecomp {y} D_, ddetail"]
    return lines


def r_staggered(spec, n, ent, tim) -> list[str]:
    y, t = n(spec["y"]), n(spec["tcol"])
    covs = spec.get("covariates") or []
    lines = [f"d$id_num <- as.integer(factor(d${ent}))"]
    if spec.get("treat_kind") == "treat_col":
        lines.append(f"d$gvar <- ave(ifelse(d${t} == 1, d${tim}, Inf), d$id_num, FUN = min)")
        lines.append("d$gvar[!is.finite(d$gvar)] <- 0")
    else:
        lines += [f"d$gvar <- d${t}", "d$gvar[is.na(d$gvar)] <- 0"]
    xf = ("~ " + " + ".join(n(c) for c in covs)) if covs else "~ 1"
    lines += [f'cs <- att_gt(yname = "{y}", tname = "{tim}", idname = "id_num", gname = "gvar",',
              f"             xformla = {xf}, data = d, bstrap = FALSE,",
              f'             control_group = "{"notyettreated" if spec.get("control") == "notyet" else "nevertreated"}")',
              "summary(cs)",
              'simple <- aggte(cs, type = "simple"); summary(simple)',
              'es <- aggte(cs, type = "dynamic"); summary(es); ggdid(es)',
              'save_coefs("staggered", cbind(simple$overall.att, simple$overall.se))',
              "# Sun & Abraham (2021) event study with fixest:",
              "d$cohort <- ifelse(d$gvar == 0, 10000, d$gvar)",
              f"sa <- feols({y} ~ sunab(cohort, {tim}) | id_num + {tim}, data = d, cluster = ~id_num)",
              "summary(sa, agg = \"ATT\")",
              "# Goodman-Bacon decomposition (balanced panel):",
              f"d$D_ <- as.integer(d$gvar > 0 & d${tim} >= d$gvar)",
              f"print(bacon({y} ~ D_, data = d, id_var = \"id_num\", time_var = \"{tim}\"))"]
    return lines


# --- regression discontinuity ----------------------------------------------------------------

def _rd_opts(spec, n, stata: bool):
    o = {"c": spec.get("cutoff", 0), "p": spec.get("p", 1), "kernel": spec.get("kernel", "triangular"),
         "bwselect": spec.get("bwselect", "mserd")}
    return o


def stata_rdd(spec, n, ent, tim) -> list[str]:
    y, x = n(spec["y"]), n(spec["run"])
    o = _rd_opts(spec, n, True)
    extra = ""
    if spec.get("covariates"):
        extra += f" covs({' '.join(n(c) for c in spec['covariates'])})"
    if spec.get("fuzzy"):
        extra += f" fuzzy({n(spec['fuzzy'])})"
    if spec.get("cluster"):
        extra += " vce(cluster id)"
    return ["foreach p in rdrobust rddensity lpdensity {", "    capture which `p'",
            "    if _rc net install `p', from(\"https://raw.githubusercontent.com/rdpackages/`p'/master/stata\") replace",
            "}",
            f"rdrobust {y} {x}, c({o['c']}) p({o['p']}) kernel({o['kernel']}) bwselect({o['bwselect']}){extra}",
            "estimates store m_rdd",
            f"rddensity {x}, c({o['c']})   // H0: no manipulation at the cutoff",
            f"rdplot {y} {x}, c({o['c']})",
            "* Stata's import delimited reads floats by default; asdouble (used above) keeps",
            "* the data identical to EconLab's."]


def r_rdd(spec, n, ent, tim) -> list[str]:
    y, x = n(spec["y"]), n(spec["run"])
    o = _rd_opts(spec, n, False)
    extra = ""
    if spec.get("covariates"):
        extra += f", covs = d[, c({', '.join(_q(n(c)) for c in spec['covariates'])})]"
    if spec.get("fuzzy"):
        extra += f", fuzzy = d${n(spec['fuzzy'])}"
    if spec.get("cluster"):
        extra += f", cluster = d${ent}"
    return [f"m_rdd <- rdrobust(d${y}, d${x}, c = {o['c']}, p = {o['p']}, kernel = \"{o['kernel']}\", "
            f"bwselect = \"{o['bwselect']}\"{extra})",
            "summary(m_rdd)",
            'save_coefs("rdd", cbind(m_rdd$coef, m_rdd$se))',
            f"summary(rddensity(d${x}, c = {o['c']}))  # H0: no manipulation",
            f"rdplot(d${y}, d${x}, c = {o['c']})"]


# --- synthetic control ---------------------------------------------------------------------

def stata_synth(spec, n, ent, tim) -> list[str]:
    y = n(spec["y"])
    start = int(spec["start"])
    preds = [n(p) for p in spec.get("predictors") or []]
    lags = spec.get("outcome_lags") or []
    if preds:
        pr = " ".join(preds) + "".join(f" {y}({int(l)})" for l in lags)
        nest = " nested"
    else:
        pr = f"{y}(`first'({1}){start - 1})".replace("({1})", "")
        nest = ""
    lines = [f"tsset id {tim}",
             "capture which synth", "if _rc ssc install synth, replace",
             f"quietly summarize id if {ent} == {_q(spec['treated'])}",
             "local tr = r(mean)",
             f"quietly summarize {tim}", "local first = r(min)"]
    if not preds:
        lines.append(f"local pre \"\"")
        lines.append(f"forvalues t = `first'/{start - 1} {{")
        lines.append(f"    local pre `pre' {y}(`t')")
        lines.append("}")
        pr = "`pre'"
    if spec.get("donors"):
        keep = " | ".join(f"{ent} == {_q(u)}" for u in spec["donors"])
        lines.append(f"keep if {ent} == {_q(spec['treated'])} | {keep}")
    lines += [f"synth {y} {pr}, trunit(`tr') trperiod({start}){nest} fig",
              "* Without predictors EconLab matches every pre-period outcome with equal weights;",
              "* synth's regression-based V can give slightly different donor weights.",
              "* For placebo inference: ssc install synth_runner, then synth_runner."]
    return lines


def r_synth(spec, n, ent, tim) -> list[str]:
    y = n(spec["y"])
    start = int(spec["start"])
    preds = [n(p) for p in spec.get("predictors") or []]
    lines = [f"d$id_num <- as.integer(factor(d${ent}))",
             f"tr <- unique(d$id_num[d${ent} == {_q(spec['treated'])}])",
             "donors <- setdiff(unique(d$id_num), tr)",
             f"pre <- sort(unique(d${tim}[d${tim} < {start}]))",
             f"allt <- sort(unique(d${tim}))"]
    if preds:
        lines.append(f"sp <- lapply(c({', '.join(str(int(l)) for l in spec.get('outcome_lags') or [])}), "
                     f"function(t) list(\"{y}\", t, \"mean\"))")
        pred_arg = f"predictors = c({', '.join(_q(p) for p in preds)}), predictors.op = \"mean\", " \
                   "time.predictors.prior = pre, special.predictors = if (length(sp)) sp else NULL,"
    else:
        lines.append(f"sp <- lapply(pre, function(t) list(\"{y}\", t, \"mean\"))")
        pred_arg = "special.predictors = sp, time.predictors.prior = pre,"
    lines += ["dp <- dataprep(foo = as.data.frame(d), " + pred_arg,
              f"              dependent = \"{y}\", unit.variable = \"id_num\", time.variable = \"{tim}\",",
              f"              unit.names.variable = \"{ent}\", treatment.identifier = tr,",
              "              controls.identifier = donors, time.optimize.ssr = pre, time.plot = allt)",
              "so <- synth(dp)",
              "print(synth.tab(synth.res = so, dataprep.res = dp)$tab.w)",
              "path.plot(synth.res = so, dataprep.res = dp)",
              "gaps.plot(synth.res = so, dataprep.res = dp)"]
    return lines


# --- VECM ----------------------------------------------------------------------------------

_VEC_TREND = {"n": "none", "ci": "rconstant", "co": "constant", "coli": "rtrend", "colo": "trend"}
_URCA_ECDET = {"n": "none", "ci": "const", "co": "none", "coli": "trend", "colo": "none"}


def stata_vecm(spec, n, ent, tim) -> list[str]:
    cols = [n(c) for c in spec["cols"]]
    r, k = int(spec["rank"]), int(spec["k_ar_diff"])
    tr = _VEC_TREND[spec.get("deterministic", "co")]
    v = " ".join(cols)
    lines = ["generate long obs = _n", "tsset obs",
             f"varsoc {v}, maxlag(6)",
             f"vecrank {v}, lags({k + 1}) trend({tr})",
             f"vec {v}, rank({r}) lags({k + 1}) trend({tr})",
             "estimates store m_vecm",
             "veclmar, mlag(4)        // residual autocorrelation",
             "vecnorm, jbera          // normality",
             "vecstable               // stability",
             f"irf create vecm_irf, set(vecm_irf, replace) step({int(spec.get('steps', 10))})",
             "irf graph oirf",
             "* Weak exogeneity: LR test of alpha = 0 for each variable"]
    for c in cols:
        lines += [f"constraint define 1 [D_{c}]L._ce1 = 0",
                  f"quietly vec {v}, rank({r}) lags({k + 1}) trend({tr}) aconstraints(1)",
                  "estimates store restricted",
                  "lrtest m_vecm restricted",
                  "constraint drop 1"]
    lines += ["estimates restore m_vecm",
              "* Residual-based tests (single equation): ssc install egranger / ghansen",
              "capture which egranger", "if _rc ssc install egranger, replace",
              f"egranger {v}",
              "capture which ghansen", "if _rc ssc install ghansen, replace",
              f"ghansen {v}, break({ {'C': 'level', 'C/T': 'trend', 'C/S': 'regime'}[spec.get('gh_model', 'C')] }) "
              "lagmethod(aic) maxlags(4)"]
    return lines


def r_vecm(spec, n, ent, tim) -> list[str]:
    cols = [n(c) for c in spec["cols"]]
    r, k = int(spec["rank"]), int(spec["k_ar_diff"])
    det = spec.get("deterministic", "co")
    ecdet = _URCA_ECDET[det]
    cv = ", ".join(_q(c) for c in cols)
    lines = [f"y <- d[, c({cv})]",
             f"jo <- ca.jo(y, type = \"trace\", K = {k + 1}, ecdet = \"{ecdet}\", spec = \"transitory\")",
             "summary(jo)",
             f"m_vecm <- cajorls(jo, r = {r})",
             "print(m_vecm$beta)  # cointegrating vector(s), first variable normalised",
             "print(summary(m_vecm$rlm))",
             f"v <- vec2var(jo, r = {r})",
             f"plot(irf(v, n.ahead = {int(spec.get('steps', 10))}, ortho = TRUE))",
             "print(serial.test(v)); print(normality.test(v))",
             "# Weak exogeneity of each variable: alpha_i = 0 (Johansen LR test)"]
    for i, c in enumerate(cols):
        others = [j for j in range(len(cols)) if j != i]
        lines.append(f"A <- matrix(0, {len(cols)}, {len(cols) - 1}); "
                     + "; ".join(f"A[{j + 1}, {m + 1}] <- 1" for m, j in enumerate(others)))
        lines.append(f"print(summary(alrtest(jo, A = A, r = {r})))  # H0: {c} weakly exogenous")
    if det in ("co", "colo"):
        lines.append("# urca puts the unrestricted constant in the short run, as EconLab's 'co'.")
    return lines


STATA = {"vecm": stata_vecm, "pardl": stata_pardl, "dpanel": stata_dpanel, "staggered": stata_staggered,
         "rdd": stata_rdd, "synth": stata_synth}
R = {"vecm": r_vecm, "pardl": r_pardl, "dpanel": r_dpanel, "staggered": r_staggered, "rdd": r_rdd,
     "synth": r_synth}
