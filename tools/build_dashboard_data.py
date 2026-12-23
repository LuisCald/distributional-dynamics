"""Build data/dashboard.json for dashboard.html (household dashboard).

    python tools/build_dashboard_data.py <results folder> [--blocks <aggregate_blocks folder>] [--no-macro]

<results folder> is a Distributional Dynamics run folder (7_Results/<run>), read from its from_mcmc/data:
  PSID_functional_data_A non-diag_.csv   decile group means ("quantiles..."), shares, joint cell masses ciw_ijk
  PSID_micro_data_A non-diag_.csv        the 10x10x10 cells with their mass and cell means (plain series cells)
  SCF_dropwave_scores.csv                track record of the model when a whole SCF wave is left out
Survey views. The model gives the distribution as each survey would measure it, and the views can drift apart
after a survey's last wave, because each then runs on its own extrapolated trend. So each variable is shown in the view
of the survey that has the most recent observations of it (VIEW below: income = CPS, net worth = SCF,
consumption = CEX). Statistics that need two or three variables at once (ratios across variables, the joint
distribution) can only come from the PSID view, the one view with all three; its last wave is 2023 and the page says so.
Dollars are 2019Q4 USD (CPI-U); consumption and income are annual flows per household.

Macro strip: public FRED series (anonymous CSV download), stored in the JSON so the page makes no external calls.

Nothing here uses maximum entropy: every cross statistic is a sum over the plain cells.
"""
import argparse
import io
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "dashboard.json")
START = "1999-Q2"            # first quarter with all three variables in the PSID view
NORMAL = ("2015-Q1", "2019-Q4")
BASE = "2019-Q4"
VARS = ["consum", "income", "wealth"]
VLAB = {"consum": "Consumption", "income": "Income", "wealth": "Net worth"}
GROUPS = {"bottom50": range(1, 6), "next40": range(6, 10), "top10": range(10, 11)}
GLAB = {"bottom50": "Bottom 50%", "next40": "Next 40%", "top10": "Top 10%"}
QUINT = {f"q{k}": range(2 * k - 1, 2 * k + 1) for k in range(1, 6)}
QLAB = {"q1": "Bottom 20%", "q2": "20-40%", "q3": "40-60%", "q4": "60-80%", "q5": "Top 20%"}
# last quarter with survey observations of each variable (data vintage v2026_11, see its README)
VIEW = {"income": "CPS", "wealth": "SCF", "consum": "CEX"}
VIEWLAB = {"CPS": "CPS view", "SCF": "SCF view", "CEX": "CEX view", "PSID": "PSID view"}
LAST_OBS = {"consum": "2023-Q4", "income": "2025-Q4", "wealth": "2025-Q3"}
LAST_OBS_PSID = "2023-Q2"     # last PSID wave (2023); income refers to the year before
# views offered for each variable (first = default) with the last quarter that view has survey observations of it.
# SCF and PSID income is dated in the fourth quarter of the year before the wave (the income reference year).
VIEWS = {
    "income": {"CPS": "2025-Q4", "SCF": "2024-Q4", "CEX": "2025-Q3", "PSID": "2022-Q4"},
    "wealth": {"SCF": "2025-Q3"},   # PSID view withdrawn (Dec 2026): its total is 13% above the SCF view, not understood
    "consum": {"CEX": "2023-Q4", "PSID": "2023-Q2"},
}
VIEWNOTE = {"CPS": "Current Population Survey", "SCF": "Survey of Consumer Finances",
            "CEX": "Consumer Expenditure Survey", "PSID": "Panel Study of Income Dynamics"}
LAST_OBS_NOTE = {
    "consum": "CEX view; CEX consumption is observed through 2023Q4",
    "income": "CPS view; CPS income is observed through 2025",
    "wealth": "SCF view; the last SCF wave is 2025",
    "joint": "PSID view; the last PSID wave is 2023",
}
FRED = [  # id, label, unit, transform (level | yoy | qoq_ann), decimals
    ("GDPC1", "Real GDP growth", "% over a year", "yoy", 1),
    ("UNRATE", "Unemployment rate", "%", "level", 1),
    ("PCEPILFE", "Core PCE inflation", "% over a year", "yoy", 1),
    ("DSPIC96", "Real disposable income", "% over a year", "yoy", 1),
    ("PCECC96", "Real consumer spending", "% over a year", "yoy", 1),
    ("PSAVERT", "Personal saving rate", "% of disposable income", "level", 1),
    ("FEDFUNDS", "Federal funds rate", "%", "level", 2),
    ("MORTGAGE30US", "30-year mortgage rate", "%", "level", 2),
    ("CSUSHPISA", "House prices (Case-Shiller)", "% over a year", "yoy", 1),
    ("TDSP", "Household debt service", "% of disposable income", "level", 1),
]


def q2s(p):
    return f"{p.year}-Q{p.quarter}"


def rnd(a, d=4):
    return [None if (v is None or not np.isfinite(v)) else round(float(v), d) for v in a]


CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
SCE_URL = "https://www.newyorkfed.org/medialibrary/interactives/sce/sce/downloads/data/frbny-sce-data.xlsx"
SCE = [  # sheet, column (0 = date), label, unit, decimals   (New York Fed Survey of Consumer Expectations, monthly)
    ("Inflation expectations", 1, "Expected inflation, one year ahead", "%, median household", 1),
    ("Inflation expectations", 2, "Expected inflation, three years ahead", "%, median household", 1),
    ("HH Income Change", 1, "Expected growth of own household income", "%, median, next 12 months", 1),
    ("HH Spending Change", 1, "Expected growth of own household spending", "%, median, next 12 months", 1),
    ("Unemployment Expectations", 1, "Chance that unemployment is higher in a year", "%, average probability", 1),
    ("Delinquency expectations", 1, "Chance of missing a debt payment", "%, average probability, next 3 months", 1),
]


def fetch_sce():
    """Household expectations, quarterly averages of the monthly survey. Uses the cached file if the download fails."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "frbny-sce-data.xlsx")
    try:
        req = urllib.request.Request(SCE_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
        assert raw[:2] == b"PK", "not an Excel file"
        with open(f, "wb") as fh:
            fh.write(raw)
    except Exception as e:
        print(f"SCE download failed ({e}); using the cached file", file=sys.stderr)
    if not os.path.exists(f):
        return []
    x, out = pd.ExcelFile(f), []
    for sheet, col, lab, unit, dcm in SCE:
        d = x.parse(sheet, header=None)
        d = d[pd.to_numeric(d[0], errors="coerce").between(201301, 210001)]
        m = pd.Series(pd.to_numeric(d[col], errors="coerce").to_numpy(),
                      index=pd.PeriodIndex(pd.to_datetime(d[0].astype(int).astype(str), format="%Y%m"), freq="Q"))
        last_month = pd.to_datetime(str(int(d[0].iloc[-1])), format="%Y%m").strftime("%B %Y")
        mm = m.dropna()
        latest = {"v": round(float(mm.iloc[-1]), 3), "m": pd.to_datetime(str(int(d[0].iloc[-1])), format="%Y%m").strftime("%b %Y")}
        q = m.groupby(level=0).mean().dropna()
        q = q[q.index >= pd.Period("2015Q1", freq="Q")]
        ref = q[q.index <= pd.Period("2019Q4", freq="Q")]
        out.append({"id": f"SCE:{sheet}:{col}", "label": lab, "unit": unit, "decimals": dcm, "t": [q2s(p_) for p_ in q.index],
                    "v": rnd(q.to_numpy(), 2), "norm_mean": round(float(ref.mean()), 2),
                    "norm_sd": round(float(ref.std(ddof=1)), 3), "through": last_month, "latest": latest})
    return out


DFA_URL = "https://www.federalreserve.gov/releases/z1/dataviz/download/zips/dfa.zip"


def fetch_dfa():
    """Top 10% share of net worth in the Fed's Distributional Financial Accounts (quarterly). Cached file if offline."""
    import zipfile
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, "dfa-networth-shares.csv")
    try:
        with urllib.request.urlopen(urllib.request.Request(DFA_URL, headers={"User-Agent": "Mozilla/5.0"}), timeout=90) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        with open(f, "wb") as fh:
            fh.write(z.read("dfa-networth-shares.csv"))
    except Exception as e:
        print(f"DFA download failed ({e}); using the cached file", file=sys.stderr)
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    p = d.pivot(index="Date", columns="Category", values="Net worth")
    top = p["TopPt1"] + p["RemainingTop1"] + p["Next9"]
    top.index = [t.replace(":", "-") for t in top.index]
    return top


def fetch_fred(sid, yoy=False):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=1995-01-01"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=40) as r:
        d = pd.read_csv(io.BytesIO(r.read()))
    d.columns = ["date", "v"]
    d["v"] = pd.to_numeric(d["v"], errors="coerce")
    d = d.dropna()
    d["q"] = pd.PeriodIndex(pd.to_datetime(d["date"]), freq="Q")
    g = d.groupby("q")["v"]
    q, cnt = g.mean(), g.count()
    last = {"v": float(d["v"].iloc[-1]), "m": pd.to_datetime(d["date"].iloc[-1]).strftime("%b %Y")}
    if yoy and len(cnt) > 8 and cnt.iloc[-1] < cnt.iloc[-9:-1].median():
        q = q.iloc[:-1]                  # an incomplete quarter against a full one a year earlier biases growth
    return q, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--blocks", default=None)
    ap.add_argument("--no-macro", action="store_true")
    ap.add_argument("--label", default=None, help="vintage label shown on the page")
    a = ap.parse_args()
    D = os.path.join(a.run, "from_mcmc", "data")

    fd = pd.read_csv(os.path.join(D, "PSID_functional_data_A non-diag_.csv"))
    fd = fd[fd.time >= START].reset_index(drop=True)
    T = fd.time.tolist()
    n = len(T)
    iB, iN0, iN1 = T.index(BASE), T.index(NORMAL[0]), T.index(NORMAL[1])
    dec = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.999999]

    def gsum(x, idx):
        return x[:, [i - 1 for i in idx]].sum(1)

    def gmean(x, idx):
        return x[:, [i - 1 for i in idx]].mean(1)

    def yoy(x):
        out = np.full_like(x, np.nan, dtype=float)
        out[4:] = 100 * (x[4:] / x[:-4] - 1)
        return out

    def gini10(sh):                      # between-decile Gini from ten equal-sized groups
        L = np.cumsum(sh, 1)
        Lm = np.hstack([np.zeros((len(sh), 1)), L[:, :-1]])
        return 1 - ((L + Lm) / 10).sum(1)

    def load(kind):
        """kind = "" (levels: trend + model part) or "detrended_" (model part only)."""
        mean = {}
        for v in VARS:
            for sv in VIEWS[v]:
                g = pd.read_csv(os.path.join(D, f"{sv}_functional_data_{kind}A non-diag_.csv")).set_index("time").loc[T]
                mean[(v, sv)] = g[[f"quantiles{v}_{d}" for d in dec]].to_numpy(float)       # n x 10 decile means
                assert np.isfinite(mean[(v, sv)]).all(), f"{sv} view has gaps in {v}"
        mc = pd.read_csv(os.path.join(D, f"PSID_micro_data_{kind}A non-diag_.csv"))
        mc = mc[mc.time.isin(T)]
        cells = {}
        for t, g in mc.groupby("time"):
            g = g.sort_values("grid_point")
            m = g.cop_share.to_numpy(float)
            assert abs(m.sum() - 1) < 1e-6 and m.min() >= 0 and len(g) == 1000, f"cells at {t}"
            cells[t] = (m, g.consum.to_numpy(float), g.income.to_numpy(float), g.wealth.to_numpy(float),
                        g.consumgrid.to_numpy(int), g.incomegrid.to_numpy(int), g.wealthgrid.to_numpy(int))
        assert all(t in cells for t in T), "micro data do not cover every quarter"
        return mean, cells

    MARG = set()                         # keys of statistics computed from decile means (one per survey view)

    def compute(mean, cells):
        """All statistics of the page from one data set; returns {key: array}."""
        R = {}
        for v in VARS:
            for sv in VIEWS[v]:
                mu = mean[(v, sv)]
                sh = mu / mu.sum(1, keepdims=True)
                x = {}
                for g, ix in GROUPS.items():
                    x[f"{v}_share_{g}"] = 100 * gsum(sh, ix)
                    x[f"{v}_mean_{g}"] = gmean(mu, ix) / 1000
                    if v != "wealth":
                        x[f"{v}_yoy_{g}"] = yoy(gmean(mu, ix))
                        x[f"{v}_cum_{g}"] = 100 * (gmean(mu, ix) / gmean(mu, ix)[iB] - 1)
                    else:
                        x[f"{v}_chg_{g}"] = (gmean(mu, ix) - gmean(mu, ix)[iB]) / 1000
                    part = mu[:, [i - 1 for i in ix]].sum(1) / 10
                    c = np.full(n, np.nan)
                    c[4:] = 100 * (part[4:] - part[:-4]) / mu.mean(1)[:-4]
                    x[f"{v}_contrib_{g}"] = c
                x[f"{v}_gini"] = gini10(sh)
                mid = mu[:, 4:6].mean(1)
                x[f"{v}_top_mid"] = mu[:, 9] / mid
                if v != "wealth":
                    x[f"{v}_mid_bot"] = mid / mu[:, :2].mean(1)
                for k_, val in x.items():
                    R[f"{k_}|{sv}"] = val
                    MARG.add(f"{k_}|{sv}")
                R[f"{v}_views_{sv}"] = 100 * sh[:, 9]
                MARG.add(f"{v}_views_{sv}")

        def cellstat(fn):
            return np.array([fn(*cells[t]) for t in T])

        def by(rank_col, idx, num_col, den_col=None, share_of_total=False):
            def f(m, c, y, w, gc, gy, gw):
                rk = {"c": gc, "y": gy, "w": gw}[rank_col]
                val = {"c": c, "y": y, "w": w}
                sel = np.isin(rk, list(idx))
                num = (m[sel] * val[num_col][sel]).sum()
                if share_of_total:
                    return 100 * num / (m * val[num_col]).sum()
                den = m[sel].sum() if den_col is None else (m[sel] * val[den_col][sel]).sum()
                return num / den
            return f

        for q, ix in QUINT.items():
            R[f"cshare_by_y_{q}"] = cellstat(by("y", ix, "c", share_of_total=True))
            R[f"yshare_by_y_{q}"] = cellstat(by("y", ix, "y", share_of_total=True))
            R[f"c_by_y_{q}"] = cellstat(by("y", ix, "c")) / 1000
        for g, ix in GROUPS.items():
            R[f"wy_{g}"] = cellstat(by("w", ix, "w", "y"))

        def mass(cond, weight=None):
            def f(m, c, y, w, gc, gy, gw):
                sel = cond(gc, gy, gw)
                if weight is None:
                    return 100 * m[sel].sum()
                val = {"c": c, "y": y, "w": w}[weight]
                return 100 * (m[sel] * val[sel]).sum() / (m * val).sum()
            return f

        lowlow = lambda gc, gy, gw: (gy <= 5) & (gw <= 5)
        R["frag_pop"] = cellstat(mass(lowlow))
        R["frag_cons"] = cellstat(mass(lowlow, "c"))
        R["frag_inc"] = cellstat(mass(lowlow, "y"))
        R["lowlow_highc"] = cellstat(mass(lambda gc, gy, gw: (gy <= 5) & (gw <= 5) & (gc >= 6)))
        R["lowy_highw_highc"] = cellstat(mass(lambda gc, gy, gw: (gy <= 5) & (gw >= 6) & (gc >= 6)))
        R["highy_loww_highc"] = cellstat(mass(lambda gc, gy, gw: (gy >= 6) & (gw <= 5) & (gc >= 6)))
        R["top_overlap_yw"] = cellstat(lambda m, c, y, w, gc, gy, gw: 100 * m[(gy == 10) & (gw == 10)].sum() / 0.1)
        R["top_overlap_yc"] = cellstat(lambda m, c, y, w, gc, gy, gw: 100 * m[(gy == 10) & (gc == 10)].sum() / 0.1)

        def rcorr(a_, b_):
            def f(m, c, y, w, gc, gy, gw):
                g = {"c": gc, "y": gy, "w": gw}
                x, z = g[a_].astype(float), g[b_].astype(float)
                mx, mz = (m * x).sum(), (m * z).sum()
                return (m * (x - mx) * (z - mz)).sum() / np.sqrt((m * (x - mx) ** 2).sum() * (m * (z - mz) ** 2).sum())
            return f
        R["rc_yw"] = cellstat(rcorr("y", "w"))
        R["rc_yc"] = cellstat(rcorr("y", "c"))
        R["rc_wc"] = cellstat(rcorr("w", "c"))
        return R, cells

    meanL, cells = load("")              # levels: trend continued at its last slope after a survey's last wave
    meanD, cellsD = load("detrended_")   # model part only
    # trend held flat after a view's last wave, applied to the decile means themselves, so that shares, growth rates,
    # contributions and ratios shown on the page are all computed from one and the same set of levels
    meanF = {}
    for (v_, sv_), L_ in meanL.items():
        k_ = T.index(VIEWS[v_][sv_])
        F_ = L_.copy()
        F_[k_ + 1:] = meanD[(v_, sv_)][k_ + 1:] + (L_[k_] - meanD[(v_, sv_)][k_])
        meanF[(v_, sv_)] = F_
    RL, _ = compute(meanL, cells)
    RD, _ = compute(meanD, cellsD)
    RF, _ = compute(meanF, cells)        # only its marginal statistics are used

    S, panels = {}, []          # series store, panel list

    def add(key, label, lo, group=None, d=4):
        """Two versions after the last survey wave `lo`:
        v  = trend held at its value in `lo`, plus the model part (the series the page draws);
        vc = trend continued at its last slope (the published convention), drawn as the other edge of the range.
        The trend of a statistic is taken as (statistic from levels) - (statistic from the model part)."""
        def one(src, lo_):
            L, Dt = RL[src], RD[src]
            k = T.index(lo_)
            if src in MARG:                     # from the flat-trend decile means
                flat = RF[src]
            else:                               # joint statistics (PSID cells): trend of the statistic held flat
                flat = L.copy()
                flat[k + 1:] = Dt[k + 1:] + (L[k] - Dt[k])
            return {"label": label, "group": group, "v": rnd(flat, 4), "vc": rnd(L, 4), "k": k}
        if key in RL:
            S[key] = one(key, lo)
        else:                                   # a marginal statistic: one series per survey view
            var = key.split("_")[0]
            for i, (sv, lo_) in enumerate(VIEWS[var].items()):
                S[f"{key}|{sv}"] = one(f"{key}|{sv}", lo_)
                if i == 0:
                    S[key] = S[f"{key}|{sv}"]   # default view
        return key

    def panel(pid, section, title, unit, keys, note="", kind="line", decimals=1, heat=True, short=None):
        panels.append({"id": pid, "section": section, "title": title, "short": short or title, "unit": unit,
                       "series": keys, "note": note, "kind": kind, "decimals": decimals,
                       "last_obs": T[S[keys[0]]["k"]], "heat": heat})

    sec = {"income": "income", "consum": "consumption", "wealth": "wealth"}
    for v in VARS:
        lo, s_ = LAST_OBS[v], sec[v]
        low = VLAB[v].lower()
        ks = [add(f"{v}_share_{g}", GLAB[g], lo, g, 2) for g in GROUPS]
        panel(f"{v}_share", s_, f"{VLAB[v]} shares", "% of total", ks,
              f"Share of total {low} held by each group, households ranked by {low}.", short="Shares")
        if v != "wealth":
            ks = [add(f"{v}_yoy_{g}", GLAB[g], lo, g, 2) for g in GROUPS]
            panel(f"{v}_yoy", s_, f"Real {low} growth", "% over a year", ks,
                  "Growth of the group average over four quarters. Totals follow the national accounts, so large "
                  "aggregate swings (2020 to 2022 transfers) are spread across groups roughly in proportion to their "
                  "shares; the chart is not a reading of who received them." if v == "income" else
                  "Growth of the group average over four quarters.", heat=False, short="Growth")
        ks = [add(f"{v}_contrib_{g}", GLAB[g], lo, g, 2) for g in GROUPS]
        panel(f"{v}_contrib", s_, f"Who carries {low} growth", "percentage points, over a year", ks,
              f"Contribution of each group to the growth of average real {low} over four quarters; the "
              "three add up to total growth.", kind="bar", heat=False, short="Who carries growth")
        if v != "wealth":
            ks = [add(f"{v}_cum_{g}", GLAB[g], lo, g, 2) for g in GROUPS]
            panel(f"{v}_cum", s_, f"Real {low} since 2019Q4", "% change since 2019Q4", ks,
                  "Cumulative change of the group average since the last quarter before the pandemic.", heat=False,
                  short="Since 2019")
        else:
            ks = [add(f"{v}_chg_{g}", GLAB[g], lo, g, 1) for g in GROUPS]
            panel(f"{v}_chg", s_, "Real net worth since 2019Q4", "thousand 2019 dollars, change", ks,
                  "Change of the group average since 2019Q4. Shown in dollars because the bottom half holds little "
                  "net worth, which makes percentage changes misleading.", heat=False, short="Since 2019")
        ks = [add(f"{v}_mean_{g}", GLAB[g], lo, g, 2) for g in GROUPS]
        panel(f"{v}_mean", s_, f"Real {low} per household", "thousand 2019 dollars", ks,
              "Group averages in 2019Q4 dollars." + ("" if v == "wealth" else " Annual flow."), heat=False,
              short="Levels")
        k1 = add(f"{v}_gini", "Gini (between deciles)", lo, None, 4)
        panel(f"{v}_gini", s_, f"{VLAB[v]} inequality", "Gini, 0 to 1", [k1],
              "Computed from the ten decile averages, so it leaves out inequality within deciles and is a lower bound.",
              decimals=3, short="Gini")
        ks = [add(f"{v}_top_mid", "Top 10% to middle", lo, None, 2)]
        if v != "wealth":
            ks.append(add(f"{v}_mid_bot", "Middle to bottom 20%", lo, None, 2))
        panel(f"{v}_ratio", s_, f"{VLAB[v]} gaps", "ratio of group averages", ks,
              "Middle = average of the fifth and sixth deciles.", decimals=2, short="Gaps")
        ks = [add(f"{v}_views_{sv}", VIEWLAB[sv] + (" (default)" if sv == VIEW[v] else ""), VIEWS[v][sv], None, 2)
              for sv in VIEWS[v]]
        panel(f"{v}_views", s_, f"Top 10% share of {low} in each survey view", "% of total", ks,
              "The same model, read as each survey would measure it. Levels differ because surveys measure "
              "differently (coverage of the top, definitions).", heat=False, short="Survey views")

    dfa = fetch_dfa()
    if dfa is not None:
        x = dfa.reindex(T)
        S["wealth_dfa_top10"] = {"label": "Fed distributional financial accounts (benchmark)", "group": None,
                                 "v": rnd(x.to_numpy(float), 2), "vc": rnd(x.to_numpy(float), 2), "k": len(T) - 1}
        pw = next(p_ for p_ in panels if p_["id"] == "wealth_views")
        pw["series"].append("wealth_dfa_top10")
        pw["title"] = "Top 10% share of net worth: this page and the Fed's distributional accounts"
        pw["short"] = "Against the Fed's accounts"
        pw["note"] = ("The Fed's Distributional Financial Accounts spread the national balance sheet across households; "
                      "this page follows the Survey of Consumer Finances, which leaves out the Forbes 400 and defined "
                      "benefit pensions and counts durables differently. Levels and short-run movements therefore differ: "
                      "in the Fed's accounts the top 10% share rose with equity prices in 2026, here it did not.")

    lp = LAST_OBS_PSID
    ks = [add("cshare_by_y_q1", "Share of consumption", lp, None, 2), add("yshare_by_y_q1", "Share of income", lp, None, 2)]
    panel("bottom_cy", "joint", "The bottom fifth of the income ranking: income and consumption shares", "% of total", ks,
          "Households in the bottom 20% of income account for a larger share of consumption than of income. Many are "
          "retired, between jobs or had a temporarily bad year, and spend out of savings and transfers in kind.",
          short="Bottom fifth")
    ks = [add("frag_pop", "Share of households", lp, None, 2), add("frag_cons", "Share of consumption", lp, None, 2),
          add("frag_inc", "Share of income", lp, None, 2)]
    panel("fragile", "joint", "Households in the bottom half of both income and net worth", "%", ks,
          "Households below the median of income and below the median of net worth at the same time: how many they "
          "are, and how much of total consumption and income they account for.", short="Low income and net worth")
    ks = [add("lowlow_highc", "Low income, low net worth, high consumption", lp, None, 2),
          add("lowy_highw_highc", "Low income, high net worth, high consumption", lp, None, 2),
          add("highy_loww_highc", "High income, low net worth, high consumption", lp, None, 2)]
    panel("cells", "joint", "Who spends above the median without the balance sheet to match", "% of households", ks,
          "High and low mean above and below the median. The first and third lines are households whose spending is "
          "above the median while their net worth is below it.", short="Spending vs balance sheet")
    # net worth by income group, SCF view (the SCF observes both; groups are the bottom 40%, middle 40%, top 20% of income)
    G3 = {"b40": ("bot40", range(1, 5), 0.4, "Bottom 40% of income"), "m40": ("mid40", range(5, 9), 0.4, "Middle 40% of income"),
          "t20": ("top20", range(9, 11), 0.2, "Top 20% of income")}
    for kind, R_ in (("", RL), ("detrended_", RD)):
        cc = pd.read_csv(os.path.join(D, f"SCF_cross_conditional_{kind}A non-diag_.csv")).set_index("time").loc[T]
        inc = (meanL if kind == "" else meanD)[("income", "SCF")]
        w = {g: cc[f"wealth_by_income_{c}"].to_numpy(float) for g, (c, _, _, _) in G3.items()}
        assert all(np.isfinite(x_).all() for x_ in w.values()), "SCF net worth by income has gaps"
        tot = sum(G3[g][2] * w[g] for g in G3)
        for g, (c, ix, wt, _) in G3.items():
            R_[f"wshare_by_y_{g}"] = 100 * wt * w[g] / tot
            R_[f"wy_by_y_{g}"] = w[g] / gmean(inc, ix)
    lw = LAST_OBS["wealth"]
    ks = [add(f"wshare_by_y_{g}", G3[g][3], lw, g, 2) for g in G3]
    panel("wshare_by_y", "joint", "Who holds net worth, by income group", "% of total net worth", ks,
          "Share of total net worth held by households in the bottom 40%, middle 40% and top 20% of income, as the "
          "SCF would measure it (the SCF observes income and net worth of the same households).", short="Net worth by income")
    ks = [add(f"wy_by_y_{g}", G3[g][3], lw, g, 2) for g in G3]
    panel("wy_by_y", "joint", "Net worth relative to income, by income group", "years of income", ks,
          "Average net worth of an income group divided by its average annual income, SCF view.", decimals=2,
          short="Net worth to income")

    ks = [add("top_overlap_yw", "Top 10% of income also in top 10% of net worth", lp, None, 1),
          add("top_overlap_yc", "Top 10% of income also in top 10% of consumption", lp, None, 1)]
    panel("overlap", "joint", "Overlap at the top", "% of the top income decile", ks,
          "How concentrated the top is across dimensions.", short="Overlap at the top")
    ks = [add("rc_yw", "Income and net worth", lp, None, 3), add("rc_yc", "Income and consumption", lp, None, 3),
          add("rc_wc", "Net worth and consumption", lp, None, 3)]
    panel("rankcorr", "joint", "How closely the three rankings line up", "correlation of decile ranks", ks,
          "Correlation between a household's decile in one dimension and its decile in another. 1 = same ranking.",
          decimals=3, short="Rank correlations")

    # buffer shares (poor_htm.jl on the cluster): share of households whose net worth is at most two weeks of income.
    # Only the levels version exists (trend continued), so v = vc and the page draws no range for these lines.
    hp = a.run.rstrip("/") + " poorhtm/poor_htm.csv"
    if os.path.exists(hp):
        h = pd.read_csv(hp)
        h["t"] = h.date.str[:4] + "-" + h.date.str[4:]
        ks = []
        for sv, lo_ in (("SCF", LAST_OBS["wealth"]),):          # PSID view withdrawn with the PSID net worth view
            g = h[h.dataset == sv].set_index("t").reindex(T)
            assert g.share_w_le_y24.notna().all(), f"buffer share: gaps in the {sv} view"
            x = rnd(100 * g.share_w_le_y24.to_numpy(float), 2)
            S[f"buffer_nw_{sv}"] = {"label": VIEWLAB[sv], "group": None, "v": x, "vc": x, "k": T.index(lo_)}
            ks.append(f"buffer_nw_{sv}")
        panel("buffer_nw", "joint", "Households with no net worth buffer", "% of households", ks,
              "Share of households whose net worth is at most two weeks of their income (including those with zero "
              "or negative net worth), as the SCF would measure it. A broad measure: it counts "
              "housing and retirement wealth, so wealthy households with little cash are not in it. Unlike the other "
              "charts, the dashed part continues the slow trend, and no range is shown.",
              heat=False, short="No net worth buffer")
    else:
        print("no buffer-share table at", hp)

    # ── balance sheets: separate estimations of the model with one balance-sheet item in place of a measure ───────
    # (folders next to the baseline run, same data vintage and settings). Every statistic is a sum over the plain
    # cells of the SCF view (liquid buffers: PSID view, the SCF has no consumption). Stocks: next 40% and top 10% only.
    base_dir, base_name = os.path.split(os.path.normpath(a.run))
    suffix = base_name[base_name.index(" data"):]

    def item_dir(word):
        import glob
        hits = glob.glob(os.path.join(base_dir, f"* {word}{suffix}", "from_mcmc", "data"))
        return hits[0] if len(hits) == 1 else None

    def item_cells(folder, sv, kind):
        m_ = pd.read_csv(os.path.join(folder, f"{sv}_micro_data_{kind}A non-diag_.csv"))
        m_ = m_[m_.time.isin(T)].copy()
        m_["cop_share"] = m_.cop_share.fillna(0.0)     # SCF view of a run with consumption: only the 10x10 cells of the two observed measures carry mass
        out_ = {t_: g_.sort_values("grid_point") for t_, g_ in m_.groupby("time")}
        assert all(t_ in out_ and len(out_[t_]) == 1000 and abs(out_[t_].cop_share.sum() - 1) < 1e-4 for t_ in T), \
            f"{folder}: {sv} cells do not cover every quarter"
        return out_

    def item_stat(folder, sv, fn):
        """fn(cells of one quarter) -> number; returns the statistic from levels and from the model part."""
        res = []
        for kind in ("", "detrended_"):
            C_ = item_cells(folder, sv, kind)
            res.append(np.array([fn(C_[t_]) for t_ in T], float))
        assert np.isfinite(res[0]).all() and np.isfinite(res[1]).all(), f"{folder}: gaps in a balance-sheet statistic"
        return res

    def pos(g_, col):                    # debts and assets cannot be negative. Cells at the bottom of an item's own
        x = g_[col].to_numpy(float)      # ranking can lie a little below zero; they are set to zero, and the build
        neg = -(g_.cop_share.to_numpy(float) * np.minimum(x, 0)).sum()          # stops if that part is not negligible
        assert neg < 1e-2 * (g_.cop_share.to_numpy(float) * np.maximum(x, 0)).sum(), f"{col}: negative cells are not negligible"
        return np.clip(x, 0, None)

    def grp_mean(col, rank, ix):
        def f(g_):
            s_ = g_[rank + "grid"].isin(list(ix)).to_numpy()
            w_ = g_.cop_share.to_numpy(float)
            return (w_ * pos(g_, col))[s_].sum() / w_[s_].sum() / 1000
        return f

    def grp_ratio(num, den, rank, ix):
        def f(g_):
            s_ = g_[rank + "grid"].isin(list(ix)).to_numpy()
            w_ = g_.cop_share.to_numpy(float)
            return 100 * (w_ * pos(g_, num))[s_].sum() / (w_ * g_[den].to_numpy(float))[s_].sum()
        return f

    lw = LAST_OBS["wealth"]
    SCFV = " As the Survey of Consumer Finances would measure it; its last wave is 2025."

    def bal_panel(pid, word, sv, lo, title, unit, lines, note, decimals=1, short=None):
        folder = item_dir(word)
        if folder is None:
            print(f"balance sheets: no run folder for '{word}', panel {pid} left out")
            return
        ks = []
        for key, label, grp, fn in lines:
            RL[key], RD[key] = item_stat(folder, sv, fn)
            ks.append(add(key, label, lo, grp, 2))
        panel(pid, "balance", title, unit, ks, note, decimals=decimals, heat=False, short=short)

    WG = [(g, GLAB[g] + " of net worth", ix) for g, ix in GROUPS.items()]
    YG = [(g, GLAB[g] + " of income", ix) for g, ix in GROUPS.items()]
    bal_panel("bal_mort_y", "hdebt economy", "SCF", lw, "Mortgage debt relative to income, by income group", "% of annual income",
              [(f"bal_mort_y_{g}", lab, g, grp_ratio("hdebt", "income", "income", ix)) for g, lab, ix in YG],
              "Mortgage debt of an income group divided by its annual income before taxes." + SCFV, short="Mortgages to income")
    bal_panel("bal_cc_y", "pdebt economy", "SCF", lw, "Consumer credit relative to income, by income group", "% of annual income",
              [(f"bal_cc_y_{g}", lab, g, grp_ratio("pdebt", "income", "income", ix)) for g, lab, ix in YG],
              "Non-housing debt (credit cards, car loans, student loans and other consumer credit) of an income group "
              "divided by its annual income before taxes." + SCFV, short="Consumer credit to income")
    AG = [(g, GLAB[g] + " of total assets", ix) for g, ix in GROUPS.items()]
    bal_panel("bal_lev", "consum_totassets_totdebt pis", "SCF", lw, "Debt relative to assets, by size of the balance sheet", "% of total assets",
              [(f"bal_lev_{g}", lab, g, grp_ratio("totdebt", "totassets", "totassets", ix)) for g, lab, ix in AG],
              "Total debt of a group divided by its total assets (without pensions), households ranked by total assets." + SCFV, short="Debt to assets")
    bal_panel("bal_re", "real_estate economy", "SCF", lw, "Real estate per household, by net worth group", "thousand 2019 dollars",
              [(f"bal_re_{g}", lab, g, grp_mean("real_estate", "wealth", ix)) for g, lab, ix in WG],
              "Average value of real estate held, before subtracting mortgages." + SCFV, short="Real estate")
    bal_panel("bal_mort", "hdebt economy", "SCF", lw, "Mortgage debt per household, by net worth group", "thousand 2019 dollars",
              [(f"bal_mort_{g}", lab, g, grp_mean("hdebt", "wealth", ix)) for g, lab, ix in WG],
              "Average mortgage debt." + SCFV, short="Mortgages")
    bal_panel("bal_pension", "pension economy", "SCF", lw, "Pension wealth per household, by net worth group", "thousand 2019 dollars",
              [(f"bal_pension_{g}", lab, g, grp_mean("pension", "wealth", ix)) for g, lab, ix in WG],
              "Average pension wealth." + SCFV, short="Pensions")
    bal_panel("bal_stocks", "stocks economy pis", "SCF", lw, "Stocks per household, next 40% and top 10% of net worth", "thousand 2019 dollars",
              [(f"bal_stocks_{g}", lab, g, grp_mean("stocks", "wealth", ix)) for g, lab, ix in WG if g != "bottom50"],
              "Average value of stocks and mutual funds held directly. The bottom half holds too little for a reliable "
              "estimate and is not shown." + SCFV, short="Stocks")

    def thin_liq(months):                # share of households whose liquid assets cover less than `months` of their consumption
        def f(g_):
            w_ = g_.cop_share.to_numpy(float)
            return 100 * w_[pos(g_, "grossliq") < months * g_["consum"].to_numpy(float) / 12].sum() / w_.sum()
        return f
    bal_panel("bal_liq", "consum_debt_grossliq pis", "PSID", LAST_OBS_PSID, "Households with thin liquid buffers", "% of households",
              [("bal_liq_1m", "Liquid assets below one month of consumption", None, thin_liq(1)),
               ("bal_liq_3m", "Below three months of consumption", None, thin_liq(3))],
              "Share of households whose liquid assets (deposits, savings bonds, stocks and mutual funds) cover less "
              "than one or three months of their own consumption. Counted over the cells of the joint distribution, so "
              "the lines move in small steps. As the Panel Study of Income Dynamics would measure it (the SCF has no "
              "consumption); its last wave is 2023.", short="Thin liquid buffers")
    nd = []
    for key, word, part, label in (("bal_nodebt_cc", "consum_debt_grossliq pis", "debt", "No consumer credit"),
                                   ("bal_nodebt_mort", "consum_grossliq_mortdebt pis", "mortdebt", "No mortgage on the main residence")):
        folder = item_dir(word)
        if folder is None:
            continue
        for kind, R_ in (("", RL), ("detrended_", RD)):
            z = pd.read_csv(os.path.join(folder, f"SCF_participation_{part}_{kind}A non-diag_.csv")).set_index("time").share_zero.reindex(T)
            assert z.notna().all(), f"share without {part}: gaps"
            R_[key] = 100 * z.to_numpy(float)
        nd.append(add(key, label, lw, None, 2))
    if nd:
        panel("bal_nodebt", "balance", "Households without debt", "% of households", nd,
              "Share of households with no debt of the given kind." + SCFV, heat=False, short="No debt")

    # historical decomposition of the cyclical part of group shares (hd_paths.csv from hd_tables.jl on the cluster:
    # per quarter and factor, the part of the smoothed factor due to aggregate and to distributional shocks).
    # The model part of a share is linear in the factors and three lags to a very good approximation (checked: R2 > 0.999),
    # so the share's decomposition is the same linear map applied to the two factor parts.
    hd = {}
    hp = os.path.join(a.blocks, "hd_paths.csv") if a.blocks else ""
    if hp and os.path.exists(hp):
        P = pd.read_csv(hp)
        P["t"] = P.year.astype(str) + "-Q" + P.quarter.astype(str)
        r = int(P.factor.max())
        wide = {c: P.pivot(index="t", columns="factor", values=c).sort_index() for c in ("aggregate", "distributional", "smoothed")}
        def lagged(W):                      # columns: factor j at lags 0..3
            return pd.concat([W.shift(k).add_suffix(f"_l{k}") for k in range(4)], axis=1)
        XS, XA, XD = lagged(wide["smoothed"]), lagged(wide["aggregate"]), lagged(wide["distributional"])
        for v in VARS:
            sv = VIEW[v]
            g = pd.read_csv(os.path.join(D, f"{sv}_functional_data_detrended_A non-diag_.csv")).set_index("time")
            mu = g[[f"quantiles{v}_{d}" for d in dec]].to_numpy(float)
            sh = pd.DataFrame(100 * mu / mu.sum(1, keepdims=True), index=g.index)
            fit = [t for t in sh.index if t >= "1985-Q1" and t in XS.dropna().index]
            for gk, ix in GROUPS.items():
                y = sh[[i - 1 for i in ix]].sum(1)
                X = np.column_stack([np.ones(len(fit)), XS.loc[fit].to_numpy()])
                b = np.linalg.lstsq(X, y.loc[fit].to_numpy(), rcond=None)[0]
                r2 = 1 - (y.loc[fit].to_numpy() - X @ b).var() / y.loc[fit].var()
                assert r2 > 0.99, f"share {v} {gk} is not linear in the factors (R2 {r2:.3f})"
                ag, di = XA.loc[T].to_numpy() @ b[1:], XD.loc[T].to_numpy() @ b[1:]
                tot = y.loc[T].to_numpy() - b[0]
                print(f"hd {v} {gk}: R2 {r2:.4f}, largest gap between the line and the two parts {np.abs(tot - ag - di).max():.3f} pt")
                hd[f"{v}_{gk}"] = {"view": VIEWLAB[sv], "agg": rnd(ag, 3), "dist": rnd(di, 3), "total": rnd(tot, 3)}
    else:
        print("no historical decomposition paths (hd_paths.csv)")

    # eight cells at the latest quarter (table)
    m, c, y, w, gc, gy, gw = cells[LAST_OBS_PSID]
    m0, c0, _, _, gc0, gy0, gw0 = cells[T[iB]]
    eight = []
    for hy in (0, 1):
        for hw in (0, 1):
            for hc in (0, 1):
                sel = ((gy >= 6) == hy) & ((gw >= 6) == hw) & ((gc >= 6) == hc)
                sel0 = ((gy0 >= 6) == hy) & ((gw0 >= 6) == hw) & ((gc0 >= 6) == hc)
                eight.append({"income": "High" if hy else "Low", "wealth": "High" if hw else "Low",
                              "consum": "High" if hc else "Low",
                              "pop": round(100 * m[sel].sum(), 1), "pop_2019": round(100 * m0[sel0].sum(), 1),
                              "cons": round(100 * (m[sel] * c[sel]).sum() / (m * c).sum(), 1),
                              "cons_2019": round(100 * (m0[sel0] * c0[sel0]).sum() / (m0 * c0).sum(), 1)})

    # ── 7: drivers ───────────────────────────────────────────────────────────────────────────────────────────────
    fevd = []
    if a.blocks and os.path.exists(os.path.join(a.blocks, "fevd_draws_summary.csv")):
        f = pd.read_csv(os.path.join(a.blocks, "fevd_draws_summary.csv"))
        f = f[f.group.isin(GROUPS) & f.measure.isin(VARS)]
        for _, r in f.iterrows():
            fevd.append({"measure": VLAB[r.measure], "group": GLAB[r.group], "gkey": r.group,
                         "median": round(r["median"], 1), "lo": round(r.q05, 1), "hi": round(r.q95, 1)})

    # ── 8: track record ──────────────────────────────────────────────────────────────────────────────────────────
    track = []
    p = os.path.join(D, "SCF_dropwave_scores.csv")
    if os.path.exists(p):
        for _, r in pd.read_csv(p).iterrows():
            track.append({"measure": VLAB.get(r.measure, r.measure), "group": GLAB.get(r.group, r.group),
                          "waves": int(r.n), "rmse": round(100 * r.rmse, 2), "cover": round(100 * r.cover),
                          "skill_trend": round(r.skill_trend, 2), "skill_last": round(r.skill_lastwave, 2)})

    # ── heat-map statistics: deviation from the 2015-2019 average in standard deviations ─────────────────────────
    for k, s_ in S.items():
        x = np.array([np.nan if v is None else v for v in s_["v"]], float)
        ref = x[iN0:iN1 + 1]
        s_["norm_mean"] = None if not np.isfinite(ref).all() else round(float(ref.mean()), 4)
        # yardstick for "far from normal": the spread of the whole pre-pandemic history, not of 2015-2019 alone,
        # because slow-moving shares barely move within five years and every later quarter would look extreme
        hist = x[:iN1 + 1]
        sd = float(hist.std(ddof=1)) if np.isfinite(hist).all() else np.nan
        s_["norm_sd"] = None if not np.isfinite(sd) or sd == 0 else round(sd, 5)

    # ── 1: macro strip ───────────────────────────────────────────────────────────────────────────────────────────
    macro, expect = [], []
    fc = os.path.join(CACHE, "fred.json")           # last successful download of each series
    cache = json.load(open(fc)) if os.path.exists(fc) else {}
    if not a.no_macro:
        expect = fetch_sce()
        for sid, lab, unit, tr, dcm in FRED:
            try:
                s_, latest = fetch_fred(sid, tr == "yoy")
                s_ = s_.dropna()
            except Exception as e:       # the page still builds without a series
                print(f"FRED {sid}: {e}" + ("; using the cached series" if sid in cache else ""), file=sys.stderr)
                if sid in cache:
                    macro.append(cache[sid])
                continue
            if tr == "yoy":
                s_ = 100 * (s_ / s_.shift(4) - 1)
            s_ = s_.dropna()
            s_ = s_[s_.index >= pd.Period("2015Q1", freq="Q")]
            ref = s_[(s_.index >= pd.Period("2015Q1", freq="Q")) & (s_.index <= pd.Period("2019Q4", freq="Q"))]
            macro.append({"id": sid, "label": lab, "unit": unit, "decimals": dcm, "t": [q2s(p_) for p_ in s_.index],
                          "v": rnd(s_.to_numpy(), 3), "norm_mean": round(float(ref.mean()), 3),
                          "norm_sd": round(float(ref.std(ddof=1)), 3)})
            if tr == "level" and sid in ("FEDFUNDS", "MORTGAGE30US", "UNRATE", "PSAVERT"):
                macro[-1]["latest"] = latest            # the tile shows the latest month or week, not a part-quarter mean
            cache[sid] = macro[-1]
        os.makedirs(CACHE, exist_ok=True)
        json.dump(cache, open(fc, "w"), separators=(",", ":"))
        nowq = q2s(pd.Timestamp.today().to_period("Q"))
        for m_ in macro:                                # a quarter still running is flagged on the tile
            m_["partial"] = m_["t"][-1] == nowq and "latest" not in m_
        for m_ in macro:                                # labels: these three are growth rates
            m_["label"] = {"DSPIC96": "Real disposable income growth", "PCECC96": "Real consumer spending growth",
                           "CSUSHPISA": "House price growth (Case-Shiller, nominal)"}.get(m_["id"], m_["label"])

    out = {
        "meta": {"asof": T[-1], "start": T[0], "base": BASE, "normal": list(NORMAL),
                 "vintage": a.label or os.path.basename(os.path.normpath(a.run)),
                 "built": pd.Timestamp.today().strftime("%Y-%m-%d"),
                 "last_obs": dict(LAST_OBS, joint=LAST_OBS_PSID), "last_obs_note": LAST_OBS_NOTE,
                 "views": {{"income": "income", "consum": "consumption", "wealth": "wealth"}[v]: VIEWS[v] for v in VARS},
                 "view_names": VIEWNOTE,
                 "groups": GLAB, "quintiles": QLAB},
        "t": T, "series": S, "panels": panels, "eight": eight, "hd": hd, "fevd": fevd, "track": track, "macro": macro, "expect": expect,
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"wrote {os.path.normpath(OUT)}: {len(S)} series, {len(panels)} panels, {n} quarters {T[0]}..{T[-1]}, "
          f"{len(macro)} macro series, {os.path.getsize(OUT) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
