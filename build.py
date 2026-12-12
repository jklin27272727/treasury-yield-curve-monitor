"""
Treasury Yield Curve Monitor - data pipeline.

Pulls US Treasury constant-maturity yields, the fed funds rate and NBER
recession dates from FRED, runs the analytics, and writes site/data.json.
The static page in site/ renders that file. A scheduled GitHub Action runs
this script every weekday so the site never goes stale.

Only numpy + pandas are required.
"""
from __future__ import annotations

import io
import json
import math
import sys
import time
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "site" / "data.json"
START = "1981-09-01"  # DGS3MO starts 1981-09; gives ~45 years of history

TENORS = {  # FRED id -> maturity in years
    "DGS1MO": 1 / 12, "DGS3MO": 0.25, "DGS6MO": 0.5, "DGS1": 1, "DGS2": 2,
    "DGS3": 3, "DGS5": 5, "DGS7": 7, "DGS10": 10, "DGS20": 20, "DGS30": 30,
}
LABELS = {"DGS1MO": "1M", "DGS3MO": "3M", "DGS6MO": "6M", "DGS1": "1Y", "DGS2": "2Y",
          "DGS3": "3Y", "DGS5": "5Y", "DGS7": "7Y", "DGS10": "10Y", "DGS20": "20Y", "DGS30": "30Y"}


# --------------------------------------------------------------------------- data
def fred(ids: list[str], start: str = START) -> pd.DataFrame:
    url = ("https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + ",".join(ids)
           + f"&cosd={start}")
    last = None
    for attempt in range(4):
        try:
            # FRED's edge tarpits Python's TLS client; curl is reliable locally and on CI.
            raw = subprocess.run(["curl", "-sSf", "--max-time", "90", url],
                                 capture_output=True, text=True, check=True).stdout
            df = pd.read_csv(io.StringIO(raw), na_values=["."])
            df = df.rename(columns={df.columns[0]: "date"})
            df["date"] = pd.to_datetime(df["date"])
            return df.set_index("date").apply(pd.to_numeric, errors="coerce")
        except Exception as e:  # network hiccup: back off and retry
            last = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"FRED download failed for {ids}: {last}")


# --------------------------------------------------------------------------- Nelson-Siegel
def ns_basis(t: np.ndarray, lam: float) -> np.ndarray:
    x = t / lam
    f1 = (1 - np.exp(-x)) / x
    return np.column_stack([np.ones_like(t), f1, f1 - np.exp(-x)])


DL_LAMBDA = 1 / (0.0609 * 12)
LAM_GRID = np.linspace(0.3, 10.0, 98)


def ns_fit(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Fit y(t) = b0 + b1*f1 + b2*f2 by OLS over a grid of decay parameters."""
    best = (None, None, np.inf)
    for lam in LAM_GRID:
        X = ns_basis(t, lam)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((X @ beta - y) ** 2).sum())
        if sse < best[2]:
            best = (beta, lam, sse)
    beta, lam, sse = best
    return beta, lam, math.sqrt(sse / len(t))


def ns_curve(beta, lam, t):
    return ns_basis(np.asarray(t, float), lam) @ beta


# --------------------------------------------------------------------------- bootstrap
SEMI = np.arange(1, 61) / 2.0  # 0.5y ... 30y


def bootstrap(par_pct: np.ndarray) -> np.ndarray:
    """Par yields (%, semiannual coupons) at 0.5y steps -> discount factors."""
    c = par_pct / 100.0
    D = np.zeros_like(c)
    for n in range(len(c)):
        D[n] = (1 - c[n] / 2 * D[:n].sum()) / (1 + c[n] / 2)
    return D


def zero_from_D(D, t):
    return 2 * (D ** (-1 / (2 * t)) - 1) * 100


def fwd(D_by_t: dict, a: float, b: float) -> float:
    """Semiannual-compounded forward rate (%) from a to b years."""
    Da = 1.0 if a == 0 else D_by_t[a]
    return 2 * ((Da / D_by_t[b]) ** (1 / (2 * (b - a))) - 1) * 100


def curve_from_par(par_obs: np.ndarray, t_obs: np.ndarray):
    beta, lam, rmse = ns_fit(t_obs, par_obs)
    par = ns_curve(beta, lam, SEMI)
    D = bootstrap(par)
    return beta, lam, rmse, par, D


# --------------------------------------------------------------------------- probit
def norm_cdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def norm_pdf(x):
    return np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def probit(X: np.ndarray, y: np.ndarray, iters: int = 100):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ b
        P = np.clip(norm_cdf(eta), 1e-10, 1 - 1e-10)
        phi = norm_pdf(eta)
        lam1, lam0 = phi / P, phi / (1 - P)
        g = np.where(y == 1, lam1, -lam0)
        w = np.where(y == 1, lam1 * (lam1 + eta), lam0 * (lam0 - eta))
        grad = X.T @ g
        H = -(X * w[:, None]).T @ X
        step = np.linalg.solve(H, grad)
        b = b - step
        if np.abs(step).max() < 1e-10:
            break
    eta = X @ b
    P = np.clip(norm_cdf(eta), 1e-10, 1 - 1e-10)
    ll = float((y * np.log(P) + (1 - y) * np.log(1 - P)).sum())
    p0 = y.mean()
    ll0 = float(len(y) * (p0 * math.log(p0) + (1 - p0) * math.log(1 - p0)))
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    return b, se, 1 - ll / ll0


# --------------------------------------------------------------------------- bond math
def bond_risk(y_pct: float, T: float, coupon_pct: float | None = None):
    """Price, modified duration, convexity, DV01 per $1mm for a semiannual bullet."""
    y = y_pct / 100
    c = (coupon_pct if coupon_pct is not None else y_pct) / 100
    n = int(round(T * 2))
    t = np.arange(1, n + 1) / 2
    cf = np.full(n, c / 2 * 100.0)
    cf[-1] += 100
    disc = (1 + y / 2) ** (-2 * t)
    P = float((cf * disc).sum())
    macaulay = float((t * cf * disc).sum() / P)
    mod = macaulay / (1 + y / 2)
    conv = float((cf * disc * t * (t + 0.5)).sum() / (P * (1 + y / 2) ** 2))
    dv01 = mod * P / 100 * 1e-4 * 1e6  # $ per bp per $1mm face
    return P, mod, conv, dv01


def r(x, d=3):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), d)


def series(s: pd.Series, d=3):
    s = s.dropna()
    return {"d": [x.strftime("%Y-%m-%d") for x in s.index], "v": [r(v, d) for v in s.values]}


# --------------------------------------------------------------------------- main
def main():
    ids = list(TENORS)
    Y = fred(ids)
    ff = fred(["DFF"])["DFF"]
    rec = fred(["USREC"], "1960-01-01")["USREC"].dropna()

    Y = Y.dropna(how="all")
    asof = Y.dropna(subset=["DGS2", "DGS10"]).index[-1]
    Y = Y.loc[:asof]
    out: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                 "asof": asof.strftime("%Y-%m-%d"),
                 "tenors": [LABELS[i] for i in ids], "tenor_years": [TENORS[i] for i in ids]}

    # ---------------------------------------------------------------- snapshot curves
    def curve_on(days_back: int):
        target = asof - pd.Timedelta(days=days_back)
        row = Y.loc[:target].ffill().iloc[-1]
        return Y.loc[:target].index[-1].strftime("%Y-%m-%d"), [r(row[i], 2) for i in ids]

    snaps = {}
    for k, d in [("Today", 0), ("1 week ago", 7), ("1 month ago", 30), ("1 year ago", 365), ("2 years ago", 730)]:
        dt, vals = curve_on(d)
        snaps[k] = {"date": dt, "y": vals}
    out["snapshots"] = snaps
    latest = Y.ffill().iloc[-1]
    out["changes_bp"] = {
        k: [r((latest[i] - snaps[k]["y"][j]) * 100, 0) if snaps[k]["y"][j] is not None else None
            for j, i in enumerate(ids)]
        for k in ["1 week ago", "1 month ago", "1 year ago"]
    }
    out["fed_funds"] = r(ff.dropna().iloc[-1], 2)

    # ---------------------------------------------------------------- NS fit today + forwards
    t_obs = np.array([TENORS[i] for i in ids])
    mask = latest[ids].notna().values
    beta, lam, rmse, par, D = curve_from_par(latest[ids].values[mask], t_obs[mask])
    Dt = dict(zip(SEMI, D))
    zero = zero_from_D(D, SEMI)
    fwd1y = [fwd(Dt, a, a + 1) for a in range(0, 30)]
    tgrid = np.linspace(1 / 12, 30, 120)
    out["ns"] = {"beta": [r(b, 3) for b in beta], "lambda": r(lam, 2), "rmse_bp": r(rmse * 100, 1),
                 "grid_t": [r(x, 3) for x in tgrid], "grid_y": [r(x, 3) for x in ns_curve(beta, lam, tgrid)]}
    out["term_structure"] = {
        "t": [r(x, 1) for x in SEMI], "par": [r(x, 3) for x in par], "zero": [r(x, 3) for x in zero],
        "fwd_start": list(range(0, 30)), "fwd1y": [r(x, 3) for x in fwd1y],
    }
    key_fwds = {"1y1y": fwd(Dt, 1, 2), "2y1y": fwd(Dt, 2, 3), "5y5y": fwd(Dt, 5, 10), "10y10y": fwd(Dt, 10, 20)}
    out["key_forwards"] = {k: r(v, 2) for k, v in key_fwds.items()}

    # ---------------------------------------------------------------- history: weekly NS factors + forwards
    W = Y[ids].resample("W-FRI").last().dropna(subset=["DGS3MO", "DGS2", "DGS10"])
    rows = []
    for dt, row in W.iterrows():
        m = row.notna().values
        if m.sum() < 6:
            continue
        _, _, rm, _, Dw = curve_from_par(row.values[m], t_obs[m])  # best-fit λ for forwards
        dd = dict(zip(SEMI, Dw))
        # factors use a fixed λ (Diebold-Li 2006: 0.0609/month -> 1.37y) so they are comparable over time
        bf, *_ = np.linalg.lstsq(ns_basis(t_obs[m], DL_LAMBDA), row.values[m], rcond=None)
        rows.append((dt, bf[0], -bf[1], bf[2], fwd(dd, 1, 2), fwd(dd, 5, 10), rm * 100))
    H = pd.DataFrame(rows, columns=["date", "level", "slope", "curv", "f1y1y", "f5y5y", "rmse"]).set_index("date")
    out["ns_history"] = {c: series(H[c], 3) for c in ["level", "slope", "curv"]}
    out["fwd_history"] = {"1y1y": series(H["f1y1y"], 3), "5y5y": series(H["f5y5y"], 3),
                          "ff": series(ff.resample("W-FRI").mean(), 3)}

    # ---------------------------------------------------------------- spreads (daily)
    s2s10 = (Y["DGS10"] - Y["DGS2"]) * 100
    s3m10 = (Y["DGS10"] - Y["DGS3MO"]) * 100
    s5s30 = (Y["DGS30"] - Y["DGS5"]) * 100
    out["spreads"] = {"2s10s": series(s2s10, 1), "3m10y": series(s3m10, 1), "5s30s": series(s5s30, 1)}
    # recession bands
    bands, start = [], None
    for dt, v in rec.items():
        if v == 1 and start is None:
            start = dt
        if v == 0 and start is not None:
            bands.append([start.strftime("%Y-%m-%d"), (dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d")])
            start = None
    if start is not None:
        bands.append([start.strftime("%Y-%m-%d"), rec.index[-1].strftime("%Y-%m-%d")])
    out["recessions"] = [b for b in bands if b[1] >= START]

    # inversion stats
    def inv_stats(s):
        s = s.dropna()
        inv = s < 0
        run = 0
        for v in inv.values[::-1]:
            if v:
                run += 1
            else:
                break
        last_inv = s[inv].index[-1].strftime("%Y-%m-%d") if inv.any() else None
        pct = s.rank(pct=True).iloc[-1] * 100
        return {"latest_bp": r(s.iloc[-1], 1), "inverted_days_running": run, "last_inverted": last_inv,
                "percentile_since_1982": r(pct, 0), "z_5y": r((s.iloc[-1] - s.iloc[-1260:].mean()) / s.iloc[-1260:].std(), 2)}
    out["spread_stats"] = {"2s10s": inv_stats(s2s10), "3m10y": inv_stats(s3m10), "5s30s": inv_stats(s5s30)}

    # ---------------------------------------------------------------- recession probit (NY Fed style)
    sp_m = s3m10.resample("MS").mean() / 100  # percentage points
    rec_m = rec.copy()
    rec_m.index = rec_m.index.to_period("M").to_timestamp()
    target = rec_m.shift(-12)  # recession 12 months ahead
    df = pd.concat([sp_m.rename("x"), target.rename("y")], axis=1, sort=True).dropna()
    X = np.column_stack([np.ones(len(df)), df["x"].values])
    b, se, pr2 = probit(X, df["y"].values.astype(float))
    prob = norm_cdf(b[0] + b[1] * sp_m.dropna().values) * 100
    prob_s = pd.Series(prob, index=sp_m.dropna().index + pd.DateOffset(months=12))  # dated to target month
    out["probit"] = {
        "alpha": r(b[0], 3), "beta": r(b[1], 3), "se_alpha": r(se[0], 3), "se_beta": r(se[1], 3),
        "pseudo_r2": r(pr2, 3), "n": int(len(df)), "sample": f"{df.index[0]:%Y-%m} to {df.index[-1]:%Y-%m}",
        "current_spread_pp": r(sp_m.dropna().iloc[-1], 3), "current_prob": r(prob[-1], 1),
        "prob_month": prob_s.index[-1].strftime("%Y-%m"),
        "history": series(prob_s, 2),
    }

    # ---------------------------------------------------------------- PCA of daily yield changes
    pca_ids = ["DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10", "DGS20", "DGS30"]
    dY = (Y[pca_ids].dropna().diff().dropna() * 100)  # bp
    dY = dY.loc[asof - pd.DateOffset(years=5):]
    C = np.cov(dY.values.T)
    evals, evecs = np.linalg.eigh(C)
    order = evals.argsort()[::-1]
    evals, evecs = evals[order], evecs[:, order]
    for k in range(3):  # sign convention: level up, slope steepens, curvature belly-up
        ref = [evecs[:, 0].sum(), evecs[-1, 1] - evecs[0, 1], evecs[4, 2] - (evecs[0, 2] + evecs[-1, 2]) / 2][k]
        if ref < 0:
            evecs[:, k] *= -1
    loadings = evecs[:, :3] * np.sqrt(evals[:3])  # bp per 1-sigma daily move
    out["pca"] = {"tenors": [LABELS[i] for i in pca_ids], "tenor_years": [TENORS[i] for i in pca_ids],
                  "explained": [r(x, 4) for x in (evals / evals.sum())[:3]],
                  "loadings_bp": [[r(x, 2) for x in loadings[:, k]] for k in range(3)],
                  "window": f"{dY.index[0]:%Y-%m-%d} to {dY.index[-1]:%Y-%m-%d}", "n": int(len(dY))}

    # ---------------------------------------------------------------- risk: duration / DV01 / scenarios
    bonds = {"2Y": ("DGS2", 2), "5Y": ("DGS5", 5), "10Y": ("DGS10", 10), "30Y": ("DGS30", 30)}
    risk = []
    for name, (fid, T) in bonds.items():
        yv = float(latest[fid])
        P, mod, conv, dv01 = bond_risk(yv, T)
        j = pca_ids.index(fid)
        scen = {}
        for k, nm in enumerate(["level", "slope", "curvature"]):
            dy = loadings[j, k] / 1e4  # decimal
            scen[nm] = r((-mod * dy + 0.5 * conv * dy * dy) * 1e6, 0)  # $ per $1mm, 1-sigma daily
        up100 = (-mod * 0.01 + 0.5 * conv * 0.0001) * 1e6
        risk.append({"bond": name, "yield": r(yv, 2), "mod_dur": r(mod, 2), "convexity": r(conv, 1),
                     "dv01_per_mm": r(dv01, 0), "pnl_1sd": scen, "pnl_up100": r(up100, 0),
                     "pnl_dn100": r((mod * 0.01 + 0.5 * conv * 0.0001) * 1e6, 0)})
    out["risk"] = risk

    # DV01-neutral 2s10s steepener: $10k/bp risk on each leg
    P2, m2, _, dv2 = bond_risk(float(latest["DGS2"]), 2)
    P10, m10, _, dv10 = bond_risk(float(latest["DGS10"]), 10)
    target_dv01 = 10_000
    sp1y = s2s10.dropna().loc[asof - pd.DateOffset(years=1):]
    pnl = (sp1y - sp1y.iloc[0]) * target_dv01  # long 2y / short 10y gains when curve steepens
    out["steepener"] = {"notional_2y_mm": r(target_dv01 / dv2, 1), "notional_10y_mm": r(target_dv01 / dv10, 1),
                        "dv01": target_dv01, "pnl": series(pnl, 0), "pnl_total": r(pnl.iloc[-1], 0)}

    # realized rate vol (10y), annualised bp
    d10 = Y["DGS10"].dropna().diff() * 100
    rv = d10.rolling(21).std() * math.sqrt(252)
    rv_recent = rv.loc[asof - pd.DateOffset(years=10):]
    out["realized_vol"] = {"series": series(rv_recent, 1), "latest": r(rv.iloc[-1], 1),
                           "median_10y": r(rv_recent.median(), 1),
                           "pct_10y": r(rv_recent.rank(pct=True).iloc[-1] * 100, 0)}

    # ---------------------------------------------------------------- curve regime (bull/bear steepener/flattener)
    m2y = Y["DGS2"].dropna().resample("ME").last()
    m10y = Y["DGS10"].dropna().resample("ME").last()
    if m2y.index[-1] > asof:  # current partial month -> use latest obs
        m2y.iloc[-1], m10y.iloc[-1] = latest["DGS2"], latest["DGS10"]
    d2, d10m = (m2y.diff() * 100).iloc[-37:], (m10y.diff() * 100).iloc[-37:]

    def regime(a, b):
        steep = (b - a) > 0
        if a * b < 0:  # front and back moved in opposite directions
            return "Steepening twist" if steep else "Flattening twist"
        bull = (a + b) / 2 < 0
        return ("Bull" if bull else "Bear") + (" steepener" if steep else " flattener")
    out["regime_scatter"] = {"d": [x.strftime("%Y-%m") for x in d2.index[1:]],
                             "d2y": [r(x, 1) for x in d2.values[1:]], "d10y": [r(x, 1) for x in d10m.values[1:]],
                             "label": [regime(a, b) for a, b in zip(d2.values[1:], d10m.values[1:])]}
    # trailing 1 month by business days
    # same window as the "vs 1 month ago" snapshot so every number on the page agrees
    a1 = out["changes_bp"]["1 month ago"][ids.index("DGS2")]
    b1 = out["changes_bp"]["1 month ago"][ids.index("DGS10")]
    out["regime_now"] = {"label": regime(a1, b1), "d2y": r(a1, 1), "d10y": r(b1, 1)}

    # ---------------------------------------------------------------- auto commentary
    out["commentary"] = commentary(out)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size/1e3:.0f} kB), as of {out['asof']}")


def ordinal(x: float) -> str:
    n = int(round(x))
    return f"{n}{'th' if 10 < n % 100 < 14 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def commentary(o: dict) -> list[str]:
    s = o["spread_stats"]
    y = dict(zip(o["tenors"], o["snapshots"]["Today"]["y"]))
    c = []
    sh = s["2s10s"]["latest_bp"]
    shape = ("inverted" if sh < 0 else "flat" if sh < 25 else "modestly upward-sloping" if sh < 100 else "steep")
    c.append(f"As of {o['asof']}, the curve is {shape}: 2s10s at {sh:+.0f} bp and 3m10y at "
             f"{s['3m10y']['latest_bp']:+.0f} bp, with the 10-year at {y['10Y']:.2f}% against fed funds of {o['fed_funds']:.2f}%.")
    rn = o["regime_now"]
    c.append(f"Over the past month the 2-year moved {rn['d2y']:+.0f} bp and the 10-year {rn['d10y']:+.0f} bp — "
             f"a {rn['label'].lower()}. "
             + {"Bull steepener": "Front-end rallying faster than the long end usually means the market is pricing more Fed cuts.",
                "Bear steepener": "Long-end yields rising faster than the front points to term premium or supply/inflation concerns rather than policy.",
                "Bull flattener": "A long-end-led rally typically reflects growth worries or a flight to duration.",
                "Bear flattener": "Front-end-led selling usually reflects a more hawkish repricing of the policy path.",
                "Flattening twist": "Front-end yields rose while the long end rallied: the market is leaning hawkish near term but trimming long-run growth/inflation expectations.",
                "Steepening twist": "Front-end yields fell while the long end sold off: easier near-term policy priced alongside a higher term premium."}[rn["label"]])
    kf = o["key_forwards"]
    path = "cuts" if kf["1y1y"] < y["1Y"] - 0.05 else "hikes" if kf["1y1y"] > y["1Y"] + 0.05 else "a roughly flat policy path"
    c.append(f"Bootstrapped forwards put the 1y1y rate at {kf['1y1y']:.2f}% vs. a spot 1-year of {y['1Y']:.2f}%, "
             f"so the curve is pricing {path} over the next year. The 5y5y forward — a read on the long-run neutral rate "
             f"plus term premium — sits at {kf['5y5y']:.2f}%.")
    p = o["probit"]
    c.append(f"A probit model of NBER recessions on the 3m10y spread (estimated {p['sample']}) assigns a "
             f"{p['current_prob']:.0f}% probability that the US is in recession in {p['prob_month']}.")
    rv = o["realized_vol"]
    c.append(f"Realized 10-year rate volatility is {rv['latest']:.0f} bp annualized, the {ordinal(rv['pct_10y'])} percentile "
             f"of the last decade (median {rv['median_10y']:.0f} bp). A $1mm 10-year position carries "
             f"${o['risk'][2]['dv01_per_mm']:,.0f} of DV01.")
    return c


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"build failed: {e}", file=sys.stderr)
        raise
