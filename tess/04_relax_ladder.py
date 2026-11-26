"""TESS completeness for the relaxed star / planet ladder (same definitions as kepler/04_relax_ladder.py).

Stars: TIC v8.2 dwarfs (logg >= 4.0), Tmag < 11.5, all sky; sectors 1-108 via tess-point.
Noise: measured SPOC 12.5-h (or duration-matched) CDPP per sector where the star was a 2-min target,
       otherwise the empirical median CDPP(Tmag, duration) over all 2-min targets.
Planet boxes averaged uniformly in log Rp and log P. Detection: MES >= 7.1 with >= 2 transits (SPOC)
inside observed sectors, estimated by Monte Carlo over orbital phase.
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "tess"))
import importlib; T = importlib.import_module("02_completeness")

STARS = {"S0 Sun twin": (5622, 5922, 0.90, 1.10), "S1 G dwarf": (5300, 6000, 0.80, 1.25),
         "S2 GK dwarf": (4800, 6300, 0.50, 1.50), "S3 FGK dwarf": (4000, 7000, 0.50, 2.00)}
PLANETS = {"P0 exact Earth": (1.0, 1.0, None, None), "P1 0.9-1.1 Re, cons. HZ": (0.9, 1.1, 0.36, 1.11),
           "P2 0.5-1.5 Re, cons. HZ": (0.5, 1.5, 0.36, 1.11), "P3 0.5-2.0 Re, opt. HZ": (0.5, 2.0, 0.25, 1.50)}
NR, NP, NPHASE = 4, 5, 1000
DURCOLS = ["rrmscdpp00p5", "rrmscdpp01p0", "rrmscdpp01p5", "rrmscdpp02p0", "rrmscdpp02p5", "rrmscdpp03p0", "rrmscdpp03p5",
           "rrmscdpp04p5", "rrmscdpp05p0", "rrmscdpp06p0", "rrmscdpp07p5", "rrmscdpp09p0", "rrmscdpp10p5", "rrmscdpp12p5", "rrmscdpp15p0"]
DURS = np.array([0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4.5, 5, 6, 7.5, 9, 10.5, 12.5, 15])

def ld_for(teff):
    # quadratic LD in TESS band, rough Claret 2017 trend for dwarfs
    u1 = np.interp(teff, [4000, 5000, 5800, 6500, 7000], [0.55, 0.45, 0.36, 0.30, 0.26])
    u2 = np.interp(teff, [4000, 5000, 5800, 6500, 7000], [0.15, 0.20, 0.22, 0.24, 0.25])
    return u1, u2

def phase_mc_grid(periods, tdur_d, starts, ends, cdpp_tab, depths, rng):
    """pdet[nrp, nper] for >=2 transits & MES>=7.1. cdpp_tab[nsec, nper] = sector noise at each period's duration.
    Vectorised: for each period, find which sector (if any) each candidate transit falls in."""
    out = np.zeros((len(depths), len(periods)))
    tmin, tmax = starts.min(), ends.max()
    order = np.argsort(starts); st, en = starts[order], ends[order]
    for j, P in enumerate(periods):
        t0 = rng.uniform(0, P, NPHASE)
        k = np.arange(int((tmax - tmin) / P) + 2)
        tt = (t0[:, None] + tmin + k[None, :] * P).ravel()
        idx = np.searchsorted(st, tt - tdur_d[j] / 2, side="right") - 1      # candidate sector
        ok = (idx >= 0)
        idx_c = np.clip(idx, 0, len(st) - 1)
        inside = ok & (tt + tdur_d[j] / 2 <= en[idx_c]) & (tt - tdur_d[j] / 2 >= st[idx_c])
        inside &= rng.uniform(size=tt.shape) < T.SECTOR_DUTY
        csq = np.where(inside, cdpp_tab[order][idx_c, j] ** 2, 0.0).reshape(NPHASE, -1)
        n = inside.reshape(NPHASE, -1).sum(1); ssum = np.sqrt(csq.sum(1).clip(1e-9))
        mes = depths[:, None] * n[None, :] / ssum[None, :]
        out[:, j] = ((n >= 2)[None, :] & (mes >= T.MES_THRESH)).mean(1)
    return out

if __name__ == "__main__":
    rng = np.random.default_rng(2)
    g = pd.read_parquet(ROOT / "data/tic_ladder.parquet").rename(columns={"Tmag": "tmag"})
    g["lum"] = pd.to_numeric(g["lum"], errors="coerce")
    g["mass"] = g["mass"].fillna(g["rad"]); g["lum"] = g["lum"].fillna(g["rad"]**2 * (g.Teff / 5772) ** 4)
    print("TIC dwarfs Tmag<11.5 (FGK box):", len(g))
    mid = T.sector_midtimes()
    cache = ROOT / "tess/sectors_cache_ladder.parquet"
    if cache.exists(): secs = pd.read_parquet(cache)
    else:
        parts = [T.observed_sectors(g.ticid.values[i:i+20000], g.ra.values[i:i+20000], g.dec.values[i:i+20000]) for i in range(0, len(g), 20000)]
        secs = pd.concat(parts, ignore_index=True); secs.to_parquet(cache)
    cd = pd.read_parquet(ROOT / "tess/cdpp_all_sectors.parquet")
    rel = pd.read_csv(ROOT / "tess/cdpp_vs_tmag_median.csv", index_col=0)
    secs = secs.merge(cd[["ticid", "sector"] + DURCOLS], on=["ticid", "sector"], how="left").merge(g[["ticid", "tmag"]], on="ticid")
    # fill missing with empirical median at that Tmag, for each duration
    for c in DURCOLS:
        r = rel[c].dropna(); fill = np.interp(secs.tmag, r.index.values, r.values)
        secs[c] = secs[c].fillna(pd.Series(fill, index=secs.index))
    secs["measured"] = secs.rrmscdpp12p5.notna()
    secs = secs.sort_values(["ticid", "sector"]).reset_index(drop=True)
    sec_arr = secs.sector.values; cd_arr = secs[DURCOLS].values.astype(float); tic_arr = secs.ticid.values
    bounds = {t: (lo, hi) for t, lo, hi in zip(*np.unique(tic_arr, return_index=True), np.r_[np.unique(tic_arr, return_index=True)[1][1:], len(tic_arr)])}

    # quick screen: best-case MES for a 2 Re planet at 1 yr (max depth in P3) in every sector
    agg = secs.groupby("ticid").agg(n_sec=("sector", "size"), sumcsq=("rrmscdpp12p5", lambda x: (x**2).sum()))
    g = g.merge(agg, on="ticid", how="left"); g[["n_sec"]] = g[["n_sec"]].fillna(0).astype(int)
    u = np.array([ld_for(t) for t in g.Teff]); dep_max = 1e6 * (2.0 * 6371 / (g["rad"].values * 695700))**2 / (1 - u[:, 0] / 3 - u[:, 1] / 6)
    g["mes_screen"] = np.where(g.n_sec > 0, dep_max * g.n_sec / np.sqrt(g.sumcsq), 0)
    cand = g[(g.mes_screen >= T.MES_THRESH) & (g.n_sec >= 2)].reset_index(drop=True)
    print("stars passing the best-case screen (2 Re, transit in every sector):", len(cand), flush=True)

    RSUN_AU = T.RSUN_AU
    pd_ = {pk: np.zeros(len(cand)) for pk in PLANETS}; pc_ = {pk: np.zeros(len(cand)) for pk in PLANETS}
    C = cand[["ticid", "Teff", "rad", "mass", "lum", "n_sec", "sumcsq"]].to_numpy()
    for i in range(len(cand)):
        ticid, teff, rad, mass, lum, n_sec, sumcsq = C[i]
        lo, hi = bounds[int(ticid)]
        starts = mid[sec_arr[lo:hi] - 1] - T.SECTOR_LEN / 2; ends = starts + T.SECTOR_LEN
        cdrows = cd_arr[lo:hi]
        u1, u2 = ld_for(teff)
        for pk, (rlo, rhi, slo, shi) in PLANETS.items():
            dmax = 1e6 * (rhi * 6371 / (rad * 695700))**2 / (1 - u1 / 3 - u2 / 6)
            if dmax * n_sec / np.sqrt(sumcsq) < T.MES_THRESH:
                continue
            if slo is None: rp = np.array([1.0]); per = np.array([365.25 / np.sqrt(mass)])
            else:
                rp = np.logspace(np.log10(rlo), np.log10(rhi), NR)
                a = np.sqrt(lum / np.array([shi, slo])); P = 365.25 * np.sqrt(a**3 / mass); per = np.logspace(np.log10(P[0]), np.log10(P[1]), NP)
            a_au = mass ** (1 / 3) * (per / 365.25) ** (2 / 3)
            tdur_h = per * 24 / np.pi * rad * RSUN_AU / a_au
            depths = 1e6 * (rp * 6371 / (rad * 695700))**2 / (1 - u1 / 3 - u2 / 6)
            tcl = np.clip(tdur_h, 0.5, 15)
            cdpp_tab = np.array([np.interp(tcl, DURS, row) for row in cdrows])
            ptr = rad * RSUN_AU / a_au
            pdet = phase_mc_grid(per, tdur_h / 24, starts, ends, cdpp_tab, depths, rng)
            pd_[pk][i] = pdet.mean(); pc_[pk][i] = (pdet * ptr[None, :]).mean()
        if i % 5000 == 0: print(i, len(cand), flush=True)
    cand = cand.assign(**{f"pdet_{k[:2]}": v for k, v in pd_.items()}, **{f"pcomp_{k[:2]}": v for k, v in pc_.items()})
    cand.to_parquet(ROOT / "tess/ladder_perstar.parquet")

    toi = pd.read_parquet(ROOT / "data/tess_toi.parquet"); toi = toi[~toi.tfopwg_disp.isin(["FP", "FA"])]
    toi = toi.merge(g[["ticid", "mass", "lum", "Teff", "rad"]], left_on="tid", right_on="ticid")
    toi["a_au"] = toi["mass"] ** (1 / 3) * (toi.pl_orbper / 365.25) ** (2 / 3); toi["insol"] = toi.lum / toi.a_au**2
    rows = []
    for sk, (t0, t1, r0, r1) in STARS.items():
        ms_all = g.Teff.between(t0, t1) & g["rad"].between(r0, r1)
        ms = cand.Teff.between(t0, t1) & cand["rad"].between(r0, r1)
        ts = toi[toi.Teff.between(t0, t1) & toi["rad"].between(r0, r1)]
        for pk, (rlo, rhi, slo, shi) in PLANETS.items():
            S = cand.loc[ms, f"pcomp_{pk[:2]}"].sum(); SD = cand.loc[ms, f"pdet_{pk[:2]}"].sum()
            if slo is None: inbox = ts[ts.pl_rade.between(0.9, 1.1) & ts.a_au.between(0.9, 1.1)]
            else: inbox = ts[ts.pl_rade.between(rlo, rhi) & ts.insol.between(slo, shi)]
            N = len(inbox); post = stats.gamma(a=N + 0.5, scale=1 / max(S, 1e-12))
            rows.append(dict(star=sk, planet=pk, n_stars=int(ms_all.sum()), n_observed=int((g.n_sec[ms_all] > 0).sum()),
                             n_screened=int(ms.sum()), sum_pdet=SD, S_eff=S, N_det=N, eta_med=post.median(), eta_95ul=post.ppf(.95),
                             names=";".join(inbox.toi.astype(str).tolist()[:10])))
    res = pd.DataFrame(rows); res.to_csv(ROOT / "tess/ladder_results.csv", index=False)
    pd.set_option("display.width", 250); print(res.drop(columns="names").round(4).to_string(index=False))
