"""TESS completeness for an exact Earth analog (1 Rearth, 1 AU) around all-sky Sun twins.

Inputs
  data/tic_suntwins.parquet          TIC v8.2 Sun twins (same definition as Kepler sample), Tmag < 13.5
  tess/cdpp_all_sectors.parquet      measured SPOC robust-RMS CDPP per 2-min target per sector (S1-S108)
  tess/cdpp_vs_tmag_median.csv       empirical median CDPP(Tmag) for star-sectors without a 2-min measurement
  tess-point                         which sectors each star fell on, and sector mid-times

Method (per star)
  depth      : b=0 transit depth, quadratic limb darkening in the TESS band
  tdur       : central transit duration for the star's mass/radius at a = 1 AU
  sectors    : all sectors <= LAST_SECTOR in which the star is on silicon
  noise C_i  : measured 12.5-h CDPP in sector i if the star was a 2-min target there,
               else the median 12.5-h CDPP of 2-min targets at the same Tmag
  MES_max    : depth * Nsec / sqrt(sum_i C_i^2)   -- upper bound: a transit in every observed sector
  For stars with MES_max >= 7.1, Monte Carlo over orbital phase: which transits (P = 1-AU period)
  land inside an observed sector (27.4 d, ~92% duty), MES = depth * N / sqrt(sum C_i^2 over hit sectors)
  pdet       : fraction of phases with N >= NTRAN_MIN and MES >= 7.1
  ptr        : R*/a
  pcomp      : pdet * ptr
"""
import numpy as np, pandas as pd, re
from pathlib import Path
from tess_stars2px import tess_stars2px_function_entry

ROOT = Path(__file__).resolve().parents[1]
LAST_SECTOR = 108          # last sector with SPOC products (CDPP tables exist through S108)
SECTOR_LEN = 27.4          # days
SECTOR_DUTY = 0.92
MES_THRESH = 7.1
NPHASE = 4000
RSUN_AU = 6.957e10 / 1.495978707e13
LD_TESS = (0.36, 0.22)     # quadratic LD, Teff~5800 logg 4.4 solar [Fe/H], TESS band (Claret 2017)

def depth_ppm(rp_rearth, rstar, ld=LD_TESS):
    """Central (b=0) transit depth, small-planet limit with quadratic limb darkening:
    depth = k^2 * I(mu=1) / <I>, with I(1)/<I> = 1 / (1 - u1/3 - u2/6)."""
    k = rp_rearth * 6371.0 / (rstar * 695700.0)
    u1, u2 = ld
    return 1e6 * k**2 / (1 - u1 / 3 - u2 / 6)

def sector_midtimes():
    src = open(Path(tess_stars2px_function_entry.__code__.co_filename)).read()
    m = re.search(r"midtimes = np\.array\(\s*\[(.*?)\]", src, re.S)
    return np.array([float(x) for x in re.findall(r"[\d.]+", m.group(1))])

def observed_sectors(ids, ra, dec):
    out = tess_stars2px_function_entry(ids, ra, dec)
    df = pd.DataFrame(dict(ticid=out[0], sector=out[3]))
    return df[(df.sector >= 1) & (df.sector <= LAST_SECTOR)].drop_duplicates()

def phase_mc(period, tdur_d, starts, ends, cdpp, depth, rng, ntran_min):
    t0 = rng.uniform(0, period, NPHASE)
    tmin, tmax = starts.min(), ends.max()
    k = np.arange(int((tmax - tmin) / period) + 2)
    tt = t0[:, None] + tmin + k[None, :] * period
    inside = np.zeros_like(tt, dtype=bool)
    csq = np.zeros_like(tt)
    for s, e, c in zip(starts, ends, cdpp):
        m = (tt - tdur_d / 2 >= s) & (tt + tdur_d / 2 <= e)
        inside |= m
        csq = np.where(m, c**2, csq)
    keep = inside & (rng.uniform(size=tt.shape) < SECTOR_DUTY)
    n = keep.sum(1)
    mes = np.where(n > 0, depth * n / np.sqrt(np.where(keep, csq, 0).sum(1).clip(1e-9)), 0.0)
    det = (n >= ntran_min) & (mes >= MES_THRESH)
    return det.mean(), mes.mean(), (n >= ntran_min).mean(), n.mean()

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    g = pd.read_parquet(ROOT / "data" / "tic_suntwins.parquet")
    g = g[g.disposition.isna() | (g.disposition == "")].reset_index(drop=True)
    g["mass"] = g["mass"].fillna(1.0)
    print("TIC Sun twins (all sky, Tmag<13.5):", len(g))
    mid = sector_midtimes()

    cache = ROOT / "tess" / "sectors_cache.parquet"
    if cache.exists():
        secs = pd.read_parquet(cache)
    else:
        parts = []
        for i in range(0, len(g), 20000):
            c = g.iloc[i:i + 20000]
            parts.append(observed_sectors(c.ticid.values, c.ra.values, c.dec.values)); print("tess-point", i, flush=True)
        secs = pd.concat(parts, ignore_index=True); secs.to_parquet(cache)

    # measured CDPP (12.5 h) per (ticid, sector); fallback: empirical median vs Tmag
    cd = pd.read_parquet(ROOT / "tess" / "cdpp_all_sectors.parquet")[["ticid", "sector", "rrmscdpp12p5"]].dropna()
    rel = pd.read_csv(ROOT / "tess" / "cdpp_vs_tmag_median.csv", index_col=0)["rrmscdpp12p5"].dropna()
    secs = secs.merge(cd, on=["ticid", "sector"], how="left").merge(g[["ticid", "tmag" if "tmag" in g else "Tmag"]].rename(columns={"Tmag": "tmag"}), on="ticid")
    secs["measured"] = secs.rrmscdpp12p5.notna()
    secs["cdpp"] = np.where(secs.measured, secs.rrmscdpp12p5, np.interp(secs.tmag, rel.index.values, rel.values))

    # per-star geometry
    g = g.rename(columns={"Tmag": "tmag"})
    g["period"] = 365.25 / np.sqrt(g["mass"])
    g["a_au"] = g["mass"] ** (1 / 3) * (g.period / 365.25) ** (2 / 3)
    g["tdur_h"] = g.period * 24 / np.pi * g["rad"] * RSUN_AU / g.a_au
    g["depth"] = depth_ppm(1.0, g["rad"].values)
    g["ptr"] = g["rad"] * RSUN_AU / g.a_au

    agg = secs.groupby("ticid").agg(n_sec=("sector", "size"), n_2min=("measured", "sum"),
                                    sumcsq=("cdpp", lambda x: (x**2).sum()), cdpp_med=("cdpp", "median"))
    g = g.merge(agg, on="ticid", how="left")
    g[["n_sec", "n_2min"]] = g[["n_sec", "n_2min"]].fillna(0).astype(int)
    g["mes_max"] = np.where(g.n_sec > 0, g.depth * g.n_sec / np.sqrt(g.sumcsq), 0.0)
    print("observed in >=1 sector:", (g.n_sec > 0).sum(), "  >=2 sectors:", (g.n_sec >= 2).sum(), "  >=13 sectors:", (g.n_sec >= 13).sum())

    cand = g[(g.mes_max >= MES_THRESH) & (g.n_sec >= 2)]
    print(f"stars where even a transit in every sector reaches MES>=7.1: {len(cand)}  -> running phase Monte Carlo")
    bysrc = {k: v for k, v in secs.groupby("ticid")}
    g["pdet2"] = 0.0; g["pdet3"] = 0.0; g["p_n2"] = np.nan; g["p_n3"] = np.nan; g["mes_mean"] = np.nan; g["ntran_mean"] = np.nan
    for idx, r in cand.iterrows():
        s = bysrc[r.ticid].sort_values("sector")
        starts = mid[s.sector.values - 1] - SECTOR_LEN / 2
        ends = starts + SECTOR_LEN
        pd2, mes_m, pn2, nm = phase_mc(r.period, r.tdur_h / 24, starts, ends, s.cdpp.values, r.depth, rng, 2)
        pd3, _, pn3, _ = phase_mc(r.period, r.tdur_h / 24, starts, ends, s.cdpp.values, r.depth, rng, 3)
        g.loc[idx, ["pdet2", "pdet3", "p_n2", "p_n3", "mes_mean", "ntran_mean"]] = [pd2, pd3, pn2, pn3, mes_m, nm]

    # window-function only (no noise) for a random subsample, to report typical P(>=2 transits)
    sub = g[g.n_sec >= 2].sample(min(3000, (g.n_sec >= 2).sum()), random_state=0)
    pn2 = []
    for idx, r in sub.iterrows():
        s = bysrc[r.ticid]
        starts = mid[s.sector.values - 1] - SECTOR_LEN / 2
        _, _, p2, _ = phase_mc(r.period, r.tdur_h / 24, starts, starts + SECTOR_LEN, np.full(len(s), 1.0), 1e9, rng, 2)
        pn2.append(p2)
    g["pcomp2"] = g.pdet2 * g.ptr
    g["pcomp3"] = g.pdet3 * g.ptr
    g.to_parquet(ROOT / "tess" / "completeness.parquet")

    print("\n=== TESS, Sun twins, exact Earth (1 Rearth at 1 AU), Sectors 1-%d ===" % LAST_SECTOR)
    print(f"Sun twins all-sky (Tmag<13.5)                    = {len(g)}")
    print(f"  observed by TESS in >=1 sector                  = {(g.n_sec>0).sum()}")
    print(f"  observed in >=2 sectors                         = {(g.n_sec>=2).sum()}")
    print(f"  with 2-min cadence (measured CDPP) in >=1 sector= {(g.n_2min>0).sum()}")
    print(f"median transit depth [ppm]                        = {g.depth.median():.1f}")
    print(f"median 12.5-h CDPP used [ppm]                     = {g.cdpp_med.median():.1f}")
    print(f"P(>=2 transits land in observed sectors), median over stars with >=2 sectors = {np.median(pn2):.3f}, mean = {np.mean(pn2):.3f}")
    print(f"stars whose best-case MES (transit in every sector) >= 7.1 = {len(cand)}")
    print(f"max best-case MES over any star                   = {g.mes_max.max():.2f}")
    print(f"stars with pdet(>=2 tr, MES>=7.1) > 0             = {(g.pdet2>0).sum()}")
    print(f"stars with pdet(>=3 tr, MES>=7.1) > 0             = {(g.pdet3>0).sum()}")
    print(f"sum pdet2                                         = {g.pdet2.sum():.3f}")
    print(f"sum pcomp2 = sum pdet2*ptr (effective N stars)    = {g.pcomp2.sum():.5f}")
    print(f"sum pcomp3                                        = {g.pcomp3.sum():.5f}")
