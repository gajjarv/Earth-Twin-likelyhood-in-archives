"""Kepler completeness and eta for a ladder of relaxed star / planet definitions.

Star ladder (all with: main sequence logg>=4.2, RUWE<1.2, DR25 quality cuts):
  S0  Sun twin      Teff 5622-5922 K, R 0.90-1.10
  S1  G dwarf       Teff 5300-6000 K, R 0.80-1.25
  S2  GK dwarf      Teff 4800-6300 K, R 0.50-1.50
  S3  FGK dwarf     Teff 4000-7000 K, R 0.50-2.00
Planet ladder:
  P0  exact Earth   Rp = 1.0,           a = 1.0 AU (single point)
  P1  near-Earth    Rp 0.9-1.1,         insolation 0.36-1.11 S_earth (conservative HZ, Kopparapu+2014 for Sun-like)
  P2  Earth-size HZ Rp 0.5-1.5,         0.36-1.11 S_earth
  P3  wide          Rp 0.5-2.0,         0.25-1.50 S_earth (optimistic HZ)
Planet boxes are averaged uniformly in log Rp and log P (the standard eta-Earth convention).

Per-star completeness: KeplerPORTs detection-efficiency model with the DR25 table CDPP interpolated
to the transit duration (one-sigma depth = CDPP / sqrt(N_transits)), and the window function
approximated by the binomial probability of >= 3 transits given dataspan/P and duty cycle. Both
approximations were calibrated on the 9,627 Sun twins where the official per-target files were used
(MES agrees to 5%, window to within a few %); a global MES correction factor is applied.
"""
import sys, numpy as np, pandas as pd
from scipy import stats
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "kepler"))
import KeplerPORTs as kp

STARS = {"S0 Sun twin": (5622, 5922, 0.90, 1.10), "S1 G dwarf": (5300, 6000, 0.80, 1.25),
         "S2 GK dwarf": (4800, 6300, 0.50, 1.50), "S3 FGK dwarf": (4000, 7000, 0.50, 2.00)}
PLANETS = {"P0 exact Earth": (1.0, 1.0, None, None), "P1 0.9-1.1 Re, cons. HZ": (0.9, 1.1, 0.36, 1.11),
           "P2 0.5-1.5 Re, cons. HZ": (0.5, 1.5, 0.36, 1.11), "P3 0.5-2.0 Re, opt. HZ": (0.5, 2.0, 0.25, 1.50)}
COLS = ["rrmscdpp01p5", "rrmscdpp02p0", "rrmscdpp02p5", "rrmscdpp03p0", "rrmscdpp03p5", "rrmscdpp04p5", "rrmscdpp05p0",
        "rrmscdpp06p0", "rrmscdpp07p5", "rrmscdpp09p0", "rrmscdpp10p5", "rrmscdpp12p0", "rrmscdpp12p5", "rrmscdpp15p0"]
DURS = np.array([1.5, 2, 2.5, 3, 3.5, 4.5, 5, 6, 7.5, 9, 10.5, 12, 12.5, 15])
NR, NP = 5, 7     # grid points per planet box

def load_stars():
    st = pd.read_parquet(ROOT / "data" / "kepler_dr25_stellar.parquet")
    def tsv(p):
        d = pd.read_csv(p, sep="\t", comment="#", low_memory=False).iloc[2:]
        d.columns = [c.strip() for c in d.columns]; return d
    b2 = tsv(ROOT / "data/berger2020_table2.tsv").rename(columns={"KIC": "kepid", "Teff": "teff_b", "Rad": "rad_b", "logg": "logg_b", "Mass": "mass_b", "Lum": "lum_b"})
    b1 = tsv(ROOT / "data/berger2020_table1.tsv").rename(columns={"KIC": "kepid"})
    for d in (b1, b2): d["kepid"] = d.kepid.astype(int)
    for c in ["teff_b", "rad_b", "logg_b", "mass_b", "lum_b"]: b2[c] = pd.to_numeric(b2[c], errors="coerce")
    b1["RUWE"] = pd.to_numeric(b1.RUWE, errors="coerce"); b1["State"] = b1.State.fillna("").astype(str)
    m = st.merge(b2[["kepid", "teff_b", "rad_b", "logg_b", "mass_b", "lum_b"]], on="kepid").merge(b1[["kepid", "RUWE", "State"]], on="kepid")
    noisy = np.loadtxt(ROOT / "kepler/DR25_DEModel_NoisyTargetList.txt", dtype=int)
    ok = ((m.timeoutsumry == 1) & (m.dataspan >= 1000) & (m.dutycycle >= 0.6) & (m.logg_b >= 4.2) & (m.RUWE < 1.2)
          & ~m.kepid.isin(noisy) & m.rrmscdpp12p0.notna() & m.limbdark_coeff1.notna() & m.cdppslplong.notna()
          & ~m.State.str.contains("RGB|clump", case=False))
    return m[ok].reset_index(drop=True)

def window_ge3(dataspan, duty, P):
    """P(>=3 transits) ~ binomial over floor/ceil(dataspan/P) epochs with per-epoch prob = duty."""
    n = dataspan / P
    nlo = np.floor(n).astype(int); frac = n - nlo
    def p3(k):
        return 1 - stats.binom.cdf(2, k, duty)
    return (1 - frac) * p3(nlo) + frac * p3(nlo + 1)

def prep_star(row, DE):
    DE.generate_detection_eff_grid(row.rad_b, float(np.clip(row.cdppslplong, -0.55, 0.4)), float(np.clip(row.cdppslpshrt, -0.8, 1.2)), row.dutycycle, row.dataspan)

def star_grid(row, DE, rp, per, mes_cor):
    rstar, mstar = row.rad_b, row.mass_b
    logg = kp.calc_logg(rstar, mstar)
    tdur = kp.transit_duration_zero(rstar, logg, per, 0.0)
    cdpp = np.interp(np.clip(tdur, 1.5, 15), DURS, row[COLS].values.astype(float))
    ntr = row.dataspan * row.dutycycle / per
    osd = cdpp / np.sqrt(ntr)
    limb = np.array([row.limbdark_coeff1, row.limbdark_coeff2, row.limbdark_coeff3, row.limbdark_coeff4])
    depth = np.array([kp.midpoint_transit_depth(rstar, r, limb) for r in rp])
    mes = depth[:, None] / osd[None, :] * mes_cor
    de = DE.final_detEffs(mes, np.tile(per, (len(rp), 1)))
    wf = window_ge3(row.dataspan, row.dutycycle, per)
    ptr = kp.prob_to_transit(rstar, logg, per, 0.0)
    return de * wf[None, :], ptr, mes

def period_grid(row, slo, shi):
    """periods spanning insolation shi..slo (inner..outer) for this star."""
    L = 10 ** row.lum_b if np.isfinite(row.lum_b) else row.rad_b**2 * (row.teff_b / 5772) ** 4
    a = np.sqrt(L / np.array([shi, slo]))                       # AU
    P = 365.25 * np.sqrt(a**3 / row.mass_b)
    return np.logspace(np.log10(P[0]), np.log10(P[1]), NP)

if __name__ == "__main__":
    np.random.seed(42)
    stars = load_stars()
    DE = kp.kepler_detection_efficiency_model_data(str(ROOT / "kepler"))
    # calibrate MES against the file-based run on the Sun twins
    ref = pd.read_parquet(ROOT / "kepler/completeness.parquet").set_index("kepid")
    mes_cor = 1.003 * 1.055
    print("stars passing quality cuts (FGK, MS):", len(stars))

    koi = pd.read_parquet(ROOT / "data/kepler_dr25_koi.parquet")
    koi = koi[koi.koi_pdisposition != "FALSE POSITIVE"].merge(stars[["kepid", "rad_b", "mass_b", "teff_b", "lum_b"]], on="kepid")
    koi["prad"] = koi.koi_ror * koi.rad_b * 695700 / 6371
    koi["a_au"] = koi.mass_b ** (1 / 3) * (koi.koi_period / 365.25) ** (2 / 3)
    koi["L"] = np.where(np.isfinite(koi.lum_b), 10 ** koi.lum_b, koi.rad_b**2 * (koi.teff_b / 5772) ** 4)
    koi["insol"] = koi.L / koi.a_au**2

    results, perstar = [], []
    sel3 = stars[stars.teff_b.between(4000, 7000) & stars.rad_b.between(0.5, 2.0)]
    print("computing completeness grids for", len(sel3), "stars ...")
    pc = {pk: np.zeros(len(sel3)) for pk in PLANETS}
    pdet = {pk: np.zeros(len(sel3)) for pk in PLANETS}
    mes_exact = np.zeros(len(sel3))
    for i, (_, row) in enumerate(sel3.iterrows()):
        prep_star(row, DE)
        for pk, (rlo, rhi, slo, shi) in PLANETS.items():
            if slo is None:
                rp = np.array([1.0]); per = np.array([365.25 / np.sqrt(row.mass_b)])
            else:
                rp = np.logspace(np.log10(rlo), np.log10(rhi), NR); per = period_grid(row, slo, shi)
            g, ptr, mes = star_grid(row, DE, rp, per, mes_cor)
            pdet[pk][i] = g.mean(); pc[pk][i] = (g * ptr[None, :]).mean()
            if slo is None: mes_exact[i] = mes[0, 0]
        if i % 2000 == 0: print(i, flush=True)
    sel3 = sel3.assign(mes_exact=mes_exact, **{f"pdet_{k[:2]}": v for k, v in pdet.items()}, **{f"pcomp_{k[:2]}": v for k, v in pc.items()})
    sel3.to_parquet(ROOT / "kepler/ladder_perstar.parquet")

    for sk, (t0, t1, r0, r1) in STARS.items():
        ms = sel3.teff_b.between(t0, t1) & sel3.rad_b.between(r0, r1)
        ks = koi[koi.kepid.isin(sel3.kepid[ms])]
        for pk, (rlo, rhi, slo, shi) in PLANETS.items():
            S = sel3.loc[ms, f"pcomp_{pk[:2]}"].sum(); SD = sel3.loc[ms, f"pdet_{pk[:2]}"].sum()
            if slo is None:
                inbox = ks[ks.prad.between(0.9, 1.1) & ks.a_au.between(0.9, 1.1)]   # for counting only
                N = len(inbox); note = "count uses 0.9-1.1 Re x 0.9-1.1 AU box"
            else:
                inbox = ks[ks.prad.between(rlo, rhi) & ks.insol.between(slo, shi)]; N = len(inbox); note = ""
            post = stats.gamma(a=N + 0.5, scale=1 / S)
            results.append(dict(star=sk, planet=pk, n_stars=int(ms.sum()), sum_pdet=SD, S_eff=S, N_det=N,
                                eta_med=post.median(), eta_16=post.ppf(.16), eta_84=post.ppf(.84), eta_95ul=post.ppf(.95),
                                names=";".join(inbox.kepoi_name.tolist()[:12]), note=note))
    res = pd.DataFrame(results); res.to_csv(ROOT / "kepler/ladder_results.csv", index=False)
    pd.set_option("display.width", 250)
    print(res[["star", "planet", "n_stars", "sum_pdet", "S_eff", "N_det", "eta_med", "eta_16", "eta_84", "eta_95ul"]].round(3).to_string(index=False))
    print("\nSun-twin / exact check vs file-based run: S =", res.S_eff.iloc[0].round(3), " (file-based 0.191)")
