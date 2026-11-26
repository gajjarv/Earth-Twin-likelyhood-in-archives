"""Count DR25 KOIs around the Sun-twin sample that fall in (or near) the exact-Earth box,
and compute eta_Earth (Bayesian, Poisson likelihood, Jeffreys prior) from
    N_det ~ Poisson( eta * sum_i pdet_i * ptr_i ).
"""
import numpy as np, pandas as pd
from scipy import stats
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
comp = pd.read_parquet(ROOT / "kepler" / "completeness.parquet")
koi = pd.read_parquet(ROOT / "data" / "kepler_dr25_koi.parquet")

k = koi[koi.kepid.isin(comp.kepid)].merge(comp[["kepid", "rad_b", "mass_b", "teff_b", "period_1au", "pcomp"]], on="kepid")
k = k[k.koi_pdisposition != "FALSE POSITIVE"].copy()
# re-derive planet radius with the Gaia (Berger) stellar radius
k["prad_gaia"] = k.koi_ror * k.rad_b * 695700.0 / 6371.0
k["a_au"] = k.mass_b ** (1 / 3) * (k.koi_period / 365.25) ** (2 / 3)
print(f"Candidate/confirmed KOIs around the {len(comp)} Sun twins: {len(k)}")

def box(df, rlo, rhi, alo, ahi):
    return df[(df.prad_gaia >= rlo) & (df.prad_gaia <= rhi) & (df.a_au >= alo) & (df.a_au <= ahi)]

exact = box(k, 0.9, 1.1, 0.9, 1.1)
wide = box(k, 0.5, 1.5, 0.75, 1.5)
print(f"KOIs with 0.9-1.1 Rearth and 0.9-1.1 AU (exact-Earth box): {len(exact)}")
print(f"KOIs with 0.5-1.5 Rearth and 0.75-1.5 AU (for context):    {len(wide)}")
cols = ["kepoi_name", "kepler_name", "koi_disposition", "koi_score", "koi_period", "a_au", "koi_prad", "prad_gaia", "koi_model_snr", "koi_num_transits", "teff_b", "rad_b"]
if len(wide): print(wide[cols].round(3).to_string(index=False))

# nearest KOIs to the Earth point in (log a, log Rp)
k["dist"] = np.hypot(np.log10(k.a_au), np.log10(k.prad_gaia))
print("\nFive KOIs closest to (1 AU, 1 Rearth):")
print(k.nsmallest(5, "dist")[cols + ["dist"]].round(3).to_string(index=False))

N = len(exact)
S = comp.pcomp.sum()
# posterior for eta with Jeffreys prior Gamma(0.5, 0) -> Gamma(N+0.5, rate S)
post = stats.gamma(a=N + 0.5, scale=1.0 / S)
print(f"\nN_det = {N},  effective searched stars S = sum pdet*ptr = {S:.3f}")
print(f"eta_Earth posterior (Jeffreys prior): median = {post.median():.2f}, 68% = [{post.ppf(0.16):.2f}, {post.ppf(0.84):.2f}]")
print(f"95% upper limit on eta_Earth = {post.ppf(0.95):.1f}   (i.e. < {post.ppf(0.95):.0f} Earth twins per Sun twin)")
print("Flat-prior 95% upper limit (N=0): eta < 3.0/S =", round(3.0 / S, 1))
pd.DataFrame([dict(N_det=N, S_eff=S, eta_median=post.median(), eta_p16=post.ppf(.16), eta_p84=post.ppf(.84), eta_95ul=post.ppf(.95))]).to_csv(ROOT / "kepler" / "eta_earth.csv", index=False)
