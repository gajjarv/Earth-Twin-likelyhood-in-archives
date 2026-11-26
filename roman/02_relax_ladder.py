"""Roman GBTDS sensitivity for the relaxed ladder, using the Penny+2019 (a, M) grid rescaled to
the 2025 design. Planet boxes are in (radius, insolation) for the transit surveys; for Roman they
are mapped to (mass, semi-major axis):
   mass from radius via the Chen & Kipping 2017 rocky relation  M = R^3.7  (R<1.23) / Otegi+2020 for larger
   semi-major axis from insolation via a = sqrt(L/S) with L the host luminosity.
Host classes use the lens-mass fraction (rate-weighted IMF) and the inner-ring efficiency factor
(1 AU in units of R_E, scaled from the grid itself).
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator
HERE = Path(__file__).resolve().parent

g = np.loadtxt(HERE / "penny2019/all.magrid.NRO.layout_7f_3_covfac.52.filled")
loga = np.unique(g[:, 0]); logm = np.unique(g[:, 1])
z = np.full((len(logm), len(loga)), np.nan)
for la, lm, v in g: z[np.searchsorted(logm, lm), np.searchsorted(loga, la)] = v
z[z <= -9] = -3
sens = RegularGridInterpolator((logm, loga), z, bounds_error=False, fill_value=-3)
RESCALE = 142.2 / 180.192
def S(a, m): return 10 ** sens(np.c_[np.log10(m), np.log10(a)]) * RESCALE

def r_to_m(r):
    return np.where(r < 1.23, r**3.7, 1.23**3.7 * (r / 1.23) ** (1 / 0.59))   # Otegi+2020 volatile branch above

# host classes: (Teff range -> mass range, luminosity), fraction of lens events, RE at D_L=6 kpc
STARS = {"S0 Sun twin": (0.90, 1.10, 1.0), "S1 G dwarf": (0.80, 1.15, 0.9), "S2 GK dwarf": (0.65, 1.20, 0.6), "S3 FGK dwarf": (0.55, 1.40, 0.7)}
def imf(m): return np.where(m < 0.5, m ** -1.3, 0.5 ** 1.0 * m ** -2.3)
mm = np.linspace(0.08, 1.40, 40000); w = imf(mm) * mm ** 0.5
def frac(m0, m1): return np.trapz(w[(mm >= m0) & (mm <= m1)], mm[(mm >= m0) & (mm <= m1)]) / np.trapz(w, mm)
def RE(M): return 3.50 * np.sqrt(M)       # AU, D_L=6, D_S=8 kpc
PLANETS = {"P0 exact Earth": (1.0, 1.0, None, None), "P1 0.9-1.1 Re, cons. HZ": (0.9, 1.1, 0.36, 1.11),
           "P2 0.5-1.5 Re, cons. HZ": (0.5, 1.5, 0.36, 1.11), "P3 0.5-2.0 Re, opt. HZ": (0.5, 2.0, 0.25, 1.50)}
rows = []
for sk, (m0, m1, L) in STARS.items():
    f = frac(m0, m1); Mh = 0.5 * (m0 + m1)
    # population-average lens is ~0.5 Msun: efficiency at fixed physical a scales with s=a/RE and q=m/M
    for pk, (rlo, rhi, slo, shi) in PLANETS.items():
        if slo is None: rp = np.array([1.0]); a = np.array([1.0])
        else:
            rp = np.logspace(np.log10(rlo), np.log10(rhi), 7); a = np.sqrt(L / np.logspace(np.log10(shi), np.log10(slo), 7))
        R, A = np.meshgrid(rp, a, indexing="ij"); M = r_to_m(R)
        S_any = S(A.ravel(), M.ravel()).mean()
        # host-specific: equivalent separation for the grid's ~0.5 Msun average lens, and q scaling
        a_eq = A.ravel() * RE(0.5) / RE(Mh); q_fac = (0.5 / Mh) ** 0.7
        S_host = (S(a_eq, M.ravel()) * q_fac).mean() * f
        rows.append(dict(star=sk, planet=pk, lens_fraction=f, S_any_host=S_any, S_host=S_host,
                         N_if_eta_0p1=0.1 * S_host, N_if_eta_0p5=0.5 * S_host, N_if_eta_1=S_host))
res = pd.DataFrame(rows); res.to_csv(HERE / "ladder_results.csv", index=False)
pd.set_option("display.width", 200); print(res.round(3).to_string(index=False))
