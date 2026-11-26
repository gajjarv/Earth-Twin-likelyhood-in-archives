"""Roman Galactic Bulge Time Domain Survey (GBTDS): expected detections of an exact Earth
analog (1 Mearth at 1 AU) and the fraction around Sun-twin hosts.

Inputs
  penny2019/all.magrid.NRO.layout_7f_3_covfac.52.filled
      Penny et al. 2019 (ApJS 241, 3) Figure 9 grid: log10(number of planet detections over the
      full survey if every star has one planet at (log a, log M)), Cycle 7 design, 432 d.
  Official nominal-GBTDS yields (roman.ipac.caltech.edu/page/gbtds, ROTAC 2025):
      1 Mearth bound planets, fiducial mass function (2 per dex^2, log-uniform in a): 142.2
      Penny+2019 Cycle-7 equivalent: 180.2  -> rescale factor 142.2/180.2 for the current design.

Method
  S(a, M) = detections per unit occurrence (planets per star at that point) = 10^grid.
  Interpolate to (1 AU, 1 Mearth).  Expected detections = eta * S(1 AU, 1 Me) where eta is the
  number of such planets per star, averaged over the *lens* population (all stellar masses).
  Host-mass fraction: microlensing lens population (Besancon/Koshimoto models) -> fraction of
  lenses that are Sun twins; an Earth at 1 AU around a Sun twin has projected separation
  s = 1 AU / R_E with R_E ~ 2.5-3.5 AU for a solar-mass lens, i.e. s ~ 0.3-0.4, inside the
  Einstein ring where the detection efficiency is far lower than at s ~ 1.
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
g = np.loadtxt(HERE / "penny2019" / "all.magrid.NRO.layout_7f_3_covfac.52.filled")
loga = np.unique(g[:, 0]); logm = np.unique(g[:, 1])
z = np.full((len(logm), len(loga)), np.nan)
for la, lm, v in g:
    z[np.searchsorted(logm, lm), np.searchsorted(loga, la)] = v
z[z <= -9] = np.nan                                     # -10 = no detections in the simulation
sens = RegularGridInterpolator((logm, loga), z, bounds_error=False, fill_value=np.nan)

def S(a_au, m_earth):
    return 10 ** float(sens([np.log10(m_earth), np.log10(a_au)]))

RESCALE = 142.2 / 180.192          # ROTAC-2025 nominal GBTDS / Penny+2019 Cycle-7 at 1 Mearth
print("=== Roman GBTDS sensitivity to an exact Earth analog (Penny+2019 grid, rescaled to 2025 design) ===")
print(f"rescale factor (current design / Cycle 7) = {RESCALE:.3f}")
rows = []
for a in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]:
    for m in [0.5, 1.0, 2.0]:
        s = S(a, m)
        rows.append(dict(a_au=a, m_earth=m, det_per_unit_occ_cycle7=s, det_per_unit_occ_2025=s * RESCALE))
tab = pd.DataFrame(rows)
print("\nDetections per survey if every lens star had one such planet (all host masses):")
print(tab.pivot(index="a_au", columns="m_earth", values="det_per_unit_occ_2025").round(2).to_string())

S1 = S(1.0, 1.0) * RESCALE
print(f"\nS(1 AU, 1 Mearth) = {S1:.2f} detections per unit occurrence (any host)")

# --- host-star composition of the microlensing lens population --------------------------------
# Lens mass function for bulge-direction microlensing (Koshimoto+2021 / Penny+2019 Besancon):
# event-rate-weighted lens mass distribution; the fraction of events with lens mass 0.9-1.1 Msun
# and the lens on the main sequence is small. We bracket it:
#   Penny+2019 Fig. (lens mass distribution of detected planets) peaks at ~0.3-0.5 Msun.
#   Rate-weighted (weight ~ M^0.5 for event rate) Kroupa/Sumi IMF, 0.08-1.1 Msun MS lenses:
def imf(m):
    return np.where(m < 0.5, m ** -1.3, 0.5 ** (-1.3 + 2.3) * m ** -2.3)
m = np.linspace(0.08, 1.10, 20000)                        # bulge MS turnoff ~1.0-1.1 Msun (old pop)
w = imf(m) * m ** 0.5                                     # event rate weight ~ sqrt(M)
f_suntwin_lens = np.trapz(w[(m >= 0.9) & (m <= 1.1)], m[(m >= 0.9) & (m <= 1.1)]) / np.trapz(w, m)
print(f"\nfraction of microlensing events with a 0.9-1.1 Msun main-sequence lens ~ {f_suntwin_lens:.3f}")
print("  (rate-weighted Kroupa IMF, MS lenses 0.08-1.1 Msun; brown dwarfs and remnants excluded, so this is an upper-ish estimate)")

# detection efficiency for 1 Mearth at 1 AU around a 1 Msun lens vs the population average:
# Einstein radius R_E = sqrt(4 G M D_L (1 - D_L/D_S) / c^2); for D_L=6 kpc, D_S=8 kpc, M=1 Msun: ~3.5 AU
def r_einstein_au(M, DL=6.0, DS=8.0):
    kpc = 3.0857e16 * 1e3; G = 6.674e-11; c = 2.998e8; Msun = 1.989e30; AU = 1.496e11
    return np.sqrt(4 * G * M * Msun * DL * kpc * (1 - DL / DS) / c**2) / AU
RE1 = r_einstein_au(1.0); RE05 = r_einstein_au(0.5)
print(f"Einstein radius (D_L=6 kpc, D_S=8 kpc): 1.0 Msun -> {RE1:.2f} AU ; 0.5 Msun -> {RE05:.2f} AU")
print(f"1 AU around a Sun twin is s = a/R_E = {1/RE1:.2f} (deep inside the ring); around 0.5 Msun s = {1/RE05:.2f}")
# Use the grid itself as the efficiency-vs-separation proxy: a Sun-twin lens at a=1 AU behaves like the
# population-average lens at a = R_E(0.5)/R_E(1) * 1 AU in units of s; same mass ratio also matters.
# q = 3e-6 for 1 Mearth / 1 Msun vs 6e-6 for 0.5 Msun: efficiency roughly ∝ q^~0.5-1 at fixed s.
a_equiv = 1.0 * RE05 / RE1
S_sun_rel = S(a_equiv, 1.0) / S(1.0, 1.0) * (0.5) ** 0.7   # q-scaling exponent ~0.7 (Penny+2019 Fig. 9 slope)
print(f"relative per-event efficiency, Sun-twin host vs population average, Earth at 1 AU ~ {S_sun_rel:.2f}")
S_suntwin = S1 * f_suntwin_lens * S_sun_rel
print(f"\nS_suntwin(1 AU, 1 Mearth) ~ {S_suntwin:.3f} detections per unit occurrence around Sun twins")

print("\nExpected number of exact Earth-analog detections (Sun-twin host), as a function of eta_Earth:")
for eta in [0.05, 0.1, 0.2, 0.5, 1.0]:
    print(f"  eta = {eta:4.2f} planets/star in the 0.9-1.1 Rearth x 0.9-1.1 AU box -> N = {eta * S_suntwin:.2f}")
# the "box" in mass-separation: Penny grid is per (a, M) point, i.e. per planet at that point.
# A 0.9-1.1 AU x 0.9-1.1 Re box is 0.087 dex in a and ~0.09 dex in R (~0.3 dex in M); convert
# eta (per star in the box) to per-star-at-point: S is already "one planet per star at (a,M)",
# so N = eta_box * S. No further factor needed.

pd.DataFrame([dict(S_any_host=S1, f_suntwin_lens=f_suntwin_lens, rel_eff_suntwin=S_sun_rel,
                   S_suntwin=S_suntwin, RE_1Msun_AU=RE1)]).to_csv(HERE / "roman_sensitivity.csv", index=False)

print("""
Notes
 * Roman identifies the host only statistically (lens-flux / proper-motion measurements, 4.5-yr baseline);
   a 'Sun-twin host' is a posterior statement, not a selection you can make up front.
 * Transit mode: GBTDS covers 6 x 72 d seasons at 12-min cadence; a 365-d planet gives at most ~1 transit
   per season and the bulge sources (W149 ~ 18-21) have per-point precision ~1-3%, so an 84 ppm dip is
   unreachable (needs ~10^4 transits). Wilson+2023 transit yields are all for P < ~30 d.
 * Coronagraph (CGI): technology demonstration, contrast ~1e-8 to 1e-9 at > 0.15"; Earth twin needs 1e-10 at 0.1".
""")
