"""Per-star DR25 pipeline completeness for an exact Earth analog (Rp = 1 Rearth, a = 1 AU)
around each Sun-twin target, using the KeplerPORTs detection-efficiency model and the
DR25 per-target window function / one-sigma-depth function files.

Outputs kepler/completeness.parquet with, per star:
  period_1au   orbital period at a = 1 AU for the star's mass [d]
  tdur_hr      central transit duration [hr]
  depth_ppm    b = 0 transit depth with DR25 limb darkening
  osd_ppm      one-sigma depth (pipeline noise at this duration & period)
  mes          expected multiple-event statistic
  pdet         detection efficiency x window function (>= 3 transits)
  ptr          geometric transit probability
  pcomp        pdet * ptr   (probability Kepler would have found the planet, if it exists)
and a small grid around the Earth point for sensitivity to the "exactly Earth" bin width.
"""
import sys, numpy as np, pandas as pd, scipy.interpolate as interp
from pathlib import Path
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kepler"))
import KeplerPORTs as kp

PDM = ROOT / "data" / "pdm"
PULSES = np.array([1.5, 2.0, 2.5, 3.0, 3.5, 4.5, 5.0, 6.0, 7.5, 9.0, 10.5, 12.0, 12.5, 15.0])
MES_COR = 1.003
R_SUN_AU = 6.9598e10 / 1.49598e13

def read_pdm(kepid):
    wf, osd = [], []
    with fits.open(PDM / f"kplr{kepid:09d}_dr25_window.fits") as h:
        for i in range(1, 15):
            wf.append((np.array(h[i].data["PERIOD"]), np.array(h[i].data["WINFUNC"])))
    with fits.open(PDM / f"kplr{kepid:09d}_dr25_onesigdepth.fits") as h:
        for i in range(1, 15):
            y = np.array(h[i].data["ONESIGDEP"]); y[~np.isfinite(y)] = 1.0e5
            osd.append((np.array(h[i].data["PERIOD"]), y))
    return wf, osd

def interp_pulse(tables, tdur, period):
    """Nearest-period lookup in the two bracketing pulse-duration tables, linear in duration
    (same scheme as KeplerPORTs.kepler_single_comp_dr25)."""
    tdur = np.clip(tdur, PULSES.min(), PULSES.max() - 0.01)
    i = max(np.digitize(tdur, PULSES) - 1, 0)
    out = []
    for j in (i, i + 1):
        x, y = tables[j]
        p = np.clip(period, x[0], x[-1])
        out.append(interp.interp1d(x, y, kind="nearest", assume_sorted=True)(p))
    w = (tdur - PULSES[i]) / (PULSES[i + 1] - PULSES[i])
    return (out[1] - out[0]) * w + out[0]

def star_completeness(row, DEMod, periods, radii):
    """Return pdet, ptr grids (nrp x nper) for one star."""
    rstar, logg, mstar = row.rad_b, row.logg_b, row.mass_b
    # logg consistent with Berger mass & radius so KeplerPORTs' mass-from-logg is exact
    logg_eff = kp.calc_logg(rstar, mstar)
    wf, osd = read_pdm(int(row.kepid))
    limb = np.array([row.limbdark_coeff1, row.limbdark_coeff2, row.limbdark_coeff3, row.limbdark_coeff4])
    tdur = kp.transit_duration_zero(rstar, logg_eff, periods, 0.0)
    one_sig = np.array([interp_pulse(osd, t, p) for t, p in zip(tdur, periods)])
    winf = np.array([interp_pulse(wf, t, p) for t, p in zip(tdur, periods)])
    ptr = kp.prob_to_transit(rstar, logg_eff, periods, 0.0)
    depth = np.array([kp.midpoint_transit_depth(rstar, rp, limb) for rp in radii])
    csl = float(np.clip(row.cdppslplong, *DEMod.cdppSlopeLongRange))
    css = float(np.clip(row.cdppslpshrt, *DEMod.cdppSlopeShortRange))
    DEMod.generate_detection_eff_grid(rstar, csl, css, row.dutycycle, row.dataspan)
    mes = depth[:, None] / one_sig[None, :] * MES_COR
    per2d = np.tile(periods, (len(radii), 1))
    de = DEMod.final_detEffs(mes, per2d)
    pdet = de * winf[None, :]
    return dict(tdur=tdur, depth=depth, one_sig=one_sig, winf=winf, de=de, mes=mes, pdet=pdet, ptr=ptr)

if __name__ == "__main__":
    np.random.seed(42)
    stars = pd.read_parquet(ROOT / "kepler" / "suntwins.parquet")
    have = [(PDM / f"kplr{k:09d}_dr25_window.fits").exists() and
            (PDM / f"kplr{k:09d}_dr25_onesigdepth.fits").exists() for k in stars.kepid]
    print(f"{sum(have)}/{len(stars)} stars have DR25 detection-metric files")
    if not all(have):
        raise SystemExit("Missing Kepler metric files. Run data/fetch_pdm.py first.")
    stars = stars.reset_index(drop=True)

    DEMod = kp.kepler_detection_efficiency_model_data(str(ROOT / "kepler"))

    # grid: radius x period-offset, used for bin-width sensitivity; index [1,2] is the exact point
    RADII = np.array([0.9, 0.95, 1.0, 1.05, 1.1])
    PFAC = np.array([0.80, 0.90, 1.0, 1.10, 1.20])   # multiples of the 1-AU period
    rows, grid = [], np.zeros((len(stars), len(RADII), len(PFAC)))
    for n, row in stars.iterrows():
        p1au = 365.25 / np.sqrt(row.mass_b)
        periods = p1au * PFAC
        r = star_completeness(row, DEMod, periods, RADII)
        pc = r["pdet"] * r["ptr"][None, :]
        grid[n] = pc
        i, j = 2, 2
        rows.append(dict(kepid=row.kepid, period_1au=p1au, tdur_hr=r["tdur"][j], depth_ppm=r["depth"][i],
                         osd_ppm=r["one_sig"][j], mes=r["mes"][i, j], deteff=r["de"][i, j],
                         winfunc=r["winf"][j], pdet=r["pdet"][i, j], ptr=r["ptr"][j], pcomp=pc[i, j]))
        if n % 500 == 0: print(n, flush=True)

    out = pd.DataFrame(rows).merge(stars, on="kepid")
    out.to_parquet(ROOT / "kepler" / "completeness.parquet")
    np.savez(ROOT / "kepler" / "completeness_grid.npz", grid=grid, radii=RADII, pfac=PFAC,
             kepid=stars.kepid.values)

    print("\n=== Kepler, Sun twins, exact Earth (1 Rearth at 1 AU) ===")
    print(f"stars searched                           N      = {len(out)}")
    print(f"median transit depth                     [ppm]  = {out.depth_ppm.median():.1f}")
    print(f"median one-sigma depth at 13 h, 365 d    [ppm]  = {out.osd_ppm.median():.1f}")
    print(f"median expected MES                              = {out.mes.median():.2f}")
    print(f"stars with MES >= 7.1                            = {(out.mes >= 7.1).sum()}")
    print(f"median detection efficiency (pipeline)           = {out.deteff.median():.3f}")
    print(f"median window function (>=3 transits)            = {out.winfunc.median():.3f}")
    print(f"median pdet = deteff*window                      = {out.pdet.median():.3f}")
    print(f"stars with pdet >= 0.5                           = {(out.pdet >= 0.5).sum()}")
    print(f"sum pdet  (stars effectively searched if transiting) = {out.pdet.sum():.1f}")
    print(f"median geometric transit prob                    = {out.ptr.median():.4f}")
    print(f"sum pcomp = sum pdet*ptr  (effective N stars)    = {out.pcomp.sum():.2f}")
