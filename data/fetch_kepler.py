"""Fetch Kepler DR25 stellar table, DR25 KOI table, and Berger+2020 Gaia-Kepler stellar
properties. Cached as parquet in data/."""
import io, sys, requests, pandas as pd
from pathlib import Path

HERE = Path(__file__).parent
TAP = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

def tap(query, out):
    out = HERE / out
    if out.exists():
        print("cached", out.name); return pd.read_parquet(out)
    r = requests.get(TAP, params={"query": query, "format": "csv"}, timeout=900)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), low_memory=False)
    df.to_parquet(out); print("saved", out.name, len(df)); return df

stellar_cols = ("kepid,tm_designation,teff,teff_err1,teff_err2,logg,radius,mass,dens,kepmag,dist,"
    "dataspan,dutycycle,dataspan_post,dutycycle_post,timeoutsumry,"
    "limbdark_coeff1,limbdark_coeff2,limbdark_coeff3,limbdark_coeff4,"
    "cdppslplong,cdppslpshrt,"
    "rrmscdpp01p5,rrmscdpp02p0,rrmscdpp02p5,rrmscdpp03p0,rrmscdpp03p5,rrmscdpp04p5,rrmscdpp05p0,"
    "rrmscdpp06p0,rrmscdpp07p5,rrmscdpp09p0,rrmscdpp10p5,rrmscdpp12p0,rrmscdpp12p5,rrmscdpp15p0,"
    "mesthres12p0,mesthres15p0,nconfp,nkoi,ntce,ra,dec")
tap(f"select {stellar_cols} from q1_q17_dr25_ks", "kepler_dr25_stellar.parquet")

toi_cols = ("tid,toi,tfopwg_disp,pl_orbper,pl_rade,pl_trandep,pl_trandurh,pl_insol,pl_eqt,"
    "st_teff,st_logg,st_rad,st_tmag,st_dist,ra,dec")
tap(f"select {toi_cols} from toi", "tess_toi.parquet")

koi_cols = ("kepid,kepoi_name,kepler_name,koi_disposition,koi_pdisposition,koi_score,koi_period,"
    "koi_prad,koi_depth,koi_duration,koi_model_snr,koi_num_transits,koi_max_mult_ev,koi_ror,koi_srad,"
    "koi_steff,koi_slogg,koi_insol,koi_teq,koi_fpflag_nt,koi_fpflag_ss,koi_fpflag_co,koi_fpflag_ec")
tap(f"select {koi_cols} from q1_q17_dr25_koi", "kepler_dr25_koi.parquet")

# Berger et al. 2020 (AJ 159, 280) Gaia-Kepler stellar properties, via Vizier
out = HERE / "berger2020.parquet"
if not out.exists():
    from astroquery.vizier import Vizier
    Vizier.ROW_LIMIT = -1
    cats = Vizier.get_catalogs("J/AJ/159/280")
    for c in cats:
        print(c.meta.get("name"), len(c), c.colnames[:40])
    df = cats[0].to_pandas()
    df.to_parquet(out); print("saved", out.name, len(df))
