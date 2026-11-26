"""Concatenate the SPOC per-sector RMS-CDPP tables into one long table
(ticid, sector, tmag, cdpp at 15 durations) and derive an empirical median
CDPP(Tmag) relation at 12.5 h (the Earth-analog transit duration), used for
stars that were only observed in FFIs (no 2-min CDPP measurement)."""
import re, glob, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
files = sorted(glob.glob(str(ROOT / "data/tess_cdpp/*_rms-cdpp.csv")))
parts = []
for f in files:
    m = re.search(r"-s(\d{4})-s(\d{4})-", f)
    s0, s1 = int(m.group(1)), int(m.group(2))
    if s0 != s1:
        continue
    df = pd.read_csv(f, comment="#", skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df["sector"] = s0
    parts.append(df)
cd = pd.concat(parts, ignore_index=True)
cd.to_parquet(ROOT / "tess" / "cdpp_all_sectors.parquet")
print("sectors:", cd.sector.min(), "-", cd.sector.max(), " rows:", len(cd), " unique TIC:", cd.ticid.nunique())

# empirical median CDPP vs Tmag at each duration (0.1 mag bins) over all sectors
bins = np.arange(2, 17.01, 0.1)
cd["tbin"] = pd.cut(cd.tmag, bins, labels=bins[:-1] + 0.05)
cols = [c for c in cd.columns if c.startswith("rrmscdpp")]
rel = cd.groupby("tbin", observed=True)[cols].median()
rel["n"] = cd.groupby("tbin", observed=True).size()
rel.index = np.round(rel.index.astype(float), 2)
rel.to_csv(ROOT / "tess" / "cdpp_vs_tmag_median.csv")
print("\nmedian measured CDPP (ppm) vs Tmag (all 2-min targets, S1-S108):")
show = rel.loc[[4.05, 6.05, 8.05, 9.05, 10.05, 11.05, 12.05, 13.05, 14.05], ["rrmscdpp01p0", "rrmscdpp12p5", "n"]]
show.columns = ["1.0 h", "12.5 h", "N"]
print(show.round(1).to_string())
