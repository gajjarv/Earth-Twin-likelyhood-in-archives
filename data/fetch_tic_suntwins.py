"""All-sky Sun twins from the TESS Input Catalog v8.2 (Gaia-DR2-based Teff/R*, Stassun+2019).
Same definition as the Kepler sample: Teff 5622-5922 K, R 0.90-1.10 Rsun, logg >= 4.2.
Fetched in Tmag slices down to Tmag 13.5 (where TESS completeness is zero by a wide margin)."""
import numpy as np, pandas as pd, time
from pathlib import Path
from astroquery.mast import Catalogs

OUT = Path(__file__).parent / "tic_suntwins.parquet"
COLS = ["ID", "GAIA", "ra", "dec", "gallong", "gallat", "eclat", "Tmag", "GAIAmag", "plx", "Teff", "logg",
        "rad", "mass", "lum", "d", "lumclass", "contratio", "duplicate_id", "disposition", "priority"]
edges = np.concatenate([[-5, 8, 9, 10, 10.5, 11, 11.5], np.arange(12, 13.51, 0.25)])
parts = []
for lo, hi in zip(edges[:-1], edges[1:]):
    for attempt in range(4):
        try:
            t = Catalogs.query_criteria(catalog="TIC", Tmag=[float(lo), float(hi)], Teff=[5622, 5922],
                                        rad=[0.9, 1.1], logg=[4.2, 6.0])
            break
        except Exception as e:
            print("retry", lo, hi, e); time.sleep(20)
    df = t[COLS].to_pandas()
    print(f"Tmag {lo:5.2f}-{hi:5.2f}: {len(df)}", flush=True)
    parts.append(df)
df = pd.concat(parts, ignore_index=True).drop_duplicates("ID")
df = df.rename(columns={"ID": "ticid"})
df["ticid"] = df.ticid.astype(int)
df.to_parquet(OUT); print("saved", len(df))
