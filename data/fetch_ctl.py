"""Stream the TESS Candidate Target List (CTL 8.01 x TIC 8.1, 10 GB CSV on MAST) and keep dwarfs
Tmag < 11.5, Teff 4000-7000, R 0.5-2.0, logg >= 4.0 for the relaxed TESS ladder."""
import io, requests, numpy as np, pandas as pd
from pathlib import Path

D = Path(__file__).parent
URL = "https://archive.stsci.edu/missions/tess/catalogs/xctl/exo_CTL_08.01xTIC_v8.1.csv"
hdr = requests.get(URL.replace(".csv", "_header.csv"), timeout=60).text.strip().split(",")
names = [h.split("]")[0].strip("[") for h in hdr]
keep = ["ID", "ra", "dec", "eclat", "Tmag", "Teff", "logg", "rad", "mass", "lum", "d", "lumclass", "disposition", "priority"]
idx = [names.index(k) for k in keep]
parts, nrows = [], 0
with requests.get(URL, stream=True, timeout=600) as r:
    r.raise_for_status()
    buf = ""
    for chunk in r.iter_content(chunk_size=64 * 1024 * 1024):
        buf += chunk.decode("utf-8", errors="replace")
        lines = buf.split("\n"); buf = lines.pop()
        df = pd.read_csv(io.StringIO("\n".join(lines)), header=None, usecols=idx, names=[names[i] for i in idx], low_memory=False)
        nrows += len(df)
        df = df[(df.Tmag < 11.5) & df.Teff.between(4000, 7000) & df["rad"].between(0.5, 2.0) & (df.logg >= 4.0)]
        parts.append(df)
        if len(parts) % 10 == 0:
            print(f"{nrows/1e6:.1f} M rows read, {sum(len(p) for p in parts)} kept", flush=True)
df = pd.concat(parts, ignore_index=True).drop_duplicates("ID").rename(columns={"ID": "ticid"})
df["ticid"] = df.ticid.astype(int)
df.to_parquet(D / "tic_ladder.parquet"); print("saved", len(df), "of", nrows)
