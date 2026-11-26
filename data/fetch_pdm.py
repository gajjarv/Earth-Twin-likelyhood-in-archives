"""Download DR25 per-target planet detection metric files (window function + one-sigma
depth function) for a list of KIC ids. Usage: fetch_pdm.py <kepids.txt> [nworkers]"""
import sys, requests, concurrent.futures as cf
from pathlib import Path

OUT = Path(__file__).parent / "pdm"; OUT.mkdir(exist_ok=True)
BASE = "https://exoplanetarchive.ipac.caltech.edu/data/KeplerData/{a:03d}/{b:06d}/{k:09d}/tps/kplr{k:09d}_dr25_{kind}.fits"

def get(k):
    done = []
    for kind in ("window", "onesigdepth"):
        f = OUT / f"kplr{k:09d}_dr25_{kind}.fits"
        if f.exists() and f.stat().st_size > 1000:
            done.append(True); continue
        url = BASE.format(a=k // 1_000_000, b=k // 1000, k=k, kind=kind)
        for _ in range(3):
            try:
                r = requests.get(url, timeout=120)
                if r.status_code == 200 and r.content.startswith(b"SIMPLE"):
                    tmp = f.with_suffix(".part")
                    tmp.write_bytes(r.content); tmp.replace(f)
                    done.append(True); break
            except requests.RequestException:
                pass
        else:
            done.append(False)
    return k, all(done)

ids = [int(x) for x in Path(sys.argv[1]).read_text().split()]
nw = int(sys.argv[2]) if len(sys.argv) > 2 else 16
ok = bad = 0
with cf.ThreadPoolExecutor(nw) as ex:
    for i, (k, good) in enumerate(ex.map(get, ids)):
        ok += good; bad += (not good)
        if i % 100 == 0: print(f"{i}/{len(ids)} ok={ok} bad={bad}", flush=True)
print("done", ok, bad)

if bad:
    raise SystemExit(1)
