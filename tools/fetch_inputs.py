"""Fetch pinned upstream code/tables for recomputing the report's sensitivity models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import time
import requests

ROOT = Path(__file__).resolve().parents[1]
KP = "https://raw.githubusercontent.com/nasa/KeplerPORTs/6770bc14516592f4e502a20d5c67e61d361c050f/"
ROMAN = "https://raw.githubusercontent.com/mtpenny/wfirst-ml-figures/4f9c3d1366789f182eef56f29097963892c634f4/sensitivity/"
KP_NAMES = ["KeplerPORTs.py", "DR25_DEModel_NoisyTargetList.txt", "detectEffData_alpha12_02272017.h5",
            "detectEffData_alpha12_SlopeLongShort_02272017.txt", "detectEffData_alpha_base_02272017.txt"]
GRID = "all.magrid.NRO.layout_7f_3_covfac.52.filled"

def fetch(src):
    url, dest, sha = src
    def valid(blob):
        return bool(blob) and (not sha or hashlib.sha256(blob).hexdigest() == sha)
    if dest.exists() and valid(dest.read_bytes()):
        return dest
    for attempt in range(3):
        try:
            with requests.get(url, timeout=(15, 120)) as r:
                r.raise_for_status()
                if not valid(r.content):
                    raise ValueError(f"SHA-256 mismatch for {url}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(r.content)
                tmp.replace(dest)
                return dest
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["kepler", "tess", "roman", "all"])
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.workers < 1: p.error("--workers must be positive")
    jobs = []
    if a.group in ("kepler", "all"):
        jobs += [(KP+n, ROOT/"kepler"/n, None) for n in KP_NAMES]
    if a.group in ("roman", "all"):
        jobs += [(ROMAN+GRID, ROOT/"roman"/"penny2019"/GRID, None)]
    if a.group in ("tess", "all"):
        for row in (ROOT/"data"/"tess_cdpp_manifest.tsv").read_text().splitlines():
            sha, url = row.split("\t")
            jobs.append((url, ROOT/"data"/"tess_cdpp"/url.rsplit("/",1)[-1], sha))
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for found in pool.map(fetch, jobs):
            print(found.relative_to(ROOT))
if __name__ == "__main__":
    main()
