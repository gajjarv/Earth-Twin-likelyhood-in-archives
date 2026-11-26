"""Rebuild the headline sensitivity and all named catalog matches from the frozen inputs."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from tess_stars2px import tess_stars2px_function_entry

ROOT = Path(__file__).resolve().parents[1]
HOSTS = [(5622,5922,.9,1.1),(5300,6000,.8,1.25),(4800,6300,.5,1.5),(4000,7000,.5,2)]
PLANETS = [(.9,1.1,.9,1.1),(.9,1.1,.36,1.11),(.5,1.5,.36,1.11),(.5,2,.25,1.5)]

def table(name):
    return pd.read_parquet(ROOT/name)

def catalog_matches():
    kh = table("snapshots/kepler_ladder_hosts.parquet")
    k = table("data/kepler_dr25_koi.parquet")
    k = k[k.koi_pdisposition.ne("FALSE POSITIVE")].merge(kh,on="kepid")
    k["radius"] = k.koi_ror*k.rad_b*695700/6371
    k["au"] = k.mass_b**(1/3)*(k.koi_period/365.25)**(2/3)
    k["flux"] = np.where(np.isfinite(k.lum_b),10**k.lum_b,k.rad_b**2*(k.teff_b/5772)**4)/k.au**2
    k = k.rename(columns=dict(kepoi_name="id",koi_disposition="catalog_status",koi_period="days",teff_b="temp",rad_b="rstar"))
    th = table("data/tic_ladder.parquet")
    th["mass"] = th.mass.fillna(th.rad)
    th["lum"] = pd.to_numeric(th.lum,errors="coerce").fillna(th.rad**2*(th.Teff/5772)**4)
    t = table("data/tess_toi.parquet")
    t = t[~t.tfopwg_disp.isin(["FP","FA"])].merge(th[["ticid","mass","lum","Teff","rad"]],left_on="tid",right_on="ticid")
    t["au"] = t.mass**(1/3)*(t.pl_orbper/365.25)**(2/3)
    t["flux"] = t.lum/t.au**2
    t["id"] = t.toi.map(lambda v: f"TOI-{float(v):.2f}")
    t = t.rename(columns=dict(tfopwg_disp="catalog_status",pl_rade="radius",pl_orbper="days",Teff="temp",rad="rstar"))
    rows=[]
    for mission, d in (("Kepler",k),("TESS",t)):
        for si,(ta,tb,ra,rb) in enumerate(HOSTS):
            stars=d[d.temp.between(ta,tb) & d.rstar.between(ra,rb)]
            for pi,(a,b,lo,hi) in enumerate(PLANETS):
                field=stars.au if pi==0 else stars.flux
                selected=stars[stars.radius.between(a,b) & field.between(lo,hi)]
                for x in selected.itertuples():
                    rows.append((mission,si,pi,x.id,x.catalog_status,x.radius,x.days,x.au,x.flux))
    return pd.DataFrame(rows,columns=["mission","host_cut","planet_cut","id","catalog_status","radius_earth","period_days","a_au","flux_earth"])

def summary(rows):
    cuts = pd.read_csv(ROOT/"kepler/star_cuts.csv").n_stars
    k = table("kepler/completeness.parquet")
    q = k[k.mes.ge(7.1)]
    t = table("tess/completeness.parquet")
    s = table("tess/sectors_cache.parquet").groupby("ticid").sector.agg(["min","max","size"])
    text = Path(tess_stars2px_function_entry.__code__.co_filename).read_text()
    mid = np.array([float(x) for x in re.findall(r"[\d.]+",re.search(r"midtimes = np\.array\(\s*\[(.*?)\]",text,re.S)[1])])
    span = mid[s["max"].to_numpy()-1]-mid[s["min"].to_numpy()-1]+27.4
    r = pd.read_csv(ROOT/"roman/ladder_results.csv")
    roman = r.loc[r.star.str.startswith("S0") & r.planet.str.startswith("P0")].iloc[0]
    shapes={}
    for mission in ["Kepler","TESS"]:
        for star,planet in [(0,0),(2,2),(3,3)]:
            v=rows.query("mission==@mission and host_cut==@star and planet_cut==@planet")
            shapes[f"{mission}_S{star}P{planet}"]={"entries":len(v),"statuses":v.catalog_status.value_counts().to_dict()}
    return {
        "kepler": {"archive_targets":int(cuts.iloc[0]),"stellar_matches":int(cuts.iloc[4]),"quality_sample":len(k),
                   "expected_mes_ge_7":int(k.mes.ge(7).sum()),"expected_mes_ge_7_1":len(q),"archive_percent_ge_7_1":100*len(q)/cuts.iloc[0],
                   "three_transit_window_equivalents":float(q.winfunc.sum()),"three_transit_geometry_weighted_equivalents":float((q.winfunc*q.ptr).sum())},
        "tess": {"catalog_sun_twins":len(t),"footprint_sun_twins":int(t.n_sec.gt(0).sum()),"nominal_days":float(s["size"].median()*27.4),
                 "median_first_to_last_span_days":float(np.median(span)),"nonzero_pdet_three":int(t.pdet3.gt(0).sum()),
                 "three_transit_footprint_percent":100*float(t.pdet3.gt(0).sum())/t.n_sec.gt(0).sum(),
                 "three_transit_phase_equivalents":float(t.pdet3.sum()),"two_transit_nonzero_comparison":int(t.pdet2.gt(0).sum())},
        "roman": {"strict_mass_based_sensitivity_per_unit_occurrence":float(roman.S_host),"lens_fraction":float(roman.lens_fraction)},
        "catalog_matches":shapes,
    }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"results")
    p.add_argument("--check",action="store_true",help="compare to the committed headline reference")
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    rows=catalog_matches()
    result=summary(rows)
    rendered=json.dumps(result,indent=2,sort_keys=True)+"\n"
    (a.output/"headline.json").write_text(rendered)
    rows.to_csv(a.output/"catalog_matches.csv",index=False)
    if a.check:
        reference=json.loads((ROOT/"snapshots/headline.json").read_text())
        def same(a,b):
            if isinstance(a,dict):
                return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
            if isinstance(a,float):
                return np.isclose(a,b,rtol=1e-8,atol=1e-10)
            return a==b
        if not same(result,reference):
            raise SystemExit("Headline results differ from the frozen reference")
    print(rendered,end="")
if __name__=="__main__":
    main()
