"""Select Sun-twin Kepler targets and report the count after each cut.

Definition (strict):
  Teff  = 5772 +/- 150 K            (Berger+2020 Gaia-derived)
  R*    = 1.00 +/- 0.10 Rsun        (Berger+2020)
  main sequence: logg >= 4.2 and Berger evolutionary state not RGB/clump
Standard DR25 occurrence-rate quality cuts (Burke & Catanzarite 2017; Bryson+2021):
  dataspan >= 1000 d, dutycycle >= 0.6, timeoutsumry == 1, CDPP/limb-darkening present,
  Gaia RUWE < 1.2 (no unresolved binary), not in DR25 noisy-target list.
"""
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"

TEFF_SUN, DTEFF = 5772.0, 150.0
RAD_LO, RAD_HI = 0.90, 1.10

st = pd.read_parquet(D / "kepler_dr25_stellar.parquet")

def read_tsv(p):
    df = pd.read_csv(p, sep="\t", comment="#", skiprows=lambda i: False, low_memory=False)
    df = df.iloc[2:].copy()                      # drop units + dashes rows
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="ignore")
    df.columns = [c.strip() for c in df.columns]
    return df

b2 = read_tsv(D / "berger2020_table2.tsv").rename(columns={"KIC": "kepid"})
b1 = read_tsv(D / "berger2020_table1.tsv").rename(columns={"KIC": "kepid"})
b2["kepid"] = b2["kepid"].astype(int); b1["kepid"] = b1["kepid"].astype(int)
b1["State"] = b1["State"].fillna("").astype(str).str.strip()
ber = b2.merge(b1, on="kepid", how="left")
ber = ber.rename(columns={"Teff": "teff_b", "Rad": "rad_b", "Mass": "mass_b", "logg": "logg_b",
                          "Lum": "lum_b", "Age": "age_b", "Dist": "dist_b"})
for c in ["teff_b", "rad_b", "mass_b", "logg_b", "lum_b", "age_b", "dist_b", "E_Teff", "e_Teff",
          "E_Rad", "e_Rad", "RUWE", "GOF", "TAMS"]:
    ber[c] = pd.to_numeric(ber[c], errors="coerce")

noisy = np.loadtxt(ROOT / "kepler" / "DR25_DEModel_NoisyTargetList.txt", dtype=int, comments="#")

df = st.merge(ber, on="kepid", how="left")
log = []
def step(name, mask):
    global df
    df = df[mask].copy()
    log.append((name, len(df))); print(f"{len(df):>8d}  after: {name}")

log.append(("DR25 stellar table (all Kepler targets)", len(df)))
print(f"{len(df):>8d}  DR25 stellar table (all Kepler targets)")
step("has Berger+2020 Gaia-based parameters", df["teff_b"].notna() & df["rad_b"].notna())
step(f"Teff in {TEFF_SUN-DTEFF:.0f}-{TEFF_SUN+DTEFF:.0f} K", (df.teff_b - TEFF_SUN).abs() <= DTEFF)
step(f"R* in {RAD_LO}-{RAD_HI} Rsun", (df.rad_b >= RAD_LO) & (df.rad_b <= RAD_HI))
step("main sequence (logg >= 4.2, not RGB/clump)",
     (df.logg_b >= 4.2) & ~df["State"].fillna("").str.contains("RGB|clump", case=False))
step("Gaia RUWE < 1.2 (not an unresolved binary)", df.RUWE < 1.2)
step("DR25 search ran, timeoutsumry == 1", df.timeoutsumry == 1)
step("CDPP and limb darkening available",
     df.rrmscdpp12p0.notna() & df.limbdark_coeff1.notna() & df.cdppslplong.notna())
step("dataspan >= 1000 d", df.dataspan >= 1000)
step("dutycycle >= 0.6", df.dutycycle >= 0.6)
step("not in DR25 noisy-target list", ~df.kepid.isin(noisy))

df.to_parquet(ROOT / "kepler" / "suntwins.parquet")
pd.DataFrame(log, columns=["cut", "n_stars"]).to_csv(ROOT / "kepler" / "star_cuts.csv", index=False)

print("\nSample summary:")
print(df[["teff_b", "rad_b", "mass_b", "logg_b", "kepmag", "dist_b", "dataspan", "dutycycle",
          "rrmscdpp12p0", "cdppslplong"]].describe().T[["mean", "min", "50%", "max"]].round(3))
print("\nDR25 radius vs Berger radius median ratio:", (df.radius / df.rad_b).median().round(3))
