# -*- coding: utf-8 -*-
"""
Aggreger afdelingsniveau -> hospitalsniveau (robust, uden groupby.apply)

Input (fra output/):
- fakt_maalepunkt.csv
- dim_hospital.csv
- dim_afdeling.csv

Output (til output/):
- fakt_hospital_aggregat.csv
- fakt_hospital_seneste_aar.csv
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

OUTPUT_MAPPE = "output"
BASELINE_AAR = 2018
SENESTE_AAR = 2024

input_maalepunkt = os.path.join(OUTPUT_MAPPE, "fakt_maalepunkt.csv")
input_hospital = os.path.join(OUTPUT_MAPPE, "dim_hospital.csv")
input_afdeling = os.path.join(OUTPUT_MAPPE, "dim_afdeling.csv")

if not (os.path.exists(input_maalepunkt) and os.path.exists(input_hospital) and os.path.exists(input_afdeling)):
    raise FileNotFoundError("Mangler inputfiler i output/. Kør generate_data.py først.")

fakt = pd.read_csv(input_maalepunkt, encoding="utf-8")
dim_hospital = pd.read_csv(input_hospital, encoding="utf-8")
dim_afdeling = pd.read_csv(input_afdeling, encoding="utf-8")

# Normaliser kolonnenavne
fakt.columns = [c.strip() for c in fakt.columns]

# Sikkerhed: tjek nødvendige kolonner
required = {"aar", "database_id", "indikator_id", "afdeling_id", "hospital_id", "vaerdi", "antal_forloeb", "retning", "enhed"}
missing = required - set(fakt.columns)
if missing:
    raise KeyError(f"Mangler kolonner i fakt_maalepunkt.csv: {missing}. Fundet: {fakt.columns.tolist()}")

# Join afdeling -> hospital (hvis nødvendigt)
if "hospital_id" not in fakt.columns or fakt["hospital_id"].isna().any():
    fakt = fakt.merge(dim_afdeling[["afdeling_id", "hospital_id"]], on="afdeling_id", how="left")

# Join hospitalnavn/region
fakt = fakt.merge(dim_hospital[["hospital_id", "hospital_navn", "region"]], on="hospital_id", how="left")

# Datatyper
fakt["aar"] = pd.to_numeric(fakt["aar"], errors="coerce").astype("Int64")
fakt["vaerdi"] = pd.to_numeric(fakt["vaerdi"], errors="coerce")
fakt["antal_forloeb"] = pd.to_numeric(fakt["antal_forloeb"], errors="coerce").fillna(0).astype(int)

# Vægtede komponenter (for vaegtede gennemsnit)
# Vi beregner sum(vaerdi*w) og sum(w) pr gruppe
fakt["vaerdi_x_w"] = fakt["vaerdi"] * fakt["antal_forloeb"]
fakt["ci_nedre_x_w"] = pd.to_numeric(fakt.get("ci_nedre", np.nan), errors="coerce") * fakt["antal_forloeb"]
fakt["ci_oevre_x_w"] = pd.to_numeric(fakt.get("ci_oevre", np.nan), errors="coerce") * fakt["antal_forloeb"]

grp = ["aar", "database_id", "indikator_id", "hospital_id"]

agg = (
    fakt.groupby(grp, as_index=False)
    .agg(
        hospital_navn=("hospital_navn", "first"),
        region=("region", "first"),
        enhed=("enhed", "first"),
        retning=("retning", "first"),
        metodebrud_flag=("metodebrud_flag", "max"),
        antal_forloeb_hospital=("antal_forloeb", "sum"),
        sum_vaerdi_x_w=("vaerdi_x_w", "sum"),
        sum_ci_nedre_x_w=("ci_nedre_x_w", "sum"),
        sum_ci_oevre_x_w=("ci_oevre_x_w", "sum"),
    )
)

# Vægtede gennemsnit
w = agg["antal_forloeb_hospital"].replace({0: np.nan})
agg["vaerdi_hospital"] = (agg["sum_vaerdi_x_w"] / w).round(3)
agg["ci_nedre_hospital"] = (agg["sum_ci_nedre_x_w"] / w).round(3)
agg["ci_oevre_hospital"] = (agg["sum_ci_oevre_x_w"] / w).round(3)

# Drop mellemregninger
agg = agg.drop(columns=["sum_vaerdi_x_w", "sum_ci_nedre_x_w", "sum_ci_oevre_x_w"])

# Forbedring siden baseline (på hospital)
baseline = agg[agg["aar"] == BASELINE_AAR][
    ["database_id", "indikator_id", "hospital_id", "vaerdi_hospital", "retning"]
].rename(columns={"vaerdi_hospital": "vaerdi_baseline_hospital"})

agg = agg.merge(
    baseline,
    on=["database_id", "indikator_id", "hospital_id", "retning"],
    how="left"
)

def beregn_forbedring(row) -> float:
    if pd.isna(row["vaerdi_baseline_hospital"]) or pd.isna(row["vaerdi_hospital"]):
        return np.nan
    if row["retning"] == "lavere_bedre":
        return row["vaerdi_baseline_hospital"] - row["vaerdi_hospital"]
    return row["vaerdi_hospital"] - row["vaerdi_baseline_hospital"]

agg["forbedring_siden_baseline_hospital"] = agg.apply(beregn_forbedring, axis=1).round(3)

# Rangering på hospital pr (aar, db, indikator) - uden apply (bevarer kolonner!)

asc_mask = agg["retning"].eq("lavere_bedre")

rank_asc = agg.groupby(["aar", "database_id", "indikator_id"])["vaerdi_hospital"].rank(
    method="dense", ascending=True
)
rank_desc = agg.groupby(["aar", "database_id", "indikator_id"])["vaerdi_hospital"].rank(
    method="dense", ascending=False
)

agg["rang_hospital"] = pd.Series(np.where(asc_mask, rank_asc, rank_desc)).astype("Int64")

# Gem
out_main = os.path.join(OUTPUT_MAPPE, "fakt_hospital_aggregat.csv")
agg.to_csv(out_main, index=False, encoding="utf-8")

seneste = agg[agg["aar"] == SENESTE_AAR].copy()
out_latest = os.path.join(OUTPUT_MAPPE, "fakt_hospital_seneste_aar.csv")
seneste.to_csv(out_latest, index=False, encoding="utf-8")

print("✅ Færdig!")
print("Skrev:", out_main)
print("Skrev:", out_latest)
print("Rækker i fakt_hospital_aggregat:", len(agg))
print("Kolonner:", agg.columns.tolist())