# -*- coding: utf-8 -*-
"""
Generér syntetiske kvalitetsdata til demo-platform (SundK/RKKP-inspireret)

Output:
- dim_database.csv
- dim_indikator.csv
- dim_hospital.csv
- dim_afdeling.csv
- map_database_indikator.csv
- fakt_maalepunkt.csv
- fakt_aktivitet.csv

Kør:
  python generate_data.py
"""

from __future__ import annotations

import os
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# -----------------------------
# Konfiguration (MVP-ramme)
# -----------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

AAR_FRA = 2015
AAR_TIL = 2024
AAR_LISTE = list(range(AAR_FRA, AAR_TIL + 1))

BASELINE_AAR = 2018
SENESTE_AAR = 2024

OUTPUT_MAPPE = "output"
os.makedirs(OUTPUT_MAPPE, exist_ok=True)


# -----------------------------
# Dimensioner
# -----------------------------
DATABASER = [
    ("dansk_hjerteinfarkt", "Dansk Hjerteinfarktdatabase", "Kardiologi"),
    ("dansk_hjertesvigt", "Dansk Hjertesvigtsdatabase", "Kardiologi"),
    ("dansk_apopleksi", "Dansk Apopleksidatabase", "Neurologi"),
    ("dansk_hoftefraktur", "Dansk Hoftefrakturdatabase", "Ortopædkirurgi"),
    ("dansk_knaealloplastik", "Dansk Knæalloplastikdatabase", "Ortopædkirurgi"),
    ("dansk_lungecancer", "Dansk Lungecancer Database", "Onkologi"),
    ("dansk_brystkraeft", "Dansk Brystkræftdatabase", "Onkologi"),
    ("dansk_kolorektal", "Dansk Kolorektalcancer Database", "Kirurgi"),
    ("akut", "Akutdatabasen", "Akutmedicin"),
    ("intensiv", "Intensivdatabasen", "Intensiv"),
    ("diabetes", "Dansk Diabetesdatabase", "Endokrinologi"),
    ("psykiatri", "Dansk Psykiatridatabase", "Psykiatri"),
]

# 18 hospitaler, med region
HOSPITALER = [
    ("Nordjylland", "Aalborg Universitetshospital"),
    ("Nordjylland", "RH Hjørring"),
    ("Nordjylland", "RH Frederikshavn"),
    ("Midtjylland", "AUH"),
    ("Midtjylland", "RH Gødstrup"),
    ("Midtjylland", "RH Horsens"),
    ("Midtjylland", "HE Midt"),
    ("Syddanmark", "OUH"),
    ("Syddanmark", "Esbjerg Sygehus"),
    ("Syddanmark", "Sygehus Sønderjylland"),
    ("Syddanmark", "Sygehus Lillebælt"),
    ("Sjælland", "Holbæk Sygehus"),
    ("Sjælland", "Næstved Sygehus"),
    ("Sjælland", "SU Roskilde"),
    ("Hovedstaden", "Rigshospitalet"),
    ("Hovedstaden", "Herlev Hospital"),
    ("Hovedstaden", "Bispebjerg Hospital"),
    ("Hovedstaden", "Hvidovre Hospital"),
]

AFDELINGSTYPER = ["Med.", "Kir."]  # genererer "Med. Afd. X" og "Kir. Afd. X"

# 9 indikatorer (Guideline adherence fjernet; Dækningsgrad -> Registreringsfuldkommenhed)
# retning: "lavere_bedre" eller "hoejere_bedre"
# enhed: tekst
INDIKATORER = [
    ("mort_30d", "30-dages dødelighed", "Outcome", "lavere_bedre", "pct"),
    ("overlevelse_1aar", "1-års overlevelse", "Outcome", "hoejere_bedre", "pct"),
    ("komplikation", "Komplikationsrate", "Outcome", "lavere_bedre", "pct"),
    ("genindlaeggelse", "Genindlæggelse", "Outcome", "lavere_bedre", "pct"),
    ("ventetid", "Ventetid", "Proces", "lavere_bedre", "dage"),
    ("tid_til_behandling", "Tid til behandling", "Proces", "lavere_bedre", "timer"),
    ("behandlingskvalitet", "Behandlingskvalitet score", "Composite", "hoejere_bedre", "index_0_100"),
    ("patienttilfredshed", "Patienttilfredshed", "PRO", "hoejere_bedre", "index_0_100"),
    ("registreringsfuldkommenhed", "Registreringsfuldkommenhed", "Datakvalitet", "hoejere_bedre", "pct"),
]


# -----------------------------
# Hjælpefunktioner
# -----------------------------
def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def forbedring(value_baseline: float, value_current: float, retning: str) -> float:
    """
    Positivt tal = forbedring.
    """
    if retning == "lavere_bedre":
        return value_baseline - value_current
    return value_current - value_baseline


def lav_databrud_flag(aar: int) -> bool:
    # Simuler en metodeændring i 2020 (kan bruges til badges i UI)
    return aar == 2020


def lav_missingness_sandsynlighed(indikator_id: str) -> float:
    # Registreringsfuldkommenhed bør sjældent mangle; nogle outcome kan mangle lidt oftere
    if indikator_id == "registreringsfuldkommenhed":
        return 0.01
    if indikator_id in {"mort_30d", "overlevelse_1aar"}:
        return 0.04
    return 0.03


# -----------------------------
# Opbyg dimensionstabeller
# -----------------------------
dim_database = pd.DataFrame([
    {"database_id": db_id, "database_navn": navn, "speciale": speciale}
    for (db_id, navn, speciale) in DATABASER
])

dim_indikator = pd.DataFrame([
    {
        "indikator_id": ind_id,
        "indikator_navn": navn,
        "indikator_type": ind_type,
        "retning": retning,
        "enhed": enhed
    }
    for (ind_id, navn, ind_type, retning, enhed) in INDIKATORER
])

dim_hospital = pd.DataFrame([
    {"hospital_id": f"h_{i+1:02d}", "region": region, "hospital_navn": navn}
    for i, (region, navn) in enumerate(HOSPITALER)
])

# Afdelinger: 2 pr hospital
afdelinger = []
for _, row in dim_hospital.iterrows():
    hosp_id = row["hospital_id"]
    hosp_navn = row["hospital_navn"]
    for afd_type in AFDELINGSTYPER:
        afd_navn = f"{afd_type} Afd. {hosp_navn}"
        afd_id = f"{hosp_id}_{'med' if afd_type=='Med.' else 'kir'}"
        afdelinger.append({
            "afdeling_id": afd_id,
            "hospital_id": hosp_id,
            "afdelingstype": "Medicinsk" if afd_type == "Med." else "Kirurgisk",
            "afdeling_navn": afd_navn
        })

dim_afdeling = pd.DataFrame(afdelinger)

# Map: hver database har 5-7 indikatorer, men altid Registreringsfuldkommenhed
indikator_ids = [x[0] for x in INDIKATORER]
altid_med = "registreringsfuldkommenhed"

map_rows = []
for db_id in dim_database["database_id"]:
    antal = random.randint(5, 7)
    valgbare = [i for i in indikator_ids if i != altid_med]
    valg = random.sample(valgbare, k=antal - 1)
    valg = [altid_med] + valg
    for ind_id in valg:
        map_rows.append({"database_id": db_id, "indikator_id": ind_id})

map_database_indikator = pd.DataFrame(map_rows).drop_duplicates()


# -----------------------------
# Syntetisk performance-profil pr hospital (niveau + forbedring)
# -----------------------------
# Vi laver et latent "niveau" og "forbedringstempo" per hospital, så rangering og forbedring ser troværdigt ud.
hospital_profiler: Dict[str, Dict[str, float]] = {}

for _, hrow in dim_hospital.iterrows():
    hosp_id = hrow["hospital_id"]
    region = hrow["region"]

    # Region-lille forskydning (kun for realismens skyld)
    region_offset = {
        "Hovedstaden": 0.15,
        "Midtjylland": 0.08,
        "Syddanmark": 0.04,
        "Sjælland": -0.02,
        "Nordjylland": -0.05,
    }.get(region, 0.0)

    niveau = np.random.normal(loc=0.0 + region_offset, scale=0.35)
    tempo = np.random.normal(loc=0.10, scale=0.20)  # forbedringstempo; kan være negativt
    hospital_profiler[hosp_id] = {"niveau": float(niveau), "tempo": float(tempo)}

# Afdelingsprofil: lille variation mellem med/kir
afdeling_profiler: Dict[str, float] = {}
for _, arow in dim_afdeling.iterrows():
    afd_id = arow["afdeling_id"]
    if arow["afdelingstype"] == "Medicinsk":
        afdeling_profiler[afd_id] = float(np.random.normal(loc=0.02, scale=0.08))
    else:
        afdeling_profiler[afd_id] = float(np.random.normal(loc=-0.02, scale=0.08))


# -----------------------------
# Indikator-baser (skalering)
# -----------------------------
# Baselines og støj pr indikator, så enheder og intervaller giver mening.
INDIKATOR_PARAMETRE = {
    "mort_30d":                {"base": 6.5, "spread": 1.5, "stoej": 0.35, "min": 1.0, "max": 15.0},
    "overlevelse_1aar":        {"base": 86.0, "spread": 4.0, "stoej": 0.9,  "min": 60.0, "max": 99.5},
    "komplikation":            {"base": 9.0, "spread": 2.5, "stoej": 0.6,  "min": 1.0, "max": 25.0},
    "genindlaeggelse":         {"base": 11.0, "spread": 2.8, "stoej": 0.7, "min": 2.0, "max": 30.0},
    "ventetid":                {"base": 18.0, "spread": 6.0, "stoej": 1.5, "min": 0.0, "max": 90.0},
    "tid_til_behandling":      {"base": 9.0, "spread": 3.0, "stoej": 0.9, "min": 0.0, "max": 72.0},
    "behandlingskvalitet":     {"base": 74.0, "spread": 8.0, "stoej": 1.8, "min": 20.0, "max": 99.0},
    "patienttilfredshed":      {"base": 78.0, "spread": 7.0, "stoej": 1.6, "min": 20.0, "max": 99.0},
    "registreringsfuldkommenhed":{"base": 94.0, "spread": 3.5, "stoej": 0.8, "min": 70.0, "max": 100.0},
}

# Indikator "sværhedsgrad" pr database for at skabe variation mellem databaser
database_svaerhed: Dict[str, float] = {
    db_id: float(np.random.normal(loc=0.0, scale=0.25))
    for db_id in dim_database["database_id"]
}


# -----------------------------
# Fakt: aktivitet (n) for usikkerhed/CI
# -----------------------------
aktivitet_rows = []
for _, arow in dim_afdeling.iterrows():
    afd_id = arow["afdeling_id"]
    hosp_id = arow["hospital_id"]
    base_n = int(clamp(np.random.normal(loc=900, scale=350), 200, 2200))

    for db_id in dim_database["database_id"]:
        # ikke alle afdelinger er lige relevante for alle databaser -> vi lader alt være "til stede" i demo,
        # men varierer n kraftigt (for at kunne simulere "små tal" og usikkerhed)
        relevance = clamp(np.random.beta(a=2.0, b=2.2), 0.15, 1.0)
        for aar in AAR_LISTE:
            trend = 1.0 + 0.02 * (aar - AAR_FRA)  # svag aktivitetsstigning
            n = int(clamp(base_n * relevance * trend + np.random.normal(0, 45), 30, 6000))
            aktivitet_rows.append({
                "afdeling_id": afd_id,
                "hospital_id": hosp_id,
                "database_id": db_id,
                "aar": aar,
                "antal_forloeb": n
            })

fakt_aktivitet = pd.DataFrame(aktivitet_rows)


# -----------------------------
# Fakt: målepunkter
# -----------------------------
maalepunkt_rows = []

# for hurtig lookup
indikator_meta = dim_indikator.set_index("indikator_id").to_dict(orient="index")

for _, arow in dim_afdeling.iterrows():
    afd_id = arow["afdeling_id"]
    hosp_id = arow["hospital_id"]

    hosp_niveau = hospital_profiler[hosp_id]["niveau"]
    hosp_tempo = hospital_profiler[hosp_id]["tempo"]
    afd_offset = afdeling_profiler[afd_id]

    for db_id in dim_database["database_id"]:
        db_svaer = database_svaerhed[db_id]

        # hvilke indikatorer findes i denne database
        inds = map_database_indikator.loc[map_database_indikator["database_id"] == db_id, "indikator_id"].tolist()

        for ind_id in inds:
            meta = indikator_meta[ind_id]
            param = INDIKATOR_PARAMETRE[ind_id]

            # Retning påvirker hvordan "niveau" slår igennem
            # Hvis lavere er bedre, så højere niveau => lavere tal
            # Hvis højere er bedre, så højere niveau => højere tal
            retning = meta["retning"]
            niveau_effekt = (-1.0 if retning == "lavere_bedre" else 1.0)

            # Baselinepunkt omkring BASELINE_AAR
            # Vi bygger en trend fra 2015-2024 med tempo + lidt non-linearitet + støj
            for aar in AAR_LISTE:
                # missingness
                if random.random() < lav_missingness_sandsynlighed(ind_id):
                    continue

                t = aar - BASELINE_AAR

                # forbedring over tid: tempo * t, men med lidt "acceleration"
                accel = 0.02 * (t ** 2) * np.sign(hosp_tempo)  # lille kurvatur
                tids_effekt = hosp_tempo * t + accel

                # indikatorbasis
                base = param["base"]
                spread = param["spread"]

                # kombiner effekter
                raw = (
                    base
                    + spread * (niveau_effekt * (hosp_niveau + afd_offset))
                    + 0.9 * spread * db_svaer
                    + ( -0.55 * spread if retning == "lavere_bedre" else 0.55 * spread ) * tids_effekt
                    + np.random.normal(loc=0.0, scale=param["stoej"])
                )

                # metodebrud i 2020: lille hop (flagges separat)
                if lav_databrud_flag(aar):
                    raw += np.random.normal(loc=0.25 if retning == "hoejere_bedre" else -0.25, scale=0.15)

                # clamp til realistiske bounds
                value = clamp(raw, param["min"], param["max"])

                # aktivitet (n) til at kunne beregne CI i UI
                n_match = fakt_aktivitet[
                    (fakt_aktivitet["afdeling_id"] == afd_id)
                    & (fakt_aktivitet["database_id"] == db_id)
                    & (fakt_aktivitet["aar"] == aar)
                ]["antal_forloeb"].iloc[0]

                # simpelt mål for usikkerhed (ikke statistisk korrekt, men demo-brugbart):
                # større n => mindre usikkerhed
                usikkerhed = float( max(0.15, 8.0 / math.sqrt(max(30, int(n_match)))) )

                # ci (groft): +/- usikkerhed i samme enhed (pct/dage/index)
                ci_nedre = value - usikkerhed
                ci_oevre = value + usikkerhed

                maalepunkt_rows.append({
                    "database_id": db_id,
                    "indikator_id": ind_id,
                    "hospital_id": hosp_id,
                    "afdeling_id": afd_id,
                    "aar": aar,
                    "vaerdi": round(float(value), 3),
                    "enhed": meta["enhed"],
                    "retning": retning,
                    "metodebrud_flag": lav_databrud_flag(aar),
                    "antal_forloeb": int(n_match),
                    "ci_nedre": round(float(ci_nedre), 3),
                    "ci_oevre": round(float(ci_oevre), 3),
                })

fakt_maalepunkt = pd.DataFrame(maalepunkt_rows)

# Beregn forbedring pr række ift baseline (2018) for samme (db, ind, afd)
baseline = (
    fakt_maalepunkt[fakt_maalepunkt["aar"] == BASELINE_AAR]
    .loc[:, ["database_id", "indikator_id", "afdeling_id", "vaerdi"]]
    .rename(columns={"vaerdi": "vaerdi_baseline"})
)

fakt_maalepunkt = fakt_maalepunkt.merge(
    baseline,
    on=["database_id", "indikator_id", "afdeling_id"],
    how="left"
)

fakt_maalepunkt["forbedring_siden_baseline"] = fakt_maalepunkt.apply(
    lambda r: None if pd.isna(r["vaerdi_baseline"]) else round(
        forbedring(r["vaerdi_baseline"], r["vaerdi"], r["retning"]), 3
    ),
    axis=1
)

# Rangering pr (aar, db, indikator): lavere/højere afhængigt af retning
asc_mask = fakt_maalepunkt["retning"].eq("lavere_bedre")

# Vi kan ikke have én global ascending for alle rækker, så vi laver to ranks og vælger den rigtige
rank_asc = fakt_maalepunkt.groupby(["aar", "database_id", "indikator_id"])["vaerdi"].rank(
    method="dense", ascending=True
)
rank_desc = fakt_maalepunkt.groupby(["aar", "database_id", "indikator_id"])["vaerdi"].rank(
    method="dense", ascending=False
)

fakt_maalepunkt["rang_afdeling"] = np.where(asc_mask, rank_asc, rank_desc).astype(int)

# Gem
dim_database.to_csv(os.path.join(OUTPUT_MAPPE, "dim_database.csv"), index=False, encoding="utf-8")
dim_indikator.to_csv(os.path.join(OUTPUT_MAPPE, "dim_indikator.csv"), index=False, encoding="utf-8")
dim_hospital.to_csv(os.path.join(OUTPUT_MAPPE, "dim_hospital.csv"), index=False, encoding="utf-8")
dim_afdeling.to_csv(os.path.join(OUTPUT_MAPPE, "dim_afdeling.csv"), index=False, encoding="utf-8")
map_database_indikator.to_csv(os.path.join(OUTPUT_MAPPE, "map_database_indikator.csv"), index=False, encoding="utf-8")

fakt_aktivitet.to_csv(os.path.join(OUTPUT_MAPPE, "fakt_aktivitet.csv"), index=False, encoding="utf-8")
fakt_maalepunkt.to_csv(os.path.join(OUTPUT_MAPPE, "fakt_maalepunkt.csv"), index=False, encoding="utf-8")

print("✅ Færdig! Filer skrevet til:", OUTPUT_MAPPE)
print("   - dim_database.csv, dim_indikator.csv, dim_hospital.csv, dim_afdeling.csv")
print("   - map_database_indikator.csv")
print("   - fakt_aktivitet.csv, fakt_maalepunkt.csv")
print("Rækker i fakt_maalepunkt:", len(fakt_maalepunkt))