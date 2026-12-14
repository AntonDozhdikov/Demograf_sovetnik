"""Prepare the regional panel using pinned Stage I/II assets and published statistics."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


REPO = "https://github.com/AntonDozhdikov/Demograf_sovetnik"
FIRST_YEAR = 2005
NAMES = (
    "Белгородская область", "Брянская область", "Владимирская область",
    "Воронежская область", "Ивановская область", "Калужская область",
    "Костромская область", "Курская область", "Липецкая область",
    "Московская область", "Орловская область", "Рязанская область",
    "Смоленская область", "Тамбовская область", "Тверская область",
    "Тульская область", "Ярославская область", "Москва",
    "СЗФО", "ЮФО", "СКФО", "ПФО", "УФО", "СФО", "ДФО",
)
DISTRICTS = (
    "Северо-Западный", "Южный", "Северо-Кавказский", "Приволжский",
    "Уральский", "Сибирский", "Дальневосточный",
)
PUBLICATION_NAMES = (*NAMES[:18], *(f"{name} федеральный округ" for name in DISTRICTS))
REGION_CODES = (
    "14", "15", "17", "20", "24", "29", "34", "38", "42",
    "46", "54", "61", "66", "68", "28", "70", "78", "45",
)
# These are source OKTMO values for the territories of the 2024 Rosstat frame.
# SPO distinguishes Arkhangelsk and Tyumen excluding their autonomous okrugs.
DISTRICT_CODES = (
    "117 118 19 27 40 41 47 49 58 86 87",
    "03 12 18 35 60 67 79 85",
    "07 26 82 83 90 91 96",
    "22 33 36 53 56 57 63 73 80 88 89 92 94 97",
    "37 65 716 718 719 75",
    "01 04 25 32 50 52 69 84 93 95",
    "05 08 10 30 44 64 76 77 81 98 99",
)
OD_CODES = {f"{code:0<8}": i for i, code in enumerate(REGION_CODES)}
for _position, _codes in enumerate(DISTRICT_CODES, start=len(REGION_CODES)):
    OD_CODES.update({f"{code:0<8}": _position for code in _codes.split()})

HANDOFF = "handoff/07_v2/07_handoff_bundle.zip"
DEMOGRAPHY = "data/processed/01_demography/d01_00_00.parquet"
ECONOMY = "data/processed/02_economy/"
SOCIO1 = ECONOMY + "02_economy_socio1_00_00_646541265840fb39.parquet"
SOCIO2 = ECONOMY + "02_economy_socio2_00_00_fcfafe030f874881.parquet"
SOCIO3 = ECONOMY + "02_economy_socio3_00_00_cafcd2322f6a9b8b.parquet"
SOCIAL = ECONOMY + "02_economy_social_00_00_32347fb007a1d05f.parquet"
SPO = "data/processed/03_spo/e01_00_00.parquet"
ML03_DIR = "research/ml03_municipal_demography/v13_3/"
ML03 = ML03_DIR + "tables/hierarchical_typology_assignments.csv"
ML5_REPORT = "research/spo_interregional_links_2021_2025/README.md"
BUDGET_SOURCE = "https://rosstat.gov.ru/storage/mediabank/osn-01-2026.pdf#page=250"
POP_SOURCE = "https://roschart.ru/en/dataset/okpopul-comp2025-site-ocenka-chislennosti-postoyannogo-nasel"
POP_OFFICIAL = "https://rosstat.gov.ru/storage/mediabank/OkPopul_Comp2025_Site.xlsx"
BIRTH_RATE_SOURCE = "https://roschart.ru/dataset/emiss-31269-chislo-rodivshihsya-na-1000-naseleniya-za-god"

# Rosstat tabulation of provisional Treasury results, thousand RUB.
BUDGET_2023 = (
    (198004971, 201555599), (114343710, 110407324), (125992150, 123366852),
    (226272045, 223780889), (81340357, 79149230), (113085332, 111996483),
    (63093404, 65457753), (123017435, 131784291), (136106447, 127628482),
    (1247540938, 1237650070), (65516907, 67927242), (115699504, 116763699),
    (98137611, 88739540), (83277813, 82812196), (134191775, 130456076),
    (153385558, 153559632), (140844971, 145360113), (4228414091, 4418017109),
    (2451590654, 2474960418), (1804035437, 1801141609), (775654265, 802474992),
    (3000680879, 3043852963), (2242973130, 2118238442), (2126128162, 2176238158),
    (1793022011, 1801213394),
)
BUDGET_2024 = (
    (204804516, 214518096), (109718762, 113649362), (141968799, 142196927),
    (240277881, 239597588), (91159767, 84846244), (127347590, 118916134),
    (74669730, 72211954), (175622666, 172658510), (146540153, 153362227),
    (1446187264, 1364659591), (68611757, 67959650), (131603730, 121937984),
    (112957847, 102101024), (88535367, 87003089), (144885855, 142484577),
    (174534560, 182250928), (148955537, 154967285), (5191858277, 5213417171),
    (2738295516, 2833939594), (1832582656, 1871814384), (808850823, 824376286),
    (3393570943, 3390764533), (2330755658, 2411938860), (2207853560, 2339113566),
    (1893961431, 1950111670),
)
BUDGET_2025 = (
    (210793715, 225831778), (118092449, 121648906), (155202867, 171234572),
    (266180922, 270820627), (96964993, 94720598), (138686303, 143454111),
    (70541938, 72899182), (275662981, 283208145), (140247216, 156853772),
    (1613643111, 1627945819), (71886036, 72893153), (145895402, 154396269),
    (117407642, 111570318), (97255538, 97322927), (164880559, 164939422),
    (193008623, 208436199), (150541918, 163048774), (5520282351, 5756852558),
    (2813701524, 3034725891), (1861944796, 1939749614), (889309318, 900883143),
    (3500626444, 3720390911), (2269676426, 2618959846), (2283712289, 2536871117),
    (2072800648, 2153412335),
)
BUDGETS = {
    2023: (BUDGET_2023, "https://rosstat.gov.ru/storage/mediabank/osn-01-2024.pdf#page=265"),
    2024: (BUDGET_2024, "https://rosstat.gov.ru/storage/mediabank/osn-01-2025.pdf#page=256"),
    2025: (BUDGET_2025, BUDGET_SOURCE),
}
BUDGET_CFO_PRINTED = {
    2023: (7448265019, 7616412580),
    2024: (8820240056, 8748738343),
    2025: (9547174564, 9898077130),
}

# 2024 Rosstat population balance (start, end, average, natural change, migration).
POPULATION_2024 = (
    (1500659, 1482025, 1491342, -11708, -6926),
    (1142404, 1132795, 1137600, -8990, -619),
    (1309942, 1297936, 1303939, -13078, 1072),
    (2273417, 2260045, 2266731, -17692, 4320),
    (905900, 898490, 902195, -8689, 1279),
    (1068410, 1066601, 1067505, -6120, 4311),
    (566266, 560825, 563546, -5279, -162),
    (1060892, 1049783, 1055337, -8706, -2403),
    (1116265, 1108295, 1112280, -8843, 873),
    (8651260, 8775735, 8713497, -25417, 149892),
    (692486, 686181, 689334, -6506, 201),
    (1082231, 1074402, 1078316, -10165, 2336),
    (863987, 857096, 860542, -8277, 1386),
    (956292, 946657, 951475, -9217, -418),
    (1199747, 1190574, 1195160, -11760, 2587),
    (1471140, 1456791, 1463965, -13578, -771),
    (1187558, 1180174, 1183866, -9798, 2414),
    (13149803, 13274285, 13212044, 4773, 119709),
    (13840352, 13876648, 13858500, -69493, 105789),
    (16624081, 16589069, 16606575, -80443, 45431),
    (10251083, 10310935, 10281009, 53434, 6418),
    (28540832, 28408677, 28474755, -170673, 38518),
    (12262295, 12282737, 12272516, -34810, 55252),
    (16567143, 16492894, 16530019, -88131, 13882),
    (7866344, 7860278, 7863311, -30288, 24222),
)
BIRTH_RATES_2024 = (
    6.2, 6.5, 6.2, 7.0, 6.9, 7.5, 7.4, 6.9, 6.7, 8.2, 6.5, 5.9, 5.7,
    6.2, 6.7, 6.0, 7.2, 9.2, 7.6, 8.1, 12.4, 7.7, 9.3, 8.4, 9.3,
)

INDICATORS = {
    # source, code, subsection, original unit -> delivered multiplier
    "pop": (SOCIO1, "Y477110461", "CD", 1_000),
    "average_pop": (SOCIO1, "Y477110373", "CD", 1_000),
    "birth_rate": (SOCIO1, "Y477110231", "CD", 1 / 1_000),
    "death_rate": (SOCIO1, "Y477110232", "CD", 1 / 1_000),
    "net_rate": (SOCIO1, "Y477110197", "CD", 1 / 10_000),
    "women_per_man": (SOCIO1, "Y477110371", "CD", 1 / 1_000),
    "age_young": (SOCIO1, "Y477110051", "CD", 1 / 100),
    "age_work": (SOCIO1, "Y477110050", "CD", 1 / 100),
    "age_old": (SOCIO1, "Y477110052", "CD", 1 / 100),
    "tfr": (SOCIO1, "Y477110402", "CD", 1),
    "life_expectancy": (SOCIO1, "Y477110256", "CD", 1),
    "employment": (SOCIO2, "Y477110372", "CD", 1_000),
    "unemployment_rate": (SOCIO2, "Y477110418", "CD", 1 / 100),
    "salary": (SOCIO3, "Y477110378", "CD", 1),
    "grp": (SOCIAL, "Y477130001", "Млрд руб.", 1_000_000_000),
}


def _write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _json_vector(values: np.ndarray) -> list:
    return [float(value) if np.isfinite(value) else None for value in values]


def _publication_indicator(frame: pd.DataFrame, code: str, subsection: str,
                           scale: float, years: range) -> np.ndarray:
    selection = frame.loc[
        frame["indicator_code"].eq(code) & frame["subsection"].eq(subsection)
        & frame["object_name"].isin(PUBLICATION_NAMES),
        ["year", "object_name", "indicator_value"],
    ].copy()
    selection["year"] = pd.to_numeric(selection["year"], errors="raise")
    selection["indicator_value"] = pd.to_numeric(selection["indicator_value"], errors="coerce")
    # Pivot deliberately raises on conflicting duplicate keys.
    series = selection.pivot(index="year", columns="object_name", values="indicator_value")
    return series.reindex(index=years, columns=PUBLICATION_NAMES).to_numpy() * scale


def _last_observed(values: np.ndarray, pos: int) -> np.ndarray:
    result = np.full(values.shape[1], np.nan)
    for row in values[:pos + 1]:
        result = np.where(np.isfinite(row), row, result)
    return result


def _harmonize_eastern_rates(frame: pd.DataFrame, observed: dict, status: dict, years: range) -> None:
    """Rebuild rates that use pre-2018 boundaries from current member regions."""
    codes = {INDICATORS[key][1]: key for key in ("average_pop", "birth_rate", "death_rate", "net_rate")}
    member_rows = frame.loc[
        frame["indicator_code"].isin(codes) & frame["object_level"].eq("Регион"),
        ["year", "object_oktmo", "indicator_code", "indicator_value"],
    ].copy()
    member_rows["year"] = pd.to_numeric(member_rows["year"], errors="raise")
    member_rows["indicator_value"] = pd.to_numeric(member_rows["indicator_value"], errors="coerce")
    for pos in (23, 24):
        members = {code.ljust(8, "0") for code in DISTRICT_CODES[pos - 18].split()}
        selected = member_rows.loc[member_rows["object_oktmo"].isin(members)]
        weights = selected.loc[selected["indicator_code"].eq(INDICATORS["average_pop"][1])]
        weights = weights.pivot(index="year", columns="object_oktmo", values="indicator_value")
        for code, key in codes.items():
            if key == "average_pop":
                continue
            rate = selected.loc[selected["indicator_code"].eq(code)]
            rate = rate.pivot(index="year", columns="object_oktmo", values="indicator_value")
            for reference in range(FIRST_YEAR, min(2019, years.stop)):
                if reference not in rate.index or reference not in weights.index:
                    continue
                p = weights.loc[reference].reindex(sorted(members)).to_numpy()
                r = rate.loc[reference].reindex(sorted(members)).to_numpy()
                row = years.index(reference)
                if np.isfinite(p).all() and np.isfinite(r).all() and p.sum() > 0:
                    observed[key][row, pos] = np.average(r, weights=p) * INDICATORS[key][3]
                    status[key][row, pos] = "estimate_fixed_geography"
                else:
                    observed[key][row, pos] = np.nan
                    status[key][row, pos] = "missing_geography"


def _nominal_nowcast(values: np.ndarray, years: range) -> np.ndarray:
    result = values.copy()
    for pos in range(1, len(years)):
        recent = values[max(0, pos - 4):pos]
        last = _last_observed(values, pos - 1)
        if len(recent) >= 2:
            with np.errstate(divide="ignore", invalid="ignore"):
                growth = np.log(recent[1:] / recent[:-1])
            growth = np.ma.median(np.ma.masked_invalid(growth), axis=0).filled(0.0)
        else:
            growth = np.zeros(values.shape[1])
        previous = np.where(np.isfinite(result[pos - 1]), result[pos - 1], last)
        carry_growth = np.exp(np.clip(growth, -0.15, 0.28))
        result[pos] = np.where(np.isfinite(values[pos]), values[pos], previous * carry_growth)
    return result


def _cohorts(pop: np.ndarray, sex_ratio: np.ndarray, groups: np.ndarray,
             group_year: int) -> np.ndarray | None:
    if not np.isfinite(np.column_stack([pop, sex_ratio, groups])).all():
        return None
    # Cutoffs come from the reference year in the Rosstat indicator notes.
    work_stop = (60, 55)
    if 2019 <= group_year <= 2020:
        work_stop = (61, 56)
    elif 2021 <= group_year <= 2022:
        work_stop = (62, 57)
    elif group_year >= 2023:
        work_stop = (63, 58)

    sex_totals = np.column_stack((pop / (1 + sex_ratio), pop * sex_ratio / (1 + sex_ratio)))
    group_totals = groups / groups.sum(axis=1, keepdims=True) * pop[:, None]
    # Positive seed with more women in the oldest broad group. IPF then
    # preserves total males/females and the three observed age group margins.
    weights = np.array([[0.51, 0.50, 0.42], [0.49, 0.50, 0.58]])
    counts = np.broadcast_to(weights, (len(pop), *weights.shape)).copy()
    for _ in range(30):
        counts *= sex_totals[:, :, None] / counts.sum(axis=2, keepdims=True)
        counts *= group_totals[:, None, :] / counts.sum(axis=1, keepdims=True)

    result = np.zeros((len(pop), 2, 111))
    for sex, stop in enumerate(work_stop):
        # Uniform within the first two broad bins. Exponentially declining
        # tail with 110+ collecting its open-ended remainder.
        tail = np.exp(-np.arange(111 - stop) / 12)
        tail[-1] /= -np.expm1(-1 / 12)
        result[:, sex, :16] = counts[:, sex, 0, None] / 16
        result[:, sex, 16:stop] = counts[:, sex, 1, None] / (stop - 16)
        result[:, sex, stop:] = counts[:, sex, 2, None] * (tail / tail.sum())
    if not np.allclose(result.sum(axis=(1, 2)), pop, rtol=0, atol=1e-5):
        raise ArithmeticError("Половозрастная реконструкция не совпала с контрольными итогами")
    return result


def _municipalities(frame: pd.DataFrame, typology: pd.DataFrame | None, year: int):
    frame = frame.loc[frame["region"].isin(NAMES[:18])].copy()
    frame["year"] = pd.to_numeric(frame["year"], errors="raise")
    for field in ("population", "births", "deaths", "migration"):
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    if frame.duplicated(["oktmo", "year"]).any():
        raise ValueError("Повторные ОКТМО и год в D01")

    # Use one common source year. Municipal population is as of January 1.
    eligible = frame.loc[frame["year"].le(year + 1) & frame["population"].gt(0)]
    source_year = int(eligible["year"].max()) if len(eligible) else None
    current = eligible.loc[eligible["year"].eq(source_year)].sort_values("oktmo")
    historic_type = {}
    if typology is not None:
        typed = typology.loc[typology["historical_reference_year"].le(year)]
        for row in typed.sort_values("historical_reference_year").itertuples(index=False):
            historic_type[(row.entity_id, row.region_name)] = (
                row.deepest_type, int(row.historical_reference_year),
            )

    result = [[] for _ in NAMES[:18]]
    regional_rows = []
    position = {name: index for index, name in enumerate(NAMES[:18])}
    for row in current.itertuples(index=False):
        if row.mun_type == "Город федерального значения":
            regional_rows.append({"name": row.region, "code": row.oktmo, "year": source_year,
                                  "pop": int(row.population)})
            continue
        ml03_type, ml03_year = historic_type.get((row.oktmo, row.region), (None, None))
        result[position[row.region]].append({
            "name": row.municipality, "code": row.oktmo, "pop": int(row.population),
            "pop_year": source_year, "pop_reference": "1 January",
            "municipality_type": row.mun_type,
            "ml03_type": ml03_type, "ml03_reference_year": ml03_year,
        })
    municipal_yearly = (
        frame.loc[frame["year"].le(year)]
        .groupby(["year", "region"])[["population", "births", "deaths", "migration"]]
        .sum(min_count=1).reset_index()
    )
    municipal_yearly = municipal_yearly.astype(object).where(municipal_yearly.notna(), None)
    return result, source_year, regional_rows, municipal_yearly.to_dict(orient="records")


def _education_od(frame: pd.DataFrame, year: int):
    if frame.duplicated(["year", "origin_region_code", "destination_region_code"]).any():
        raise ValueError("Повторные ребра СПО в исходных данных")
    if frame["indicator_value"].lt(0).any():
        raise ValueError("Отрицательные потоки СПО в исходных данных")

    frame = frame.loc[frame["year"].le(year)].copy()
    frame["origin"] = frame["origin_region_code"].map(OD_CODES)
    frame["destination"] = frame["destination_region_code"].map(OD_CODES)
    period = {}
    for reference, rows in frame.groupby("year"):
        known = rows["origin"].notna() & rows["destination"].notna()
        matched = rows.loc[known]
        flow = np.zeros((len(NAMES), len(NAMES)), dtype=np.int64)
        observed = flow.copy()
        pairs = (matched["origin"].to_numpy(dtype=int), matched["destination"].to_numpy(dtype=int))
        np.add.at(flow, pairs, matched["indicator_value"].to_numpy(dtype=int))
        np.add.at(observed, pairs, 1)
        if flow.sum() != matched["indicator_value"].sum():
            raise ArithmeticError("Итог OD после агрегации не сходится")
        period[int(reference)] = {
            "matrix": flow.tolist(),
            "observed_edges": observed.tolist(),
            "included_volume": int(flow.sum()),
            "excluded_volume": int(rows.loc[~known, "indicator_value"].sum()),
            "unmapped_codes": sorted(set(rows.loc[rows["origin"].isna(), "origin_region_code"])
                                     | set(rows.loc[rows["destination"].isna(), "destination_region_code"])),
        }
    return period


def prepare(tree: list[dict], read, out: Path, year: int = 2026) -> dict:
    """Return a JSON-compatible regional starting state and write its audit.

    `read` accepts a path in the supplied Git tree and returns its bytes.
    A historical start only uses reference years on or before that start.
    Historical releases can include later revisions to those observations.
    """
    if not isinstance(year, int) or not FIRST_YEAR <= year <= 2026:
        raise ValueError(f"Год начального состояния должен быть от {FIRST_YEAR} до 2026")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by_path = {entry["path"]: entry for entry in tree if entry.get("type", "blob") == "blob"}
    registry = {}
    assets = {}

    def fetch(path: str) -> bytes:
        entry = by_path[path]
        data = read(path)
        size = len(data)
        revision = hashlib.sha1(f"blob {size}\0".encode() + data).hexdigest()
        if size != entry.get("size", size) or revision != entry.get("sha", revision):
            raise ValueError(f"Размер или Git SHA не совпадает для {path}")
        digest = hashlib.sha256(data).hexdigest()
        expected = assets.get(path, {}).get("sha256")
        if expected and digest != expected:
            raise ValueError(f"SHA256 не совпадает с паспортом Stage II для {path}")
        registry[path] = {
            "path": path, "url": f"{REPO}/blob/main/{path}", "git_blob_sha": revision,
            "sha256": digest, "bytes": size,
            "classification": "metadata" if path == HANDOFF else "fact",
            "asset_id": assets.get(path, {}).get("asset_id"),
            "source_url": assets.get(path, {}).get("source_url"),
            "source_observation_version": assets.get(path, {}).get("member"),
        }
        return data

    with zipfile.ZipFile(io.BytesIO(fetch(HANDOFF))) as handoff:
        index = json.loads(handoff.read("dataset_index.json"))
        constraints = pd.read_parquet(io.BytesIO(handoff.read("methodological_constraints.parquet")))
    assets = {
        record["locator"]["path"]: record for record in index["assets"]
        if record["locator"]["type"] == "git"
    }
    registry[HANDOFF]["as_of"] = index["created_at"]

    def parquet(path: str) -> pd.DataFrame:
        frame = pd.read_parquet(io.BytesIO(fetch(path)))
        registry[path]["as_of"] = index["created_at"]
        registry[path]["rows"] = len(frame)
        registry[path]["schema"] = {key: str(dtype) for key, dtype in frame.dtypes.items()}
        expected = assets.get(path, {}).get("rows_actual")
        if expected is not None and len(frame) != expected:
            raise ValueError(f"Число строк не совпадает с паспортом Stage II для {path}")
        return frame

    # Legacy path is a byte-for-byte alias. Prefer the registered Stage II path.
    spo = next(path for path, asset in assets.items() if asset["role"] == "education_od_flows")
    if spo not in by_path:
        spo = SPO
    frames = {path: parquet(path) for path in (SOCIO1, SOCIO2, SOCIO3, SOCIAL)}
    demography = parquet(DEMOGRAPHY)
    try:
        education = parquet(spo)
    except FileNotFoundError:
        if spo == SPO:
            raise
        assets[SPO] = assets[spo]
        education = parquet(SPO)
    edu_history = _education_od(education, year)
    spo_source_year = max(edu_history, default=None)
    if ML03 in by_path and year >= 2017:
        try:
            typology = pd.read_csv(io.BytesIO(fetch(ML03)), dtype={"entity_id": str})
            registry[ML03].update(classification="estimate", as_of="ML03 V13.3", rows=len(typology))
        except FileNotFoundError:
            typology = None
    else:
        typology = None
    municipalities, municipal_year, city_rows, municipal_history = _municipalities(
        demography, typology, year,
    )

    years = range(FIRST_YEAR, year + 1)
    observed = {
        key: _publication_indicator(frames[path], code, subsection, scale, years)
        for key, (path, code, subsection, scale) in INDICATORS.items()
    }
    # Past district statistics often use the contemporaneous membership.
    # Record the published geography and flag break years for validation.
    source_status = {key: np.where(np.isfinite(value), "fact", "missing").astype("<U40")
                     for key, value in observed.items()}
    _harmonize_eastern_rates(frames[SOCIO1], observed, source_status, years)
    for key in ("revenue", "expenditure", "natural_change"):
        observed[key] = np.full((len(years), len(NAMES)), np.nan)
        source_status[key] = np.full((len(years), len(NAMES)), "missing", dtype="<U20")
    previous, pop, avg, natural, net = np.asarray(POPULATION_2024).T
    if 2023 in years:
        # This is the stock as of 1 Jan 2024, the same observation date as
        # the 2023 year-end stock in the rounded Rosstat regional yearbook.
        observed["pop"][years.index(2023)] = previous
    if 2024 in years:
        if not np.array_equal(pop - previous, natural + net):
            raise ArithmeticError("Опубликованный баланс населения 2024 не сходится")
        for key, values in (("pop", pop), ("average_pop", avg), ("natural_change", natural),
                            ("net_rate", net / avg),
                            ("birth_rate", np.asarray(BIRTH_RATES_2024) / 1_000)):
            observed[key][years.index(2024)] = values
            source_status[key][years.index(2024)] = "fact"
        source_status["net_rate"][years.index(2024)] = "estimate_from_exact_counts"
    for reference, (values, _) in BUDGETS.items():
        if reference in years:
            for key, column in zip(("revenue", "expenditure"), np.asarray(values).T):
                observed[key][years.index(reference)] = column * 1_000
                source_status[key][years.index(reference)] = "preliminary_fact"

    panel = {key: value.copy() for key, value in observed.items()}
    status = {key: np.asarray(value, dtype="<U40").copy() for key, value in source_status.items()}
    for key in ("salary", "grp", "employment"):
        panel[key] = _nominal_nowcast(observed[key], years)
        status[key][~np.isfinite(observed[key]) & np.isfinite(panel[key])] = "nowcast_trend"
    for key in ("revenue", "expenditure", "tfr", "life_expectancy", "unemployment_rate",
                "women_per_man", "age_young", "age_work", "age_old",
                "birth_rate", "death_rate", "net_rate"):
        for pos in range(len(years)):
            last = _last_observed(observed[key], pos)
            miss = ~np.isfinite(observed[key][pos]) & np.isfinite(last)
            panel[key][pos, miss] = last[miss]
            status[key][pos, miss] = "nowcast_carry"

    if 2024 in years:
        pos = years.index(2024)
        # Preserve the measured natural balance in 2024 and the ensuing nowcast.
        natural_rate = panel["natural_change"][pos] / panel["average_pop"][pos]
        panel["death_rate"][pos:] = panel["birth_rate"][pos] - natural_rate
        status["death_rate"][pos] = "estimate_from_natural_balance"
        if year > 2024:
            # Use a recent median so the exceptionally large 2024 migration
            # balance is not simply repeated in the two unobserved years.
            recent = observed["net_rate"][max(0, pos - 2):pos + 1]
            panel["net_rate"][pos + 1:] = np.ma.median(
                np.ma.masked_invalid(recent), axis=0,
            ).filled(np.nan)
            status["net_rate"][pos + 1:] = "nowcast_recent_median"

    for pos in range(1, len(years)):
        natural = panel["birth_rate"][pos] - panel["death_rate"][pos]
        change = natural + panel["net_rate"][pos]
        estimated = panel["pop"][pos - 1] * (1 + change / 2) / (1 - change / 2)
        missing = ~np.isfinite(panel["pop"][pos]) & np.isfinite(estimated)
        panel["pop"][pos, missing] = estimated[missing]
        status["pop"][pos, missing] = "nowcast_balance"
        avg = (panel["pop"][pos - 1] + panel["pop"][pos]) / 2
        missing_avg = ~np.isfinite(panel["average_pop"][pos]) & np.isfinite(avg)
        panel["average_pop"][pos, missing_avg] = avg[missing_avg]
        status["average_pop"][pos, missing_avg] = "estimate_midpoint"

    for output, rate in (("births", "birth_rate"), ("deaths", "death_rate"), ("net", "net_rate")):
        panel[output] = panel["average_pop"] * panel[rate]
        status[output] = np.where(
            np.isfinite(panel[output]), np.where(
                (status["average_pop"] == "fact") & (status[rate] == "fact"),
                "estimate_from_rounded_rate", "nowcast_from_rate",
            ), "missing",
        ).astype("<U40")
        status[output][status[rate] == "estimate_fixed_geography"] = "estimate_fixed_geography"

    if 2024 in years:
        pos = years.index(2024)
        status["deaths"][pos] = "estimate_from_natural_balance"
        panel["net"][pos] = np.asarray(POPULATION_2024)[:, 4]
        status["net"][pos] = "fact"
    calculated_natural = panel["births"] - panel["deaths"]
    missing_natural = ~np.isfinite(panel["natural_change"]) & np.isfinite(calculated_natural)
    panel["natural_change"][missing_natural] = calculated_natural[missing_natural]
    status["natural_change"][missing_natural] = np.where(
        (status["births"][missing_natural] == "estimate_from_rounded_rate")
        | (status["births"][missing_natural] == "estimate_fixed_geography"),
        "estimate_from_rates", "nowcast_from_rate",
    )

    released = {"pop": "человек на конец года", "average_pop": "человек, среднее за год",
                "births": "человек за год", "deaths": "человек за год",
                "net": "человек за год, внутреннее и международное сальдо вместе",
                "birth_rate": "родившихся за год на человека", "death_rate": "умерших за год на человека",
                "net_rate": "чистый годовой приток мигрантов на человека",
                "natural_change": "человек за год", "salary": "номинальные рубли в месяц",
                "grp": "номинальные рубли за год", "revenue": "номинальные рубли за год",
                "expenditure": "номинальные рубли за год", "employment": "человек",
                "unemployment_rate": "доля рабочей силы", "tfr": "детей на женщину",
                "life_expectancy": "лет"}
    history = {str(reference): {key: _json_vector(panel[key][pos]) for key in released}
               for pos, reference in enumerate(years)}
    history_status = {
        str(reference): {key: status[key][pos].tolist() for key in released}
        for pos, reference in enumerate(years)
    }

    registry["rosstat_population_2024"] = {
        "url": POP_OFFICIAL, "accessible_copy_url": POP_SOURCE,
        "as_of": "2025-03-14", "revision": "25-row extract of Rosstat 2024 components",
        "classification": "fact", "data_year": 2024,
    }
    registry["emiss_birth_rate_2024"] = {
        "url": "https://www.fedstat.ru/indicator/31269", "accessible_copy_url": BIRTH_RATE_SOURCE,
        "as_of": "2025-04-07", "classification": "fact", "data_year": 2024,
        "unit": "родившихся за год на 1000 человек",
    }
    for reference, (_, url) in BUDGETS.items():
        registry[f"rosstat_treasury_budget_{reference}"] = {
            "url": url, "as_of": f"{reference}-12-31", "data_year": reference,
            "revision": f"Росстат, Социально-экономическое положение России, январь {reference + 1}",
            "classification": "preliminary_fact",
            "unit": "тысяч рублей",
            "scope": "Консолидированные бюджеты субъектов. Округа — сумма бюджетов субъектов.",
        }
    registry["initialization"] = {
        "as_of": f"{year}-12-31", "classification": "estimate",
        "methods": {
            "nowcast_balance": "N1 = N0 × (1 + r/2)/(1 − r/2), r = b − d + m.",
            "nowcast_carry": "Последнее наблюдаемое значение или коэффициент, без будущих лет.",
            "nowcast_recent_median": "Для сальдо миграции медиана трёх последних доступных коэффициентов.",
            "estimate_fixed_geography": "Средневзвешенный по населению коэффициент субъектов "
                                         "в составе округа после изменения границ СФО и ДФО в 2018.",
            "estimate_from_exact_counts": "Число из опубликованного баланса / среднее население.",
            "nowcast_trend": "Последний уровень × exp(медиана до 3 годовых лог-приростов); "
                             "лог-прирост ограничен интервалом −0.15…0.28.",
            "estimate_from_rounded_rate": "Официальный округлённый коэффициент × среднее население.",
            "estimate_from_rates": "Разность расчётных рождений и смертей.",
            "estimate_from_natural_balance": "Рождения по наблюдаемому округлённому коэффициенту; "
                                             "смерти = рождения − опубликованный естественный прирост.",
            "estimate_midpoint": "Среднее арифметическое запаса населения начала и конца года.",
            "age_sex": "IPF по официальному соотношению полов и трём возрастным группам. "
                       "Внутри групп до старшего возраста равномерно, в старшей группе "
                       "экспоненциальная форма с масштабом 12 лет и открытой группой 110+. "
                       "Форма внутри групп — модельное предположение.",
            "edu_od": "Последняя наблюдаемая матрица СПО. Нулевые заполнители без наблюдения "
                      "отличает observed_edges; отложенные пары не считаются известными нулями.",
        },
        "fields": {
            key: {"path": path, "indicator": code, "subsection": subsection, "scale": scale}
            for key, (path, code, subsection, scale) in INDICATORS.items()
        },
        "units": released,
    }
    if spo_source_year is not None:
        registry["education_od"] = {
            "path": ML5_REPORT, "url": f"{REPO}/blob/main/{ML5_REPORT}",
            "classification": "fact" if spo_source_year == year else "nowcast_carry",
            "source_path": registry[SPO if SPO in registry else spo]["path"],
            "data_year": spo_source_year,
        }
    limitations = [
        "Население субъектов и округов берётся из региональной статистики Росстата. "
        "СФО и ДФО используют численность по опубликованной фиксированной географии и "
        "перевзвешенные демографические коэффициенты до 2019. ЮФО меняет состав в 2014; "
        "Москва меняет границы в 2012. Межгодовые сравнения через эти разрывы исключаются.",
        "Исторические значения ретроспективно пересмотрены. Даты первых публикаций наблюдений "
        "и доступность каждой ревизии в момент исторического старта не подтверждены.",
        "Отдельные региональные бюджетные регистры и межбюджетные проводки отсутствуют. "
        "Входные факты 2023–2025 относятся к консолидированным бюджетам субъектов. "
        "Агрегаты не являются бюджетами федеральных округов.",
        "Миграционное сальдо — общая опубликованная статистика, без разделения на внутреннее "
        "и международное. Матрица СПО отражает регионы предыдущего и текущего обучения.",
        "Веса муниципалитетов относятся к одному доступному году. Непокрытая часть территории "
        "или город Москва целиком отдельно учтены в аудите.",
        "ML03 добавляет историческую структурную типологию по коду ОКТМО и региону. "
        "Типы не представляют классификацию состояния на конец 2026.",
        "ML5 использует входные наблюдения СПО из общей базы. Состав и наблюдаемость "
        "потоков меняются по годам; опубликованные полные модели ML-5 и ML-6 не исполняются.",
    ]
    municipal_denominator = history.get(str(municipal_year - 1), {}).get("pop") if municipal_year else None
    municipality_coverage = []
    for i, items in enumerate(municipalities):
        population = sum(item["pop"] for item in items)
        total = municipal_denominator[i] if municipal_denominator is not None else None
        municipality_coverage.append({
            "territory": NAMES[i], "n": len(items), "reported_population": population,
            "compared_regional_population": total,
            "reported_share_of_regional_population": population / total if total and items else None,
        })
    audit = {
        "year": year,
        "history_starts": [ref for ref, row in history.items()
                           if all(value is not None for key in ("pop", "births", "deaths",
                                                                  "net", "salary", "grp")
                                  for value in row[key])],
        "history_status": history_status,
        "comparability_breaks": {
            "2012": {"territories": ["Москва", "Московская область"], "reason": "изменение границ"},
            "2014": {"territories": ["ЮФО"], "reason": "изменение географии источника"},
            "2022": {"territories": list(NAMES), "reason": "пересчёт населения и коэффициентов ВПН-2020"},
        },
        "municipal_coverage": municipality_coverage,
        "municipal_reference": f"{municipal_year}-01-01" if municipal_year is not None else None,
        "municipal_source_has_regional_totals": city_rows,
        "municipal_reported_sums_by_year": municipal_history,
        "education_od": {str(ref): x for ref, x in edu_history.items()},
        "handoff_as_of": index["created_at"],
        "handoff_catalog_assets": len(index["assets"]),
        "handoff_constraints": constraints.to_dict(orient="records"),
        "budget_cfo_reconciliation_rub": {
            str(reference): dict(zip(("revenue", "expenditure"), (
                (np.asarray(values[:18]).sum(axis=0) - BUDGET_CFO_PRINTED[reference]) * 1_000
            ).tolist()))
            for reference, (values, _) in BUDGETS.items() if reference in years
        },
        "release_assets_not_loaded": [
            {"asset_id": item["asset_id"], "locator": item["locator"],
             "source_url": item.get("source_url"), "sha256": item["sha256"]}
            for item in index["assets"] if item["locator"]["type"] == "release"
        ],
        "limitations": limitations,
    }
    _write_json(out / "source_registry.json", registry)
    _write_json(out / "data_audit.json", audit)
    _write_json(out / "historical_panel.json", history)

    initial = history[str(year)].copy()
    initial.update(
        year=year, names=list(NAMES), municipalities=municipalities,
        history=history, history_status=history_status, education_by_year=audit["education_od"],
        edu_od=edu_history[spo_source_year]["matrix"] if spo_source_year else None,
        edu_od_observed=edu_history[spo_source_year]["observed_edges"] if spo_source_year else None,
        edu_od_year=spo_source_year,
        history_starts=audit["history_starts"],
        data_limitations=limitations,
    )
    cohorts = _cohorts(panel["pop"][-1], panel["women_per_man"][-1],
                       np.column_stack([panel[key][-1] for key in ("age_young", "age_work", "age_old")]),
                       min(year, 2023))
    if cohorts is not None:
        initial["age_sex"] = cohorts.tolist()
    return initial
