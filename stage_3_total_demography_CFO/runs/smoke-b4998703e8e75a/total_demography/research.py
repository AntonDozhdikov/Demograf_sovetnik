"""Reconcile immutable research artifacts with the aggregate simulation."""

import csv
import hashlib
import io
import json
import math
import re
import tempfile
import zipfile
from collections import defaultdict
from itertools import combinations
from pathlib import PurePosixPath
from statistics import median

from .common import write
from .data import ML03, NAMES, OD_CODES, PUBLICATION_NAMES


REPOSITORY = "https://github.com/AntonDozhdikov/Demograf_sovetnik"
ML1 = "c82ad23c2187fe5b40b05c32b556c87ddca81d72"
ML2 = "82c5ec88c62317897d4c05047848498ad4f8a874"
TRIAD = "e6bfdff9f9f0060cee771403d18b31ca6eff2d3b"
EDUCATION = "27f0b6d25226a77282813683b736a7bd7ad9da54"
ML5 = "ded247da90aaef985af7c56103af208fa2701be0"
ML5_GATES = "383bf640519a7c0f90503521557ac7dae65ecf4b"
TRIAD_ROOT = (
    "research/triad_ru/r632/checkpoints/PILOT1/R632_GITCLI_DURABLE_V6_20261125/files"
)
EDUCATION_PATH = "research/education_mobility/data"
OD_PATH = f"{EDUCATION_PATH}/fact_education_od.parquet"
VO_PATH = f"{EDUCATION_PATH}/fact_education_panel.parquet"
AUDIT_PATH = "stage2/ml01_migration/validation/v4_predictions_audit_20261027"
ML2_ROOT = "stage2/ml02_demography"
ML5_PATH = (
    "stage2/ml05_education/v10.2/20261124-184818730468-a50a10cc/ML5_RUN_MANIFEST_V10_2.json"
)

_RETENTION_CENTER = .60
_UNCERTAINTY_DEFAULT = .08
_RATE_SERIES = {"births": "birth_rate", "deaths": "death_rate", "net": "net_rate", "tfr": "tfr"}
_COMMIT_DATE = {
    ML1: "2026-10-29T18:29:20Z",
    ML2: "2026-11-02T12:38:53Z",
    TRIAD: "2026-12-03T13:18:52Z",
    EDUCATION: "2026-12-02T06:23:13Z",
    ML5: "2026-11-24T18:54:03Z",
}


def _normalized_name(name):
    key = "".join(c for c in name.lower().replace("ё", "е") if c.isalpha())
    return "москва" if key in {"городмосква", "гмосква"} else key


def _location_indices(names):
    indices = {_normalized_name(name): i for i, name in enumerate(names)}
    for abbreviation, publication in zip(NAMES[18:], PUBLICATION_NAMES[18:]):
        keys = _normalized_name(abbreviation), _normalized_name(publication)
        for key in keys:
            if key in indices:
                indices.update(dict.fromkeys(keys, indices[key]))
                break
    return indices


def _territories(names):
    indices = _location_indices(names)
    return {code: indices[_normalized_name(NAMES[index])] for code, index in OD_CODES.items()
            if _normalized_name(NAMES[index]) in indices}


def _source(registry, key, read_ref, ref, path, kind, parse):
    record = {
        "commit": ref, "path": path, "url": f"{REPOSITORY}/blob/{ref}/{path}",
        "type": kind, "revision_date": _COMMIT_DATE.get(ref),
    }
    registry["sources"][key] = record
    try:
        payload = read_ref(ref, path)
        record["sha256"] = hashlib.sha256(payload).hexdigest()
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        record.update(status="unavailable", detail=str(error)[:250])
        return None
    try:
        result = parse(payload)
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, ImportError) as error:
        record.update(status="unreadable", detail=str(error)[:250])
        return None
    record["status"] = "read"
    return result


def _value(table, field, index):
    try:
        value = float(table[field][index])
        return value if math.isfinite(value) else None
    except (IndexError, KeyError, TypeError, ValueError):
        return None


def _rate(table, field, index):
    reported = _value(table, _RATE_SERIES[field], index)
    if reported is not None or field == "tfr":
        return reported
    cases = _value(table, field, index)
    pop = _value(table, "average_pop", index) or _value(table, "pop", index)
    if cases is None or pop is None or pop <= 0:
        return None
    return cases / pop


def _historical_rates(history, field, index, positive=False):
    points = []
    for year, row, status in history:
        labels = status.get(_RATE_SERIES[field], status.get(field))
        if labels is not None and (index >= len(labels) or not labels[index].startswith(
            ("fact", "preliminary_fact", "estimate_from", "estimate_fixed_geography")
        )):
            continue
        rate = _rate(row, field, index)
        if rate is not None and (not positive or rate > 0):
            points.append((year, rate))
    return points


def _clip(value, low, high):
    return min(high, max(low, value))


def _annual_log_step(points):
    """Ensemble of no change, recent annual growth and a robust five-point trend."""
    logs = [(year, math.log(rate)) for year, rate in points[-5:]]
    if len(logs) < 2:
        return 0.
    short = median((b - a) / (y - x) for (x, a), (y, b) in zip(logs, logs[1:]))
    robust = median((b - a) / (y - x) for (x, a), (y, b) in combinations(logs, 2))
    return _clip(.50 * short + .25 * robust, math.log(.98), math.log(1.02))


def _rolling_rate_errors(points):
    errors = []
    for i, (year, rate) in enumerate(points):
        if i >= 2 and year - points[i - 1][0] == 1:
            estimate = points[i - 1][1] * math.exp(_annual_log_step(points[:i]))
            errors.append(abs(estimate / rate - 1.))
    return errors


def _vital_parameters(data, history):
    result = []
    for index in range(len(data["names"])):
        tfr = _historical_rates(history, "tfr", index, positive=True)
        fertility_field = "tfr" if len(tfr) >= 2 else "births"
        births = tfr if fertility_field == "tfr" else _historical_rates(
            history, "births", index, positive=True
        )
        deaths = _historical_rates(history, "deaths", index, positive=True)
        errors = _rolling_rate_errors(births) + _rolling_rate_errors(deaths)
        # When regional errors are sparse, pool against an explicit default forecast scale.
        dispersion = math.sqrt((sum(min(e, .5) ** 2 for e in errors)
                                + 3 * _UNCERTAINTY_DEFAULT ** 2) / (len(errors) + 3))
        result.append({
            "fertility_trend": _clip(math.expm1(_annual_log_step(births)), -.02, .02),
            "mortality_trend": _clip(math.expm1(_annual_log_step(deaths)), -.02, .02),
            "uncertainty": _clip(dispersion, .005, .25),
            "birth_years": [year for year, _ in births],
            "fertility_field": fertility_field,
            "death_years": [year for year, _ in deaths],
            "rolling_errors": len(errors),
        })
    return result


def _fact_value(row, status, field, index):
    labels = status.get(field, ())
    if index < len(labels) and labels[index].startswith(
        ("fact", "preliminary_fact", "estimate_fixed_geography")
    ):
        return _value(row, field, index)
    return None


def _migration_features(history, size):
    features = {}
    for year, row, status in history:
        vectors = []
        for field in ("salary", "unemployment_rate", "grp"):
            values = [_fact_value(row, status, field, i) for i in range(size)]
            if field == "grp":
                population = [_fact_value(row, status, "pop", i) for i in range(size)]
                values = [value / pop if value and pop and pop > 0 else None
                          for value, pop in zip(values, population)]
            if field != "unemployment_rate":
                values = [math.log(value) if value and value > 0 else None for value in values]
            available = [value for value in values if value is not None]
            center = median(available) if available else 0.
            vectors.append([value - center if value is not None else None for value in values])
        for i, vector in enumerate(zip(*vectors)):
            if None not in vector:
                features[i, year] = vector
    return features


def _migration_factor_adjustments(data, history):
    """Test a local aggregate adaptation of the ML-1 economic factor groups."""
    import numpy as np

    size = len(data["names"])
    features = _migration_features(history, size)
    rates = [_historical_rates(history, "net", i) for i in range(size)]
    samples = []
    for i, points in enumerate(rates):
        for j, (year, rate) in enumerate(points):
            # Keep the 2022 census break and later observations outside factor selection.
            x = features.get((i, year - 1))
            if year <= 2021 and x is not None and j >= 3 and points[j - 1][0] == year - 1:
                lag = median(value for _, value in points[max(0, j - 5):j])
                samples.append((year, x, rate - lag))
    diagnostics = {
        "status": "inertial_fallback", "validation_years": [], "validation_rows": 0,
        "features": ["relative_log_wage", "relative_unemployment", "relative_log_grp_per_capita"],
        "last_factor_fit_target": max((row[0] for row in samples), default=None),
    }
    if not samples:
        return {}, diagnostics

    def fit(subset):
        _, x, y = zip(*subset)
        x = np.asarray(x)
        scale = np.maximum(np.std(x, axis=0), [0.05, 0.005, 0.05])
        x = x / scale
        penalty = 10. * np.eye(x.shape[1])
        return np.linalg.solve(x.T @ x + penalty, x.T @ y) / scale

    errors = []
    for year in sorted({year for year, _, _ in samples}):
        train = [row for row in samples if row[0] < year]
        valid = [row for row in samples if row[0] == year]
        if len(train) < 8 * len(diagnostics["features"]) or len(valid) < 10:
            continue
        coefficients = fit(train)
        diagnostics["validation_years"].append(year)
        errors.extend((abs(y), abs(y - float(coefficients @ x))) for _, x, y in valid)
    if errors:
        inertial, factors = np.asarray(errors).mean(axis=0).tolist()
        diagnostics.update(validation_rows=len(errors), inertial_mae=inertial, factor_mae=factors)
    if len(diagnostics["validation_years"]) < 3 or diagnostics["factor_mae"] >= .98 * diagnostics["inertial_mae"]:
        return {}, diagnostics

    coefficients = fit(samples)
    base = int(data["year"])
    latest = {
        i: max((year for j, year in features if j == i and base - 3 <= year < base), default=None)
        for i in range(size)
    }
    adjustments = {
        i: _clip(float(coefficients @ features[i, year]), -.005, .005)
        for i, year in latest.items() if year is not None
    }
    diagnostics.update(
        status="integrated_aggregate_factor_associations" if adjustments else "inertial_fallback",
        factor_reference_years=sorted({latest[i] for i in adjustments}),
        bounded_adjustment_per_resident=.005, applied_territories=len(adjustments),
    )
    return adjustments, diagnostics


def _migration_parameters(data, history, adjustments):
    rates = []
    coverage = []
    for index in range(len(data["names"])):
        tail = _historical_rates(history, "net", index)[-5:]
        rates.append(median(rate for _, rate in tail) if tail else _rate(data, "net", index))
        coverage.append([year for year, _ in tail])
    present = [rate for rate in rates if rate is not None]
    center = median(present) if present else 0.
    scale = max(.002, 1.4826 * median([abs(rate - center) for rate in present] or [0.]))
    return [
        {
            "migration_prior": math.tanh((rate + adjustments.get(i, 0.) - center) / scale)
            if rate is not None else 0.,
            "net_rate": rate,
            "factor_adjustment": adjustments.get(i),
            "history_years": years,
            "source": "historical_series" if years else ("base_state" if rate is not None else "neutral"),
        }
        for i, (rate, years) in enumerate(zip(rates, coverage))
    ]


def _od_parquet(payload):
    import pyarrow.parquet as pq

    columns = [
        "year", "source_year", "origin_code", "destination_code", "value", "direction",
        "measure", "coverage_status", "value_status", "evidence_class",
    ]
    return pq.read_table(io.BytesIO(payload), columns=columns).to_pylist()


def _education_matrix(rows, territories, size, base_year):
    quality_rows = [
        row for row in rows
        if row["year"] is not None and row["year"] < base_year
        and row["source_year"] is not None and row["source_year"] <= base_year
        and row["measure"] == "admission_transition" and row["evidence_class"] == "observed"
        and row["coverage_status"] == "campaign_crosschecked"
        and row["value_status"] in {"observed", "observed_zero"}
        and row["direction"] in {"local", "interregional"}
    ]
    if not quality_rows:
        raise ValueError("Нет проверенных сопоставимых кампаний СПО до стартового года")
    year = max(row["year"] for row in quality_rows)
    matrix = [[0] * size for _ in range(size)]
    count = [[0] * size for _ in range(size)]
    counted = set()
    source_years = set()
    excluded_codes = set()
    for row in quality_rows:
        if row["year"] != year:
            continue
        origin, destination = row["origin_code"], row["destination_code"]
        if origin not in territories or destination not in territories:
            excluded_codes.update({origin, destination} - territories.keys())
            continue
        pair = (origin, destination)
        value = row["value"]
        if pair in counted or value is None or value < 0:
            raise ValueError(f"Дубликат или недопустимое значение СПО {year}, {pair}")
        counted.add(pair)
        source_years.add(row["source_year"])
        i, j = territories[origin], territories[destination]
        matrix[i][j] += value
        count[i][j] += 1
    expected = {(a, b) for a in territories for b in territories}
    if expected != counted:
        raise ValueError(f"Не хватает {len(expected - counted)} пар исходных территорий СПО в {year} г.")
    return matrix, count, {
        "campaign_year": year, "source_year": sorted(source_years), "observed_pairs": len(counted),
        "excluded_codes": sorted(excluded_codes), "cross_boundary_count": sum(
            matrix[i][j] for i in range(size) for j in range(size) if i != j
        ),
    }


def _graduate_parquet(payload):
    import pyarrow.parquet as pq

    filters = [
        ("territory_level", "=", "region"), ("education_level", "=", "all"),
        ("education_form", "=", "all"), ("funding", "=", "all"),
        ("measure", "=", "graduates"), ("sector", "=", "VO"),
    ]
    columns = ["year", "territory_code", "value"]
    return pq.read_table(io.BytesIO(payload), columns=columns, filters=filters).to_pylist()


def _graduate_counts(rows, territories, size, base_year):
    if not any(row["year"] < base_year for row in rows):
        return {"status": "no_prior_observation"}
    year = max(row["year"] for row in rows if row["year"] < base_year)
    values = {}
    code_counts = [0] * size
    graduates = [None] * size
    for row in rows:
        code = row["territory_code"]
        if row["year"] != year or code not in territories or row["value"] is None:
            continue
        if code in values:
            raise ValueError(f"Дубликат ВО {year}, {code}")
        values[code] = row["value"]
        index = territories[code]
        code_counts[index] += 1
        graduates[index] = (graduates[index] or 0.) + float(row["value"])
    expected = [sum(i == index for i in territories.values()) for index in range(size)]
    return {
        "status": "coverage_audit", "year": year,
        "graduates_reported": graduates, "source_units": code_counts, "expected_units": expected,
        "note": "Суммы только наблюдаемых записей ВО; охват неполных агрегатов указан отдельно.",
    }


def _ml2_audit(payload):
    from openpyxl import load_workbook

    book = load_workbook(io.BytesIO(payload), read_only=True, data_only=True)
    by_year = defaultdict(lambda: {"regions": 0, "observed": 0., "abs_error": 0.})
    try:
        sheet = book["Региональные_ошибки"]
        rows = sheet.values
        headers = next(rows)
        for values in rows:
            row = dict(zip(headers, values))
            if row["horizon"] == 1:
                bucket = by_year[row["target_year"]]
                bucket["regions"] += 1
                bucket["observed"] += row["P_real"]
                bucket["abs_error"] += abs(row["region_error_component"])
    finally:
        book.close()
    return {
        str(year): {
            "covered_regions": value["regions"],
            "population_weighted_abs_relative_error": value["abs_error"] / value["observed"],
        }
        for year, value in sorted(by_year.items()) if value["observed"] > 0
    }


def _read_triad_archive(manifest, read_ref, stream, report):
    root = TRIAD_ROOT.rsplit("/files", 1)[0] + "/objects/"
    parts = manifest["parts"]
    if not isinstance(parts, list) or not parts or not re.fullmatch(r"[a-f0-9]{64}", manifest["sha256"]):
        raise ValueError("Недопустимый манифест TRIAD")
    total = hashlib.sha256()
    report["parts_verified"] = 0
    for position, part in enumerate(parts):
        path, expected, size = part["path"], part["sha256"], part["size"]
        report["last_part"] = path
        if path != f"{root}{manifest['sha256']}/{position:06d}-{expected}.part":
            raise ValueError("Части TRIAD не соответствуют пути и порядку в манифесте")
        if not re.fullmatch(r"[a-f0-9]{64}", expected) or size <= 0:
            raise ValueError("Недопустимое описание части TRIAD")
        chunk = read_ref(TRIAD, path)
        if len(chunk) != size or hashlib.sha256(chunk).hexdigest() != expected:
            raise ValueError(f"Контроль размера или SHA256 не пройден для части {position}")
        report["parts_verified"] += 1
        total.update(chunk)
        stream.write(chunk)
    if stream.tell() != manifest["size"] or total.hexdigest() != manifest["sha256"]:
        raise ValueError("Контроль размера или SHA256 всего архива TRIAD не пройден")
    report["archive_verified"] = True
    stream.seek(0)


_TRIAD_COLUMNS = {
    "region": ("region", "region_name", "region_group", "territory_name"),
    "target": ("component", "target", "target_variable"),
    "origin": ("origin_year", "origin", "forecast_origin"),
    "year": ("target_year", "forecast_year"),
    "horizon": ("horizon", "h"),
    "prediction": ("ru_advanced", "forecast", "prediction", "advanced_prediction", "triad_prediction",
                   "y_pred", "yhat", "triad_seed_pred", "q50"),
    "level": ("level", "territory_level"),
    "cutoff": ("cutoff_year", "information_cutoff_year"),
    "history_max": ("history_max_year",),
    "protocol": ("protocol",),
}
_TRIAD_TARGETS = {
    "BIRTHS", "DEATHS", "BIRTH_RATE", "DEATH_RATE", "TFR",
    "CRUDE_BIRTH_RATE", "CRUDE_DEATH_RATE",
}
_TRIAD_PRETEST = "r63_temporal_pretest_oof.csv"


def _triad_forecasts(archive, names):
    import pyarrow.parquet as pq

    geography = _location_indices(names)
    combined = defaultdict(list)
    files = []
    preferred = [entry for entry in archive.infolist()
                 if PurePosixPath(entry.filename).name == "r63_advanced_predictions.parquet"]
    for member in preferred or archive.infolist():
        path = PurePosixPath(member.filename)
        leaf = path.name.lower()
        if member.is_dir() or path.suffix.lower() != ".parquet":
            continue
        if not any(token in leaf for token in ("pred", "forecast", "backtest")):
            continue
        with archive.open(member) as source:
            parquet = pq.ParquetFile(source)
            schema = set(parquet.schema_arrow.names)
            columns = {
                key: next((column for column in aliases if column in schema), None)
                for key, aliases in _TRIAD_COLUMNS.items()
            }
            if not all(columns[k] for k in ("region", "target", "origin", "year", "prediction", "cutoff")):
                continue
            files.append(member.filename)
            for batch in parquet.iter_batches(columns=[c for c in columns.values() if c]):
                for values in batch.to_pylist():
                    row = {key: values.get(column) for key, column in columns.items()}
                    region = geography.get(_normalized_name(str(row["region"])))
                    target = str(row["target"]).upper()
                    if region is None or target not in _TRIAD_TARGETS:
                        continue
                    if row["level"] and str(row["level"]).lower() not in {
                        "region", "district", "federal_district", "subject",
                    }:
                        continue
                    # The group name alone can refer to a municipality's parent region.
                    if columns["region"] == "region_group" and columns["level"] is None:
                        continue
                    if row["protocol"] and str(row["protocol"]).upper() not in {
                        "ROLLING_TIME", "TEMPORAL", "TEMPORAL_TEST", "FUTURE",
                    }:
                        continue
                    origin, year = row["origin"], row["year"]
                    if not (isinstance(origin, int) and isinstance(year, int) and 1 <= year - origin <= 30):
                        continue
                    if row["horizon"] is not None and row["horizon"] != year - origin:
                        continue
                    if not isinstance(row["cutoff"], int) or row["cutoff"] > origin:
                        continue
                    if row["history_max"] is not None and row["history_max"] > row["cutoff"]:
                        continue
                    predicted = row["prediction"]
                    if not isinstance(predicted, (int, float)) or not math.isfinite(predicted) or predicted <= 0:
                        continue
                    combined[(region, target, origin, year)].append(predicted)
    return combined, files


def _triad_pretest_errors(archive, data, history):
    if _TRIAD_PRETEST not in archive.namelist():
        return {}
    base = int(data["year"])
    geography = _location_indices(data["names"])
    actual = {
        (i, year): rate
        for i in range(len(data["names"]))
        for year, rate in _historical_rates(history, "tfr", i, positive=True)
    }
    errors = defaultdict(set)
    with archive.open(_TRIAD_PRETEST) as member, io.TextIOWrapper(member, encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            # Alpha zero is the archive's uncorrected causal baseline. Its repeated
            # copies for alternative expert families must not add observations.
            if row["task"] != "region|TFR|1|ROLLING_TIME" or float(row["alpha"]) != 0.:
                continue
            origin, year = int(row["origin_year"]), int(row["target_year"])
            region = geography.get(_normalized_name(row["region_group"]))
            key = region, year
            if year != origin + 1 or year >= base or key not in actual:
                continue
            error = float(row["base_ae"])
            if math.isfinite(error) and error >= 0:
                errors[key].add(error)
    return {
        key: min(.5, next(iter(values)) / actual[key])
        for key, values in errors.items() if len(values) == 1
    }


def _triad_evidence(archive, data, history, report):
    evidence_name = "ML4_EVIDENCE_V381_R63.zip"
    if evidence_name not in archive.namelist():
        return (*_triad_forecasts(archive, data["names"]), _triad_pretest_errors(archive, data, history))
    with archive.open("run_manifest.json") as run_manifest:
        run = json.load(run_manifest)
    report["run"] = {key: run.get(key) for key in (
        "version", "profile", "status", "r63_scientific_gate", "r63_predictions",
    )}
    expected = run["files"][evidence_name]
    with archive.open(evidence_name) as evidence, tempfile.TemporaryFile() as container:
        calculated = hashlib.sha256()
        while chunk := evidence.read(4 * 1024 * 1024):
            calculated.update(chunk)
            container.write(chunk)
        if calculated.hexdigest() != expected:
            raise ValueError("Контроль SHA256 вложенного архива доказательств TRIAD не пройден")
        report["evidence_sha256"] = expected
        with zipfile.ZipFile(container) as inner:
            if "r63_advanced_predictions.parquet" not in inner.namelist():
                raise ValueError("В архиве отсутствует r63_advanced_predictions.parquet")
            return (*_triad_forecasts(inner, data["names"]), _triad_pretest_errors(inner, data, history))


def _apply_triad_forecasts(combined, errors, data, registry):
    base = int(data["year"])
    forecast = {key: median(series) for key, series in combined.items()}
    integrated = {"uncertainty": 0, "fertility_trend": 0, "mortality_trend": 0}
    for region, item in enumerate(registry["territories"]):
        pretest = sorted((year, error) for (i, year), error in errors.items() if i == region and year < base)
        residuals = [error for _, error in pretest]
        if residuals:
            history_weight = max(3, item["rolling_errors"])
            historical = data["uncertainty"][region]
            variance = history_weight * historical ** 2 + sum(e ** 2 for e in residuals)
            dispersion = math.sqrt(variance / (history_weight + len(residuals)))
            data["uncertainty"][region] = item["uncertainty"] = _clip(dispersion, .005, .25)
            item["triad_rolling_errors"] = len(residuals)
            item["triad_error_years"] = [year for year, _ in pretest]
            integrated["uncertainty"] += 1
        for field, targets in (
            ("fertility_trend", ("TFR", "BIRTH_RATE", "CRUDE_BIRTH_RATE")),
            ("mortality_trend", ("DEATH_RATE", "CRUDE_DEATH_RATE")),
        ):
            matches = [
                (targets.index(target), -origin, target, forecast[(i, target, origin, year + 1)] / prediction)
                for (i, target, origin, year), prediction in forecast.items()
                if i == region and target in targets and origin < base and year == base
                and (i, target, origin, base + 1) in forecast
            ]
            if matches:
                _, negative_origin, target, ratio = min(matches)
                data[field][region] = item[field] = _clip(ratio - 1., -.02, .02)
                item.setdefault("triad_trends", {})[field] = {"target": target, "origin_year": -negative_origin}
                integrated[field] += 1
    return integrated


def _integrate_triad(data, history, registry, read_ref, manifest, report):
    try:
        with tempfile.TemporaryFile() as stream:
            _read_triad_archive(manifest, read_ref, stream, report)
            with zipfile.ZipFile(stream) as archive:
                combined, files, errors = _triad_evidence(archive, data, history, report)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, ImportError, zipfile.BadZipFile) as error:
        report["fallback_reason"] = str(error)[:350]
        return
    report.update(
        compatible_prediction_members=files, compatible_forecast_keys=len(combined),
        compatible_forecast_years=sorted({year for _, _, _, year in combined}),
    )
    report.update(pretest_residuals=len(errors), pretest_years=sorted({year for _, year in errors}),
                  pretest_component="TFR", pretest_prediction="baseline_alpha_0",
                  test_labels_used=False)
    integrated = _apply_triad_forecasts(combined, errors, data, registry)
    report["applied_parameters"] = integrated
    if not any(integrated.values()):
        report["fallback_reason"] = "Нет совместимых ошибок или прогнозов на нужные годы."
        return
    trends_used = bool(integrated["fertility_trend"] or integrated["mortality_trend"])
    report.update(
        status=("triad_forecasts_and_historical_ensemble" if trends_used
                else "triad_pretest_uncertainty_and_historical_ensemble"),
        forecast_outputs_used=trends_used, pretest_forecast_errors_used=bool(integrated["uncertainty"]),
        detail="Неопределённость использует только ошибки PRETEST исходного ансамбля TRIAD по СКР. "
               "Тренды берутся из исторических рядов, где нет совместимых прогнозных пар.",
    )


def _ml03_coverage(data):
    territories = []
    for name, items in zip(data["names"], data.get("municipalities", [])):
        classified = defaultdict(int)
        reference_years = set()
        total = sum(item.get("pop", 0) or 0 for item in items)
        for item in items:
            category, year = item.get("ml03_type"), item.get("ml03_reference_year")
            if category and category != "UNASSIGNED" and year is not None and year <= int(data["year"]):
                classified[category] += item.get("pop", 0) or 0
                reference_years.add(year)
        if classified:
            territories.append({
                "territory": name, "reference_years": sorted(reference_years),
                "share_of_municipal_population": sum(classified.values()) / total if total else None,
                "municipal_population_by_type": dict(sorted(classified.items())),
            })
    return {
        "status": "historical_typology_in_initial_state" if territories else "historical_typology_unavailable",
        "source_path": ML03, "territories": territories,
        "detail": "Типы муниципалитетов сопоставлены по коду ОКТМО и субъекту. "
                  "Транспортные связи модели не выводятся из пространственных прокси и типов ML-03.",
    }


def _record_research(registry, read_ref):
    research = registry["research"]
    audit = _source(
        registry, "ml1_audit", read_ref, ML1, f"{AUDIT_PATH}/AUDIT_MANIFEST.json",
        "forecast_validation", json.loads,
    )
    research["ML-1"] = {
        "status": "method_reference" if audit else "unavailable",
        "method": "Медиана миграционного сальдо на душу населения и проверка добавочной точности совместимых экономических факторов.",
        "detail": "Факторная проверка заново оценивается на агрегатах игры по результатам последовательной ретропроверки до 2022 года. "
                  "Опубликованные муниципальные метрики используются для справки.",
    }
    if audit:
        research["ML-1"]["source_manifest"] = audit

    manifest = _source(
        registry, "ml2_manifest", read_ref, ML2, f"{ML2_ROOT}/run_manifest.json",
        "forecast_validation", json.loads,
    )
    errors = _source(
        registry, "ml2_results", read_ref, ML2, f"{ML2_ROOT}/ML2_DEMOGRAPHY_RESULTS.xlsx",
        "forecast_validation", _ml2_audit,
    )
    research["ML-2"] = {
        "status": "validation_reference" if manifest else "unavailable",
        "experiment": "Демографическая устойчивость муниципалитетов, компоненты баланса и риск депопуляции.",
        "reported_sample": manifest.get("data") if manifest else None,
        "reported_checks": manifest.get("checks") if manifest else None,
        "one_year_population_error": errors,
        "used_in_parameter_fit": False,
        "detail": "Ошибки уровней населения служат ориентиром для проверки; разброс рождаемости и смертности оценён на собственных временных рядах.",
    }

    triad = _source(
        registry, "triad_archive_index", read_ref, TRIAD,
        f"{TRIAD_ROOT}/final_R63/ML4_TRIAD_RU_ADVANCED_R63_DOWNLOAD.zip.ckpt",
        "checkpoint_manifest", json.loads,
    )
    research["ML-4/TRIAD"] = {
        "status": "historical_ensemble",
        "trained_model_loaded": False,
        "forecast_outputs_used": False,
        "archive": {
            "bytes": triad.get("size"), "sha256": triad.get("sha256"), "parts": len(triad.get("parts", [])),
        } if triad and triad.get("kind") == "multipart" else None,
        "detail": "Отдельные глобальные ряды PILOT1 не имеют региональных и временных ключей.",
    }
    manifest = _source(
        registry, "ml5_manifest", read_ref, ML5, ML5_PATH, "forecast_validation", json.loads,
    )
    gates = _source(
        registry, "ml5_scientific_gates", read_ref, ML5_GATES,
        "stage2/ml05_education/ML5_V740_SEVEN_SCIENTIFIC_GATES.csv",
        "forecast_validation", lambda content: list(csv.DictReader(io.StringIO(content.decode("utf-8-sig")))),
    )
    research["ML-5/6: выпускники"] = {
        "status": "scenario_probability",
        "scientific_gates": gates or [],
        "reported_gates": [
            item for item in (manifest or {}).get("not_feasible_subtasks", [])
            if item.get("критерий") == "NON_OBSERVABLE_RETENTION"
        ],
        "detail": "Занятость и зарплата выпускников доступны в исследовании. Регион работы или проживания выпускника не идентифицирован.",
        "ml6_integration": "Использованы фактические образовательные таблицы и ограничения ML-5. Отдельная модель ML-6 для закрепления выпускников не обнаружена в проверенных ветках.",
    }
    return triad


def _record_education(data, registry, read_ref):
    names = data["names"]
    territories = _territories(names)
    rows = _source(registry, "spo_od", read_ref, EDUCATION, OD_PATH, "fact", _od_parquet)
    metadata = {"status": "input_matrix_retained"}
    shares = [None] * len(names)
    if rows is not None:
        try:
            if len(territories) != 85:
                raise ValueError("Названия модели не сопоставились с 85 исходными территориями факта СПО")
            matrix, observed, metadata = _education_matrix(
                rows, territories, len(names), int(data["year"])
            )
            incoming = [sum(row[j] for row in matrix) for j in range(len(names))]
            if not sum(incoming):
                raise ValueError("Проверенная матрица СПО содержит только нули")
            shares = [row[i] / incoming[i] if incoming[i] > 0 else None for i, row in enumerate(matrix)]
            baseline = sum(row[i] for i, row in enumerate(matrix)) / sum(incoming)
            data["edu_od"] = matrix
            data["edu_od_observed"] = observed
            data["edu_od_year"] = metadata["campaign_year"]
            metadata.update(status="integrated_observed_od", diagonal="По месту происхождения внутри территории")
        except ValueError as error:
            metadata.update(detail=str(error))
    registry["research"]["ML-5/6: потоки"] = metadata
    data["retention"] = [
        _clip(_RETENTION_CENTER + .25 * (share - baseline), 0., 1.)
        if share is not None else _RETENTION_CENTER
        for share in shares
    ]
    for item, share, retention in zip(registry["territories"], shares, data["retention"]):
        item.update(local_admission_share=share, retention=retention)
    rows = _source(registry, "vo_panel", read_ref, EDUCATION, VO_PATH, "fact", _graduate_parquet)
    if rows is not None:
        try:
            registry["research"]["ВО: выпуск"] = _graduate_counts(
                rows, territories, len(names), int(data["year"])
            )
        except ValueError as error:
            registry["research"]["ВО: выпуск"] = {"status": "coverage_error", "detail": str(error)}


def augment(data, read_ref, out):
    """Add scenario parameters in place and save the research snapshot in out."""
    history_status = data.get("history_status", {})
    history = sorted(
        (int(year), row, history_status.get(str(year), {}))
        for year, row in data.get("history", {}).items()
        if int(year) < int(data["year"])
    )
    vital = _vital_parameters(data, history)
    adjustment, factor_diagnostics = _migration_factor_adjustments(data, history)
    migration = _migration_parameters(data, history, adjustment)
    for field in ("fertility_trend", "mortality_trend", "uncertainty"):
        data[field] = [row[field] for row in vital]
    data["migration_prior"] = [row["migration_prior"] for row in migration]
    registry = {
        "base_year": data["year"],
        "sources": {},
        "research": {},
        "territories": [
            {"name": name, **rates, "migration": prior}
            for name, rates, prior in zip(data["names"], vital, migration)
        ],
        "method": {
            "fertility_trend": "Изменение наблюдаемого СКР, при менее двух наблюдениях используется число рождений на жителя. 25% инерция, 50% медиана последовательных наклонов логарифма и 25% робастный наклон по всем парам пяти последних доступных точек. Диапазон ±2% в год.",
            "mortality_trend": "Та же процедура для числа смертей на жителя. Агрегированные ряды не выделяют влияние возрастной структуры.",
            "uncertainty": "Сценарный масштаб относительной ошибки. Ошибки последовательных прогнозов рождаемости и смертности на год вперёд. Три псевдонаблюдения ошибки 8%, диапазон 0,5–25%.",
            "migration_prior": "Медиана до пяти наблюдаемых сальдо на жителя. Добавка по зарплате, безработице и ВРП на душу применяется при снижении средней однолетней ошибки более чем на 2% по минимум трём годам ретропроверки до 2022 года. Лаг признаков для стартовой добавки составляет от одного до трёх лет. Центр — медиана, масштаб — 1,4826 MAD и минимум 0,002; tanh ограничивает диапазон.",
            "retention": "Сценарное допущение 0,60 плюс четверть разницы региональной и общей доли приёма СПО из этой же территории. Без наблюдений 0,60.",
            "edu_od": "Последняя проверенная кампания СПО до стартового года. Регион предыдущего общего образования → регион СПО. Учтены фактические нули, агрегирование по взаимоисключающим кодам ОКТМО.",
            "triad": "Ошибки TFR из отдельной PRETEST-выгрузки для базовой модели TRIAD нормируются на исторический региональный СКР. Для тренда при наличии используется прогнозное отношение стартового и следующего годов с одним предшествующим началом прогноза.",
            "territorial_scope": "85 сопоставленных субъектов; входы без регионального ключа и с кодами, отсутствующими в игровой географии, исключены.",
        },
    }
    triad = _record_research(registry, read_ref)
    registry["research"]["ML-1"]["aggregate_adaptation"] = factor_diagnostics
    registry["research"]["ML-03"] = _ml03_coverage(data)
    if triad and triad.get("kind") == "multipart":
        _integrate_triad(data, history, registry, read_ref, triad, registry["research"]["ML-4/TRIAD"])
    _record_education(data, registry, read_ref)
    write(out / "research_registry.json", registry)
