import io
import json
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from total_demography import research


def test_triad_uses_only_pretest_errors_and_causally_timestamped_predictions():
    records = [
        {"region": "Москва", "level": "region", "component": "TFR", "protocol": "ROLLING_TIME",
         "origin_year": 2019, "cutoff_year": 2018, "history_max_year": 2018, "target_year": 2020,
         "ru_advanced": 1.5, "truth_for_audit_only": 999_999.},
        {"region": "Москва", "level": "region", "component": "TFR", "protocol": "ROLLING_TIME",
         "origin_year": 2020, "cutoff_year": 2021, "history_max_year": 2020, "target_year": 2021,
         "ru_advanced": 1.51, "truth_for_audit_only": 999_999.},
    ]
    parquet = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(records), parquet)
    csv = (
        "family,alpha,target_year,origin_year,region_group,ae,base_ae,task\n"
        "catboost,0,2020,2019,Москва,0.2,0.2,region|TFR|1|ROLLING_TIME\n"
        "ridge,0,2020,2019,Москва,0.2,0.2,region|TFR|1|ROLLING_TIME\n"
        "ridge,1,2020,2019,Москва,0.9,0.9,region|TFR|1|ROLLING_TIME\n"
        "ridge,0,2021,2020,Москва,0.9,0.9,region|TFR|1|ROLLING_TIME\n"
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("r63_advanced_predictions.parquet", parquet.getvalue())
        stream.writestr("r63_temporal_pretest_oof.csv", csv)
    data = {"names": ["Москва"], "year": 2021, "uncertainty": [.08],
            "mortality_trend": [0.], "fertility_trend": [0.]}
    history = [(2020, {"tfr": [2.]}, {"tfr": ["fact"]}),
               (2021, {"tfr": [3.]}, {"tfr": ["fact"]})]
    report = {"territories": [{"rolling_errors": 3}]}
    with zipfile.ZipFile(archive) as stream:
        forecast, _, errors = research._triad_evidence(stream, data, history, {})
    assert forecast == {(0, "TFR", 2019, 2020): [1.5]}
    assert errors == {(0, 2020): .1}
    applied = research._apply_triad_forecasts(forecast, errors, data, report)
    assert applied == {"uncertainty": 1, "fertility_trend": 0, "mortality_trend": 0}
    assert data["uncertainty"] == [pytest.approx(((3 * .08**2 + .1**2) / 4) ** .5)]
    assert report["territories"][0]["triad_error_years"] == [2020]


def test_education_uses_last_campaign_with_available_source_year():
    rows = [
        {"year": year, "source_year": release, "origin_code": "a", "destination_code": "a",
         "value": value, "direction": "local", "measure": "admission_transition",
         "coverage_status": "campaign_crosschecked", "value_status": "observed",
         "evidence_class": "observed"}
        for year, release, value in [(2022, 2023, 10), (2023, 2025, 90), (2024, 2024, 99)]
    ]
    matrix, observed, metadata = research._education_matrix(rows, {"a": 0}, 1, 2024)
    assert matrix == [[10]]
    assert observed == [[1]]
    assert metadata["campaign_year"] == 2022


def test_migration_factor_fit_excludes_late_outcomes_and_missing_factors():
    size = 25
    history = []
    for year in range(2010, 2026):
        rates = [(-1) ** year * (i - 12) / 1_000 for i in range(size)]
        wage = [50_000 * (1 + (-1) ** (year + 1) * (i - 12) / 50) for i in range(size)]
        row = {"net_rate": rates, "salary": wage, "unemployment_rate": [.05] * size,
               "grp": [100_000_000] * size, "pop": [1_000] * size}
        history.append((year, row, {key: ["fact"] * size for key in row}))
    data = {"names": list(research.NAMES), "year": 2026}
    original, diagnostics = research._migration_factor_adjustments(data, history)
    assert diagnostics["status"] == "integrated_aggregate_factor_associations"
    assert diagnostics["applied_territories"] == size
    assert diagnostics["last_factor_fit_target"] == 2021
    assert diagnostics["factor_mae"] < diagnostics["inertial_mae"]
    assert max(map(abs, original.values())) <= .005
    for year, row, _ in history:
        if year > 2021:
            row["net_rate"] = [999_999.] * size
    assert research._migration_factor_adjustments(data, history) == (original, diagnostics)


def test_missing_research_sources_leave_documented_fallbacks(tmp_path):
    data = {"names": ["Москва"], "year": 2026, "history": {}, "edu_od": [[5]], "net_rate": [.01]}

    def unavailable(ref, path):
        raise FileNotFoundError(path)

    research.augment(data, unavailable, tmp_path)
    registry = json.loads((tmp_path / "research_registry.json").read_text())
    assert registry["research"]["ML-4/TRIAD"]["status"] == "historical_ensemble"
    assert registry["research"]["ML-1"]["aggregate_adaptation"]["status"] == "inertial_fallback"
    assert registry["research"]["ML-03"]["status"] == "historical_typology_unavailable"
    assert registry["research"]["ML-2"]["used_in_parameter_fit"] is False
    assert registry["research"]["ML-5/6: потоки"]["status"] == "input_matrix_retained"
    assert data["edu_od"] == [[5]]
    assert data["retention"] == [.60]
