"""Действия модели, условия допуска и источники начального правового режима."""

import csv
import json
from pathlib import Path

_DATA = Path(__file__).parent
BASE_MONTHLY_WAGE = 70_000
SECTORS = (
    "финансы", "демография и семья", "здравоохранение", "образование и наука",
    "труд и миграция", "экономика и инвестиции", "промышленность и технологии",
    "строительство и ЖКХ", "транспорт", "сельское хозяйство и экология",
    "культура, туризм и молодёжь", "цифровизация и управление",
)
REGIONAL_COST_FACTOR = {
    "formula": "(clip(региональная_реальная_зарплата / 70000, 0.35, 3.8) ** 0.72) "
               "* (1 + 0.5 * доля_вакансий) * (региональный_дефлятор / общий_дефлятор) ** 0.25",
    "nominal_formula": "реальные_расходы * региональный_накопленный_дефлятор",
    "unit_adjustment": "Материалы и оборудование индексируются по сценарному давлению цен. G04 и G05 сохраняют реальную удельную ставку.",
    "base_monthly_wage_rub": BASE_MONTHLY_WAGE,
    "source_id": "rosstat_wage",
    "evidence_type": "structural_calibration",
}

# Удельная цена и фиксированная подготовка заданы в месячных зарплатах.
# Интервал отражает неизвестную спецификацию, подрядчиков и сложность исполнения.
PRICE_BASES = {
    "transfer": ("Размер выплаты задаётся эквивалентом зарплаты за часть месяца или несколько месяцев.", 0.75, 1.30),
    "service": ("Оплата времени поставщика, материалов и сопровождения на получателя или проект.", 0.65, 1.55),
    "build": ("Эквивалент затрат на материалы, работы и инженерное обеспечение новой мощности.", 0.55, 1.85),
    "equipment": ("Закупка, доставка, монтаж и ввод оборудования или платформы.", 0.60, 1.70),
    "cofinance": ("Бюджетный вклад за единицу проекта с подтверждённым частным либо публичным вкладом.", 0.60, 1.65),
    "revenue": ("Единица соответствует одному млн руб. уменьшения доходов в базовом номинале.", 1.00, 1.00),
    "credit": ("Сценарная доля 18% от основного долга отражает субсидию и возможные потери бюджета по финансированию.", 0.55, 1.65),
}

_BUILD_PAYMENT = {
    0: (1.0,),
    1: (1.0,),
    2: (0.50, 0.50),
    3: (0.25, 0.45, 0.30),
}
_PEAK_SHARE = (0.20, 0.30, 0.25, 0.15, 0.10)
_CROSS_EFFECTS = {
    "F06": {"jobs": 0.30, "edu": 0.18},
    "F09": {"family": 0.26},
    "H08": {"health": 0.36},
    "K03": {"jobs": 0.40, "productivity": 0.18},
    "E04": {"edu": 0.34, "migration": 0.19},
    "E09": {"migration": 0.18},
    "I06": {"jobs": 0.19, "ecology": 0.16},
    "I09": {"productivity": 0.16},
    "M03": {"migration": 0.32},
    "TR05": {"productivity": 0.25},
    "EC02": {"health": 0.24},
    "DT03": {"productivity": 0.29},
    "AU01": {"tech": 0.30},
}
_GATE_SOURCES = {
    "sites": ["urban_code", "eis"],
    "municipal_agreement": ["law_33", "law_414"],
    "road_authority": ["law_33", "urban_code"],
    "tax_law": ["tax_code"],
    "external_agreement": ["law_4_external"],
    "foreign_employment": ["law_115", "decree_738"],
    "resettlement_program": ["decree_738"],
    "federal_partners": ["law_115", "decree_738"],
    "competition": ["eis"],
    "federal_assets": ["urban_code", "eis"],
}


def _read_json(filename):
    with (_DATA / filename).open(encoding="utf-8") as file:
        return json.load(file)


def _read_tsv(filename):
    with (_DATA / filename).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file, delimiter="\t"))


SOURCE_REGISTRY = _read_json("source_registry.json")
INSTITUTIONS = _read_json("institutions.json")
_ELIGIBILITY = _read_json("eligibility.json")
PROJECT_REGISTRY = {
    row["project_id"]: dict(row, mapping_version="2025-2030.1")
    for row in _read_tsv("projects.tsv")
}
PROJECTS = list(PROJECT_REGISTRY)


def _annual_opex(row, unit_cost, staff, recurring_asset):
    if not recurring_asset:
        return 0.0
    maintenance = 0.025 if row["price_basis"] == "build" else 0.055
    payroll = staff * BASE_MONTHLY_WAGE * 12 * 1.30
    return round(unit_cost * maintenance + payroll, 2)


def _payment_schedule(price_basis, lead_time):
    if price_basis in {"build", "equipment", "cofinance"}:
        return list(_BUILD_PAYMENT.get(lead_time, (0.15, 0.30, 0.35, 0.20)))
    return [1.0]


def _effect_profile(lead_time, lag_max):
    count = min(len(_PEAK_SHARE), lag_max - lead_time + 1)
    weights = list(_PEAK_SHARE[:count])
    if count < lag_max - lead_time + 1:
        weights.extend([0.06 * 0.75 ** index for index in range(lag_max - lead_time + 1 - count)])
    total = sum(weights)
    return {
        "lag_min_years": lead_time,
        "lag_max_years": lag_max,
        "normalized_weights": [weight / total for weight in weights],
        "normalization": "индекс на 1% ВРП, до учёта насыщения",
        "source_id": "action_effects_v1",
    }


def _funding(price_basis, federal):
    sources = ["regional_budget"]
    if price_basis in {"build", "cofinance", "equipment"}:
        sources.extend(["municipal_agreement", "federal_subsidy_agreement"])
    if price_basis in {"cofinance", "credit"}:
        sources.append("private_agreement")
    return sources, {
        "federal_approval_required": federal,
        "external_commitment_required": price_basis == "cofinance",
        "external_shares": "по подписанному соглашению и доступному лимиту; ноль при отсутствии подтверждения",
        "single_expense_ledger": True,
    }


def _load_action(row):
    action_id = row["action_id"]
    project_id = action_id[:-2]
    sector = int(row["sector"])
    infra = int(row["infra"])
    federal = row["federal"] == "1"
    lead_time, lag_max = int(row["lag_min"]), int(row["lag_max"])
    min_scale, max_scale = float(row["min_scale"]), float(row["max_scale"])
    staff, capacity = float(row["staff_per_unit"]), float(row["capacity_per_unit"])
    unit_months, fixed_months = float(row["unit_wage_months"]), float(row["fixed_wage_months"])
    unit_cost = round(unit_months * BASE_MONTHLY_WAGE, 2)
    fixed_cost = round(fixed_months * BASE_MONTHLY_WAGE, 2)
    basis = row["price_basis"]
    basis_description, low, high = PRICE_BASES[basis]
    sources, funding_rules = _funding(basis, federal)
    target = row["target"]
    cross_effects = _CROSS_EFFECTS.get(action_id, {}).copy()
    eligibility = _ELIGIBILITY[row["gate"]]
    return {
        "action_id": action_id,
        "project_id": project_id,
        "title_ru": row["title_ru"],
        "role": "regional_sector",
        "sector": sector,
        "role_ru": SECTORS[sector],
        "eligibility": eligibility,
        "eligibility_source_ids": ["law_414", "budget_code", *_GATE_SOURCES.get(row["gate"], [])],
        "gate": row["gate"],
        "scale_unit": row["scale_unit"],
        "min_scale": min_scale,
        "max_scale": max_scale,
        "fixed_cost_rub": fixed_cost,
        "unit_cost_rub": unit_cost,
        "regional_cost_factor": REGIONAL_COST_FACTOR.copy(),
        "price_basis": {
            "id": basis,
            "description_ru": basis_description,
            "fixed_wage_months": fixed_months,
            "unit_wage_months": unit_months,
            "fixed_cost_range_rub": [round(fixed_cost * 0.60, 2), round(fixed_cost * 1.70, 2)],
            "unit_cost_range_rub": [round(unit_cost * low, 2), round(unit_cost * high, 2)],
            "cost_source_id": "wage_proxy_v1",
        },
        "fiscal_kind": {"revenue": "foregone_revenue", "credit": "net_financing_cost"}.get(basis, "expenditure"),
        "capex_schedule": _payment_schedule(basis, lead_time),
        "annual_opex": _annual_opex(row, unit_cost, staff, infra >= 0 or capacity > 0),
        "funding_sources": sources,
        "cofunding_rules": funding_rules,
        "prerequisites": ["legal_scope", "available_budget", "unique_project_id", row["gate"]]
            + (["federal_approval"] if federal else []),
        "lead_time": lead_time,
        "lag_max": lag_max,
        "effect": float(row["effect"]),
        "effect_profile": _effect_profile(lead_time, lag_max),
        "target": target,
        "target_variables": [target, *cross_effects],
        "capacity_per_unit": capacity,
        "staff_per_unit": staff,
        "infra": infra,
        "federal": federal,
        "capacity_limits": {"max_scale": max_scale, "staff_per_unit": staff, "capacity_per_unit": capacity},
        "interactions": {
            "secondary_effect_share": cross_effects,
            "shared_staff_pool": SECTORS[sector],
            "asset_class": infra,
            "saturation": "региональный индекс результата и загрузка мощности",
        },
        "uncertainty": {
            "cost_multiplier_range": [low, high],
            "effect_multiplier_range": [0.55, 1.45],
            "note": "Сценарный диапазон без статистической доверительной вероятности.",
        },
        "source_id": "wage_proxy_v1",
        "project_source_id": PROJECT_REGISTRY[project_id]["source_id"],
        "evidence_type": "expert_range",
    }


ACTIONS = [_load_action(row) for row in _read_tsv("action_catalog.tsv")]
