"""Transparent translational nanocarrier screening models.

These are parameter-driven research calculators, not trained clinical predictors.
Every result carries its assumptions and evidence status. Replace/augment them
with externally validated models only after curated, versioned experimental data
and prospective validation are available.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List


def _positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def pkpd_simulate(
    dose_mg: float, volume_l: float, clearance_l_h: float,
    release_half_life_h: float, elimination_half_life_h: float,
    emax: float, ec50_mg_l: float, duration_h: float = 48.0,
    step_h: float = 0.5,
) -> Dict:
    """One-compartment IV depot-release + first-order elimination + Emax PD."""
    dose_mg = _positive("dose_mg", dose_mg)
    volume_l = _positive("volume_l", volume_l)
    clearance_l_h = _positive("clearance_l_h", clearance_l_h)
    release_half_life_h = _positive("release_half_life_h", release_half_life_h)
    elimination_half_life_h = _positive("elimination_half_life_h", elimination_half_life_h)
    ec50_mg_l = _positive("ec50_mg_l", ec50_mg_l)
    if not 0 < emax <= 100 or not 0 < duration_h <= 720 or not 0 < step_h <= 6:
        raise ValueError("emax must be 0–100; duration 0–720 h; step 0–6 h")
    kr = math.log(2) / release_half_life_h
    ke = clearance_l_h / volume_l\n    clearance_implied_half_life_h = math.log(2) / ke
    depot, central = dose_mg, 0.0
    points = []
    n = int(math.ceil(duration_h / step_h))
    for i in range(n + 1):
        t = min(i * step_h, duration_h)
        cp = central / volume_l
        effect = emax * cp / (ec50_mg_l + cp)
        points.append({"time_h": round(t, 4), "plasma_mg_l": round(cp, 8),
                       "effect_percent_emax": round(effect, 6),
                       "depot_mg": round(depot, 8)})
        if i == n:
            break
        dt = min(step_h, duration_h - t)
        released = depot * (1 - math.exp(-kr * dt))
        depot -= released
        central = central * math.exp(-ke * dt) + released
    peak = max(points, key=lambda x: x["plasma_mg_l"])
    return {
        "model": "one_compartment_depot_release_emax_v1",
        "evidence_status": "parameterized_scenario_not_experimental_prediction",
        "assumptions": ["IV depot input", "first-order release", "one well-mixed central compartment",
                        "first-order elimination with k=clearance/volume",\n                        "entered elimination half-life is a consistency reference, not a fitted parameter",\n                        "instantaneous Emax relationship"],
        "parameters": {"dose_mg": dose_mg, "volume_l": volume_l, "clearance_l_h": clearance_l_h,
                       "release_half_life_h": release_half_life_h,
                       "elimination_half_life_h": elimination_half_life_h,
                       "emax": emax, "ec50_mg_l": ec50_mg_l},
        "summary": {"cmax_mg_l": peak["plasma_mg_l"], "tmax_h": peak["time_h"],
                    "max_effect_percent_emax": max(x["effect_percent_emax"] for x in points)},
        "timecourse": points,
    }


def biodistribution_simulate(plasma_fraction: float, tissue_partition: Dict[str, float],
                             time_h: Iterable[float]) -> Dict:
    """Mass-balanced exploratory partitioning using user-supplied tissue fractions."""
    if not 0 < plasma_fraction <= 1:
        raise ValueError("plasma_fraction must be in (0, 1]")
    if not tissue_partition or len(tissue_partition) > 20:
        raise ValueError("Provide 1–20 tissue partition fractions")
    vals = {str(k): float(v) for k, v in tissue_partition.items()}
    if any(not math.isfinite(v) or v < 0 for v in vals.values()):
        raise ValueError("Tissue fractions must be finite and non-negative")
    total = plasma_fraction + sum(vals.values())
    if abs(total - 1.0) > 0.02:
        raise ValueError("Plasma + tissue fractions must sum to 1.0 ± 0.02")
    times = [float(t) for t in time_h]
    if not times or len(times) > 200 or any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("Provide 1–200 non-negative time points")
    return {
        "model": "user_supplied_fractional_partition_v1",
        "evidence_status": "mass_balance_scenario_not_pbpk_or_in_vivo_prediction",
        "assumptions": ["fractions are supplied by the user from a cited source or assay",
                        "fractions are static across time", "no inter-organ flows or metabolism are modelled"],
        "fraction_sum": total,
        "compartments": {"plasma": plasma_fraction, **vals},
        "timecourse": [{"time_h": t, "fractions": {"plasma": plasma_fraction, **vals}}
                       for t in times],
    }


def protein_corona_analyze(proteins: List[Dict]) -> Dict:
    """Analyze measured corona abundance; does not infer adsorption from sequence."""
    if not proteins or len(proteins) > 200:
        raise ValueError("Provide 1–200 measured protein entries")
    rows = []
    total = 0.0
    for p in proteins:
        name = str(p.get("protein", "")).strip()
        abundance = _positive("abundance", p.get("abundance", 0))
        if not name or len(name) > 120:
            raise ValueError("Each protein requires a name up to 120 characters")
        total += abundance
        rows.append({"protein": name, "abundance": abundance})
    if total <= 0:
        raise ValueError("Total measured abundance must be positive")
    for row in rows:
        row["relative_abundance"] = row["abundance"] / total
    rows.sort(key=lambda x: x["relative_abundance"], reverse=True)
    shannon = -sum(x["relative_abundance"] * math.log(x["relative_abundance"])
                   for x in rows if x["relative_abundance"] > 0)
    return {
        "model": "measured_corona_composition_v1",
        "evidence_status": "descriptive_analysis_of_user_supplied_measurements",
        "assumptions": ["abundance values are comparable and measured using a consistent assay",
                        "protein identification and quantification quality are user responsibility"],
        "total_abundance": total, "shannon_diversity": shannon,
        "top_proteins": rows[:10], "protein_count": len(rows),
        "not_inferred": ["adsorption kinetics", "hard/soft corona exchange", "opsonization",
                         "complement activation", "in-vivo clearance"],
    }


def immunogenicity_screen(assays: Dict[str, float]) -> Dict:
    """Conservative assay-flagging; missing assays remain unknown, never 'low risk'."""
    thresholds = {
        "c3a_fold_change": 2.0, "sc5b9_fold_change": 2.0,
        "il6_fold_change": 2.0, "tnf_alpha_fold_change": 2.0,
        "il1b_fold_change": 2.0, "hemolysis_percent": 5.0,
        "endotoxin_eu_ml": 0.5, "anti_peg_positive": 0.5,
    }
    if len(assays) > len(thresholds):
        raise ValueError("Unsupported assay field")
    flags, missing, observed = [], [], {}
    for key, threshold in thresholds.items():
        if key not in assays or assays[key] is None:
            missing.append(key)
            continue
        value = float(assays[key])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and non-negative")
        observed[key] = value
        if value >= threshold:
            flags.append({"assay": key, "value": value, "screening_threshold": threshold})
    complete = not missing
    return {
        "model": "assay_threshold_flagging_v1",
        "evidence_status": "screening_flags_not_immunogenicity_prediction",
        "status": "review_flags_present" if flags else ("assay_panel_complete_no_threshold_flags"
                  if complete else "insufficient_assay_data"),
        "flags": flags, "missing_assays": missing, "observed_assays": observed,
        "assumptions": ["thresholds are configurable research triage defaults, not regulatory cutoffs",
                        "assay-specific controls, species, matrix and timepoints require expert review"],
        "not_inferred": ["clinical immunogenicity", "ADA incidence", "anaphylaxis probability",
                         "patient-specific safety"],
    }


def validate_lims_record(record: Dict) -> Dict:
    """Validate a minimal LIMS observation envelope; no network or data persistence."""
    required = ("sample_id", "candidate_id", "assay", "value", "unit", "timestamp", "source_system")
    missing = [k for k in required if record.get(k) in (None, "")]
    if missing:
        raise ValueError("Missing LIMS fields: " + ", ".join(missing))
    value = float(record["value"])
    if not math.isfinite(value):
        raise ValueError("LIMS value must be finite")
    return {"valid": True, "record": {**record, "value": value},
            "evidence_status": "validated_envelope_not_persisted",
            "next_step": "Configure authenticated LIMS adapter and map this record to a versioned assay schema."}
