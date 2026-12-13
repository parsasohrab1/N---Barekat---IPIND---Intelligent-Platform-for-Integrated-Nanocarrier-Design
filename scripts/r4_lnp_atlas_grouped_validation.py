#!/usr/bin/env python3
"""Frozen publication-grouped LNP Atlas update/holdout evaluation for R4."""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit import rdBase
from rdkit.Chem import Descriptors, Lipinski
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
import sklearn

RDLogger.DisableLog("rdApp.*")
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
COMPONENTS = (
    "ionizable_lipid_smiles",
    "peg_lipid_smiles",
    "sterol_lipid_smiles",
    "helper_lipid_smiles",
)
MODEL_SEED = 20261213


def _doi_group(row):
    doi = (row.get("paper_doi") or "").strip().casefold()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi).rstrip(" .;/")
    if doi:
        return "doi:" + doi
    title = re.sub(r"\s+", " ", (row.get("paper_title") or "").strip().casefold())
    return "title:" + title if title else "unknown-paper:" + str(row.get("lnp_id", ""))


def _measured_size(text):
    value = (text or "").strip()
    scalar = re.fullmatch(rf"\s*({NUMBER})\s*(?:nm)?\s*", value, flags=re.I)
    if scalar:
        return float(scalar.group(1)), "scalar"
    mean_sd = re.fullmatch(rf"\s*({NUMBER})\s*(?:¡¾|±|\+/-)\s*({NUMBER})\s*", value)
    if mean_sd:
        return float(mean_sd.group(1)), "mean_pm_sd"
    zavg = re.fullmatch(rf"\s*({NUMBER})\s*\(Z-average\);\s*({NUMBER})\s*\(number average\)\s*", value, flags=re.I)
    if zavg:
        return float(zavg.group(1)), "z_average"
    return None, "excluded_ambiguous"


def _ratio_vector(text):
    prefix = (text or "").split("(", 1)[0].strip()
    parts = prefix.split(":")
    if len(parts) != 4 or any(not re.fullmatch(rf"\s*{NUMBER}\s*", part) for part in parts):
        return None
    values = np.asarray([float(part) for part in parts], dtype=np.float64)
    if np.any(values < 0) or values.sum() <= 0:
        return None
    values = np.sort(values / values.sum())
    return values.astype(np.float32)


def _component_features(smiles):
    if not smiles:
        return None, ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, ""
    charge = float(sum(atom.GetFormalCharge() for atom in mol.GetAtoms()))
    names = ("mol_wt", "logp", "tpsa", "rot_bonds", "h_donors", "h_acceptors", "rings", "fraction_csp3", "formal_charge", "heavy_atoms")
    values = np.asarray([
        Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
        Descriptors.NumRotatableBonds(mol), Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol),
        Descriptors.RingCount(mol), Descriptors.FractionCSP3(mol), charge, mol.GetNumHeavyAtoms(),
    ], dtype=np.float32)
    values[~np.isfinite(values)] = 0.0
    return values, Chem.MolToSmiles(mol, canonical=True)


def build_record(row):
    y, parse_kind = _measured_size(row.get("particle_size_nm_std", ""))
    if y is None or y <= 0:
        return None, parse_kind
    features, identities = [], []
    ionizable_valid = False
    for i, column in enumerate(COMPONENTS):
        values, canonical = _component_features(row.get(column, "").strip())
        present = values is not None
        if i == 0:
            ionizable_valid = present
        features.extend([float(present), *(values.tolist() if present else [0.0] * 10)])
        identities.append(canonical or "<missing>")
    if not ionizable_valid:
        return None, "invalid_or_missing_ionizable_smiles"
    ratio = _ratio_vector(row.get("lipid_molar_ratio", ""))
    if ratio is None:
        features.extend([0.0] * 4)
        features.append(0.0)
        ratio_key = "<missing-ratio>"
    else:
        features.extend(ratio.tolist())
        features.append(1.0)
        ratio_key = ",".join(f"{v:.6f}" for v in ratio)
    signature = hashlib.sha256(("|".join(identities) + "|" + ratio_key).encode()).hexdigest()
    return {
        "x": np.asarray(features, dtype=np.float32),
        "y": float(y),
        "group": _doi_group(row),
        "doi": _doi_group(row).removeprefix("doi:"),
        "lnp_id": str(row.get("lnp_id", "")),
        "signature": signature,
        "parse_kind": parse_kind,
    }, parse_kind


def _stable_key(value):
    return hashlib.sha256(f"{MODEL_SEED}:{value}".encode()).hexdigest()


def _new_model():
    return ExtraTreesRegressor(
        n_estimators=500,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=MODEL_SEED,
        n_jobs=-1,
    )


def _metrics(model, rows):
    x = np.vstack([r["x"] for r in rows])
    y = np.asarray([r["y"] for r in rows])
    pred = model.predict(x)
    return {
        "n": int(len(rows)),
        "rmse_nm": float(mean_squared_error(y, pred) ** 0.5),
        "mae_nm": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
        "predictions": pred,
        "truth": y,
    }


def run(dataset: Path, out: Path):
    raw_bytes = dataset.read_bytes()
    with dataset.open(encoding="cp1252", newline="") as handle:
        raw = list(csv.DictReader(handle))
    rows, parse_counts = [], defaultdict(int)
    for record in raw:
        sample, status = build_record(record)
        parse_counts[status] += 1
        if sample is not None:
            rows.append(sample)
    if len(rows) < 100:
        raise RuntimeError(f"Too few usable formulations after conservative parsing: {len(rows)}")

    x = np.vstack([r["x"] for r in rows])
    y = np.asarray([r["y"] for r in rows], dtype=np.float64)
    groups = np.asarray([r["group"] for r in rows])
    row_indices = np.arange(len(rows))

    # Reserve publication groups first. This final holdout is not inspected for model selection.
    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=MODEL_SEED)
    development_idx, holdout_idx = next(outer.split(x, y, groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=MODEL_SEED + 1)
    fit_rel, adaptation_rel = next(inner.split(x[development_idx], y[development_idx], groups[development_idx]))
    fit_idx = development_idx[fit_rel]
    adaptation_idx = development_idx[adaptation_rel]

    fit_rows = [rows[i] for i in fit_idx]
    holdout_rows = [rows[i] for i in holdout_idx]
    holdout_signatures = {r["signature"] for r in holdout_rows}
    fit_rows = [r for r in fit_rows if r["signature"] not in holdout_signatures]
    fit_signatures = {r["signature"] for r in fit_rows}

    adaptation_pool = [rows[i] for i in adaptation_idx]
    adaptation_pool = [r for r in adaptation_pool if r["signature"] not in holdout_signatures | fit_signatures]
    by_group = defaultdict(list)
    for row in adaptation_pool:
        by_group[row["group"]].append(row)
    selected = []
    for group in sorted(by_group, key=_stable_key):
        candidates = sorted(by_group[group], key=lambda r: _stable_key(r["lnp_id"]))
        if candidates:
            selected.append(candidates[0])
        if len(selected) == 10:
            break
    if len(selected) < 10:
        raise RuntimeError(
            f"Frozen split has only {len(selected)} leakage-free feedback publications; cannot claim the 10-result gate"
        )
    selected_signatures = {r["signature"] for r in selected}
    if len(selected_signatures) != 10:
        raise RuntimeError("Feedback batch contains duplicate formulation signatures")

    model_before = _new_model().fit(
        np.vstack([r["x"] for r in fit_rows]),
        np.asarray([r["y"] for r in fit_rows]),
    )
    before = _metrics(model_before, holdout_rows)
    retrain_rows = fit_rows + selected
    model_after = _new_model().fit(
        np.vstack([r["x"] for r in retrain_rows]),
        np.asarray([r["y"] for r in retrain_rows]),
    )
    after = _metrics(model_after, holdout_rows)

    # Group bootstrap: equal weight per held-out paper, so one large publication cannot dominate.
    group_errors = defaultdict(lambda: [[], []])
    for i, row in enumerate(holdout_rows):
        group_errors[row["group"]][0].append((before["truth"][i] - before["predictions"][i]) ** 2)
        group_errors[row["group"]][1].append((after["truth"][i] - after["predictions"][i]) ** 2)
    per_group_delta = np.asarray([
        np.sqrt(np.mean(err_before)) - np.sqrt(np.mean(err_after))
        for err_before, err_after in group_errors.values()
    ])
    rng = np.random.default_rng(MODEL_SEED)
    boot = np.asarray([
        rng.choice(per_group_delta, size=len(per_group_delta), replace=True).mean()
        for _ in range(5000)
    ])
    ci = np.quantile(boot, [0.025, 0.975]).tolist()
    overlap_hold_fit = len(holdout_signatures & {r["signature"] for r in fit_rows})
    overlap_hold_feedback = len(holdout_signatures & selected_signatures)
    result = {
        "protocol": "docs/R4_LNP_ATLAS_PROTOCOL.md",
        "dataset": str(dataset.as_posix()),
        "dataset_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "target": "particle_size_nm_std; scalar/mean value in nm",
        "seed": MODEL_SEED,
        "parser_counts": dict(parse_counts),
        "n_raw": len(raw),
        "n_usable": len(rows),
        "n_fit_after_overlap_filter": len(fit_rows),
        "n_feedback": len(selected),
        "n_feedback_publications": len({r["group"] for r in selected}),
        "n_holdout": len(holdout_rows),
        "n_holdout_publications": len({r["group"] for r in holdout_rows}),
        "fit_publications": sorted({r["doi"] for r in fit_rows}),
        "feedback_publications": sorted({r["doi"] for r in selected}),
        "holdout_publications": sorted({r["doi"] for r in holdout_rows}),
        "leakage_audit": {
            "publication_overlap_fit_holdout": len({r["group"] for r in fit_rows} & {r["group"] for r in holdout_rows}),
            "publication_overlap_feedback_holdout": len({r["group"] for r in selected} & {r["group"] for r in holdout_rows}),
            "exact_formulation_overlap_fit_holdout": overlap_hold_fit,
            "exact_formulation_overlap_feedback_holdout": overlap_hold_feedback,
            "exact_formulation_overlap_fit_feedback": len(fit_signatures & selected_signatures),
        },
        "model": {
            "class": "sklearn.ensemble.ExtraTreesRegressor",
            "parameters": {"n_estimators": 500, "min_samples_leaf": 3, "max_features": 0.8, "random_state": MODEL_SEED},
            "feature_note": "RDKit descriptors by named component plus sorted normalized molar ratios; no paper or outcome metadata",
            "update": "refit on initial training rows plus 10 held-back real measurements from 10 distinct publications",
        },
        "before": {k: v for k, v in before.items() if k not in ("predictions", "truth")},
        "after": {k: v for k, v in after.items() if k not in ("predictions", "truth")},
        "mean_per_publication_rmse_reduction_nm": float(per_group_delta.mean()),
        "publication_bootstrap_95pct_ci_nm": [float(v) for v in ci],
        "improved": bool(after["rmse_nm"] < before["rmse_nm"]),
        "r4_data_gate_passed": bool(
            len(selected) >= 10
            and len({r["group"] for r in selected}) >= 10
            and overlap_hold_fit == 0
            and overlap_hold_feedback == 0
            and after["rmse_nm"] < before["rmse_nm"]
            and ci[0] > 0
        ),
        "r4_data_gate_reasons_not_met": [
            reason for condition, reason in (
                (len(selected) >= 10, "fewer_than_10_feedback_results"),
                (len({r["group"] for r in selected}) >= 10, "feedback_not_from_10_distinct_publications"),
                (overlap_hold_fit == 0 and overlap_hold_feedback == 0, "heldout_leakage_detected"),
                (after["rmse_nm"] < before["rmse_nm"], "holdout_rmse_did_not_decrease"),
                (ci[0] > 0, "paper_bootstrap_interval_includes_no_improvement"),
            ) if not condition
        ],
        "scope_limit": "Offline formulation-level public-data update; not the production single-molecule GNN or /lab/results API.",
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__, "rdkit": rdBase.rdkitVersion},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/external/lnp_atlas/LNP_Atlas_DB_202509_v1.csv")
    parser.add_argument("--out", default="docs/r4_lnp_atlas_evaluation.json")
    args = parser.parse_args()
    result = run(Path(args.dataset), Path(args.out))
    print(json.dumps({
        "usable": result["n_usable"],
        "feedback": result["n_feedback"],
        "holdout": result["n_holdout"],
        "rmse_before_nm": result["before"]["rmse_nm"],
        "rmse_after_nm": result["after"]["rmse_nm"],
        "improved": result["improved"],
        "r4_data_gate_passed": result["r4_data_gate_passed"],
    }, indent=2))


if __name__ == "__main__":
    main()
