"""Evaluate one lab feedback round on a separate, fixed experimental holdout."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from ..active_learning.loop import EXPERIMENTAL_TO_TARGET, ActiveLearningLoop
from ..featurization import canonical_smiles
from ..training import ModelBundle
from ..trl import MIN_REAL_LAB_RESULTS


def _read_measurements(path: Path, measurement: str) -> tuple[pd.DataFrame, str]:
    raw = path.read_bytes()
    data = pd.read_csv(BytesIO(raw), dtype={"smiles": str})
    required = ["smiles", measurement]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {', '.join(sorted(missing))}")
    data = data.loc[:, required].copy()
    data["smiles"] = data["smiles"].fillna("").map(canonical_smiles)
    data[measurement] = pd.to_numeric(data[measurement], errors="coerce")
    if data.empty or data["smiles"].isna().any() or not np.isfinite(data[measurement]).all():
        raise ValueError(f"{path.name}: every row must have a valid SMILES and a finite primary measurement")
    if data["smiles"].duplicated().any():
        raise ValueError(f"{path.name}: duplicate molecular structures; aggregate replicates before validation")
    return data, hashlib.sha256(raw).hexdigest()


def validate_feedback(
    model_dir: Path,
    feedback_path: Path,
    holdout_path: Path,
    measurement: str,
    provenance: str,
) -> dict:
    if not provenance.strip():
        raise ValueError("Provide the reference for the laboratory data used in both CSV files")
    target = EXPERIMENTAL_TO_TARGET[measurement]
    feedback, feedback_hash = _read_measurements(feedback_path, measurement)
    holdout, holdout_hash = _read_measurements(holdout_path, measurement)
    if len(feedback) < MIN_REAL_LAB_RESULTS:
        raise ValueError(f"Provide at least {MIN_REAL_LAB_RESULTS} distinct measured feedback rows")
    if set(feedback["smiles"]) & set(holdout["smiles"]):
        raise ValueError("Feedback and holdout contain the same molecular structure")

    bundle = ModelBundle.load(str(model_dir))
    predictors = {"physico": bundle.physico, "bio": bundle.bio}
    predictor = next((name for name, model in predictors.items() if target in model.target_names), None)
    if predictor is None:
        raise ValueError(f"The model bundle does not predict {target}")
    loop = ActiveLearningLoop({predictor: predictors[predictor]}, feedback["smiles"].to_dict())
    loop.ingest(feedback.assign(molecule_id=feedback.index))
    report = loop.retrain(holdout=holdout.rename(columns={measurement: target}))
    if report is None or report.n_new < MIN_REAL_LAB_RESULTS:
        raise ValueError("Fewer than ten measured rows were used for the update")
    before = report.metrics_before.get(target)
    after = report.metrics_after.get(target)
    if before is None or after is None or not np.isfinite([before, after]).all():
        raise ValueError("The chosen target did not produce finite holdout metrics")
    return {
        "laboratory_evidence": provenance.strip(),
        "model_version": bundle.version,
        "feedback_sha256": feedback_hash,
        "holdout_sha256": holdout_hash,
        "feedback_rows_used": report.n_new,
        "holdout_rows": len(holdout),
        "target": target,
        "metric": "normalized_rmse",
        "before": before,
        "after": after,
        "holdout_improved": after < before,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--feedback", required=True, type=Path)
    parser.add_argument("--holdout", required=True, type=Path)
    parser.add_argument("--measurement", required=True, choices=EXPERIMENTAL_TO_TARGET)
    parser.add_argument("--lab-evidence", required=True, help="Reference to the source laboratory evidence")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = validate_feedback(args.model_dir, args.feedback, args.holdout, args.measurement, args.lab_evidence)
    except ValueError as exc:
        parser.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Holdout improvement: {report['holdout_improved']}. Report: {args.out}")
    return 0 if report["holdout_improved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
