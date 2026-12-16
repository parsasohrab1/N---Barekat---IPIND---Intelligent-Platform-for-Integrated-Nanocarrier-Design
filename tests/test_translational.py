import pytest

from ipind2.translational import (
    biodistribution_simulate,
    immunogenicity_screen,
    pkpd_simulate,
    protein_corona_analyze,
    validate_lims_record,
)


def test_pkpd_returns_bounded_timecourse_and_explicit_evidence_status():
    result = pkpd_simulate(10, 5, 0.5, 6, 8, 100, 1, duration_h=12, step_h=1)
    assert result["evidence_status"] == "parameterized_scenario_not_experimental_prediction"
    assert result["timecourse"][0]["plasma_mg_l"] == 0
    assert len(result["timecourse"]) == 13
    assert result["summary"]["cmax_mg_l"] > 0


def test_pkpd_rejects_nonphysical_inputs():
    with pytest.raises(ValueError):
        pkpd_simulate(-1, 5, 0.5, 6, 8, 100, 1)


def test_biodistribution_enforces_mass_balance():
    result = biodistribution_simulate(0.2, {"liver": 0.4, "spleen": 0.4}, [0, 2, 8])
    assert result["evidence_status"] == "mass_balance_scenario_not_pbpk_or_in_vivo_prediction"
    assert result["fraction_sum"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        biodistribution_simulate(0.2, {"liver": 0.2}, [0])


def test_corona_analysis_is_descriptive_and_normalizes_measured_abundance():
    result = protein_corona_analyze([
        {"protein": "Albumin", "abundance": 70},
        {"protein": "ApoE", "abundance": 30},
    ])
    assert result["protein_count"] == 2
    assert sum(x["relative_abundance"] for x in result["top_proteins"]) == pytest.approx(1.0)
    assert "adsorption kinetics" in result["not_inferred"]


def test_immunogenicity_missing_assays_are_unknown_not_low_risk():
    result = immunogenicity_screen({"c3a_fold_change": 1.0})
    assert result["status"] == "insufficient_assay_data"
    assert "sc5b9_fold_change" in result["missing_assays"]


def test_immunogenicity_flags_high_assay_result():
    result = immunogenicity_screen({"c3a_fold_change": 3.0})
    assert result["status"] == "review_flags_present"
    assert result["flags"][0]["assay"] == "c3a_fold_change"


def test_lims_envelope_validation_does_not_claim_persistence():
    record = {"sample_id": "S1", "candidate_id": "C1", "assay": "DLS",
              "value": "90.5", "unit": "nm", "timestamp": "2026-12-16T10:00:00Z",
              "source_system": "LIMS"}
    result = validate_lims_record(record)
    assert result["valid"] is True
    assert result["evidence_status"] == "validated_envelope_not_persisted"
    with pytest.raises(ValueError):
        validate_lims_record({"sample_id": "S1"})
