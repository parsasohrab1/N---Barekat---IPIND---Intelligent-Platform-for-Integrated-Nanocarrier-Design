# Translational research modules — evidence and validation plan

## What is now executable

The dashboard exposes authenticated endpoints for four translational workflows plus a LIMS record contract validator.

| Module | Executable capability | Evidence boundary |
|---|---|---|
| PK/PD | Parameterized one-compartment IV depot-release model, first-order elimination and Emax response time course | Scenario calculation only; not a validated PBPK model, clinical PK forecast or dose recommendation |
| Biodistribution | Mass-balance validation and visualization of user-entered plasma/tissue fractions at selected times | Static partition scenario; no organ blood flows, permeability, RES uptake, metabolism or in-vivo inference |
| Protein corona | Normalization, ranking and Shannon diversity of user-supplied measured protein abundances | Descriptive proteomics; no adsorption-affinity model, hard/soft corona kinetics or clearance prediction |
| Immunogenicity | Conservative flags on measured complement, cytokine, hemolysis, endotoxin and anti-PEG assay inputs | Assay triage only; thresholds are configurable research defaults, not regulatory cutoffs or clinical risk probabilities |
| LIMS | Validates a minimum sample/candidate/assay/value/unit/timestamp/source envelope | No live connector, credentials, persistence or instrument integration is configured |

All translational endpoints are RBAC-protected. Results include model identifiers, assumptions and explicit evidence-status strings. Missing immunogenicity assays remain "insufficient_assay_data", never "low risk".

## Data/model work required before scientific prediction claims

1. **PK/PD:** curate formulation-linked release profiles and concentration-time datasets with dose, route, species, matrix, sampling schedule and assay LLOQ; fit compartmental/non-compartmental models; quantify parameter uncertainty; compare against held-out experiments and external datasets.
2. **Biodistribution:** collect quantitative organ-level concentration/time data, dose-normalized %ID/g or %ID, species, route, time, particle size/surface chemistry and assay method; develop PBPK/compartment model with blood-flow/permeability/RES terms; verify mass recovery and external holdout performance.
3. **Protein corona:** ingest LC-MS/MS proteomics with raw-file provenance, peptide/protein FDR, normalization method, plasma source/species, incubation time, particle composition and replicate metadata; model adsorption/abundance with grouped splits by study and independent external validation.
4. **Immunogenicity:** capture validated complement activation (C3a, C5a, SC5b-9), cytokine release, hemolysis, endotoxin, anti-PEG/ADA and relevant controls; stratify by species, matrix, concentration and time; define thresholds from qualified assays and domain-expert/regulatory review.
5. **LIMS:** select the partner's LIMS vendor/API, authentication method, network allowlist, sample/candidate identifier mapping, assay ontology, units, timestamps/time zones, retry/idempotency and audit requirements. The current endpoint only validates a record envelope and deliberately makes no network call.

## Acceptance gates

- Every dataset has source, license/permission, version, units, protocol, species, formulation composition, replicate and QC metadata.
- No random row split when samples share study/batch; use study-/batch-grouped train/validation/test splits and a locked external test set.
- Report MAE/RMSE/R² or task-appropriate calibration, confidence intervals, missingness and applicability domain; compare with simple baselines.
- Freeze model weights, feature schema, training manifest and validation report; add drift monitoring and rollback.
- Require independent scientific review and partner-lab confirmation before using predictions to support formulation selection or translational decisions.

**TRL remains unchanged.** Adding calculators and UI workflows is engineering progress, not evidence of validation in a relevant environment. No real experimental dataset, qualified LIMS connection, or prospective PK/PD/biodistribution validation is asserted by this implementation.
