# R4 public-data evaluation protocol (frozen before evaluation)

## Question and acceptance rule

Can a formulation-level model improve prediction of experimentally reported LNP hydrodynamic size after receiving ten new real formulation results, when the final test consists of papers not used for fitting or feedback?

The outcome is `particle_size_nm_std`. Accept only a numeric value or a mean followed by the source file's `¡¾`/`±` uncertainty marker. For explicit `Z-average` plus `number average` entries, use the Z-average. Exclude ranges and other ambiguous/mixed values. Do not edit the bundled CSV.

## Frozen design

- Input: the bundled LNP Atlas CSV, verified against the SHA-256 in [`DATASETS.md`](DATASETS.md).
- Split unit: normalized publication DOI (paper title only when DOI is absent). Split publications into 20% final holdout and 20% feedback publications using fixed seeds `20261213` and `20261214`; the remaining publications form the initial training set.
- Feedback: select one measured formulation from each of ten distinct feedback publications, deterministically by `lnp_id`. These ten labels are added once to the initial training data, then the same model family is refit.
- Leakage controls: do not use paper metadata, measured outcomes other than size, or bioactivity in the features. Remove exact formulation-signature duplicates from training/feedback if they occur in the held-out publications. Verify no DOI or exact formulation signature crosses the final boundary.
- Features: RDKit descriptors for each named component, presence indicators, and the four parsed molar-ratio values sorted and normalized. Sorting is intentional: it avoids assigning a ratio token to a lipid role because the source's examples/interpretations have shown order ambiguity. It also limits the signal this evaluation can use.
- Model: ExtraTrees regressor with fixed parameters and seed, no tuning against the final holdout. Compare the fit before feedback with the refit after the ten feedback records.
- Success: at least ten feedback labels from ten papers, zero held-out formulation overlap, lower final-holdout RMSE after update, and a positive paper-bootstrap 95% interval for the mean per-paper RMSE reduction. Otherwise R4 remains unmet.

## Scope

This is a formulation-level offline feedback evaluation, not a test of the single-molecule GNN or of the `/lab/results` API. A pass would establish the public-data learning loop for LNP size only; it would not validate zeta, loading, biological endpoints, or the full laboratory deployment loop. Report that boundary alongside any positive metric.

Run with the project's Python dependencies and RDKit:

```bash
python scripts/r4_lnp_atlas_grouped_validation.py
```
