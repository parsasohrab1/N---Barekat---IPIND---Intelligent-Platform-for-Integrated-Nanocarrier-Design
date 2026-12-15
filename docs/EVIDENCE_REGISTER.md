# Evidence register

This register summarizes evidence described in the repository. It does not
constitute independent reproduction or laboratory verification.

| Evidence | Source | Scope and limitation |
|---|---|---|
| Synthetic holdout | [Model validation](MODEL_VALIDATION.md), [raw report](validation_report.json) | Rule-generated targets with noise. Metrics assess learning on synthetic data. |
| Public-data benchmark | [Reported results](public_benchmark.json), [LANTERN source](https://github.com/AsalMehradfar/LANTERN) | Reported 1,100 records and five splits for HeLa transfection efficiency. The source CSV is external. |
| Molecular dynamics | [Validation report](MODEL_VALIDATION.md) | Reported 2 ns per candidate for three single molecules in implicit solvent. Does not establish nanoparticle stability. |
| Laboratory feedback | [Technology readiness assessment](TRL_ASSESSMENT.md) | Zero project-specific real lab results reported. |
| Public structure inventory | [Raw report](validation_report.json) | One million combinatorial structures reported, with zero from public sources in that inventory. |

## Interpretation

The public benchmark reports mean R² of 0.507 for the platform with fingerprints
and 0.459 for the random forest baseline. The platform release bundle described
in the validation report was trained without those fingerprints. The comparison
therefore does not establish the performance of that bundle.

Experimental accuracy for the platform's size, zeta potential and cytotoxicity
targets remains unverified in the cited reports. The reported public benchmark
does not measure those targets.

## Verification status

The numbers above are transcribed from project documents. Independent
reproduction would require the exact external dataset version, split definitions,
environment and execution records. These were not independently verified for
this register.
