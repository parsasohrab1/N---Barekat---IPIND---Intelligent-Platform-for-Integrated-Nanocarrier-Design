# TRL 5 execution record

On 2026-12-13, the work was based on main at `47fdf2de7a30beea59d790dfa90e8a89ba12466e`.
The four unmet criteria, R3 through R6, remain open.

| Criterion | Evidence from this work | Remaining evidence |
| --- | --- | --- |
| R1 | The release-validation workflow trained model `20261213-release-e99cbd64` on 10,000 synthetic training rows, evaluated on 1,500 synthetic holdout rows, and passed NFR-01/02/03, FR-03, NFR-04/05/06/08 and the frozen benchmark gate. See the [workflow run](https://github.com/parsasohrab1/N---Barekat---IPIND---Intelligent-Platform-for-Integrated-Nanocarrier-Design/actions/runs/49093100384) and its `validated-release-model` artifact. | Preserve this exact model bundle with any downstream staging evidence. This verifies the repository's defined release gate; synthetic holdout scores are not experimental performance. |
| R2 | Re-ran the public LANTERN/AGILE HeLa benchmark on 1,100 records and the five predefined splits, with the full 80-epoch configuration. Mean R² was 0.5055 for IPIND and 0.4587 for the Random Forest baseline. See [rerun metrics](public_benchmark_recheck.json). | R2 passes under the repository's threshold. The endpoint is transfection efficiency, so this evidence does not establish accuracy on particle size or other project targets. |
| R3 | OpenMM 8.6.1 ran 0.02 ns on CPU for one previously reported candidate. The campaign correctly reported `complete: false`. Regression coverage checks that a successful shard alone cannot certify the full candidate list. The original 2 ns report remains in place. | Run the full campaign on durable compute, verify the simulation configuration against FR-05, and obtain at least 100 ns for each candidate. The current runner is a single-solute implicit-solvent model and its scope differs from the particle-level validation specified in the SRS. |
| R4 | The [experimental feedback evaluator](OPERATIONS.md#lab-feedback-fr-06fr-11) checks canonical structures for overlap and records input hashes and before/after RMSE. The software flow ran on 12 generated feedback rows and eight generated holdout rows. Public LNP Atlas physical-property data is now bundled in [`DATASETS.md`](DATASETS.md), but has not yet been split or evaluated through this loop. | Freeze a publication-aware independent holdout from the public data or lab data, run the evaluator with at least 10 real results, and document an error reduction. |
| R5 | In addition to the [native loopback smoke](staging_evidence/native_smoke.json), a [GitHub Actions Compose smoke run](https://github.com/parsasohrab1/N---Barekat---IPIND---Intelligent-Platform-for-Integrated-Nanocarrier-Design/actions/runs/49093785301) built the exact Compose topology on a disposable runner. It verified TLS 1.3 and rejection of TLS 1.2, PostgreSQL, Redis, TOTP login, authenticated design and report retrieval. Its evidence explicitly sets `staging_attested: false`; it used a disposable smoke model. | Deploy the release bundle on the team's intended persistent staging host, retain health and end-to-end evidence, and obtain the staging owner's attestation. |
| R6 | The local PostgreSQL smoke exercise included encrypted backup and restore, and a restored account was checked. The existing security test suite gives supporting evidence. | The independent reviewer verifies SEC-01 through SEC-06 on the release configuration and signs the result. Confirm the staging backup schedule and retention in that review. |

The R2 input came from `data/AGILE.csv` in [LANTERN commit 11240f29](https://github.com/AsalMehradfar/LANTERN/tree/11240f29ef92323649ae60d177b21df77e2d428b).
This rerun has separate output and does not change the recorded release history or default assessment files.

On commit `5178cb11d43fd9ea0660a216e34b8d3081b082de` on `Sonia-Kazemi`, GitHub Actions completed successfully for the full pytest suite, model gate and Compose smoke workflow ([CI run](https://github.com/parsasohrab1/N---Barekat---IPIND---Intelligent-Platform-for-Integrated-Nanocarrier-Design/actions/runs/49093785184), [Compose smoke](https://github.com/parsasohrab1/N---Barekat---IPIND---Intelligent-Platform-for-Integrated-Nanocarrier-Design/actions/runs/49093785301)). The release validation passed on commit `e98ebff4237c08e214c49af8e0571a00265cc5ad` ([run](https://github.com/parsasohrab1/N---Barekat---IPIND---Intelligent-Platform-for-Integrated-Nanocarrier-Design/actions/runs/49093100384)). These jobs ran on GitHub-hosted CI; they do not supply a persistent project staging host or replace real laboratory, MD or signed review evidence.

## Evidence for independent review

- SEC-01, SEC-04 and SEC-05: existing enrolment, TOTP login, audit and role tests, plus the authenticated staging flow.
- SEC-02: existing AES-256-GCM and encrypted-TOTP tests. Check encryption for the intended staging data stores and who can access the encryption key.
- SEC-03: Compose TLS configuration and the native test that negotiated TLS 1.3 and rejected TLS 1.2 with certificate verification enabled.
- SEC-06: PostgreSQL encrypted backup and verified restore in the smoke environment. Obtain separate evidence of the scheduled job and a restore on staging.

Save the final evidence against the same code and release bundle. Use
[the assessment instructions](TRL_ASSESSMENT.md) to enter signed attestations and run the assessment once the external evidence exists.
