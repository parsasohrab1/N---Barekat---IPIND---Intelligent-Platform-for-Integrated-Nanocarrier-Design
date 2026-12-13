# TRL 5 execution record

On 2026-12-13, the work was based on main at `47fdf2de7a30beea59d790dfa90e8a89ba12466e`.
The four unmet criteria, R3 through R6, remain open.

| Criterion | Evidence from this work | Remaining evidence |
| --- | --- | --- |
| R1 | Earlier passing benchmark and validation reports are preserved. The locally trained smoke bundle ran through the frozen benchmark and missed the three release accuracy thresholds. | Re-run the frozen benchmark with the release model bundle intended for staging. |
| R2 | Re-ran the public LANTERN/AGILE HeLa benchmark on 1,100 records and the five predefined splits, with the full 80-epoch configuration. Mean R² was 0.5055 for IPIND and 0.4587 for the Random Forest baseline. See [rerun metrics](public_benchmark_recheck.json). | R2 passes under the repository's threshold. The endpoint is transfection efficiency, so this evidence does not establish accuracy on particle size or other project targets. |
| R3 | OpenMM 8.6.1 ran 0.02 ns on CPU for one previously reported candidate. The campaign correctly reported `complete: false`. Regression coverage checks that a successful shard alone cannot certify the full candidate list. The original 2 ns report remains in place. | Run the full campaign on durable compute, verify the simulation configuration against FR-05, and obtain at least 100 ns for each candidate. The current runner is a single-solute implicit-solvent model and its scope differs from the particle-level validation specified in the SRS. |
| R4 | The [experimental feedback evaluator](OPERATIONS.md#lab-feedback-fr-06fr-11) checks canonical structures for overlap and records input hashes and before/after RMSE. The software flow ran on 12 generated feedback rows and eight generated holdout rows. | Obtain the partner lab's measurement records, reserve the independent experimental holdout before training, and document an error reduction after updating on at least 10 real results. |
| R5 | The Compose configuration validates. A [native loopback smoke test](staging_evidence/native_smoke.json) verified TLS 1.3, the authenticated API flow, PostgreSQL and the API's Redis connection with a disposable model. | Build and run the actual Compose deployment with the release bundle on the intended staging host, retain its health and end-to-end evidence, and obtain the staging owner's attestation. |
| R6 | The local PostgreSQL smoke exercise included encrypted backup and restore, and a restored account was checked. The existing security test suite gives supporting evidence. | The independent reviewer verifies SEC-01 through SEC-06 on the release configuration and signs the result. Confirm the staging backup schedule and retention in that review. |

The R2 input came from `data/AGILE.csv` in [LANTERN commit 11240f29](https://github.com/AsalMehradfar/LANTERN/tree/11240f29ef92323649ae60d177b21df77e2d428b).
This rerun has separate output and does not change the recorded release history or default assessment files.

The latest main-branch CI run failed in the Parquet tests because PyArrow 26 requires NumPy 2 and
the project uses NumPy 1.x. After restricting PyArrow to a compatible range, the four seed-library
tests passed with NumPy 1.26.4 and PyArrow 25.0.1. The single-process full test run was stopped by
the execution environment. Focused runs cover the corrected Parquet tests, the lab and MD
changes, the staging API and the backup path.

## Evidence for independent review

- SEC-01, SEC-04 and SEC-05: existing enrolment, TOTP login, audit and role tests, plus the authenticated staging flow.
- SEC-02: existing AES-256-GCM and encrypted-TOTP tests. Check encryption for the intended staging data stores and who can access the encryption key.
- SEC-03: Compose TLS configuration and the native test that negotiated TLS 1.3 and rejected TLS 1.2 with certificate verification enabled.
- SEC-06: PostgreSQL encrypted backup and verified restore in the smoke environment. Obtain separate evidence of the scheduled job and a restore on staging.

Save the final evidence against the same code and release bundle. Use
[the assessment instructions](TRL_ASSESSMENT.md) to enter signed attestations and run the assessment once the external evidence exists.
