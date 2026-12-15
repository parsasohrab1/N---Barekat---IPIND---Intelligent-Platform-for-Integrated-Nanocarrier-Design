# Assurance checklist

Use this checklist for release reviews. Items remain open until evidence is linked.

| Review | Evidence to record | Status |
|---|---|---|
| Scientific claims | Evidence register, scope and limitations | Register added |
| Model identity | Release identifier and matching report identifier | Review required |
| Data rights | Source, license and approval for each external dataset | Review required |
| Security | Independent reviewer, date, findings and remediation | Review required |
| Deployment | Environment, health checks and signed staging report | Review required |
| Recovery | Backup restoration test date and outcome | Review required |

## Register validation

Run `python tools/check_evidence.py` from the repository root.
The check verifies register structure and local file references. It does not
verify the truth of a claim, confirm licenses or certify an independent review.
An independently verified entry must include a separate local verification report,
a reviewer and an ISO review date.

## Release review

Record the reviewer, date, release identifier and evidence links for each review.
Keep sensitive security findings in the approved restricted channel and reference
the review outcome here without including secrets.
