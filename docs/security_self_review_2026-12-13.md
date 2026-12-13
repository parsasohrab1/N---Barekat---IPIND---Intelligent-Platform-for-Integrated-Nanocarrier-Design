# Sonia-K Lab security self-review

- Review date: 2026-12-13
- Reviewed branch: `Sonia-Kazemi`
- Reviewed revision: `0eaac65314112ccfca8ac2f86089036377c116eb`
- Scope: application authentication and authorization, deployment configuration, audit logging, TLS, encryption, and backup wiring.
- Review type: static implementation review by the agent that also prepared changes on this branch. This is **not independent** and does not satisfy TRL R6 sign-off.
- Execution: source and deployment files were inspected. No dynamic penetration test or production-host check was performed.

## Findings requiring action before an independent R6 sign-off

| ID | Priority | Finding | Evidence | Recommended action |
| --- | --- | --- | --- | --- |
| SR-01 | High | Login reveals account lock state: a locked account receives a different message from an unknown user or incorrect credentials. The early locked-account path also skips the bcrypt work used to equalize unknown-user responses. Repeated failed attempts can lock a known user's account for 15 minutes, allowing targeted denial of service. | `src/ipind2/security/auth.py:199-220` | Return the same external response for unknown, locked, disabled, and incorrect-credential cases. Design a throttling/lockout policy that resists both guessing and deliberate lockout, and verify response timing and status codes. |
| SR-02 | High | TOTP enrollment confirmation has no attempt throttling or failed-attempt audit. The endpoint checks a password and a six-digit TOTP code, then calls `confirm_totp`; repeated guesses are not counted by the login lockout logic. | `src/ipind2/api/app.py:334-345` | Add bounded, shared throttling for enrollment attempts, audit failures, and confirm the chosen controls on a multi-process staging deployment. |
| SR-03 | Medium | SEC-06 backup encryption exists as a callable helper, but the Compose deployment has no scheduler or backup service configured. Therefore the requirement for an automatic daily database backup is not demonstrated by the deployed configuration. | `src/ipind2/security/tls.py:32-89`; `docker-compose.yml` | Configure a daily backup on the intended host, protect the key and backup destination, define retention, and record a restore drill. |
| SR-04 | Medium | Failed bearer-token checks return before an audit event is written. In Compose, Nginx forwards an address header, but Uvicorn is launched with `--no-proxy-headers`; the application's `request.client.host` therefore records its direct proxy peer rather than the original client address. | `src/ipind2/api/app.py:257-280, 317`; `docker-compose.yml:7`; `deploy/nginx.conf:17-20` | Audit rejected authentication attempts without storing tokens. Configure trusted-proxy handling for the known proxy only, and verify the resulting client address in staging logs. |
| SR-05 | Medium | The API body-size middleware rejects oversized bodies only when a valid `Content-Length` is present. Nginx currently enforces a 2 MB limit for the reference Compose path, but direct API deployments can bypass that proxy limit. | `src/ipind2/api/app.py:225-240`; `deploy/nginx.conf:14` | Enforce the limit in the application for streamed/chunked requests as well, or restrict deployment so all untrusted traffic must pass through the proxy. |

## SEC-01..SEC-06 evidence status

| Requirement | Code evidence | Review status |
| --- | --- | --- |
| SEC-01 — two-factor authentication | Login requires password and TOTP; enrollment is confirmed before login is enabled. | Implemented, with SR-02 still open. |
| SEC-02 — encryption at rest | AES-256-GCM encrypts TOTP secrets and backup files; the encryption key is read from the environment. | Code path present. Staging key custody, access restrictions, and recovery/rotation procedure remain unverified. |
| SEC-03 — TLS 1.3 | Nginx config permits TLS 1.3 only; the disposable Compose smoke test negotiated TLS 1.3 and rejected TLS 1.2. | Local CI evidence only. A trusted certificate, real staging endpoint, and configuration review remain outstanding. |
| SEC-04 — activity logging | Successful logins, login failures, and authorized route access are written to the audit table. | Partial; rejected bearer-token requests are not logged and proxy client-IP attribution needs correction (SR-04). |
| SEC-05 — role-based access | Explicit permission mapping denies unknown roles; job/report/export access checks job ownership or admin role. | Code evidence is present. Independent route-by-route verification is still required. |
| SEC-06 — automatic daily backup | Encrypted backup code supports SQLite and PostgreSQL. | Not demonstrated as automatic: no schedule is configured in the Compose deployment (SR-03). |

## Overall result

This self-review found useful controls and concrete gaps. It is not a clean security approval. Fix or formally accept the findings, deploy the release configuration on the intended staging host, and have a different qualified reviewer verify SEC-01 through SEC-06 and sign the evidence. Until that happens, TRL criterion R6 remains open.

The authentication observations follow OWASP's current guidance to keep failure responses generic and to design throttling/lockout controls against both guessing and account lockout denial of service: https://cheatsheetseries.owasp.org/cheatsheets/Authentication_Cheat_Sheet.html
