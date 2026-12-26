# Security Policy — StudyCraft AI

## Supported Scope

StudyCraft AI is currently developed as a **single-user, local academic study assistant** (default bind: `127.0.0.1`). It does not provide multi-user authentication, authorization, or tenant isolation and should not be exposed directly to the public internet.

See:
- [`docs/security/THREAT_MODEL.md`](docs/security/THREAT_MODEL.md)
- [`docs/security/SECURITY_RISK_REGISTER.md`](docs/security/SECURITY_RISK_REGISTER.md)
- [`docs/security/SECURE_CONFIGURATION.md`](docs/security/SECURE_CONFIGURATION.md)
- [`docs/security/BACKUP_AND_RECOVERY.md`](docs/security/BACKUP_AND_RECOVERY.md)
- [`docs/PHASE_09_SECURITY_HARDENING_REPORT.md`](docs/PHASE_09_SECURITY_HARDENING_REPORT.md)
- [`docs/PHASE_09_1_RELEASE_VALIDATION_REPORT.md`](docs/PHASE_09_1_RELEASE_VALIDATION_REPORT.md)

## Reporting a Vulnerability

No dedicated external security contact email is configured for this repository. If you discover a security issue:
1. Do **not** post API keys, private textbook content, or active credentials in public issues or pull requests.
2. Report the issue privately to the repository maintainer through the hosting platform's private advisory/reporting channel once enabled.
3. Include affected file paths, minimal reproduction steps using synthetic data, and expected vs actual behavior.

## Secret Handling

- Never commit `.env` files, API keys, or third-party copyrighted textbooks.
- Keep `backend/.env` gitignored and use `.env.example` with placeholders only.
- If a Gemini API key is accidentally pasted into chat, logs, or tracked files, revoke and rotate it immediately in Google AI Studio.
