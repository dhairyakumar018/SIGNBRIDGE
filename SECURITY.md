# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability, please report it responsibly.

**Do NOT open a public GitHub issue for security vulnerabilities.**

Instead, email the maintainers directly with:
- Description of the vulnerability
- Steps to reproduce
- Potential impact

## Security Practices

- Camera data is processed locally and never uploaded by default
- No user recordings are stored without explicit permission
- API keys and secrets are never committed (`.env` is in `.gitignore`)
- No arbitrary file execution from user uploads
- CORS is configured to restrict origins

## Supported Versions

| Version | Supported |
|---------|-----------|
| 1.x     | ✅        |
