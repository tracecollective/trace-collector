# Contributing to Trace Collector

Thanks for contributing!

## Local Guardrails

Enable the repository's local pre-commit and pre-push hygiene hooks:

```bash
git config core.hooksPath .githooks
```

## Required Checks Before Opening a PR

```bash
./scripts/check-public-hygiene.sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## Testing Rules

- Use **strictly synthetic fixtures** in all tests. Never commit real user sessions, real tokens, private paths, or internal hostnames.
- Never add `--skip-gitleaks` or weaken mandatory secret-scanning gates.
