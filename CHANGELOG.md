# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] – 2026-11-28

The first release: a Julia port of rlppinv 3.0.0 (the methodology of pylppinv 5.0.0) on CLSP.jl 1.0.0. The preparation of version 1.0.0 — code, tests and documentation — was assisted by Claude (Anthropic), an AI assistant.

### Added

- `lppinv()`: linear programs (A_ub·x ≤ b_ub, A_eq·x = b_eq, x ≥ 0 or other bounds) in the canonical form of CLSP with signed inequality slacks, rows with b_ub = Inf dropped, and `replace_value`.
- `LPPinvError` with the messages of pylppinv.
- Test suite `test/runtests.jl` (27 tests; references of pylppinv 5.0.0), run by `Pkg.test`.
