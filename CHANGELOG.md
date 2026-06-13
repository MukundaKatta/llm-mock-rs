# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `MockLlm::when` — match calls with an arbitrary predicate over the raw
  messages JSON, enabling assertions on roles or structured fields.
- `MockLlm::when_sequence` / `MockLlm::always_sequence` — return a different
  canned response on each successive matching call, making it easy to drive
  multi-step agent loops (e.g. tool call then final answer). Once a sequence is
  exhausted, its final response repeats.
- `MockLlm::was_called`, `MockLlm::any_call_contains`, and `MockLlm::clear_rules`
  helpers for inspecting recorded calls and resetting state between tests.
- Integration tests under `tests/` and additional unit tests covering the new
  matchers, sequence behaviour, and edge cases.
- GitHub Actions CI running `cargo fmt --check`, `cargo clippy -D warnings`,
  `cargo build`, and `cargo test`.
- `LICENSE` file (MIT, matching the `license` field in `Cargo.toml`).

### Fixed

- Configuring a rule with an empty response sequence no longer panics with an
  index-out-of-bounds error; the rule is now skipped and matching falls through
  to the next rule (and ultimately the default response).

### Changed

- Normalised source formatting to satisfy `cargo fmt`.
- Expanded crate- and method-level documentation with runnable examples.
