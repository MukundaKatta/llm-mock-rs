# llm-mock

A deterministic mock LLM for testing agent pipelines in Rust.

`llm-mock` lets you replace a real language-model call with a predictable,
rule-based stand-in. Instead of hitting a network API (which is slow,
non-deterministic, and costs money), you configure canned responses keyed on the
content of the messages you send. This makes it easy to unit-test agent loops,
tool-calling logic, and prompt construction without any external dependencies.

## Features

- **Deterministic responses** — no randomness, no network, fully reproducible.
- **Rule matching** — return responses based on substring matches (`when_contains`),
  exact matches (`when_exact`), or an unconditional fallthrough (`always`).
- **Tool-call simulation** — produce `tool_use` style responses to exercise
  agent tool-dispatch code paths.
- **Call recording** — inspect how many times the mock was called, the last
  request, and the full call log, then reset it between tests.
- **JSON-shaped output** — responses include `content`, `tool_calls`,
  `input_tokens`, `output_tokens`, and `stop_reason` so they resemble a real
  provider response.

## Installation

Add it to your `Cargo.toml`:

```toml
[dev-dependencies]
llm-mock = "0.1"
```

Or with cargo:

```sh
cargo add --dev llm-mock
```

## Usage

```rust
use llm_mock::{MockLlm, MockResponse};
use serde_json::json;

let mut mock = MockLlm::new();
mock.when_contains("hello", MockResponse::text("hi there"));

let resp = mock.call(&json!([{"role": "user", "content": "say hello"}]));
assert_eq!(resp["content"].as_str().unwrap(), "hi there");
```

### Simulating a tool call

```rust
use llm_mock::{MockLlm, MockResponse};
use serde_json::json;

let mut mock = MockLlm::new();
mock.when_contains("search", MockResponse::tool_call("search", json!({"q": "rust"})));

let resp = mock.call(&json!([{"role": "user", "content": "please search for rust"}]));
assert_eq!(resp["stop_reason"], "tool_use");
```

### Inspecting calls

```rust
use llm_mock::MockLlm;
use serde_json::json;

let mut mock = MockLlm::new();
mock.call(&json!([{"role": "user", "content": "one"}]));
mock.call(&json!([{"role": "user", "content": "two"}]));

assert_eq!(mock.call_count(), 2);
assert!(mock.last_call().is_some());

mock.reset_log();
assert_eq!(mock.call_count(), 0);
```

## API overview

| Method | Description |
| --- | --- |
| `MockLlm::new()` | Create a mock with a default `"mock response"` fallback. |
| `when_contains(needle, response)` | Match when the serialized messages contain `needle`. |
| `when_exact(text, response)` | Match when the serialized messages equal `text`. |
| `always(response)` | Match any message (fallthrough rule). |
| `set_default(response)` | Set the response used when no rule matches. |
| `call(messages)` | Run the mock against `messages`, returning a response JSON. |
| `call_count()` | Number of calls made so far. |
| `last_call()` | The most recent messages sent. |
| `call_log()` | All recorded calls. |
| `reset_log()` | Clear the recorded call log. |

Rules are evaluated in registration order, and the first matching rule wins.

`MockResponse::text(content)` builds a plain text response, and
`MockResponse::tool_call(name, input)` builds a tool-use response.

## Tech stack

- Rust (edition 2021)
- [`serde_json`](https://crates.io/crates/serde_json) for JSON message handling

## Development

```sh
cargo build
cargo test
```

## License

Licensed under the MIT License.
