/*!
llm-mock: deterministic mock LLM for testing agent pipelines.

`llm-mock` replaces a real language-model call with a predictable, rule-based
stand-in so you can unit-test agent loops, tool-dispatch logic, and prompt
construction without hitting a network API.

# Quick start

```rust
use llm_mock::{MockLlm, MockResponse};
use serde_json::json;

let mut mock = MockLlm::new();
mock.when_contains("hello", MockResponse::text("hi there"));
let resp = mock.call(&json!([{"role": "user", "content": "say hello"}]));
assert_eq!(resp["content"].as_str().unwrap(), "hi there");
```

# Matching rules

Rules are evaluated in the order they were added; the **first** matching rule
wins. Available matchers:

- [`MockLlm::when_contains`] — match when the serialized messages contain a substring.
- [`MockLlm::when_exact`] — match when the serialized messages equal a string exactly.
- [`MockLlm::when`] — match using an arbitrary predicate over the messages [`Value`].
- [`MockLlm::always`] — match unconditionally (a fallthrough rule).

If no rule matches, the response set with [`MockLlm::set_default`] is returned.

# Multi-step agent loops

Use [`MockLlm::when_sequence`] (or [`MockLlm::always_sequence`]) to return a
different response on each successive matching call. This is the idiomatic way
to drive an agent through, e.g., a tool call followed by a final answer:

```rust
use llm_mock::{MockLlm, MockResponse};
use serde_json::json;

let mut mock = MockLlm::new();
mock.always_sequence(vec![
    MockResponse::tool_call("search", json!({"q": "rust"})),
    MockResponse::text("Rust is a systems programming language."),
]);

let first = mock.call(&json!([{"role": "user", "content": "what is rust?"}]));
assert_eq!(first["stop_reason"], "tool_use");

let second = mock.call(&json!([{"role": "user", "content": "what is rust?"}]));
assert_eq!(second["stop_reason"], "end_turn");
```
*/

use serde_json::Value;

/// A canned response from the mock.
#[derive(Debug, Clone)]
pub struct MockResponse {
    pub content: String,
    pub tool_calls: Vec<Value>,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub stop_reason: String,
}

impl MockResponse {
    /// Simple text response.
    pub fn text(content: &str) -> Self {
        Self {
            content: content.to_string(),
            tool_calls: Vec::new(),
            input_tokens: 100,
            output_tokens: content.split_whitespace().count() as u64,
            stop_reason: "end_turn".to_string(),
        }
    }

    /// Tool-call response.
    pub fn tool_call(name: &str, input: Value) -> Self {
        Self {
            content: String::new(),
            tool_calls: vec![serde_json::json!({"type": "tool_use", "name": name, "input": input})],
            input_tokens: 100,
            output_tokens: 10,
            stop_reason: "tool_use".to_string(),
        }
    }

    /// Convert to a response JSON object.
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "content": self.content,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "stop_reason": self.stop_reason,
        })
    }
}

/// A predicate over the raw messages [`Value`] used by [`MockLlm::when`].
type Predicate = Box<dyn Fn(&Value) -> bool + Send + Sync>;

/// A condition for matching messages.
enum Condition {
    Contains(String),
    Exact(String),
    Always,
    Predicate(Predicate),
}

impl Condition {
    /// Returns `true` if this condition matches the given call.
    ///
    /// `messages` is the raw value passed to [`MockLlm::call`] and
    /// `messages_str` is its serialized form (cached so it is only computed
    /// once per call).
    fn matches(&self, messages: &Value, messages_str: &str) -> bool {
        match self {
            Condition::Contains(s) => messages_str.contains(s.as_str()),
            Condition::Exact(s) => messages_str == s.as_str(),
            Condition::Always => true,
            Condition::Predicate(p) => p(messages),
        }
    }
}

/// The response(s) a rule produces when it matches.
enum Reply {
    /// A single response returned on every match.
    Single(MockResponse),
    /// A sequence of responses returned one per match. Once exhausted, the
    /// last element is repeated for every subsequent match.
    Sequence {
        responses: Vec<MockResponse>,
        index: usize,
    },
}

impl Reply {
    /// Produce the response for this match, advancing internal state if needed.
    ///
    /// Returns `None` for an empty sequence so the caller can fall through to
    /// the next rule (or the default) rather than panic.
    fn next(&mut self) -> Option<&MockResponse> {
        match self {
            Reply::Single(r) => Some(r),
            Reply::Sequence { responses, index } => {
                if responses.is_empty() {
                    return None;
                }
                let i = (*index).min(responses.len() - 1);
                *index += 1;
                Some(&responses[i])
            }
        }
    }
}

struct Rule {
    condition: Condition,
    reply: Reply,
}

/// A deterministic mock LLM.
pub struct MockLlm {
    rules: Vec<Rule>,
    default: MockResponse,
    call_log: Vec<Value>,
}

impl MockLlm {
    pub fn new() -> Self {
        Self {
            rules: Vec::new(),
            default: MockResponse::text("mock response"),
            call_log: Vec::new(),
        }
    }

    /// Add a rule: if the serialized messages contain `needle`, return `response`.
    pub fn when_contains(&mut self, needle: &str, response: MockResponse) {
        self.rules.push(Rule {
            condition: Condition::Contains(needle.to_string()),
            reply: Reply::Single(response),
        });
    }

    /// Add a rule: if the serialized messages equal `text` exactly, return `response`.
    pub fn when_exact(&mut self, text: &str, response: MockResponse) {
        self.rules.push(Rule {
            condition: Condition::Exact(text.to_string()),
            reply: Reply::Single(response),
        });
    }

    /// Add a rule that matches using an arbitrary predicate over the raw
    /// messages [`Value`].
    ///
    /// This is useful when substring/exact matching is too coarse, e.g. to
    /// inspect a specific message role or a structured field.
    ///
    /// ```
    /// use llm_mock::{MockLlm, MockResponse};
    /// use serde_json::json;
    ///
    /// let mut mock = MockLlm::new();
    /// mock.when(
    ///     |msgs| msgs.as_array().is_some_and(|a| a.len() > 1),
    ///     MockResponse::text("multi-turn"),
    /// );
    /// let r = mock.call(&json!([{"role": "user", "content": "a"},
    ///                           {"role": "assistant", "content": "b"}]));
    /// assert_eq!(r["content"], "multi-turn");
    /// ```
    pub fn when<F>(&mut self, predicate: F, response: MockResponse)
    where
        F: Fn(&Value) -> bool + Send + Sync + 'static,
    {
        self.rules.push(Rule {
            condition: Condition::Predicate(Box::new(predicate)),
            reply: Reply::Single(response),
        });
    }

    /// Always return this response (an unconditional fallthrough rule).
    pub fn always(&mut self, response: MockResponse) {
        self.rules.push(Rule {
            condition: Condition::Always,
            reply: Reply::Single(response),
        });
    }

    /// Add a rule that returns each response in `responses` on successive
    /// matching calls when the serialized messages contain `needle`.
    ///
    /// Once the sequence is exhausted, the final response repeats. This is the
    /// idiomatic way to test multi-step agent loops (e.g. a tool call followed
    /// by a final answer).
    pub fn when_sequence(&mut self, needle: &str, responses: Vec<MockResponse>) {
        self.rules.push(Rule {
            condition: Condition::Contains(needle.to_string()),
            reply: Reply::Sequence {
                responses,
                index: 0,
            },
        });
    }

    /// Add an unconditional rule that returns each response in `responses` on
    /// successive calls. Once exhausted, the final response repeats.
    pub fn always_sequence(&mut self, responses: Vec<MockResponse>) {
        self.rules.push(Rule {
            condition: Condition::Always,
            reply: Reply::Sequence {
                responses,
                index: 0,
            },
        });
    }

    /// Set the default response returned when no rule matches.
    pub fn set_default(&mut self, response: MockResponse) {
        self.default = response;
    }

    /// Simulate an LLM call, recording it in the call log and returning a
    /// response JSON object shaped like a provider reply.
    pub fn call(&mut self, messages: &Value) -> Value {
        self.call_log.push(messages.clone());
        let messages_str = messages.to_string();
        for rule in &mut self.rules {
            if rule.condition.matches(messages, &messages_str) {
                // An empty sequence yields no response; fall through to the
                // next rule (and ultimately the default) instead of panicking.
                if let Some(resp) = rule.reply.next() {
                    return resp.to_json();
                }
            }
        }
        self.default.to_json()
    }

    /// Number of calls made.
    pub fn call_count(&self) -> usize {
        self.call_log.len()
    }

    /// Returns `true` if [`MockLlm::call`] has never been invoked.
    pub fn was_called(&self) -> bool {
        !self.call_log.is_empty()
    }

    /// Last messages sent.
    pub fn last_call(&self) -> Option<&Value> {
        self.call_log.last()
    }

    /// All recorded calls.
    pub fn call_log(&self) -> &[Value] {
        &self.call_log
    }

    /// Returns `true` if any recorded call's serialized messages contain `needle`.
    pub fn any_call_contains(&self, needle: &str) -> bool {
        self.call_log.iter().any(|c| c.to_string().contains(needle))
    }

    /// Clear the call log, leaving configured rules intact.
    pub fn reset_log(&mut self) {
        self.call_log.clear();
    }

    /// Remove all configured rules, leaving the call log intact.
    pub fn clear_rules(&mut self) {
        self.rules.clear();
    }
}

impl Default for MockLlm {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn msgs(content: &str) -> Value {
        json!([{"role": "user", "content": content}])
    }

    #[test]
    fn when_contains_matches() {
        let mut m = MockLlm::new();
        m.when_contains("hello", MockResponse::text("hi"));
        let r = m.call(&msgs("say hello world"));
        assert_eq!(r["content"], "hi");
    }

    #[test]
    fn default_when_no_rule() {
        let mut m = MockLlm::new();
        m.set_default(MockResponse::text("default"));
        let r = m.call(&msgs("something"));
        assert_eq!(r["content"], "default");
    }

    #[test]
    fn tool_call_response() {
        let mut m = MockLlm::new();
        m.when_contains(
            "search",
            MockResponse::tool_call("search", json!({"q": "rust"})),
        );
        let r = m.call(&msgs("please search for rust"));
        assert_eq!(r["stop_reason"], "tool_use");
        assert!(!r["tool_calls"].as_array().unwrap().is_empty());
    }

    #[test]
    fn call_count_increments() {
        let mut m = MockLlm::new();
        m.call(&msgs("1"));
        m.call(&msgs("2"));
        assert_eq!(m.call_count(), 2);
    }

    #[test]
    fn last_call_recorded() {
        let mut m = MockLlm::new();
        let req = msgs("hello");
        m.call(&req);
        assert_eq!(m.last_call().unwrap(), &req);
    }

    #[test]
    fn reset_log() {
        let mut m = MockLlm::new();
        m.call(&msgs("x"));
        m.reset_log();
        assert_eq!(m.call_count(), 0);
    }

    #[test]
    fn first_rule_wins() {
        let mut m = MockLlm::new();
        m.when_contains("hi", MockResponse::text("first"));
        m.when_contains("hi", MockResponse::text("second"));
        let r = m.call(&msgs("hi"));
        assert_eq!(r["content"], "first");
    }

    #[test]
    fn always_rule_matches_anything() {
        let mut m = MockLlm::new();
        m.always(MockResponse::text("always"));
        let r = m.call(&msgs("anything"));
        assert_eq!(r["content"], "always");
    }

    #[test]
    fn response_has_token_counts() {
        let r = MockResponse::text("hello world");
        let j = r.to_json();
        assert!(j["input_tokens"].as_u64().unwrap() > 0);
        assert!(j["output_tokens"].as_u64().unwrap() > 0);
    }

    #[test]
    fn response_stop_reason() {
        let r = MockResponse::text("ok");
        assert_eq!(r.stop_reason, "end_turn");
        let t = MockResponse::tool_call("fn", json!({}));
        assert_eq!(t.stop_reason, "tool_use");
    }

    #[test]
    fn call_log_accessible() {
        let mut m = MockLlm::new();
        m.call(&msgs("a"));
        m.call(&msgs("b"));
        assert_eq!(m.call_log().len(), 2);
    }

    #[test]
    fn no_rules_uses_default_text() {
        let mut m = MockLlm::new();
        let r = m.call(&msgs("anything"));
        assert_eq!(r["content"], "mock response");
    }

    #[test]
    fn when_exact_matches_only_exact() {
        let mut m = MockLlm::new();
        let exact = msgs("hi").to_string();
        m.when_exact(&exact, MockResponse::text("matched"));
        assert_eq!(m.call(&msgs("hi"))["content"], "matched");
        // A superset string should not match an exact rule.
        assert_eq!(m.call(&msgs("hi there"))["content"], "mock response");
    }

    #[test]
    fn predicate_rule_matches() {
        let mut m = MockLlm::new();
        m.when(
            |msgs| msgs.as_array().is_some_and(|a| a.len() > 1),
            MockResponse::text("multi"),
        );
        let single = m.call(&msgs("one"));
        assert_eq!(single["content"], "mock response");
        let multi = m.call(&json!([
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"}
        ]));
        assert_eq!(multi["content"], "multi");
    }

    #[test]
    fn when_sequence_returns_in_order_then_repeats() {
        let mut m = MockLlm::new();
        m.when_sequence(
            "go",
            vec![MockResponse::text("first"), MockResponse::text("second")],
        );
        assert_eq!(m.call(&msgs("go"))["content"], "first");
        assert_eq!(m.call(&msgs("go"))["content"], "second");
        // Exhausted: the last response repeats.
        assert_eq!(m.call(&msgs("go"))["content"], "second");
    }

    #[test]
    fn always_sequence_drives_agent_loop() {
        let mut m = MockLlm::new();
        m.always_sequence(vec![
            MockResponse::tool_call("search", json!({"q": "rust"})),
            MockResponse::text("done"),
        ]);
        assert_eq!(m.call(&msgs("x"))["stop_reason"], "tool_use");
        assert_eq!(m.call(&msgs("y"))["stop_reason"], "end_turn");
    }

    #[test]
    fn empty_sequence_falls_through_to_default() {
        let mut m = MockLlm::new();
        m.when_sequence("go", vec![]);
        // An empty sequence must not panic; it falls through to the default.
        let r = m.call(&msgs("go"));
        assert_eq!(r["content"], "mock response");
    }

    #[test]
    fn was_called_tracks_invocation() {
        let mut m = MockLlm::new();
        assert!(!m.was_called());
        m.call(&msgs("x"));
        assert!(m.was_called());
    }

    #[test]
    fn any_call_contains_searches_log() {
        let mut m = MockLlm::new();
        m.call(&msgs("the quick brown fox"));
        assert!(m.any_call_contains("brown"));
        assert!(!m.any_call_contains("zebra"));
    }

    #[test]
    fn clear_rules_keeps_log() {
        let mut m = MockLlm::new();
        m.when_contains("hi", MockResponse::text("hello"));
        m.call(&msgs("hi"));
        m.clear_rules();
        assert_eq!(m.call_count(), 1);
        // With no rules, the next call falls through to the default.
        assert_eq!(m.call(&msgs("hi"))["content"], "mock response");
    }

    #[test]
    fn tool_call_payload_shape() {
        let r = MockResponse::tool_call("lookup", json!({"id": 7}));
        let j = r.to_json();
        let calls = j["tool_calls"].as_array().unwrap();
        assert_eq!(calls[0]["type"], "tool_use");
        assert_eq!(calls[0]["name"], "lookup");
        assert_eq!(calls[0]["input"]["id"], 7);
    }
}
