/*!
llm-mock: deterministic mock LLM for testing agent pipelines.

```rust
use llm_mock::{MockLlm, MockResponse};
use serde_json::json;

let mut mock = MockLlm::new();
mock.when_contains("hello", MockResponse::text("hi there"));
let resp = mock.call(&json!([{"role": "user", "content": "say hello"}]));
assert_eq!(resp["content"].as_str().unwrap(), "hi there");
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

/// A condition for matching messages.
enum Condition {
    Contains(String),
    Exact(String),
    Always,
}

impl Condition {
    fn matches(&self, messages_str: &str) -> bool {
        match self {
            Condition::Contains(s) => messages_str.contains(s.as_str()),
            Condition::Exact(s) => messages_str == s.as_str(),
            Condition::Always => true,
        }
    }
}

struct Rule {
    condition: Condition,
    response: MockResponse,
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

    /// Add a rule: if messages contain `needle`, return `response`.
    pub fn when_contains(&mut self, needle: &str, response: MockResponse) {
        self.rules.push(Rule { condition: Condition::Contains(needle.to_string()), response });
    }

    /// Add a rule: if messages exactly equal `text`, return `response`.
    pub fn when_exact(&mut self, text: &str, response: MockResponse) {
        self.rules.push(Rule { condition: Condition::Exact(text.to_string()), response });
    }

    /// Always return this response (fallthrough default).
    pub fn always(&mut self, response: MockResponse) {
        self.rules.push(Rule { condition: Condition::Always, response });
    }

    /// Set the default response when no rule matches.
    pub fn set_default(&mut self, response: MockResponse) {
        self.default = response;
    }

    /// Simulate an LLM call. Returns a response JSON.
    pub fn call(&mut self, messages: &Value) -> Value {
        self.call_log.push(messages.clone());
        let messages_str = messages.to_string();
        for rule in &self.rules {
            if rule.condition.matches(&messages_str) {
                return rule.response.to_json();
            }
        }
        self.default.to_json()
    }

    /// Number of calls made.
    pub fn call_count(&self) -> usize { self.call_log.len() }

    /// Last messages sent.
    pub fn last_call(&self) -> Option<&Value> { self.call_log.last() }

    /// All recorded calls.
    pub fn call_log(&self) -> &[Value] { &self.call_log }

    /// Clear call log.
    pub fn reset_log(&mut self) { self.call_log.clear(); }
}

impl Default for MockLlm {
    fn default() -> Self { Self::new() }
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
        m.when_contains("search", MockResponse::tool_call("search", json!({"q": "rust"})));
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
}
