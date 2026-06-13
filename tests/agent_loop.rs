//! Integration tests that exercise `llm-mock` exactly as a downstream crate
//! would: through its public API, from a separate compilation unit.

use llm_mock::{MockLlm, MockResponse};
use serde_json::json;

fn user(content: &str) -> serde_json::Value {
    json!([{"role": "user", "content": content}])
}

/// A tiny agent loop: it keeps calling the model, dispatching any tool call it
/// receives, until the model returns a final text answer. This mirrors the
/// real use case the crate is designed for.
fn run_agent(mock: &mut MockLlm, prompt: &str, max_steps: usize) -> String {
    let mut steps = 0;
    loop {
        steps += 1;
        assert!(steps <= max_steps, "agent exceeded max steps");
        let resp = mock.call(&user(prompt));
        if resp["stop_reason"] == "tool_use" {
            // Pretend we executed the tool and continue the loop.
            continue;
        }
        return resp["content"].as_str().unwrap_or_default().to_string();
    }
}

#[test]
fn agent_loop_terminates_with_final_answer() {
    let mut mock = MockLlm::new();
    mock.always_sequence(vec![
        MockResponse::tool_call("search", json!({"q": "rust"})),
        MockResponse::tool_call("read", json!({"url": "https://rust-lang.org"})),
        MockResponse::text("Rust is a systems programming language."),
    ]);

    let answer = run_agent(&mut mock, "what is rust?", 10);
    assert_eq!(answer, "Rust is a systems programming language.");
    // One call per sequence element.
    assert_eq!(mock.call_count(), 3);
}

#[test]
fn routes_by_content_to_distinct_responses() {
    let mut mock = MockLlm::new();
    mock.when_contains("weather", MockResponse::text("it is sunny"));
    mock.when_contains("time", MockResponse::text("it is noon"));
    mock.set_default(MockResponse::text("I do not know"));

    assert_eq!(
        mock.call(&user("how is the weather"))["content"],
        "it is sunny"
    );
    assert_eq!(mock.call(&user("what time is it"))["content"], "it is noon");
    assert_eq!(mock.call(&user("hello"))["content"], "I do not know");
}

#[test]
fn call_log_is_inspectable_for_assertions() {
    let mut mock = MockLlm::new();
    mock.always(MockResponse::text("ok"));

    mock.call(&user("first question"));
    mock.call(&user("second question"));

    assert_eq!(mock.call_count(), 2);
    assert!(mock.any_call_contains("second question"));
    assert_eq!(
        mock.last_call().unwrap()[0]["content"],
        json!("second question")
    );

    mock.reset_log();
    assert!(!mock.was_called());
}

#[test]
fn predicate_inspects_structured_messages() {
    let mut mock = MockLlm::new();
    // Match only when there is a system message present.
    mock.when(
        |msgs| {
            msgs.as_array()
                .is_some_and(|arr| arr.iter().any(|m| m["role"] == "system"))
        },
        MockResponse::text("with system prompt"),
    );
    mock.set_default(MockResponse::text("no system prompt"));

    let with_system = json!([
        {"role": "system", "content": "be helpful"},
        {"role": "user", "content": "hi"}
    ]);
    assert_eq!(mock.call(&with_system)["content"], "with system prompt");
    assert_eq!(mock.call(&user("hi"))["content"], "no system prompt");
}
