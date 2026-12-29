#![cfg(feature = "cortex")]
use serde_json::Value;
use std::io::Write;
use std::process::{Command, Output, Stdio};

fn run(args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_irontimber-cortex"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}
fn rows(args: &[&str], input: &[u8]) -> Vec<Value> {
    let out = run(args, input);
    assert!(out.status.success() && out.stderr.is_empty());
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|s| {
            let v: Value = serde_json::from_str(s).unwrap();
            assert!(v["elapsed_ns"].is_u64());
            v
        })
        .collect()
}
#[test]
fn one_response_per_request() {
    let data = b"What is 09-11?\r\nCalculate 09-11.\n/cortex bad\nConvert 8.5 inches to cm";
    for args in [&[][..], &["--expanded"][..]] {
        let v = rows(args, data);
        assert_eq!(v.len(), 4);
        assert_eq!(v[0]["route"], "pass");
        assert!(v[0].get("answer").is_none());
        assert_eq!(v[1]["answer"], "-2");
        assert_eq!(v[1]["source"], "exact");
        assert!(v[2]["error"].is_string());
        if args.is_empty() {
            assert_eq!(v[3]["route"], "pass");
        } else {
            assert_eq!(v[3]["answer"], "21.59 cm");
        }
    }
}
#[test]
fn reject_unsupported_flags() {
    for args in [
        &["--expanded", "--expanded"][..],
        &["--unknown"],
        &["--expanded", "extra"],
    ] {
        assert_eq!(run(args, b"").status.code(), Some(2));
    }
}
#[test]
fn bounded_input() {
    let input = format!(
        "{}\r\n{}\n\nabc\0def\na\rb\n",
        "a".repeat(4096),
        "b".repeat(4097)
    );
    let v = rows(&[], input.as_bytes());
    assert_eq!(v.len(), 5);
    assert_eq!(v[0]["route"], "pass");
    assert!(v[1..].iter().all(|r| r["error"] == "invalid prompt"));
    assert_eq!(run(&[], &[0xff]).status.code(), Some(2));
    assert_eq!(run(&[], &[b'a'; 4098]).status.code(), Some(2));
}
