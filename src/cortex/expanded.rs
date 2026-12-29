//! Offline opt-in. Never retry an explicit request or change an existing answer.
use super::{answer_motion, calculate, explicit, json, route, Value, DIRECTIONS, LIMIT};
mod calendar;
mod grid;
mod numbers;
#[cfg(test)]
mod tests;
mod transform;

fn prefix<'a>(s: &'a str, choices: &[&str]) -> Option<&'a str> {
    choices.iter().find_map(|p| s.strip_prefix(p))
}
fn task(s: &str) -> Option<&str> {
    prefix(
        s,
        &[
            "what is ",
            "what's ",
            "how much is ",
            "find ",
            "compute ",
            "calculate ",
            "evaluate ",
            "work out ",
            "tell me ",
            "give me ",
        ],
    )
}
fn answer(route: &str, a: String) -> Value {
    json!({"route":route,"source":"exact","answer":a})
}

/// Try the base grammar first. Additional grammars are only available for short printable ASCII lines.
pub fn route_expanded(prompt: &str) -> Option<Value> {
    if let Some(v) = route(prompt) {
        return Some(v);
    }
    if prompt.len() > 320 || explicit(prompt) || !prompt.bytes().all(|c| (32..=126).contains(&c)) {
        return None;
    }
    // Normalize whitespace but preserve an equal-length original for literals and unit symbols.
    let raw = prompt
        .split_ascii_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let lower = raw.to_ascii_lowercase();
    let s = lower.strip_suffix(['?', '.']).unwrap_or(&lower);
    let s = s.strip_suffix(", please").unwrap_or(s);
    let end = s.len();
    let s = prefix(s, &["can you ", "could you ", "would you "]).unwrap_or(s);
    let s = s.strip_prefix("please ").unwrap_or(s);
    if s.is_empty() || s.contains(['?', '!']) {
        return None;
    }
    let original = &raw[end - s.len()..end];
    if let Some(word) = transform::reverse(s, original) {
        return Some(answer("reverse", word));
    }
    if s.contains('[') {
        return Some(answer("json", transform::array(s)?));
    }
    if s.contains(['$', '%']) {
        return Some(answer("finance", numbers::finance(s)?));
    }
    if s.contains("origin") || s.contains("(0,") {
        return grid::solve(s);
    }
    if s.contains("true") || s.contains("false") {
        return Some(answer("logic", boolean(s)?.to_string()));
    }
    if let Some(v) = calendar::solve(s) {
        return Some(answer("calendar", v));
    }
    if let Some(v) = numbers::convert(s, original) {
        return Some(answer("units", v));
    }
    numbers::arithmetic(s)
}

fn pair(s: &str, link: &str) -> Option<(bool, bool)> {
    let (a, b) = s.split_once(link)?;
    Some((a.parse().ok()?, b.parse().ok()?))
}
fn boolean(s: &str) -> Option<bool> {
    if let Some(q) = prefix(s, &["are the booleans ", "are "]) {
        for (tail, expected) in [
            (" equivalent", None),
            (" equal", None),
            (" the same truth value", None),
            (" both false", Some(false)),
            (" both true", Some(true)),
        ] {
            if let Some(p) = q.strip_suffix(tail) {
                let (a, b) = pair(p, " and ")?;
                return Some(a == b && expected.is_none_or(|v| a == v));
            }
        }
    }
    if let Some(q) = prefix(s, &["do the booleans ", "do "]) {
        for (tail, same) in [
            (" differ", false),
            (" have different truth values", false),
            (" have the same truth value", true),
            (" match", true),
        ] {
            if let Some(p) = q.strip_suffix(tail) {
                let (a, b) = pair(p, " and ")?;
                return Some((a == b) == same);
            }
        }
    }
    if let Some(q) = s.strip_prefix("does ") {
        let (a, b) = pair(q, " imply ")?;
        return Some(!a || b);
    }
    let q =
        task(s).or_else(|| prefix(s, &["is it true that ", "is ", "evaluate: ", "compute: "]))?;
    if let Some(p) = prefix(
        q,
        &[
            "the material implication: ",
            "material implication: ",
            "the implication: ",
            "implication: ",
        ],
    ) {
        let (a, b) = pair(p, " implies ")?;
        return Some(!a || b);
    }
    for link in [
        " implies ",
        " iff ",
        " if and only if ",
        " nand ",
        " nor ",
        " logically equivalent to ",
        " equivalent to ",
        " equal to ",
    ] {
        if q.contains(link) {
            let (a, b) = pair(q, link)?;
            return Some(match link {
                " implies " => !a || b,
                " nand " => !(a && b),
                " nor " => !(a || b),
                _ => a == b,
            });
        }
    }
    None
}
