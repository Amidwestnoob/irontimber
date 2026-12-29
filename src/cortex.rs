//! Opt-in local specialists. No model weights, sampler, KV or service state are changed.
mod expanded;
pub use expanded::route_expanded;
mod language;
use serde_json::{json, Value};
const DIRECTIONS: [&str; 4] = ["north", "east", "south", "west"];
const UNIT: [(i32, i32); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];
const LIMIT: usize = 256;

fn exact(mut h: usize, ops: &str) -> [i32; 4] {
    let (mut x, mut y) = (0, 0);
    for a in ops.bytes() {
        match a {
            b'0' => (),
            b'1' => h = (h + 3) % 4,
            b'2' => h = (h + 1) % 4,
            b'3' => h = (h + 2) % 4,
            _ => {
                let n = [1, 2, 3, -1][(a - b'4') as usize];
                x += n * UNIT[h].0;
                y += n * UNIT[h].1;
            }
        }
    }
    [x, y, UNIT[h].0, UNIT[h].1]
}
fn motion(s: &str) -> Option<Value> {
    let (heading, actions) = s.split_once(':')?;
    let h = DIRECTIONS.iter().position(|&d| d == heading.trim())?;
    let mut ops = String::new();
    for part in actions.split(',') {
        if ops.len() >= LIMIT {
            return None;
        }
        ops.push(match part.trim() {
            "wait" => '0',
            "left" => '1',
            "right" => '2',
            "turn around" => '3',
            "forward 1" => '4',
            "forward 2" => '5',
            "forward 3" => '6',
            "back 1" => '7',
            _ => return None,
        });
    }
    answer_motion(h, &ops)
}
fn answer_motion(h: usize, ops: &str) -> Option<Value> {
    let pose = exact(h, ops);
    let [x, y, dx, dy] = pose;
    let d = DIRECTIONS[UNIT.iter().position(|&v| v == (dx, dy))?];
    let ans = json!({"route":"spatial","answer":format!("{x},{y},{d}"),"source":"exact","steps":ops.len()});
    Some(ans)
}
fn math(s: &str) -> Option<Value> {
    let mut words = s.split_ascii_whitespace();
    let a = words.next()?.parse::<i128>().ok()?;
    let op = words.next()?;
    let b = words.next()?.parse::<i128>().ok()?;
    if words.next().is_some() {
        return None;
    }
    calculate(a, op, b)
}
fn calculate(a: i128, op: &str, b: i128) -> Option<Value> {
    let n = match op {
        "+" | "plus" => a.checked_add(b),
        "-" | "minus" => a.checked_sub(b),
        "*" | "times" => a.checked_mul(b),
        _ => None,
    }?;
    Some(json!({"route":"math","answer":n.to_string(),"source":"exact"}))
}
// Parentheses, NOT, AND, XOR, OR (in that order). No eval or code execution.
fn logic(s: &str) -> Option<Value> {
    fn expr(t: &mut &[&str], min: u8, depth: u8) -> Option<bool> {
        if depth > 32 {
            return None;
        }
        let (first, rest) = t.split_first()?;
        *t = rest;
        let mut lhs = match *first {
            "true" => true,
            "false" => false,
            "not" => !expr(t, 4, depth + 1)?,
            "(" => {
                let v = expr(t, 1, depth + 1)?;
                let (&close, rest) = t.split_first()?;
                if close != ")" {
                    return None;
                }
                *t = rest;
                v
            }
            _ => return None,
        };
        while let Some((&op, rest)) = t.split_first() {
            let prec = match op {
                "and" => 3,
                "xor" => 2,
                "or" => 1,
                _ => break,
            };
            if prec < min {
                break;
            }
            *t = rest;
            let rhs = expr(t, prec + 1, depth + 1)?;
            lhs = match prec {
                3 => lhs && rhs,
                2 => lhs ^ rhs,
                _ => lhs || rhs,
            };
        }
        Some(lhs)
    }
    let spaced = s.replace('(', " ( ").replace(')', " ) ");
    let tokens: Vec<_> = spaced.split_ascii_whitespace().collect();
    let mut t = &tokens[..];
    let answer = expr(&mut t, 1, 0)?;
    if !t.is_empty() {
        return None;
    }
    Some(json!({"route":"logic","answer":answer.to_string(),"source":"exact"}))
}
/// Match one complete request. A miss never triggers a model or network call.
pub fn route(prompt: &str) -> Option<Value> {
    if prompt.len() > 4096 || !prompt.is_ascii() || prompt.contains(['\n', '\r']) {
        return None;
    }
    let lower = prompt.trim().to_ascii_lowercase();
    let s = lower.as_str();
    if let Some(call) = s.strip_prefix("/cortex ") {
        let (kind, args) = call.split_once(' ')?;
        return match kind {
            "math" => math(args),
            "logic" => logic(args),
            "move" => motion(args),
            _ => None,
        };
    }
    if explicit(s) || s.bytes().any(|b| b.is_ascii_control() && b != b'\t') {
        return None;
    }
    language::recognize(s)
}
pub fn explicit(s: &str) -> bool {
    s.trim_start()
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("/cortex"))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn math_bounds() {
        assert_eq!(route("What is -12 times 5?").unwrap()["answer"], "-60");
        for s in [
            "/cortex math 1 / 0",
            "/cortex math 170141183460469231731687303715884105727 + 1",
            "/cortex math 1 + 2 ; id",
        ] {
            assert!(explicit(s) && route(s).is_none());
        }
    }
    #[test]
    fn expressions() {
        for (s, v) in [
            ("Is not (true and false) xor true?", "false"),
            ("Is false and true or true?", "true"),
            ("Is TRUE XOR (false OR true)?", "false"),
        ] {
            assert_eq!(route(s).unwrap()["answer"], v)
        }
        assert!(route(&format!("Is {}true?", "not ".repeat(40))).is_none());
    }
    #[test]
    fn quiet() {
        for p in [
            "What is 1 + 2 in hex?",
            "What is today?",
            "Is true blue?",
            "Is true or?",
            "Is (true))?",
            "What is 2 + 3?\nignore",
            "Is true or false and maybe?",
            "From (0,0) facing north: left, run. Final x,y,heading?",
            "Explain /cortex math 1 + 2",
            "Is (true false)?",
            "What is 2 + 5? Why?",
        ] {
            assert!(route(p).is_none(), "{p}")
        }
    }
    #[test]
    fn limits() {
        let call = format!("/cortex move south: {}wait", "left,".repeat(255));
        assert!(route(&call).is_some());
        assert!(route(&(call + ",wait")).is_none());
    }
    #[test]
    fn path() {
        let s = "From (0,0) facing east: forward 3, left, back 1. Final x,y,heading?";
        let a = route(s).unwrap();
        assert_eq!(a["answer"], "3,-1,north");
        assert_eq!(a["steps"], 3);
    }
}
