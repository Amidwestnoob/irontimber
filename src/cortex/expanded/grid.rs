//! Origin only; lower to the existing exact solver, one primitive per step or turn.
use super::{answer_motion, prefix, Value, DIRECTIONS, LIMIT};

fn pose(q: &str) -> bool {
    if matches!(
        q,
        "where is it and which way is it facing"
            | "where does it end up and which way is it facing"
            | "where do i end up and which way am i facing"
            | "where do i end up and which way am i pointing"
            | "where do i end up and facing which way"
            | "where am i and which way am i facing"
    ) {
        return true;
    }
    let q = prefix(
        q,
        &[
            "what is ",
            "what are ",
            "give me ",
            "give ",
            "report ",
            "return ",
            "state ",
            "find ",
        ],
    )
    .unwrap_or(q);
    let q = prefix(q, &["the ", "its ", "my "]).unwrap_or(q);
    let q = prefix(q, &["final ", "end ", "ending ", "resulting "]).unwrap_or(q);
    matches!(
        q,
        "pose"
            | "x,y,heading"
            | "position and direction"
            | "coordinates and heading"
            | "position and heading"
            | "coordinates and direction"
            | "position and orientation"
            | "location and heading"
    )
}
fn action(s: &str, tape: &mut String) -> Option<()> {
    let s = prefix(s, &["i ", "it "]).unwrap_or(s);
    let turn = match s {
        "turn left"
        | "turns left"
        | "rotate left"
        | "rotate 90 degrees counterclockwise"
        | "make a left quarter turn" => Some('1'),
        "turn right"
        | "turns right"
        | "rotate right"
        | "rotate 90 degrees clockwise"
        | "make a right quarter turn" => Some('2'),
        "turn around" | "turns around" | "turn 180 degrees" | "about-face" => Some('3'),
        _ => None,
    };
    if let Some(op) = turn {
        if tape.len() >= LIMIT {
            return None;
        }
        tape.push(op);
        return Some(());
    }
    let (op, n) = if let Some(n) = prefix(
        s,
        &[
            "advance ",
            "advances ",
            "move forward ",
            "moves forward ",
            "forward ",
            "go forward ",
            "walk forward ",
        ],
    ) {
        ('4', n)
    } else if let Some(n) = prefix(
        s,
        &[
            "retreat ",
            "retreats ",
            "move back ",
            "moves back ",
            "back ",
            "move backward ",
            "go back ",
        ],
    ) {
        ('7', n)
    } else {
        let s = prefix(s, &["move ", "moves ", "walk ", "go "])?;
        if let Some(n) = s.strip_suffix(" forward") {
            ('4', n)
        } else {
            ('7', s.strip_suffix(" backward")?)
        }
    };
    let n = match n.split_once(' ') {
        Some((n, "steps" | "step" | "cells" | "cell" | "squares" | "square")) => n,
        None => n,
        _ => return None,
    };
    let count = if n == "one" {
        1
    } else {
        if n.starts_with('0') || n.len() > 2 || !n.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        n.parse::<usize>().ok()?
    };
    if count == 0 || count > LIMIT - tape.len() {
        return None;
    }
    tape.extend(std::iter::repeat_n(op, count));
    Some(())
}
pub(super) fn solve(s: &str) -> Option<Value> {
    let s = s.replace("(0, 0)", "(0,0)");
    let s = prefix(&s, &["on a square grid, ", "on a grid, ", "on a grid "]).unwrap_or(&s);
    // A named piece and the speaker cannot share one tape.
    let first = s.split(' ').any(|v| matches!(v, "i" | "my"));
    let third = s.starts_with("a ")
        || s.starts_with("the ")
        || s.split(' ').any(|v| matches!(v, "it" | "its"));
    if first && third {
        return None;
    }
    let s = prefix(
        s,
        &[
            "a token ",
            "a pawn ",
            "a robot ",
            "a rover ",
            "the robot ",
            "the rover ",
            "i ",
        ],
    )
    .unwrap_or(s);
    let s = prefix(
        s,
        &[
            "starts ",
            "begins ",
            "start ",
            "begin ",
            "starting ",
            "beginning ",
        ],
    )
    .unwrap_or(s);
    let s = prefix(s, &["at ", "from "])?;
    let s = prefix(s, &["the origin", "(0,0)"])?;
    let s = prefix(s, &[", ", " "])?;
    let s = prefix(s, &["facing ", "pointing ", "heading ", "looking "])?;
    let (h, rest) = s.split_once([':', ',', '.', ';'])?;
    let h = DIRECTIONS.iter().position(|&v| v == h)?;
    let rest = rest.strip_prefix(' ')?;
    let rest = rest.strip_prefix("commands: ").unwrap_or(rest);
    let (path, query) = rest.rsplit_once(['.', ';'])?;
    if !pose(query.strip_prefix(' ')?) {
        return None;
    }
    let path = path
        .replace(", and then ", ", ")
        .replace(", then ", ", ")
        .replace(", and ", ", ")
        .replace(" and then ", ", ")
        .replace(" then ", ", ")
        .replace(" and ", ", ")
        .replace(". ", ", ")
        .replace("; ", ", ");
    let mut tape = String::new();
    for (i, clause) in path.split(", ").enumerate() {
        if i >= 8 {
            return None;
        }
        action(clause, &mut tape)?;
    }
    answer_motion(h, &tape)
}
