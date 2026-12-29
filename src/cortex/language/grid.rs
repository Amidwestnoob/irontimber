//! Pose requests only. Require an explicit origin, heading, complete sequence
//! of discrete actions and a question about *both* position and orientation.
use super::{prefix, small, Value};
use crate::cortex::{answer_motion, DIRECTIONS, LIMIT};

fn pose_query(s: &str) -> bool {
    let s = prefix(
        s,
        &[
            "what's ",
            "what is ",
            "what are ",
            "give me ",
            "give ",
            "report ",
            "return ",
            "find ",
            "tell me ",
        ],
    )
    .unwrap_or(s);
    let s = prefix(s, &["my ", "the ", "our ", "its "]).unwrap_or(s);
    let s = prefix(s, &["final ", "ending ", "resulting ", "new "]).unwrap_or(s);
    let s = s.strip_suffix(" now").unwrap_or(s);
    if matches!(
        s,
        "pose" | "x,y,heading" | "x,y and heading" | "x,y,and heading"
    ) {
        return true;
    }
    if let Some((pos, dir)) = s.split_once(" and ") {
        if matches!(pos, "position" | "coordinates" | "location")
            && matches!(
                dir,
                "heading" | "direction" | "orientation" | "facing direction"
            )
        {
            return true;
        }
        if matches!(
            pos,
            "where am i"
                | "where do i end up"
                | "where do i finish"
                | "where will i be"
                | "where am i now"
        ) {
            return matches!(
                dir,
                "which way am i facing"
                    | "what direction am i facing"
                    | "which way do i face"
                    | "which direction do i face"
                    | "which direction am i facing"
                    | "which way will i be facing"
                    | "what's my heading"
                    | "what is my heading"
            );
        }
    }
    false
}

fn start(s: &str) -> Option<(usize, &str)> {
    let s = prefix(
        s,
        &[
            "on a grid,",
            "on a square grid,",
            "on a grid ",
            "grid: ",
            "suppose ",
        ],
    )
    .unwrap_or(s);
    let s = prefix(
        s,
        &[
            "i'm ",
            "i am ",
            "i ",
            "we ",
            "you ",
            "a robot ",
            "the robot ",
        ],
    )
    .unwrap_or(s);
    let s = prefix(
        s,
        &["starting ", "start ", "starts ", "begin ", "beginning "],
    )
    .unwrap_or(s);
    let (setup, s) = if let Some(loc) = prefix(s, &["at ", "from "]) {
        let loc = prefix(loc, &["the origin", "(0,0)"])?;
        prefix(loc, &[",", " "])?.split_once([',', ':', '.', ';'])?
    } else {
        let (setup, loc) = s.split_once(" at ")?;
        let loc = prefix(loc, &["the origin", "(0,0)"])?;
        (setup, loc.strip_prefix([',', ':', '.', ';'])?)
    };
    let h = prefix(
        setup,
        &[
            "facing ",
            "looking ",
            "pointing ",
            "headed ",
            "heading ",
            "pointed ",
        ],
    )?;

    let index = DIRECTIONS.iter().position(|&v| v == h)?;
    let s = s.trim_start();
    Some((index, s.strip_prefix("then ").unwrap_or(s)))
}
fn distance(s: &str) -> Option<usize> {
    let n = s
        .strip_suffix(" steps")
        .or_else(|| s.strip_suffix(" squares"))
        .or_else(|| s.strip_suffix(" cells"))
        .or_else(|| s.strip_suffix(" spaces"))
        .or_else(|| s.strip_suffix(" step"))
        .or_else(|| s.strip_suffix(" square"))
        .or_else(|| s.strip_suffix(" cell"))
        .or_else(|| s.strip_suffix(" space"))
        .unwrap_or(s);
    let count = if n == "a" && n != s {
        1
    } else if n.bytes().all(|v| v.is_ascii_digit()) {
        n.parse().ok()?
    } else {
        small(n)? as usize
    };
    (1..=LIMIT).contains(&count).then_some(count)
}
fn action(s: &str, ops: &mut String) -> Option<()> {
    let s = prefix(s, &["i ", "we ", "you "]).unwrap_or(s);
    if ops.len() >= LIMIT {
        return None;
    }
    let turn = match s {
        "wait" | "pause" => Some('0'),
        "left" | "turn left" | "rotate left" | "turn 90 degrees left" => Some('1'),
        "right" | "turn right" | "rotate right" | "turn 90 degrees right" => Some('2'),
        "turn around" | "turn 180 degrees" | "make a u-turn" | "about-face" => Some('3'),
        _ => None,
    };
    if let Some(op) = turn {
        ops.push(op);
        return Some(());
    }
    let s = prefix(s, &["move ", "walk ", "go ", "step ", "travel "]).unwrap_or(s);
    let (back, n) = if let Some(n) = prefix(s, &["forward ", "forwards ", "advance "]) {
        (false, n)
    } else if let Some(n) = prefix(s, &["back ", "backward ", "backwards "]) {
        (true, n)
    } else if let Some(n) = s
        .strip_suffix(" forward")
        .or_else(|| s.strip_suffix(" forwards"))
    {
        (false, n)
    } else {
        (
            true,
            s.strip_suffix(" back").or_else(|| {
                s.strip_suffix(" backward")
                    .or_else(|| s.strip_suffix(" backwards"))
            })?,
        )
    };
    let mut left = distance(n)?;
    // Lower long distances to the original instruction alphabet. Bound the
    // expanded tape, not just the number of English clauses.
    while left != 0 {
        if ops.len() >= LIMIT {
            return None;
        }
        let k = if back { 1 } else { left.min(3) };
        ops.push(if back { '7' } else { ['4', '5', '6'][k - 1] });
        left -= k;
    }
    Some(())
}

pub(super) fn parse(body: &str) -> Option<Value> {
    if body.split('.').skip(1).any(|s| !s.starts_with(' ')) {
        return None;
    }
    let text = body
        .replace(", ", ",")
        .replace("( ", "(")
        .replace(" )", ")");
    let (heading, rest) = start(&text)?;
    let (path, query) = rest.rsplit_once(['.', ';'])?;
    if !pose_query(query.trim_start()) {
        return None;
    }
    let path = path
        .replace(". then ", ",")
        .replace("; then ", ",")
        .replace(",and then ", ",")
        .replace(",then ", ",")
        .replace(",and ", ",")
        .replace(" and then ", ",")
        .replace(" then ", ",")
        .replace(" and ", ",");
    let mut ops = String::new();
    for clause in path.split([',', ';', '.']) {
        action(clause.trim(), &mut ops)?;
    }
    answer_motion(heading, &ops)
}
