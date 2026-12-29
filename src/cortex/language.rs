//! Small, closed English grammars. Each production must consume its entire
//! input: no searching a sentence for something we know how to solve.
use super::{calculate, logic, Value};
mod grid;
#[cfg(test)]
mod tests;

fn prefix<'a>(s: &'a str, choices: &[&str]) -> Option<&'a str> {
    choices.iter().find_map(|p| s.strip_prefix(p))
}
fn suffix<'a>(s: &'a str, choices: &[&str]) -> Option<&'a str> {
    choices.iter().find_map(|p| s.strip_suffix(p))
}

pub(super) fn recognize(input: &str) -> Option<Value> {
    let norm = input.split_ascii_whitespace().collect::<Vec<_>>().join(" ");
    // '!' after a numeral may be factorial rather than emphasis.
    if norm
        .strip_suffix('!')
        .is_some_and(|s| s.trim_end().ends_with(|c: char| c.is_ascii_digit()))
    {
        return None;
    }
    let question = norm.ends_with('?');
    let body = norm
        .strip_suffix(['?', '.', '!'])
        .unwrap_or(&norm)
        .trim_end();
    let body = suffix(body, &[", please", " please", " for me"]).unwrap_or(body);
    let body = prefix(body, &["please, ", "please "]).unwrap_or(body);
    let body = prefix(body, &["can you ", "could you ", "would you ", "will you "]).unwrap_or(body);
    let body = body.strip_prefix("please ").unwrap_or(body);
    if body.is_empty() || body.contains('?') {
        return None;
    }
    if body.contains("origin") || body.contains("(0") {
        return grid::parse(body);
    }
    if body.contains("true") || body.contains("false") {
        return boolean(body, question);
    }
    arithmetic(body, question)
}

// A word numeral has one unambiguous boundary (no internal "and").
fn small(s: &str) -> Option<i128> {
    const LOW: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 8] = [
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];
    if let Some(i) = LOW.iter().position(|&n| n == s) {
        return Some(i as i128);
    }
    let (t, u) = match s.split_once([' ', '-']) {
        Some((t, u)) => (t, LOW[1..10].iter().position(|&n| n == u)? + 1),
        None => (s, 0),
    };
    Some(((TENS.iter().position(|&n| n == t)? + 2) * 10 + u) as i128)
}
fn number(s: &str) -> Option<i128> {
    if let Some(n) = s.strip_prefix("negative ") {
        if n.starts_with(['+', '-']) {
            return None;
        }
        return n.parse::<i128>().ok().or_else(|| small(n))?.checked_neg();
    }
    s.parse().ok().or_else(|| small(s))
}
fn task(s: &str) -> Option<&str> {
    prefix(
        s,
        &[
            "what is ",
            "what's ",
            "how much is ",
            "how much are ",
            "what are ",
            "what do you get if you ",
            "what do i get if i ",
            "what do you get when you ",
            "work out ",
            "calculate: ",
            "calculate ",
            "compute: ",
            "compute ",
            "evaluate: ",
            "evaluate ",
            "solve: ",
            "solve ",
            "find ",
            "give me ",
            "tell me ",
            "i need ",
        ],
    )
}
fn value(s: &str) -> Option<&str> {
    prefix(s, &["the result of ", "the value of ", "the answer to "])
}
fn arithmetic(body: &str, question: bool) -> Option<Value> {
    let conditional = prefix(body, &["if i ", "if you "]).and_then(|s| {
        suffix(
            s,
            &[
                ", what do i get",
                ", what do you get",
                ", what's the result",
                ", what is the result",
            ],
        )
    });
    let request = task(body).or(conditional).or_else(|| {
        body.strip_prefix("what would ")
            .and_then(|s| s.strip_suffix(" be"))
    });
    let s = request.unwrap_or(body);
    let s = value(s).unwrap_or(s);
    let s = s
        .strip_suffix(" together")
        .filter(|_| s.starts_with("add "))
        .unwrap_or(s);
    // Verb, connector, operator, reversed argument order.
    for (verb, link, op, reverse) in [
        ("add ", " to ", "+", false),
        ("add ", " and ", "+", false),
        ("sum ", " and ", "+", false),
        ("subtract ", " from ", "-", true),
        ("take ", " away from ", "-", true),
        ("take ", " from ", "-", true),
        ("multiply ", " by ", "*", false),
        ("multiply ", " and ", "*", false),
        ("increase ", " by ", "+", false),
        ("decrease ", " by ", "-", false),
    ] {
        if let Some((a, b)) = s
            .strip_prefix(verb)
            .filter(|x| !x.starts_with("of "))
            .and_then(|x| x.split_once(link))
        {
            let (a, b) = (number(a)?, number(b)?);
            return if reverse {
                calculate(b, op, a)
            } else {
                calculate(a, op, b)
            };
        }
    }
    if request.is_none() && !question {
        return None;
    }
    let noun = s.strip_prefix("the ").unwrap_or(s);
    for (name, op) in [("sum of ", "+"), ("total of ", "+"), ("product of ", "*")] {
        if let Some(pair) = noun.strip_prefix(name) {
            let (a, b) = pair.split_once(" and ")?;
            return calculate(number(a)?, op, number(b)?);
        }
    }
    let s = if question {
        s.strip_suffix('=').unwrap_or(s).trim_end()
    } else {
        s
    };
    for (word, op) in [
        (" plus ", "+"),
        (" minus ", "-"),
        (" times ", "*"),
        (" multiplied by ", "*"),
        (" added to ", "+"),
        (" x ", "*"),
    ] {
        if let Some((a, b)) = s.split_once(word) {
            return calculate(number(a)?, op, number(b)?);
        }
    }
    if let Some((a, b)) = s.split_once(" subtracted from ") {
        return calculate(number(b)?, "-", number(a)?);
    }
    // Compact numeric notation: consume optional sign, digits, a single
    // operator, then the entire signed second integer. Reject unasked ranges.
    let pos = s
        .char_indices()
        .skip(1)
        .find(|(_, c)| matches!(c, '+' | '-' | '*' | 'x'))?
        .0;
    let (a, right) = s.split_at(pos);
    let (op, b) = right.split_at(1);
    if op == "x" && a.trim_end().trim_start_matches(['-', '+']) == "0" {
        return None;
    }
    if request.is_none() && matches!(op, "-" | "x") && !body.ends_with('=') {
        return None;
    }
    // A generic question about 09-11 can mean a date, range, or identifier.
    // Require a math cue for unsigned pairs without two-sided spacing.
    if op == "-"
        && !(a.ends_with(' ') && b.starts_with(' '))
        && !a.starts_with(['+', '-'])
        && !b.trim_start().starts_with(['+', '-'])
        && !body.ends_with('=')
        && !["calculate", "compute", "evaluate", "solve", "work out"]
            .iter()
            .any(|verb| {
                body.strip_prefix(verb)
                    .is_some_and(|rest| rest.starts_with([' ', ':']))
            })
    {
        return None;
    }
    calculate(
        a.trim_end().parse().ok()?,
        if op == "x" { "*" } else { op },
        b.trim_start().parse().ok()?,
    )
}

fn literal(v: &str) -> Option<&str> {
    matches!(v, "true" | "false").then_some(v)
}
fn boolean(body: &str, question: bool) -> Option<Value> {
    // Unqualified "true or false" is also the ordinary prompt for a
    // missing proposition. Require an explicit evaluation cue there.
    let s = prefix(body, &["tell me whether ", "tell me if "]).unwrap_or(body);
    if let Some(claim) = s.strip_prefix("are ").or_else(|| s.strip_prefix("is ")) {
        for (count, op) in [
            ("exactly one of ", "xor"),
            ("at least one of ", "or"),
            ("both ", "and"),
        ] {
            if let Some(pair) = claim
                .strip_prefix(count)
                .and_then(|x| x.strip_suffix(" true"))
            {
                let (a, b) = pair.split_once(" and ")?;
                return logic(&format!("{} {op} {}", literal(a)?, literal(b)?));
            }
        }
    }
    let cue = prefix(
        s,
        &[
            "true or false: ",
            "is it true that ",
            "is the expression ",
            "boolean: ",
            "simplify ",
            "simplify: ",
        ],
    )
    .or_else(|| task(s));
    let tail = s
        .strip_prefix("what does ")
        .and_then(|v| suffix(v, &[" evaluate to", " equal", " return"]))
        .or_else(|| {
            s.strip_prefix("does ")
                .and_then(|v| suffix(v, &[" evaluate to true", " equal true", " hold"]))
        });
    let is = s.strip_prefix("is ");
    let raw = cue.or(tail).or(is).unwrap_or(s);
    if cue.is_none()
        && tail.is_none()
        && (!question || matches!(raw, "true or false" | "false or true"))
    {
        return None;
    }
    let expr = prefix(
        raw,
        &[
            "the truth value of ",
            "the boolean value of ",
            "the logical value of ",
            "the expression ",
            "this boolean expression: ",
            "the boolean expression ",
        ],
    )
    .or_else(|| value(raw))
    .unwrap_or(raw);
    let expr = if question {
        expr.strip_suffix('=').unwrap_or(expr).trim_end()
    } else {
        expr
    };
    if literal(expr).is_some() && is.is_none() {
        return None;
    }
    if let Some(v) = prefix(expr, &["the negation of ", "the opposite of "]) {
        return logic(&format!("not ({v})"));
    }
    let canonical = expr.replace(" exclusive or ", " xor ");
    // Prefer a complete expression to any predicate interpretation; an
    // invalid expression cannot be fixed by simply deleting its final word.
    if let Some(result) = logic(&canonical) {
        return Some(result);
    }
    if s != body {
        if let Some(v) = expr.strip_suffix(" is true") {
            return logic(v);
        }
        if let Some(v) = expr.strip_suffix(" is false") {
            return logic(&format!("not ({v})"));
        }
    }
    if s.starts_with("is the expression ") {
        if let Some(v) = expr.strip_suffix(" true") {
            return logic(v);
        }
        if let Some(v) = expr.strip_suffix(" false") {
            return logic(&format!("not ({v})"));
        }
    }
    None
}
