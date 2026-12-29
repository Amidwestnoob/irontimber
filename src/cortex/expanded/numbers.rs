use super::{answer, calculate, prefix, task, Value};
mod units;
pub(super) use units::convert;

// No exponent, locale punctuation, leading zero padding or implicit precision.
fn integer(s: &str) -> Option<i128> {
    let digits = s.strip_prefix('-').unwrap_or(s);
    if !(1..=12).contains(&digits.len())
        || (digits.len() > 1 && digits.starts_with('0'))
        || !digits.bytes().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    s.parse().ok()
}
fn decimal(s: &str, places: usize) -> Option<(i128, i128)> {
    let (w, f) = match s.split_once('.') {
        Some((w, f))
            if (1..=places).contains(&f.len()) && f.bytes().all(|c| c.is_ascii_digit()) =>
        {
            (w, f)
        }
        Some(_) => return None,
        None => (s, ""),
    };
    let scale = 10i128.checked_pow(f.len() as u32)?;
    let fraction = if f.is_empty() {
        0
    } else {
        f.parse::<i128>().ok()?
    };
    let whole = integer(w)?.checked_mul(scale)?;
    let n = if w.starts_with('-') {
        whole.checked_sub(fraction)?
    } else {
        whole.checked_add(fraction)?
    };
    Some((n, scale))
}
// Exact long division. No rounding even on the last digit.
fn render(num: i128, den: i128) -> Option<String> {
    if den == 0 {
        return None;
    }
    let sign = if num != 0 && (num < 0) != (den < 0) {
        "-"
    } else {
        ""
    };
    let (n, d) = (num.unsigned_abs(), den.unsigned_abs());
    let mut out = format!("{sign}{}", n / d);
    let mut rem = n % d;
    for i in 0..12 {
        if rem == 0 {
            break;
        }
        if i == 0 {
            out.push('.');
        }
        rem = rem.checked_mul(10)?;
        out.push(char::from_digit((rem / d) as u32, 10)?);
        rem %= d;
    }
    (rem == 0).then_some(out)
}
pub(super) fn arithmetic(s: &str) -> Option<Value> {
    let cue = task(s).or_else(|| {
        prefix(
            s,
            &[
                "how much do i get when i ",
                "what do i get when i ",
                "what are ",
            ],
        )
    });
    let q = cue.unwrap_or(s);
    if let Some(p) = prefix(q, &["deduct ", "take off ", "take away "]) {
        let (a, b) = p.split_once(" from ")?;
        return calculate(integer(b)?, "-", integer(a)?);
    }
    if let Some(p) = q.strip_prefix("from ") {
        let (a, b) = p.split_once(' ')?;
        let a = integer(a.strip_suffix(',').unwrap_or(a))?;
        let b = integer(prefix(b, &["deduct ", "subtract ", "take away "])?)?;
        return calculate(a, "-", b);
    }
    if let Some(p) = prefix(q, &["scale ", "multiply "]) {
        let (a, b) = p.split_once(" by ")?;
        return calculate(
            integer(a)?,
            "*",
            integer(b.strip_prefix("a factor of ").unwrap_or(b))?,
        );
    }
    if let Some(p) = q.strip_prefix("divide ") {
        let (a, b) = p.split_once(" by ")?;
        return Some(answer("math", render(integer(a)?, integer(b)?)?));
    }
    if let Some(pair) = s
        .strip_prefix("what do ")
        .and_then(|p| p.strip_suffix(" add up to"))
    {
        let (a, b) = pair.split_once(" and ")?;
        return calculate(integer(a)?, "+", integer(b)?);
    }
    let q = cue?;
    if let Some(p) = q.strip_suffix(" multiplied together") {
        let (a, b) = p.split_once(" and ")?;
        return calculate(integer(a)?, "*", integer(b)?);
    }
    for (link, op) in [
        (" reduced by ", "-"),
        (" diminished by ", "-"),
        (" decreased by ", "-"),
        (" increased by ", "+"),
        (" combined with the addend ", "+"),
        (" divided by ", "/"),
    ] {
        if let Some((a, b)) = q.split_once(link) {
            let (a, b) = (integer(a)?, integer(b)?);
            return if op == "/" {
                Some(answer("math", render(a, b)?))
            } else {
                calculate(a, op, b)
            };
        }
    }
    None
}

fn cents(s: &str) -> Option<i128> {
    let s = s.strip_prefix('$')?;
    if s.starts_with('-') {
        return None;
    }
    let (n, d) = decimal(s, 2)?;
    n.checked_mul(100 / d)
}
fn percentage(s: &str) -> Option<(i128, i128)> {
    let p = s.strip_suffix('%').or_else(|| s.strip_suffix(" percent"))?;
    if p.starts_with('-') {
        return None;
    }
    let (n, d) = decimal(p, 4)?;
    let base = d.checked_mul(100)?;
    (n <= base).then_some((n, base))
}
#[derive(Clone, Copy)]
enum Request {
    Part,
    Increase,
    Decrease,
}
fn money(amount: &str, rate: &str, request: Request) -> Option<String> {
    let c = cents(amount)?;
    let (n, d) = percentage(rate)?;
    let product = c.checked_mul(n)?;
    if product % d != 0 {
        return None;
    }
    let part = product / d;
    let result = match request {
        Request::Part => part,
        Request::Increase => c.checked_add(part)?,
        Request::Decrease => c.checked_sub(part)?,
    };
    Some(dollars(result))
}
fn dollars(c: i128) -> String {
    format!("${}.{:02}", c / 100, c % 100)
}
fn share(amount: &str, rest: &str) -> Option<String> {
    let rest = prefix(rest, &["evenly ", "equally "])?;
    let count = prefix(rest, &["among ", "between "])?.strip_suffix(" people")?;
    let n = integer(count)?;
    let c = cents(amount)?;
    if !(2..=1000).contains(&n) || c % n != 0 {
        return None;
    }
    Some(dollars(c / n))
}
pub(super) fn finance(s: &str) -> Option<String> {
    use Request::*;
    let q = task(s).unwrap_or(s);
    if let Some(rest) = q.strip_prefix("split ") {
        let (a, rest) = rest.split_once(' ')?;
        return share(a, rest);
    }
    if let Some((a, rest)) = q.split_once(" split ") {
        return share(a, rest);
    }
    if let Some((a, rest)) = q.split_once(" after ").filter(|(a, _)| a.starts_with('$')) {
        let rest = rest.strip_prefix("a ").unwrap_or(rest);
        if let Some(rate) = rest.strip_suffix(" discount") {
            return money(a, rate, Decrease);
        }
        let rate = rest
            .strip_suffix(" sales tax")
            .or_else(|| rest.strip_suffix(" tax"))?;
        return money(a, rate, Increase);
    }
    for (verb, op) in [
        ("increase ", Increase),
        ("decrease ", Decrease),
        ("reduce ", Decrease),
    ] {
        if let Some(p) = q.strip_prefix(verb) {
            let (a, r) = p.split_once(" by ")?;
            return money(a, r, op);
        }
    }
    for (link, op) in [
        (" increased by ", Increase),
        (" decreased by ", Decrease),
        (" reduced by ", Decrease),
    ] {
        if let Some((a, r)) = q.split_once(link) {
            return money(a, r, op);
        }
    }
    if let Some(p) = prefix(
        q,
        &[
            "the total after ",
            "the total with ",
            "the final price after ",
            "the price after ",
            "total after ",
        ],
    ) {
        let p = p.strip_prefix("a ").unwrap_or(p);
        for (link, op) in [
            (" sales tax on ", Increase),
            (" tax on ", Increase),
            (" tip on ", Increase),
            (" discount on ", Decrease),
            (" off ", Decrease),
        ] {
            if let Some((r, a)) = p.split_once(link) {
                return money(a, r, op);
            }
        }
        return None;
    }
    if let Some((r, a)) = q.split_once(" of ") {
        return money(a, r, Part);
    }
    if let Some((r, a)) = q.split_once(" off ") {
        return money(a, r, Decrease);
    }
    let q = prefix(q, &["a ", "the "]).unwrap_or(q);
    for link in [
        " tip on ",
        " sales tax on ",
        " tax on ",
        " discount amount on ",
    ] {
        if let Some((r, a)) = q.split_once(link) {
            return money(a, r, Part);
        }
    }
    if let Some((a, rest)) = q.split_once(" plus ") {
        let rate = rest
            .strip_suffix(" tax")
            .or_else(|| rest.strip_suffix(" tip"))?;
        return money(a, rate, Increase);
    }
    None
}
