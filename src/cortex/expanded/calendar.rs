//! Day zero is Monday, 0001-01-01 in the proleptic Gregorian calendar.
use super::{prefix, task};

// Bound the year to 1..=10000 (last value is an exclusive sentinel).
// All ordinals, including intermediate products, are below four million.
fn jan1(year: i32) -> i32 {
    let n = year - 1;
    n * 365 + n / 4 - n / 100 + n / 400
}
fn months(year: i32) -> [i32; 12] {
    let feb = if jan1(year + 1) - jan1(year) == 366 {
        29
    } else {
        28
    };
    [31, feb, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
}
fn ordinal(s: &str) -> Option<i32> {
    if s.len() != 10
        || !s.bytes().enumerate().all(|(i, c)| match i {
            4 | 7 => c == b'-',
            _ => c.is_ascii_digit(),
        })
    {
        return None;
    }
    let year = s[..4].parse::<i32>().ok()?;
    let m = s[5..7].parse::<usize>().ok()?.checked_sub(1)?;
    let day = s[8..].parse::<i32>().ok()?;
    if year == 0 {
        return None;
    }
    let lengths = months(year);
    if !(1..=*lengths.get(m)?).contains(&day) {
        return None;
    }
    Some(jan1(year) + lengths[..m].iter().sum::<i32>() + day - 1)
}
fn date(mut n: i32) -> Option<String> {
    if !(0..jan1(10000)).contains(&n) {
        return None;
    }
    let (mut year, mut hi) = (1, 10000);
    while hi - year > 1 {
        let mid = (year + hi) / 2;
        if jan1(mid) <= n {
            year = mid;
        } else {
            hi = mid;
        }
    }
    n -= jan1(year);
    for (m, len) in months(year).into_iter().enumerate() {
        if n < len {
            return Some(format!("{year:04}-{:02}-{:02}", m + 1, n + 1));
        }
        n -= len;
    }
    None
}
fn days(s: &str) -> Option<i32> {
    let (n, u) = s.split_once(' ')?;
    if n.len() > 7 || !n.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let n = n.parse::<i32>().ok()?;
    matches!(u, "day" | "days" | "calendar days" | "calendar day").then_some(n)
}
pub(super) fn solve(s: &str) -> Option<String> {
    const WEEK: [&str; 7] = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ];
    if let Some(q) = prefix(
        s,
        &[
            "what day of the week ",
            "what day of week ",
            "which day of the week ",
            "what weekday ",
            "which weekday ",
        ],
    ) {
        let d = prefix(q, &["is ", "was ", "will "])?;
        let d = if q.starts_with("will ") {
            d.strip_suffix(" be")?
        } else {
            d
        };
        return Some(WEEK[ordinal(d)? as usize % 7].into());
    }
    let t = task(s).unwrap_or(s);
    if let Some(d) = prefix(
        t,
        &[
            "the weekday for ",
            "weekday for ",
            "the day of the week for ",
            "the weekday of ",
        ],
    ) {
        return Some(WEEK[ordinal(d)? as usize % 7].into());
    }
    if let Some(pair) = prefix(
        t,
        &[
            "how many days are between ",
            "how many days between ",
            "how many calendar days between ",
            "days between ",
            "the number of days between ",
        ],
    ) {
        let (a, b) = pair.split_once(" and ")?;
        return Some(ordinal(a)?.abs_diff(ordinal(b)?).to_string());
    }
    let t = prefix(t, &["what date is ", "which date is ", "the date "]).unwrap_or(t);
    if let Some(rest) = t.strip_prefix("add ") {
        let (n, d) = rest.split_once(" to ")?;
        return date(ordinal(d)?.checked_add(days(n)?)?);
    }
    if let Some(rest) = t.strip_prefix("subtract ") {
        let (n, d) = rest.split_once(" from ")?;
        return date(ordinal(d)?.checked_sub(days(n)?)?);
    }
    for (link, sign) in [(" after ", 1), (" before ", -1), (" from ", 1)] {
        if let Some((n, d)) = t.split_once(link) {
            return date(ordinal(d)?.checked_add(sign * days(n)?)?);
        }
    }
    for (link, sign) in [(" plus ", 1), (" minus ", -1)] {
        if let Some((d, n)) = t.split_once(link) {
            return date(ordinal(d)?.checked_add(sign * days(n)?)?);
        }
    }
    None
}
