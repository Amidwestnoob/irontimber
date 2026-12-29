use super::prefix;

pub(super) fn reverse(s: &str, original: &str) -> Option<String> {
    let (word, tail) = if let Some(q) = s.strip_prefix("spell ") {
        let q = q.strip_prefix("the word ").unwrap_or(q);
        let suffix = [" backwards", " backward"]
            .into_iter()
            .find(|p| q.ends_with(p))?;
        (q.strip_suffix(suffix)?, suffix.len())
    } else if let Some(q) = s.strip_prefix("write ") {
        let suffix = " in reverse letter order";
        (q.strip_suffix(suffix)?, suffix.len())
    } else {
        let q = s.strip_prefix("reverse ")?;
        let q = q.strip_prefix("the ").unwrap_or(q);
        (
            prefix(
                q,
                &[
                    "letters in ",
                    "letters of ",
                    "characters of ",
                    "characters in ",
                    "word ",
                    "string ",
                ],
            )?,
            0,
        )
    };
    if !(1..=32).contains(&word.len())
        || !word.bytes().all(|b| b.is_ascii_alphabetic())
        || matches!(
            word,
            "it" | "this" | "that" | "them" | "above" | "below" | "backwards" | "backward"
        )
    {
        return None;
    }
    let end = original.len() - tail;
    Some(original[end - word.len()..end].chars().rev().collect())
}

pub(super) fn array(s: &str) -> Option<String> {
    let (op, q) = s.split_once(' ')?;
    let q = prefix(q, &["the ", "this "]).unwrap_or(q);
    let q = prefix(q, &["json array ", "json array: ", "json list ", "array "])?;
    let (q, order) = match op {
        "sort" => [
            " in ascending order",
            " ascending",
            " in descending order",
            " descending",
        ]
        .into_iter()
        .find_map(|tail| q.strip_suffix(tail).map(|v| (v, tail)))?,
        "reverse" | "deduplicate" => (q, ""),
        _ => return None,
    };
    // Decode directly into signed integers. No generic Value, object keys,
    // floating-point coercion or recursive collection types.
    let mut values: Vec<i64> = serde_json::from_str(q).ok()?;
    if values.len() > 64 {
        return None;
    }
    match op {
        "sort" => {
            values.sort_unstable();
            if order.contains("descending") {
                values.reverse();
            }
        }
        "reverse" => values.reverse(),
        "deduplicate" => {
            let mut seen = std::collections::BTreeSet::new();
            values.retain(|v| seen.insert(*v));
        }
        _ => return None,
    }
    serde_json::to_string(&values).ok()
}
