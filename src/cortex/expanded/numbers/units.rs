use super::{decimal, render};

#[derive(PartialEq)]
enum Dimension {
    Length,
    Mass,
    Duration,
    Volume,
    Temperature,
}
// Ratios use integer micrometers, micrograms, seconds, or milliliters.
fn unit(s: &str) -> Option<(Dimension, i128, &'static str)> {
    use Dimension::*;
    let lower = s.to_ascii_lowercase();
    // SI prefixes are case sensitive. Only full names are case folded.
    Some(match if s.len() <= 2 { s } else { &lower } {
        "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => (Length, 1000, "mm"),
        "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => (Length, 10000, "cm"),
        "m" | "meter" | "meters" | "metre" | "metres" => (Length, 1000000, "m"),
        "km" | "kilometer" | "kilometers" | "kilometre" | "kilometres" => {
            (Length, 1000000000, "km")
        }
        "in" | "inch" | "inches" => (Length, 25400, "in"),
        "ft" | "foot" | "feet" => (Length, 304800, "ft"),
        "yd" | "yard" | "yards" => (Length, 914400, "yd"),
        "mi" | "mile" | "miles" => (Length, 1609344000, "mi"),
        "mg" | "milligram" | "milligrams" => (Mass, 1000, "mg"),
        "g" | "gram" | "grams" => (Mass, 1000000, "g"),
        "kg" | "kilogram" | "kilograms" => (Mass, 1000000000, "kg"),
        "lb" | "pound" | "pounds" => (Mass, 453592370, "lb"),
        "s" | "second" | "seconds" => (Duration, 1, "s"),
        // Unlike the full names, the three-letter symbol must retain its case.
        "min" if s == "min" => (Duration, 60, "min"),
        "minute" | "minutes" => (Duration, 60, "min"),
        "h" | "hr" | "hour" | "hours" => (Duration, 3600, "h"),
        "mL" | "ml" | "milliliter" | "milliliters" | "millilitre" | "millilitres" => {
            (Volume, 1, "mL")
        }
        "L" | "l" | "liter" | "liters" | "litre" | "litres" => (Volume, 1000, "L"),
        "C" | "celsius" => (Temperature, 1, "C"),
        "F" | "fahrenheit" => (Temperature, 1, "F"),
        _ => return None,
    })
}
pub(in crate::cortex::expanded) fn convert(s: &str, raw: &str) -> Option<String> {
    let words: Vec<_> = raw.split(' ').collect();
    let lower: Vec<_> = s.split(' ').collect();
    let (amount, from, to) = match lower.as_slice() {
        ["convert" | "change", _, _, "to" | "into" | "in", _] => (1, 2, 4),
        ["what", "is", _, _, "in", _] => (2, 3, 5),
        ["what's", _, _, "in", _] => (1, 2, 4),
        ["how", "much", "is", _, _, "in", _] => (3, 4, 6),
        ["how", "many", _, "are", "in", _, _] => (5, 6, 2),
        ["how", "many", _, "in", _, _] => (4, 5, 2),
        [_, _, "in", _] => (0, 1, 3),
        _ => return None,
    };
    let (n, d) = decimal(words[amount], 6)?;
    let (dim, a, src) = unit(words[from])?;
    let (target, b, dst) = unit(words[to])?;
    if dim != target || src == dst {
        return None;
    }
    let result = match (src, dst) {
        ("C", "F") => render(
            n.checked_mul(9)?.checked_add(d.checked_mul(160)?)?,
            d.checked_mul(5)?,
        )?,
        ("F", "C") => render(
            n.checked_sub(d.checked_mul(32)?)?.checked_mul(5)?,
            d.checked_mul(9)?,
        )?,
        _ => render(n.checked_mul(a)?, d.checked_mul(b)?)?,
    };
    Some(format!("{result} {dst}"))
}
