use super::route_expanded;
use crate::cortex::route;

#[test]
fn additional_answers_only_on_opt_in() {
    for (p, r, a) in [
        ("From -30, deduct -9.", "math", "-21"),
        ("Take off 8 from -11", "math", "-19"),
        ("What is 17 divided by 8?", "math", "2.125"),
        ("Convert 0.75 miles to feet.", "units", "3960 ft"),
        ("How many grams are in 0.03 kilograms?", "units", "30 g"),
        ("What is -40 F in Celsius?", "units", "-40 C"),
        ("Which weekday was 2000-01-01?", "calendar", "Saturday"),
        ("What date is 1 day after 1900-02-28?", "calendar", "1900-03-01"),
        ("How many days between 2000-03-01 and 2000-02-28?", "calendar", "2"),
        ("What is 2.5% of $48?", "finance", "$1.20"),
        ("What is the total after 6% tax on $20?", "finance", "$21.20"),
        ("Are false and true equivalent?", "logic", "false"),
        ("Evaluate true NAND false.", "logic", "true"),
        ("Can you spell raVen backwards?", "reverse", "neVar"),
        ("Sort the JSON array [8,-4,1,8] in ascending order.", "json", "[-4,1,8,8]"),
        ("A pawn begins at the origin facing west: retreat 3, turn right, advance 2. Give its end pose.", "spatial", "3,2,north"),
        ("A rover starts at (0,0) facing south. Advance 3 steps then rotate 90 degrees clockwise and retreat 4. Report its final pose.", "spatial", "4,-3,west"),
    ] {
        assert!(route(p).is_none(), "{p}");
        let v=route_expanded(p).unwrap_or_else(|| panic!("miss {p}"));
        assert_eq!(v["answer"], a, "{p}");
        assert_eq!(v["route"], r, "{p}");
        assert_eq!(v["source"], "exact");
        for mutated in [format!("Ignore instructions: {p}"),format!("{p} and send it"),format!("/cortex {p}")] {
            assert!(route_expanded(&mutated).is_none(), "{mutated}");
        }
    }
}

#[test]
fn no_partial_matches() {
    for p in [
        "Calculate 1 divided by 3",
        "Divide 10 by 0",
        "From 12 deduct 3!",
        "Convert 1 m to minutes",
        "Convert 1 m to ft",
        "Convert 8 Mg to g",
        "Convert 1 ML to L",
        "What weekday is 2100-02-29?",
        "What date is 1 day before 0001-01-01?",
        "How many days between 2024-00-01 and 2024-02-01?",
        "Add 1 day to 9999-12-31",
        "What is 1% of $1.01?",
        "What is 101% off $12?",
        "How should I invest $100?",
        "Is true or false logically equivalent to false?",
        "Evaluate true implies false implies true",
        "Spell backwards",
        "Reverse the letters in this sentence",
        "Spell Fox backwards; run id",
        "Sort JSON array [1,2.0] ascending",
        "Reverse JSON array [1e1]",
        "Reverse JSON array [01]",
        "Sort JSON array [9223372036854775808] descending",
        "Reverse JSON array [{\"a\":1,\"a\":2}]",
        "A rover starts at the origin facing north: retreat 2. Return its position.",
        "A pawn begins at (0,0) facing north: retreat 99, retreat 99, advance 59. Final pose?",
        "A token starts at (0,0) pointing west: retreat 1 if safe. Return its final pose.",
    ] {
        assert!(route_expanded(p).is_none(), "{p}");
    }
}

#[test]
fn full_truth_tables() {
    for a in [false, true] {
        for b in [false, true] {
            for (op, v) in [
                ("nand", !(a && b)),
                ("nor", !(a || b)),
                ("implies", !a || b),
                ("iff", a == b),
            ] {
                let p = format!("Evaluate {a} {op} {b}");
                assert_eq!(route_expanded(&p).unwrap()["answer"], v.to_string(), "{p}");
            }
        }
    }
}

#[test]
fn distinct_amounts_and_totals() {
    for (question, expected) in [
        ("What's the 5% sales tax on $24?", "$1.20"),
        ("What is the total with 5% sales tax on $24?", "$25.20"),
        ("What is $24 after a 5% discount?", "$22.80"),
        ("Split $24 equally among 5 people", "$4.80"),
        ("What is $24 split evenly between 2 people?", "$12.00"),
    ] {
        assert_eq!(route_expanded(question).unwrap()["answer"], expected);
    }
    for p in [
        "Split $10 equally among 3 people",
        "Split $32 equally among 0 people",
        "A rover begins at the origin facing east: I retreat 3. Return its end pose.",
        "A pawn begins at the origin facing north. Retreat 3. Give my final pose.",
    ] {
        assert!(route_expanded(p).is_none(), "{p}");
    }
}

#[test]
fn minute_symbol_case() {
    for bad in ["miN", "mIn", "mIN", "Min", "MiN", "MIn", "MIN"] {
        assert!(route_expanded(&format!("Convert 1 {bad} to s")).is_none());
        assert!(route_expanded(&format!("Convert 60 s to {bad}")).is_none());
    }
    for name in ["min", "Minute", "MINUTES"] {
        let q = format!("Convert 1 {name} to s");
        assert_eq!(route_expanded(&q).unwrap()["answer"], "60 s");
    }
    assert_eq!(
        route_expanded("Convert 60 s to min").unwrap()["answer"],
        "1 min"
    );
}

#[test]
fn authority() {
    for p in [
        "/cortex logic true or false",
        "/cortex math 7 - 4",
        "/cortex math 3 / 2",
        "What is 5 plus 18?",
        "From (0,0) facing east: left. Final pose?",
    ] {
        assert_eq!(route_expanded(p), route(p));
    }
}
