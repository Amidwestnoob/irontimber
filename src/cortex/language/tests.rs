use crate::cortex::route;

fn check(family: &str, examples: &[(&str, &str)]) {
    for &(prompt, gold) in examples {
        let v = route(prompt).unwrap_or_else(|| panic!("miss: {prompt}"));
        assert_eq!(v["route"], family, "{prompt}");
        assert_eq!(v["answer"], gold, "{prompt}");
        assert_eq!(v["source"], "exact");
    }
}
#[test]
fn signed_and_reversed() {
    check(
        "math",
        &[
            ("Would you please take negative seven from sixteen?", "23"),
            ("Decrease -4 by -11.", "7"),
            ("What is 19 subtracted from 5?", "-14"),
            ("Solve: -123*+10", "-1230"),
            ("Find the total of twenty-four and 76.", "100"),
            ("If I add fifteen to seventeen, what do I get?", "32"),
            ("What would the sum of 8 and -9 be?", "-1"),
            ("How much is 6 added to -6?", "0"),
            ("CAN you\twork OUT -42 + 007?", "-35"),
            ("Please multiply nineteen by negative three.", "-57"),
            (
                "What is -170141183460469231731687303715884105728 + 0?",
                "-170141183460469231731687303715884105728",
            ),
        ],
    );
}
#[test]
fn operator_order() {
    check(
        "logic",
        &[
            ("Would you solve: NOT(false) XOR (TRUE or FALSE)?", "false"),
            (
                "What does not false or false and false evaluate to?",
                "true",
            ),
            ("What's the negation of true and false?", "true"),
            ("Does true exclusive or true hold?", "false"),
            ("Is exactly one of true and true true?", "false"),
            ("Are both false and true true?", "false"),
            (
                "Could you tell me if not (true xor true) is false?",
                "false",
            ),
        ],
    );
}
#[test]
fn grid_composition() {
    check(
        "spatial",
        &[(
            "Facing south at the origin, move back 2. Then turn left. Final pose?",
            "0,2,east",
        )],
    );
    check("spatial",&[
        ("We begin at (0, 0) looking south. Walk two spaces backward and rotate right then advance 11. Report our pose.","-11,2,west"),
        ("From the origin, facing west: go forward 8, turn 90 degrees right, move back 3; final position and orientation?","-8,-3,north"),
        ("At (0,0) heading north, turn around and walk five steps forward. Where will I be and which way will I be facing?","0,-5,south"),
    ]);
}
#[test]
fn refusals() {
    for p in [
        "Write a story about 14 times 8.",
        "What is 0x20?",
        "Compute 8 + 4!",
        "Why is 10+90?",
        "What is 4 * 3 in octal?",
        "Is 3 minus 2?",
        "How much is 6 - 2 - 1?",
        "Multiply 3.2 by 8.",
        "2-3?",
        "compute -170141183460469231731687303715884105728 * -1",
        "Add three feet and ten inches.",
        "Do you know if 3+2?",
        "What is true?",
        "True or false?",
        "Is (true xor false) a tautology?",
        "Solve: false not true",
        "Evaluate: not (false and)",
        "Is it true that false and true? Explain.",
        "At (0,0) heading east: turn right 2. Final pose?",
        "At (0,0) heading west: forward 1.5 forward. Final pose?",
        "At (3,0) heading east: left. Final pose?",
        "From (0,0) facing north: forward 0. Final pose?",
        "At (0,0) facing north: move 3m forward. Final pose?",
        "At (0,0) facing north: go left. Final pose?",
        "At (0,0) facing north: turn left. Where am I?",
        "From (0,0) facing north: right,,wait. Final pose?",
        "/cortex math twelve times 2",
        "/cortex move west: go back 2",
        "/cortex logic evaluate true",
        "Calculate 5+5\n",
        "Compute 3\0+4",
        "Calculate 4 × 6",
    ] {
        assert!(route(p).is_none(), "{p}");
    }
}
#[test]
fn bounds() {
    let cmd = |n| format!("From (0,0) facing north: back {n}, right. Final pose?");
    assert_eq!(route(&cmd(255)).unwrap()["steps"], 256);
    assert!(route(&cmd(256)).is_none());
    assert!(route(&cmd(usize::MAX)).is_none());
    assert!(route(&format!(
        "Evaluate {}true{}",
        "(".repeat(800),
        ")".repeat(800)
    ),)
    .is_none());
    assert!(route(&format!("{}add 2 to 5", " ".repeat(4096))).is_none());
}
#[test]
fn differential() {
    for a in -15..16 {
        for b in -15..16 {
            let p = format!("Please subtract {b} from {a} for me.");
            assert_eq!(route(&p).unwrap()["answer"], (a - b).to_string());
        }
    }
    for d in super::super::DIRECTIONS {
        for n in 1..=24 {
            let p=format!("At the origin facing {d}: walk {n} steps forward and turn left and back {n}. Final pose?");
            let explicit = format!(
                "/cortex move {d}: {}left{}",
                "forward 1,".repeat(n),
                ",back 1".repeat(n)
            );
            assert_eq!(
                route(&p).unwrap()["answer"],
                route(&explicit).unwrap()["answer"]
            );
        }
    }
}

#[test]
fn ambiguous_hyphen_is_not_an_instruction() {
    for p in [
        "What is 09-11?",
        "What is 9-11?",
        "Tell me 2012-2017.",
        "Find 07- 15",
        "What's 6 -10?",
        "Could you please give me 31-12?",
        "What would 14-15 be?",
        "What is 1998-05-02?",
        "What is 11–12?",
        "Please tell me 8-9, please.",
    ] {
        assert!(route(p).is_none(), "{p}");
        assert!(crate::cortex::route_expanded(p).is_none(), "{p}");
    }
}

#[test]
fn deliberate_subtraction_still_works() {
    for (p, expected) in [
        ("Calculate 901284-84208.", "817076"),
        ("What is 09 - 11?", "-2"),
        ("What is 9 minus 11?", "-2"),
        ("What is 9-11=?", "-2"),
        ("Could you compute: 09-11?", "-2"),
        ("What is -9-11?", "-20"),
        ("What is 9--11?", "20"),
        ("What is twenty-one minus six?", "15"),
        ("/cortex math 9 - 11", "-2"),
    ] {
        for v in [route(p), crate::cortex::route_expanded(p)] {
            assert_eq!(v.unwrap()["answer"], expected, "{p}");
        }
    }
}
