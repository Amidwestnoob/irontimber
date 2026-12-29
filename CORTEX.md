# IronTimber Cortex

Cortex answers narrowly defined questions on the CPU. It matches the whole line against a set of rules. It does not run a model or send unmatched text anywhere. The `cortex` feature is off by default. Building it adds an independent command and a library module; it does not intercept chat requests or change inference.

## Try it

From the repository root, with Rust and Cargo installed:

```sh
cargo build --locked --release --no-default-features --features cortex --bin irontimber-cortex
printf '%s\n' 'What is 09-11?' 'Calculate 09-11.' 'Convert 8.5 inches to cm' | target/release/irontimber-cortex --expanded
```

Results, omitting the varying `elapsed_ns` field:

```jsonl
{"route":"pass"}
{"route":"math","source":"exact","answer":"-2"}
{"route":"units","source":"exact","answer":"21.59 cm"}
```

The first question could refer to a date or a range. Cortex also passes on `What is 17-3?` to avoid guessing. Use `Calculate 17-3.`, `What is 17 - 3?` or `/cortex math 17 - 3` for subtraction. These rules reduce ambiguity; `exact` describes the calculation, not certainty about the author's intent.

## Interface

`irontimber-cortex` takes one plain UTF-8 request per line. The only execution option is `--expanded`. Use `--help` for usage. The Rust entry points `bonsai::cortex::route` and `route_expanded` return `None` on a miss. The CLI distinguishes three results:

- A match gives a `route`, `source: "exact"` and `answer` (always a string, even for compact JSON). Spatial answers also include `steps`.
- `route: "pass"` has no answer. The caller decides whether to ask for clarification or use another tool.
- An `error` string indicates an invalid prompt or unsupported explicit `/cortex` request. Check every response, not just the exit status.

Each JSON line includes `elapsed_ns` for local processing. Requests are independent, not a multiline document. Use LF or CRLF. Empty or whitespace-only lines, embedded CR or NUL, and requests over 4096 bytes that fit the reader produce an error response. Invalid UTF-8, exhausting the 4098-byte reader without LF, or invalid options terminate the process with exit code 2.

## Base grammar

- **Arithmetic:** `What is -12 times 5?` or `/cortex math -12 * 5`. Explicit math accepts two space-separated signed 128-bit integers with `+`, `-`, `*`, `plus`, `minus` or `times`. Overflow is rejected.
- **Logic:** `Is true and not false?` or `/cortex logic (true xor false) or false`. Parentheses, then NOT, AND, XOR, OR. Limited nesting; no variables.
- **Grid:** `From (0,0) facing north: right, forward 2. Final x,y,heading?` or `/cortex move north: right, forward 2`. Explicit moves accept 1–256 comma-separated actions: wait, left, right, turn around, forward 1, forward 2, forward 3, back 1. East is +x and north is +y. No physical control.

## Additional templates with `--expanded`

The base grammar runs first. Only unmatched, non-explicit requests of 1–320 printable ASCII bytes can reach the extra rules. These templates accept common English question forms, not arbitrary paraphrases. A result must be representable under the stated rules; for instance, `Convert 1 m to ft` passes instead of rounding.

- **math**: `From -14, deduct 8`, `Take off -5 from 42`, `Scale 17 by a factor of -2`, `What is 10 diminished by 13?`, `What do 19 and -3 add up to?`, `Divide 19 by 4`. One operation, signed decimal integers with up to 12 digits (minus only, no padding). `deduct A from B` = B−A. Division by zero, recurring decimals and more than 12 fractional places pass. The base integer grammar still runs first.
- **units**: `How many grams are in 0.25 kilograms?`, `What is 72 inches in feet?`, `Convert -5 C to F`. Separate amount, source, target by spaces. Signed, up to 12 whole and 6 fractional digits; no exponent, grouping or padding. Returns a plain decimal (shortest exact, at most 12 fractional digits) and a canonical symbol separated by one space. Checked integer ratios, no float rounding. Distinct units of one dimension: mm cm m km in ft yd mi (international inch = 0.0254 m), mg g kg lb (0.45359237 kg), s min h, mL L, C F (absolute temperature scale readings, F = C × 9/5 + 32, no physical plausibility check). Symbols case sensitive; ml, l, hr and common full English names also work. No compound units, implied targets or rounding; 1 m to ft passes.
- **calendar**: `Which weekday was 1999-03-31?`, `How many days between 2024-01-01 and 2024-01-31?`, `Subtract 3 days from 2040-01-02`, `What date is 9 days before 2025-04-09?`. Proleptic Gregorian ISO YYYY-MM-DD years 0001–9999, including result. Full English weekday, absolute elapsed days (same date = 0), or ISO date. Unsigned offset up to seven digits, calendar days only; not inclusive counts, month shifts, business days, relative-to-now or time zones.
- **finance**: `$` amounts only, nonnegative up to 12 whole digits and 0–2 decimal places, rate 0–100 with 0–4 fractional digits and `%` or ` percent`. No leading padding. `What is 10% of $56?`, `What is a 10% tip on $56?` and `Calculate 10% tax on $56` give the part ($5.60). `What is the total with 10% tax on $56?` or `Increase $56 by 10%` gives $61.60. `10% off $56` or `$56 after a 10% discount` gives the remaining $50.40. `Split $56 equally among 4 people` returns the per-person share (2–1000 people). Exactly two digits after the point. Any fractional cent passes. No advice, payments, plain currency subtraction, bare percentages without dollars, interest schedules, combined rates or tax rules.
- **logic**: `Do the booleans false and true differ?`, `Does false imply true?`, `Evaluate true iff false`, `Compute true NOR false`. Exactly two literal truth values for new predicates. Equivalence/iff = equality; material implication is false only for true implying false. NAND and NOR negate conjunction and disjunction. No variables or mixing new operators into the base expression grammar.
- **reverse**: `Spell CaMel backwards`, `Reverse the letters in Quartz`, `Write Night in reverse letter order`. One literal of 1–32 ASCII letters, preserving case. No quotes, punctuation within the word, Unicode or phrases; some reference-like words such as “it” and “above” are excluded.
- **json**: `Sort this JSON array: [9,2,2,-6] in descending order`, `Reverse JSON array [5,8]`, `Deduplicate the JSON array [8,3,8]`. Ascending/descending numeric sort requires a direction; deduplication keeps first occurrences. Empty through 64 elements, signed i64 integer tokens only. No negative-zero token, decimal/exponent, strings, objects (including duplicate keys), nested arrays, trailing commas or coercions. The line bound still applies.
- **spatial**: `A rover begins at (0,0) facing west: advance 2, rotate 90 degrees clockwise, retreat 1. Report its final pose.` Origin or (0,0), initial cardinal, 1–8 clauses, separate pose query (position **and** direction). Also tokens, pawns, robots; advance/retreat 1–99 cells, left/right quarter turns, turn around. Retreat preserves heading. New grammar uses one primitive per cell or turn (256 total); the earlier grammar can compress forward steps. Result `x,y,heading`, east +x, north +y. Simulation only; no obstacles, other starting cells, partial answers or physical navigation.

## Tests

```sh
cargo test --locked --release --no-default-features --features cortex --lib --bin irontimber-cortex
cargo test --locked --release --features cortex --test cortex_cli
```

The second command also builds the default features. Both suites run without model weights or a GPU. Add `--offline` to Cargo commands if all locked dependencies are already cached.
