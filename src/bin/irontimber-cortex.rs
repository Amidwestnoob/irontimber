//! Offline line protocol. No fallback, subprocesses, or model access.
use bonsai::cortex::{explicit, route, route_expanded};
use serde_json::json;
use std::{
    io::{self, BufRead, Read, Write},
    process::ExitCode,
    time::Instant,
};

const USAGE: &str = "usage: irontimber-cortex [--expanded]\nRead one plain UTF-8 request per line; write JSON lines.";
const MAX_LINE: usize = 4096;

fn run(expanded: bool) -> io::Result<()> {
    let solve = if expanded { route_expanded } else { route };
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut line = String::new();
    loop {
        line.clear();
        let limit = MAX_LINE + 2; // allow a full-size request followed by CRLF
        let n = input.by_ref().take(limit as u64).read_line(&mut line)?;
        if n == 0 {
            return Ok(());
        }
        if n == limit && !line.ends_with('\n') {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "oversized line"));
        }
        let p = line
            .strip_suffix("\r\n")
            .or_else(|| line.strip_suffix('\n'))
            .unwrap_or(&line);
        let start = Instant::now();
        let mut result = if p.trim().is_empty() || p.len() > MAX_LINE || p.contains(['\r', '\0']) {
            json!({"error":"invalid prompt"})
        } else if let Some(answer) = solve(p) {
            answer
        } else if explicit(p) {
            json!({"error":"invalid or unsupported explicit request"})
        } else {
            json!({"route":"pass"})
        };
        result["elapsed_ns"] = json!(start.elapsed().as_nanos() as u64);
        writeln!(output, "{result}")?;
    }
}

fn main() -> ExitCode {
    let mut args = std::env::args_os().skip(1);
    let expanded = match (args.next(), args.next()) {
        (None, None) => false,
        (Some(arg), None) if arg == "--expanded" => true,
        (Some(arg), None) if arg == "--help" || arg == "-h" => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(expanded) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("irontimber-cortex: {e}");
            ExitCode::from(2)
        }
    }
}
