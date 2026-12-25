use std::path::PathBuf;
use std::process::{Command, Output};

fn luffy(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_luffy"))
        .args(args)
        .output()
        .expect("luffy binary should run")
}

fn temp_program(name: &str, source: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("luffy_cli_{}_{name}.luffy", std::process::id()));
    std::fs::write(&path, source).expect("temp program should be writable");
    path
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

#[test]
fn run_executes_a_script_and_prints_its_output() {
    let source = "\
def greet(name):
    return f\"Hello, {name}!\"

for i in range(3):
    print(greet(i))
";
    let path = temp_program("ok", source);
    let output = luffy(&["run", path.to_str().unwrap()]);
    let _ = std::fs::remove_file(&path);

    assert!(output.status.success(), "stderr: {}", text(&output.stderr));
    assert_eq!(text(&output.stdout), "Hello, 0!\nHello, 1!\nHello, 2!\n");
    assert_eq!(text(&output.stderr), "");
}

#[test]
fn run_reports_runtime_errors_after_output_already_printed() {
    let path = temp_program("runtime_error", "print(\"before\")\nprint(1 / 0)\n");
    let output = luffy(&["run", path.to_str().unwrap()]);
    let _ = std::fs::remove_file(&path);

    assert!(!output.status.success());
    assert_eq!(text(&output.stdout), "before\n");
    assert_eq!(
        text(&output.stderr),
        "\
runtime error: division by zero (line 2, column 7)
  |
2 | print(1 / 0)
  |       ^^^^^
fix: Avoid the exact value that causes the problem
"
    );
}

#[test]
fn run_reports_syntax_errors_without_running_the_program() {
    let path = temp_program("syntax_error", "print(\"never\")\nif True\n    print(1)\n");
    let output = luffy(&["run", path.to_str().unwrap()]);
    let _ = std::fs::remove_file(&path);

    assert!(!output.status.success());
    assert_eq!(text(&output.stdout), "");
    let stderr = text(&output.stderr);
    assert!(stderr.starts_with("syntax error: "), "{stderr}");
    assert!(stderr.contains("(line 2, column 8)"), "{stderr}");
    assert!(stderr.contains("2 | if True"), "{stderr}");
    assert!(stderr.contains("  |        ^"), "{stderr}");
}

#[test]
fn run_reports_lex_errors_with_a_caret() {
    let path = temp_program("lex_error", "print(@)\n");
    let output = luffy(&["run", path.to_str().unwrap()]);
    let _ = std::fs::remove_file(&path);

    assert!(!output.status.success());
    assert_eq!(text(&output.stdout), "");
    assert_eq!(
        text(&output.stderr),
        "\
lex error: unexpected character '@' (line 1, column 7)
  |
1 | print(@)
  |       ^
fix: Delete or replace the unknown character
"
    );
}

#[test]
fn run_requires_exactly_one_file() {
    let output = luffy(&["run"]);
    assert!(!output.status.success());
    let stderr = text(&output.stderr);
    assert!(stderr.contains("missing FILE"), "{stderr}");
    assert!(stderr.contains("usage: luffy run FILE"), "{stderr}");

    let output = luffy(&["run", "a.luffy", "b.luffy"]);
    assert!(!output.status.success());
    let stderr = text(&output.stderr);
    assert!(stderr.contains("unexpected argument 'b.luffy'"), "{stderr}");
    assert!(stderr.contains("usage: luffy run FILE"), "{stderr}");
}

#[test]
fn run_reports_files_that_cannot_be_read() {
    let output = luffy(&["run", "/definitely/not/here.luffy"]);
    assert!(!output.status.success());
    let stderr = text(&output.stderr);
    assert!(
        stderr.contains("error: could not read '/definitely/not/here.luffy'"),
        "{stderr}"
    );
}

#[test]
fn help_lists_run_and_train() {
    for flag in ["--help", "-h", "help"] {
        let output = luffy(&[flag]);
        assert!(output.status.success(), "{flag}");
        let stdout = text(&output.stdout);
        assert!(stdout.contains("luffy run FILE"), "{stdout}");
        assert!(stdout.contains("luffy train [OPTIONS]"), "{stdout}");
    }
}

#[test]
fn unknown_commands_are_rejected() {
    let output = luffy(&["bogus"]);
    assert!(!output.status.success());
    let stderr = text(&output.stderr);
    assert!(stderr.contains("unknown command 'bogus'"), "{stderr}");
}
