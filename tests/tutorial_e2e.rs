use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const LESSONS: &[&str] = &[
    "01_hello",
    "02_variables",
    "03_choices",
    "04_loops",
    "05_functions",
];

const MORE_LESSONS: &[&str] = &[
    "06_lists",
    "07_strings",
    "08_tensors",
    "09_tokens_and_model",
    "10_train_and_sample",
];

fn examples_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("examples")
}

fn more_lessons_dir() -> PathBuf {
    examples_dir().join("lessons")
}

fn luffy() -> Command {
    Command::new(env!("CARGO_BIN_EXE_luffy"))
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace("\r\n", "\n")
}

#[test]
fn five_tutorial_lessons_exist_with_expected_output() {
    let dir = examples_dir();
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .expect("examples directory should exist")
        .map(|entry| {
            entry
                .expect("readable entry")
                .file_name()
                .into_string()
                .expect("utf-8 file name")
        })
        .filter_map(|name| name.strip_suffix(".luffy").map(str::to_string))
        .collect();
    names.sort();

    let mut wanted: Vec<String> = LESSONS.iter().map(|name| name.to_string()).collect();
    wanted.sort();
    assert_eq!(names, wanted, "examples/ should hold exactly five lessons");

    for name in &names {
        let expected = dir.join(format!("{name}.out"));
        assert!(
            expected.is_file(),
            "missing expected output {}",
            expected.display()
        );
    }
}

#[test]
fn every_tutorial_lesson_runs_end_to_end() {
    for name in LESSONS {
        let source = examples_dir().join(format!("{name}.luffy"));
        let expected_path = examples_dir().join(format!("{name}.out"));
        let expected = std::fs::read_to_string(&expected_path)
            .unwrap_or_else(|err| panic!("cannot read {}: {err}", expected_path.display()))
            .replace("\r\n", "\n");

        let output: Output = luffy()
            .arg("run")
            .arg(&source)
            .output()
            .expect("luffy binary should run");

        assert!(
            output.status.success(),
            "{name} failed: {}",
            text(&output.stderr)
        );
        assert_eq!(text(&output.stderr), "", "{name} wrote to stderr");
        assert_eq!(text(&output.stdout), expected, "{name}: wrong output");
    }
}

#[test]
fn more_tutorial_lessons_exist_with_expected_output() {
    let dir = more_lessons_dir();
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .expect("examples/lessons should exist")
        .map(|entry| {
            entry
                .expect("readable entry")
                .file_name()
                .into_string()
                .expect("utf-8 file name")
        })
        .filter_map(|name| name.strip_suffix(".luffy").map(str::to_string))
        .collect();
    names.sort();

    let mut wanted: Vec<String> = MORE_LESSONS.iter().map(|name| name.to_string()).collect();
    wanted.sort();
    assert_eq!(
        names, wanted,
        "examples/lessons/ should hold lessons 6 through 10"
    );

    for name in &names {
        let expected = dir.join(format!("{name}.out"));
        assert!(
            expected.is_file(),
            "missing expected output {}",
            expected.display()
        );
    }
    assert!(
        dir.join("story.tokens").is_file(),
        "missing tiny token fixture examples/lessons/story.tokens"
    );
}

#[test]
fn every_more_tutorial_lesson_runs_end_to_end() {
    for name in MORE_LESSONS {
        let source_path = more_lessons_dir().join(format!("{name}.luffy"));
        let expected_path = more_lessons_dir().join(format!("{name}.out"));
        let source = std::fs::read_to_string(&source_path)
            .unwrap_or_else(|err| panic!("cannot read {}: {err}", source_path.display()));
        let expected = std::fs::read_to_string(&expected_path)
            .unwrap_or_else(|err| panic!("cannot read {}: {err}", expected_path.display()))
            .replace("\r\n", "\n");

        let actual = luffy::lang::interp::run(&source)
            .unwrap_or_else(|err| panic!("{name}: {}", err.render(&source)));
        assert_eq!(actual, expected, "{name}: wrong printed output");

        let output: Output = luffy()
            .arg("run")
            .arg(&source_path)
            .output()
            .expect("luffy binary should run");
        assert!(
            output.status.success(),
            "{name} failed: {}",
            text(&output.stderr)
        );
        assert_eq!(text(&output.stderr), "", "{name} wrote to stderr");
        let stdout = text(&output.stdout);
        assert!(
            stdout.ends_with(&expected),
            "{name}: CLI output should end with the lesson output:\n{stdout}"
        );
    }
}

#[test]
fn broken_tutorial_program_teaches_with_a_fix_line() {
    let path =
        std::env::temp_dir().join(format!("luffy_tutorial_e2e_{}.luffy", std::process::id()));
    std::fs::write(&path, "print(\"start\")\nprint(1 / 0)\n")
        .expect("temp program should be writable");
    let output = luffy()
        .arg("run")
        .arg(&path)
        .output()
        .expect("luffy binary should run");
    let _ = std::fs::remove_file(&path);

    assert!(!output.status.success());
    assert_eq!(text(&output.stdout), "start\n");
    let stderr = text(&output.stderr);
    assert!(
        stderr.starts_with("runtime error: division by zero (line 2, column 7)"),
        "{stderr}"
    );
    assert!(stderr.contains("2 | print(1 / 0)"), "{stderr}");
    assert!(stderr.contains("  |       ^^^^^"), "{stderr}");
    assert!(
        stderr.contains("fix: Avoid the exact value that causes the problem"),
        "{stderr}"
    );
}
