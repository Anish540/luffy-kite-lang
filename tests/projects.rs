use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn project_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join("projects")
        .join(name)
}

fn run_project(name: &str, program: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_luffy"))
        .arg("run")
        .arg(project_dir(name).join(program))
        .output()
        .expect("luffy binary should run")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).replace("\r\n", "\n")
}

#[test]
fn projects_have_readmes_programs_and_tiny_fixtures() {
    for (dir, program, tokens) in [
        ("story_generator", "story.luffy", Some("story.tokens")),
        ("text_classifier", "classifier.luffy", None),
        ("chat_sampler", "chat.luffy", Some("chat.tokens")),
    ] {
        let base = project_dir(dir);
        assert!(
            base.join("README.md").is_file(),
            "{dir} should have a README.md"
        );
        assert!(base.join(program).is_file(), "{dir} should have {program}");
        if let Some(tokens) = tokens {
            let fixture = base.join(tokens);
            assert!(fixture.is_file(), "{dir} should have {tokens}");
            let bytes = std::fs::read(&fixture).expect("read token fixture");
            assert!(
                bytes.starts_with(b"LUFFY1"),
                "{tokens} should be a Luffy token file"
            );
            assert!(bytes.len() > 32, "{tokens} should hold a small toy text");
        }
    }
}

#[test]
fn text_classifier_runs_the_word_score_baseline() {
    let output = run_project("text_classifier", "classifier.luffy");
    assert!(
        output.status.success(),
        "classifier failed: {}",
        text(&output.stderr)
    );
    assert_eq!(text(&output.stderr), "");
    let expected = "Text classifier (word-score baseline)\n\
I love this bright little lamp -> positive\n\
The bus was slow and broken -> negative\n\
The table has four legs -> neutral\n\
Today felt good and happy -> positive\n";
    assert_eq!(text(&output.stdout), expected);
}

#[test]
fn story_generator_trains_and_keeps_the_prompt() {
    let output = run_project("story_generator", "story.luffy");
    assert!(
        output.status.success(),
        "story generator failed: {}",
        text(&output.stderr)
    );
    assert_eq!(text(&output.stderr), "");
    let stdout = text(&output.stdout);
    assert!(
        stdout.contains(
            "Story generator\nStarts with prompt: True\nHas generated text: True\n\nOnce upon a time"
        ),
        "unexpected story output:\n{stdout}"
    );
    assert!(
        stdout.contains("step 30/30"),
        "story generator should train 30 steps:\n{stdout}"
    );
}

#[test]
fn chat_sampler_prints_two_prompt_and_reply_pairs() {
    let output = run_project("chat_sampler", "chat.luffy");
    assert!(
        output.status.success(),
        "chat sampler failed: {}",
        text(&output.stderr)
    );
    assert_eq!(text(&output.stderr), "");
    let stdout = text(&output.stdout);
    assert!(
        stdout.contains("step 30/30"),
        "chat sampler should train 30 steps:\n{stdout}"
    );
    let lines: Vec<&str> = stdout.lines().collect();
    let you_lines: Vec<&&str> = lines
        .iter()
        .filter(|line| line.starts_with("you> "))
        .collect();
    assert_eq!(
        you_lines,
        vec![&"you> hello", &"you> who are you"],
        "unexpected prompt lines:\n{stdout}"
    );
    let bot_lines: Vec<&&str> = lines
        .iter()
        .filter(|line| line.starts_with("bot> "))
        .collect();
    assert_eq!(bot_lines.len(), 2, "expected two bot replies:\n{stdout}");
    assert!(
        bot_lines.iter().all(|line| line.len() > "bot> ".len()),
        "each bot reply should contain generated text:\n{stdout}"
    );
}
