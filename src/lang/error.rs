use std::fmt;

/// Source location of a token or error. Lines and columns are 1-based character positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub column: usize,
    pub len: usize,
}

impl Span {
    pub const fn new(line: usize, column: usize, len: usize) -> Self {
        Self { line, column, len }
    }
}

/// Which stage of the language produced an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    Lex,
    Syntax,
    Type,
    Runtime,
}

impl ErrorKind {
    pub fn label(self) -> &'static str {
        match self {
            ErrorKind::Lex => "lex",
            ErrorKind::Syntax => "syntax",
            ErrorKind::Type => "type",
            ErrorKind::Runtime => "runtime",
        }
    }
}

/// An error in Luffy source code, always tied to a source location.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LuffyError {
    pub kind: ErrorKind,
    pub message: String,
    pub span: Span,
    pub suggestion: Option<String>,
}

impl LuffyError {
    pub fn new(kind: ErrorKind, message: impl Into<String>, span: Span) -> Self {
        Self {
            kind,
            message: message.into(),
            span,
            suggestion: None,
        }
    }

    pub fn lex(message: impl Into<String>, span: Span) -> Self {
        Self::new(ErrorKind::Lex, message, span)
    }

    pub fn syntax(message: impl Into<String>, span: Span) -> Self {
        Self::new(ErrorKind::Syntax, message, span)
    }

    pub fn type_err(message: impl Into<String>, span: Span) -> Self {
        Self::new(ErrorKind::Type, message, span)
    }

    pub fn runtime(message: impl Into<String>, span: Span) -> Self {
        Self::new(ErrorKind::Runtime, message, span)
    }

    /// Replace the suggestion line at the end of the rendered message.
    /// When `suggestion` is set, `render` appends one fix line after the caret.
    pub fn with_suggestion(mut self, suggestion: impl Into<String>) -> Self {
        self.suggestion = Some(suggestion.into());
        self
    }

    /// Attach a one-line fix when the error does not have one yet.
    /// Language entry points call this so every user-facing error has all three parts.
    pub fn with_default_suggestion(self) -> Self {
        if self.suggestion.is_some() {
            return self;
        }
        let fix = default_suggestion(self.kind, &self.message);
        self.with_suggestion(fix)
    }

    /// Full message with the offending source line, a caret pointing at the span,
    /// and an optional one-line fix.
    pub fn render(&self, source: &str) -> String {
        let header = self.to_string();
        let Some(line_text) = source.lines().nth(self.span.line.saturating_sub(1)) else {
            let extra = match &self.suggestion {
                Some(s) => format!("\nfix: {s}"),
                None => String::new(),
            };
            return format!("{header}{extra}");
        };
        let line_number = self.span.line.to_string();
        let pad = " ".repeat(line_number.len());
        let line_text = line_text.replace('\t', "    ");
        let caret_indent = " ".repeat(self.span.column.saturating_sub(1));
        let carets = "^".repeat(self.span.len.max(1));
        let body = format!(
            "{header}\n{pad} |\n{line_number} | {line_text}\n{pad} | {caret_indent}{carets}"
        );
        match &self.suggestion {
            Some(s) => format!("{body}\nfix: {s}"),
            None => body,
        }
    }
}

fn default_suggestion(kind: ErrorKind, message: &str) -> &'static str {
    let lower = message.to_ascii_lowercase();
    if lower.contains("is not defined") {
        "Define the name before you use it: it has no value yet"
    } else if lower.contains("expected ':'") {
        "Add ':' at the end of the line"
    } else if lower.contains("indent") {
        "Fix the indentation. Move the indented block"
    } else if lower.contains("unclosed")
        || lower.contains("unmatched")
        || lower.contains("does not match opening")
        || lower.contains("expected ')'")
        || lower.contains("expected ']'")
        || lower.contains("expected '}'")
    {
        "Pair every '(' with a ')'"
    } else if lower.contains("unexpected character") {
        "Delete or replace the unknown character"
    } else if lower.contains("unsupported operand types")
        || lower.contains("cannot combine")
        || lower.contains("must be integers")
    {
        "Convert the values to the same type first"
    } else if lower.contains("not callable") {
        "Use a function call where the left side is a function name"
    } else if lower.contains("expects") && lower.contains("argument") {
        "Check the function's required arguments"
    } else if lower.contains("out of range") {
        "Use a valid index between 0 and len(text)-1"
    } else if lower.contains("matmul") && lower.contains("mismatch") {
        "Match the inner dimensions of the two matrices: [M, K] and [K, N]"
    } else if lower.contains("shape mismatch") || lower.contains("rank mismatch") {
        "Reshape or match the tensor dimensions before combining them"
    } else if lower.contains("annotation") || lower.contains("return type") {
        "Update the value or the type annotation so both shapes and types match"
    } else if lower.contains("backward()") {
        "Reduce the loss to a scalar tensor (for example with .sum() or cross_entropy) before calling backward()"
    } else if lower.contains("division by zero")
        || lower.contains("modulo by zero")
        || lower.contains("overflow")
        || lower.contains("negative power")
        || lower.contains("must not be zero")
    {
        "Avoid the exact value that causes the problem"
    } else {
        match kind {
            ErrorKind::Lex => "Check the quotes, brackets, and characters near this spot",
            ErrorKind::Syntax => "Check the statement's spelling, colons, and indentation",
            ErrorKind::Type => "Check that the value types and tensor shapes match",
            ErrorKind::Runtime => "Check the names and values used on this line",
        }
    }
}

impl fmt::Display for LuffyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} error: {} (line {}, column {})",
            self.kind.label(),
            self.message,
            self.span.line,
            self.span.column
        )
    }
}

impl std::error::Error for LuffyError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_is_a_single_header_line() {
        let err = LuffyError::syntax("expected ':'", Span::new(3, 9, 1));
        assert_eq!(
            err.to_string(),
            "syntax error: expected ':' (line 3, column 9)"
        );
    }

    #[test]
    fn render_adds_source_line_and_caret() {
        let source = "x = 1\nprint(@)\n";
        let err = LuffyError::lex("unexpected character '@'", Span::new(2, 7, 1));
        let expected = "\
lex error: unexpected character '@' (line 2, column 7)
  |
2 | print(@)
  |       ^";
        assert_eq!(err.render(source), expected);
    }

    #[test]
    fn render_keeps_two_digit_line_numbers_aligned() {
        let source = "\n\n\n\n\n\n\n\n\nprint(@)\n";
        let err = LuffyError::lex("unexpected character '@'", Span::new(10, 7, 1));
        let text = err.render(source);
        assert!(
            text.contains("\n   |\n10 | print(@)\n   |       ^"),
            "{text}"
        );
    }

    #[test]
    fn render_handles_multi_character_spans_and_missing_lines() {
        let source = "abc";
        let err = LuffyError::syntax("bad name", Span::new(1, 1, 3));
        assert!(err.render(source).ends_with("1 | abc\n  | ^^^"));
        let err = LuffyError::runtime("boom", Span::new(9, 1, 1));
        assert_eq!(err.render(source), "runtime error: boom (line 9, column 1)");
    }

    #[test]
    fn render_expands_tabs() {
        let err = LuffyError::lex("bad", Span::new(1, 2, 1));
        let text = err.render("\tx");
        assert!(
            text.contains("1 |     x") && text.contains("  |  ^"),
            "{text}"
        );
    }

    #[test]
    fn render_with_suggestion_appends_a_fix_line_after_the_caret() {
        let source = "print(@)\n";
        let err = LuffyError::lex("unexpected character '@'", Span::new(1, 7, 1))
            .with_suggestion("delete or replace the unknown character");
        assert_eq!(
            err.render(source),
            "\
lex error: unexpected character '@' (line 1, column 7)
  |
1 | print(@)
  |       ^\nfix: delete or replace the unknown character"
        );
    }

    #[test]
    fn render_with_suggestion_still_works_when_the_source_line_is_missing() {
        let err = LuffyError::runtime("boom", Span::new(9, 1, 1))
            .with_suggestion("avoid the value that causes the problem");
        assert_eq!(
            err.render("short"),
            "runtime error: boom (line 9, column 1)\nfix: avoid the value that causes the problem"
        );
    }

    #[test]
    fn render_with_suggestion_matches_the_ten_error_format() {
        // Same 3-part shape as the golden error tests:
        //   header -> offending line + caret -> one-line fix
        let source = "1 + \"hi\"\n";
        let err = LuffyError::runtime("cannot add an int and a string", Span::new(1, 5, 4))
            .with_suggestion("convert the values to the same type first");
        assert!(
            err.render(source)
                .ends_with("fix: convert the values to the same type first")
        );
    }
}
