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
    Runtime,
}

impl ErrorKind {
    pub fn label(self) -> &'static str {
        match self {
            ErrorKind::Lex => "lex",
            ErrorKind::Syntax => "syntax",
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
}

impl LuffyError {
    pub fn new(kind: ErrorKind, message: impl Into<String>, span: Span) -> Self {
        Self {
            kind,
            message: message.into(),
            span,
        }
    }

    pub fn lex(message: impl Into<String>, span: Span) -> Self {
        Self::new(ErrorKind::Lex, message, span)
    }

    pub fn syntax(message: impl Into<String>, span: Span) -> Self {
        Self::new(ErrorKind::Syntax, message, span)
    }

    pub fn runtime(message: impl Into<String>, span: Span) -> Self {
        Self::new(ErrorKind::Runtime, message, span)
    }

    /// Full message with the offending source line and a caret pointing at the span.
    pub fn render(&self, source: &str) -> String {
        let header = self.to_string();
        let Some(line_text) = source.lines().nth(self.span.line.saturating_sub(1)) else {
            return header;
        };
        let line_number = self.span.line.to_string();
        let pad = " ".repeat(line_number.len());
        let line_text = line_text.replace('\t', "    ");
        let caret_indent = " ".repeat(self.span.column.saturating_sub(1));
        let carets = "^".repeat(self.span.len.max(1));
        format!("{header}\n{pad} |\n{line_number} | {line_text}\n{pad} | {caret_indent}{carets}")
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
}
