use crate::lang::error::{LuffyError, Span};

/// The maximum number of brackets that may be open at the same time.
/// Deeper nesting is a lex error, so the parser never recurses too far.
const MAX_BRACKET_DEPTH: usize = 64;

/// A token together with its position in the source text.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// Every lexical unit of Luffy, including layout tokens (`Newline`, `Indent`, `Dedent`).
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Int(i64),
    Size(u64),
    Float(f64),
    Str(String),
    FString(Vec<FStringPart>),
    Ident(String),

    And,
    Or,
    Not,
    If,
    Elif,
    Else,
    While,
    For,
    In,
    Def,
    Return,
    Break,
    Continue,
    Pass,
    True,
    False,
    None,
    Budget,
    Auto,

    Plus,
    Minus,
    Star,
    Slash,
    DoubleSlash,
    Percent,
    DoubleStar,
    Assign,
    PlusAssign,
    MinusAssign,
    StarAssign,
    SlashAssign,
    DoubleSlashAssign,
    PercentAssign,
    DoubleStarAssign,
    EqualEqual,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Dot,
    Arrow,

    Newline,
    Indent,
    Dedent,
    Eof,
}

/// One piece of an f-string: literal text, or `{expression}` with an optional format spec.
#[derive(Debug, Clone, PartialEq)]
pub enum FStringPart {
    Literal(String),
    Expr {
        source: String,
        spec: Option<String>,
        span: Span,
    },
}

/// Turn Luffy source text into a flat token stream ending with `Eof`.
///
/// Layout rules follow Python: indentation opens blocks (`Indent`/`Dedent`),
/// logical lines end with `Newline`, and newlines inside `()`, `[]` or `{}` are ignored.
pub fn lex(source: &str) -> Result<Vec<Token>, LuffyError> {
    Lexer::new(source)
        .run()
        .map_err(LuffyError::with_default_suggestion)
}

struct Lexer {
    chars: Vec<char>,
    pos: usize,
    line: usize,
    column: usize,
    indents: Vec<usize>,
    brackets: Vec<(char, Span)>,
    tokens: Vec<Token>,
    at_line_start: bool,
    line_has_tokens: bool,
}

fn matching_close(open: char) -> char {
    match open {
        '(' => ')',
        '[' => ']',
        '{' => '}',
        other => other,
    }
}

impl Lexer {
    fn new(source: &str) -> Self {
        Self {
            chars: source.chars().collect(),
            pos: 0,
            line: 1,
            column: 1,
            indents: vec![0],
            brackets: Vec::new(),
            tokens: Vec::new(),
            at_line_start: true,
            line_has_tokens: false,
        }
    }

    fn run(mut self) -> Result<Vec<Token>, LuffyError> {
        while self.pos < self.chars.len() {
            if self.at_line_start && self.brackets.is_empty() && self.begin_line()? {
                break;
            }
            let Some(c) = self.peek() else {
                break;
            };
            match c {
                ' ' | '\t' | '\r' => {
                    self.advance();
                }
                '\n' => self.newline(),
                '#' => self.skip_comment(),
                _ => {
                    self.at_line_start = false;
                    self.token(c)?;
                }
            }
        }

        if let Some((open, span)) = self.brackets.last().copied() {
            let close = matching_close(open);
            return Err(LuffyError::lex(
                format!("unclosed '{open}' (missing '{close}')"),
                span,
            ));
        }
        if self.line_has_tokens {
            let span = Span::new(self.line, self.column, 1);
            self.emit(TokenKind::Newline, span);
        }
        let eof_span = Span::new(self.line, self.column, 0);
        while self.indents.len() > 1 {
            self.indents.pop();
            self.emit(TokenKind::Dedent, eof_span);
        }
        self.emit(TokenKind::Eof, eof_span);
        Ok(self.tokens)
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_n(&self, offset: usize) -> Option<char> {
        self.chars.get(self.pos + offset).copied()
    }

    fn advance(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        if c == '\n' {
            self.line += 1;
            self.column = 1;
        } else {
            self.column += 1;
        }
        Some(c)
    }

    fn here(&self) -> Span {
        Span::new(self.line, self.column, 1)
    }

    fn eat(&mut self, expected: char) -> bool {
        if self.peek() == Some(expected) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn emit(&mut self, kind: TokenKind, span: Span) {
        if matches!(kind, TokenKind::Newline) {
            self.line_has_tokens = false;
        } else if !matches!(kind, TokenKind::Indent | TokenKind::Dedent | TokenKind::Eof) {
            self.line_has_tokens = true;
        }
        self.tokens.push(Token { kind, span });
    }

    /// Emit a token that started at `(line, column)` and ends at the current position.
    fn finish(&mut self, kind: TokenKind, line: usize, column: usize) {
        let len = self.column.saturating_sub(column).max(1);
        self.emit(kind, Span::new(line, column, len));
    }

    fn skip_comment(&mut self) {
        while let Some(c) = self.peek() {
            if c == '\n' {
                break;
            }
            self.advance();
        }
    }

    fn newline(&mut self) {
        let span = self.here();
        self.advance();
        if self.brackets.is_empty() && self.line_has_tokens {
            self.emit(TokenKind::Newline, span);
            self.at_line_start = true;
        }
    }

    /// Handle the indentation at the start of a logical line, skipping blank and
    /// comment-only lines. Returns `Ok(true)` when the end of the file is reached.
    fn begin_line(&mut self) -> Result<bool, LuffyError> {
        loop {
            let indent_start = self.column;
            while let Some(c) = self.peek() {
                match c {
                    ' ' => {
                        self.advance();
                    }
                    '\t' => {
                        return Err(LuffyError::lex(
                            "tab character in indentation (use spaces)",
                            self.here(),
                        ));
                    }
                    _ => break,
                }
            }
            let width = self.column - indent_start;
            match self.peek() {
                None => return Ok(true),
                Some('\n') => {
                    self.advance();
                    continue;
                }
                Some('\r') => {
                    self.advance();
                    continue;
                }
                Some('#') => {
                    self.skip_comment();
                    if self.peek() == Some('\n') {
                        self.advance();
                    }
                    continue;
                }
                Some(_) => {
                    let span = self.here();
                    let current = *self.indents.last().expect("indent stack is never empty");
                    if width > current {
                        self.indents.push(width);
                        self.emit(TokenKind::Indent, span);
                    } else if width < current {
                        while *self.indents.last().expect("indent stack is never empty") > width {
                            self.indents.pop();
                            self.emit(TokenKind::Dedent, span);
                        }
                        if *self.indents.last().expect("indent stack is never empty") != width {
                            return Err(LuffyError::lex(
                                "unindent does not match any outer indentation level",
                                span,
                            ));
                        }
                    }
                    self.at_line_start = false;
                    return Ok(false);
                }
            }
        }
    }

    fn token(&mut self, c: char) -> Result<(), LuffyError> {
        if c.is_alphabetic() || c == '_' {
            return self.lex_ident();
        }
        if c.is_ascii_digit() {
            return self.lex_number();
        }
        let (line, column) = (self.line, self.column);
        match c {
            '"' | '\'' => return self.lex_string(c),
            '(' | '[' => {
                let span = self.here();
                if self.brackets.len() >= MAX_BRACKET_DEPTH {
                    return Err(LuffyError::lex(
                        format!("nested brackets are too deep (max {MAX_BRACKET_DEPTH})"),
                        span,
                    ));
                }
                self.advance();
                self.brackets.push((c, span));
                let kind = if c == '(' {
                    TokenKind::LParen
                } else {
                    TokenKind::LBracket
                };
                self.finish(kind, line, column);
                return Ok(());
            }
            ')' | ']' => {
                let span = self.here();
                let expected_open = if c == ')' { '(' } else { '[' };
                self.advance();
                match self.brackets.pop() {
                    Some((open, _)) if open == expected_open => {}
                    Some((open, open_span)) => {
                        return Err(LuffyError::lex(
                            format!(
                                "closing '{c}' does not match opening '{open}' on line {}",
                                open_span.line
                            ),
                            span,
                        ));
                    }
                    None => {
                        return Err(LuffyError::lex(format!("unmatched closing '{c}'"), span));
                    }
                }
                let kind = if c == ')' {
                    TokenKind::RParen
                } else {
                    TokenKind::RBracket
                };
                self.finish(kind, line, column);
                return Ok(());
            }
            _ => {}
        }

        let kind = match c {
            '+' => {
                self.advance();
                if self.eat('=') {
                    TokenKind::PlusAssign
                } else {
                    TokenKind::Plus
                }
            }
            '-' => {
                self.advance();
                if self.eat('>') {
                    TokenKind::Arrow
                } else if self.eat('=') {
                    TokenKind::MinusAssign
                } else {
                    TokenKind::Minus
                }
            }
            '*' => {
                self.advance();
                if self.eat('*') {
                    if self.eat('=') {
                        TokenKind::DoubleStarAssign
                    } else {
                        TokenKind::DoubleStar
                    }
                } else if self.eat('=') {
                    TokenKind::StarAssign
                } else {
                    TokenKind::Star
                }
            }
            '/' => {
                self.advance();
                if self.eat('/') {
                    if self.eat('=') {
                        TokenKind::DoubleSlashAssign
                    } else {
                        TokenKind::DoubleSlash
                    }
                } else if self.eat('=') {
                    TokenKind::SlashAssign
                } else {
                    TokenKind::Slash
                }
            }
            '%' => {
                self.advance();
                if self.eat('=') {
                    TokenKind::PercentAssign
                } else {
                    TokenKind::Percent
                }
            }
            '=' => {
                self.advance();
                if self.eat('=') {
                    TokenKind::EqualEqual
                } else {
                    TokenKind::Assign
                }
            }
            '!' => {
                self.advance();
                if self.eat('=') {
                    TokenKind::NotEqual
                } else {
                    return Err(LuffyError::lex(
                        "unexpected character '!' (use '!=' for not equal)",
                        Span::new(line, column, 1),
                    ));
                }
            }
            '<' => {
                self.advance();
                if self.eat('=') {
                    TokenKind::LessEqual
                } else {
                    TokenKind::Less
                }
            }
            '>' => {
                self.advance();
                if self.eat('=') {
                    TokenKind::GreaterEqual
                } else {
                    TokenKind::Greater
                }
            }
            ',' => {
                self.advance();
                TokenKind::Comma
            }
            ':' => {
                self.advance();
                TokenKind::Colon
            }
            '.' => {
                self.advance();
                TokenKind::Dot
            }
            other => {
                return Err(LuffyError::lex(
                    format!("unexpected character '{other}'"),
                    Span::new(line, column, 1),
                ));
            }
        };
        self.finish(kind, line, column);
        Ok(())
    }

    fn lex_ident(&mut self) -> Result<(), LuffyError> {
        let (line, column) = (self.line, self.column);
        if matches!(self.peek(), Some('f' | 'F')) && matches!(self.peek_n(1), Some('"' | '\'')) {
            return self.lex_fstring(line, column);
        }
        let mut text = String::new();
        while let Some(c) = self.peek() {
            if c.is_alphanumeric() || c == '_' {
                text.push(c);
                self.advance();
            } else {
                break;
            }
        }
        let kind = match text.as_str() {
            "and" => TokenKind::And,
            "or" => TokenKind::Or,
            "not" => TokenKind::Not,
            "if" => TokenKind::If,
            "elif" => TokenKind::Elif,
            "else" => TokenKind::Else,
            "while" => TokenKind::While,
            "for" => TokenKind::For,
            "in" => TokenKind::In,
            "def" => TokenKind::Def,
            "return" => TokenKind::Return,
            "break" => TokenKind::Break,
            "continue" => TokenKind::Continue,
            "pass" => TokenKind::Pass,
            "True" => TokenKind::True,
            "False" => TokenKind::False,
            "None" => TokenKind::None,
            "budget" => TokenKind::Budget,
            "auto" => TokenKind::Auto,
            _ => TokenKind::Ident(text),
        };
        self.finish(kind, line, column);
        Ok(())
    }

    fn lex_number(&mut self) -> Result<(), LuffyError> {
        let (line, column) = (self.line, self.column);
        let mut text = String::new();
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                text.push(c);
                self.advance();
            } else {
                break;
            }
        }
        let mut is_float = false;
        if self.peek() == Some('.') && self.peek_n(1).is_some_and(|c| c.is_ascii_digit()) {
            is_float = true;
            text.push('.');
            self.advance();
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    text.push(c);
                    self.advance();
                } else {
                    break;
                }
            }
        }
        let exponent_starts = matches!(self.peek(), Some('e' | 'E'))
            && (self.peek_n(1).is_some_and(|c| c.is_ascii_digit())
                || (matches!(self.peek_n(1), Some('+' | '-'))
                    && self.peek_n(2).is_some_and(|c| c.is_ascii_digit())));
        if exponent_starts {
            is_float = true;
            if let Some(c) = self.peek() {
                text.push(c);
            }
            self.advance();
            if matches!(self.peek(), Some('+' | '-')) {
                if let Some(c) = self.peek() {
                    text.push(c);
                }
                self.advance();
            }
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    text.push(c);
                    self.advance();
                } else {
                    break;
                }
            }
        }
        if let Some(c) = self.peek()
            && (c.is_alphabetic() || c == '_')
        {
            if !is_float {
                let mut suffix = String::new();
                let mut offset = 0;
                while let Some(next) = self.peek_n(offset) {
                    if next.is_alphanumeric() || next == '_' {
                        suffix.push(next);
                        offset += 1;
                    } else {
                        break;
                    }
                }
                let multiplier = match suffix.to_ascii_uppercase().as_str() {
                    "KB" => Some(1024u64),
                    "MB" => Some(1024u64 * 1024),
                    "GB" => Some(1024u64 * 1024 * 1024),
                    _ => None,
                };
                if let Some(multiplier) = multiplier {
                    for _ in 0..offset {
                        self.advance();
                    }
                    let base = text.parse::<u64>().map_err(|_| {
                        LuffyError::lex(
                            format!("invalid size literal '{text}{suffix}'"),
                            Span::new(line, column, (self.column - column).max(1)),
                        )
                    })?;
                    let bytes = base.checked_mul(multiplier).ok_or_else(|| {
                        LuffyError::lex(
                            "size literal is too large",
                            Span::new(line, column, (self.column - column).max(1)),
                        )
                    })?;
                    let span = Span::new(line, column, (self.column - column).max(1));
                    self.emit(TokenKind::Size(bytes), span);
                    return Ok(());
                }
            }
            return Err(LuffyError::lex(
                format!("invalid number literal (unexpected '{c}' after digits)"),
                Span::new(line, column, self.column + 1 - column),
            ));
        }
        let span = Span::new(line, column, (self.column - column).max(1));
        let kind = if is_float {
            match text.parse::<f64>() {
                Ok(value) => {
                    if !value.is_finite() {
                        return Err(LuffyError::lex(
                            format!("float literal '{text}' is too large (max ~1.8e308)"),
                            span,
                        ));
                    }
                    TokenKind::Float(value)
                }
                Err(_) => {
                    return Err(LuffyError::lex(
                        format!("invalid float literal '{text}'"),
                        span,
                    ));
                }
            }
        } else {
            match text.parse::<i64>() {
                Ok(value) => TokenKind::Int(value),
                Err(_) => {
                    return Err(LuffyError::lex(
                        format!("integer literal '{text}' is too large (max {})", i64::MAX),
                        span,
                    ));
                }
            }
        };
        self.emit(kind, span);
        Ok(())
    }

    fn lex_string(&mut self, quote: char) -> Result<(), LuffyError> {
        let (line, column) = (self.line, self.column);
        let start = self.here();
        self.advance();
        if self.peek() == Some(quote) && self.peek_n(1) == Some(quote) {
            return Err(LuffyError::lex(
                "triple-quoted strings are not supported yet",
                start,
            ));
        }
        let mut out = String::new();
        loop {
            match self.peek() {
                None | Some('\n') => {
                    return Err(LuffyError::lex(
                        "unterminated string literal (missing closing quote)",
                        start,
                    ));
                }
                Some(c) if c == quote => {
                    self.advance();
                    break;
                }
                Some('\\') => self.read_escape(&mut out, start)?,
                Some(c) => {
                    out.push(c);
                    self.advance();
                }
            }
        }
        self.finish(TokenKind::Str(out), line, column);
        Ok(())
    }

    /// Consume one escape sequence starting at the backslash. Unknown escapes are kept verbatim.
    fn read_escape(&mut self, out: &mut String, start: Span) -> Result<(), LuffyError> {
        self.advance();
        match self.advance() {
            None | Some('\n') => Err(LuffyError::lex(
                "unterminated string literal (line ends after backslash)",
                start,
            )),
            Some('n') => {
                out.push('\n');
                Ok(())
            }
            Some('t') => {
                out.push('\t');
                Ok(())
            }
            Some('r') => {
                out.push('\r');
                Ok(())
            }
            Some('0') => {
                out.push('\0');
                Ok(())
            }
            Some('\\') => {
                out.push('\\');
                Ok(())
            }
            Some('\'') => {
                out.push('\'');
                Ok(())
            }
            Some('"') => {
                out.push('"');
                Ok(())
            }
            Some(other) => {
                out.push('\\');
                out.push(other);
                Ok(())
            }
        }
    }

    fn lex_fstring(&mut self, line: usize, column: usize) -> Result<(), LuffyError> {
        let start = Span::new(line, column, 1);
        let quote = self.peek_n(1).expect("caller checked the opening quote");
        self.advance();
        self.advance();
        if self.peek() == Some(quote) && self.peek_n(1) == Some(quote) {
            return Err(LuffyError::lex(
                "triple-quoted strings are not supported yet",
                start,
            ));
        }
        let parts = self.lex_fstring_body(quote, start)?;
        self.finish(TokenKind::FString(parts), line, column);
        Ok(())
    }

    fn lex_fstring_body(
        &mut self,
        quote: char,
        start: Span,
    ) -> Result<Vec<FStringPart>, LuffyError> {
        let mut parts = Vec::new();
        let mut literal = String::new();
        loop {
            match self.peek() {
                None | Some('\n') => {
                    return Err(LuffyError::lex(
                        "unterminated f-string (missing closing quote)",
                        start,
                    ));
                }
                Some(c) if c == quote => {
                    self.advance();
                    break;
                }
                Some('\\') => self.read_escape(&mut literal, start)?,
                Some('{') if self.peek_n(1) == Some('{') => {
                    literal.push('{');
                    self.advance();
                    self.advance();
                }
                Some('}') if self.peek_n(1) == Some('}') => {
                    literal.push('}');
                    self.advance();
                    self.advance();
                }
                Some('{') => {
                    self.advance();
                    if !literal.is_empty() {
                        parts.push(FStringPart::Literal(std::mem::take(&mut literal)));
                    }
                    parts.push(self.read_fstring_expr(start)?);
                }
                Some('}') => {
                    return Err(LuffyError::lex(
                        "single '}' is not allowed in f-string (use '}}' for a literal brace)",
                        self.here(),
                    ));
                }
                Some(c) => {
                    literal.push(c);
                    self.advance();
                }
            }
        }
        if !literal.is_empty() {
            parts.push(FStringPart::Literal(literal));
        }
        Ok(parts)
    }

    /// Scan `{expression[:spec]}` after the opening `{` has been consumed.
    fn read_fstring_expr(&mut self, fstring_start: Span) -> Result<FStringPart, LuffyError> {
        let start_line = self.line;
        let start_column = self.column;
        let brace_span = Span::new(start_line, start_column.saturating_sub(1), 1);
        let mut expr = String::new();
        let mut spec: Option<String> = None;
        let mut stack: Vec<char> = Vec::new();

        loop {
            let Some(c) = self.peek() else {
                return Err(LuffyError::lex(
                    "unterminated f-string expression (missing '}')",
                    fstring_start,
                ));
            };

            if let Some(spec_text) = spec.as_mut() {
                match c {
                    '}' => {
                        self.advance();
                        break;
                    }
                    '{' => {
                        return Err(LuffyError::lex(
                            "nested replacement fields in format specs are not supported",
                            self.here(),
                        ));
                    }
                    '\n' => {
                        return Err(LuffyError::lex(
                            "newline inside f-string expression is not supported",
                            brace_span,
                        ));
                    }
                    other => {
                        spec_text.push(other);
                        self.advance();
                    }
                }
                continue;
            }

            match c {
                '\n' => {
                    return Err(LuffyError::lex(
                        "newline inside f-string expression is not supported",
                        brace_span,
                    ));
                }
                '\'' | '"' => {
                    let quote = c;
                    expr.push(quote);
                    self.advance();
                    loop {
                        match self.peek() {
                            None | Some('\n') => {
                                return Err(LuffyError::lex(
                                    "unterminated string inside f-string expression (or missing '}')",
                                    brace_span,
                                ));
                            }
                            Some('\\') => {
                                expr.push('\\');
                                self.advance();
                                match self.advance() {
                                    Some(escaped) => expr.push(escaped),
                                    None => {
                                        return Err(LuffyError::lex(
                                            "unterminated string inside f-string expression (or missing '}')",
                                            brace_span,
                                        ));
                                    }
                                }
                            }
                            Some(x) if x == quote => {
                                expr.push(x);
                                self.advance();
                                break;
                            }
                            Some(x) => {
                                expr.push(x);
                                self.advance();
                            }
                        }
                    }
                }
                '(' | '[' | '{' => {
                    stack.push(c);
                    expr.push(c);
                    self.advance();
                }
                ')' | ']' => {
                    let Some(open) = stack.pop() else {
                        return Err(LuffyError::lex(
                            format!("unmatched '{c}' in f-string expression"),
                            self.here(),
                        ));
                    };
                    let expected = matching_close(open);
                    if expected != c {
                        return Err(LuffyError::lex(
                            format!("expected '{expected}' before '{c}'"),
                            self.here(),
                        ));
                    }
                    expr.push(c);
                    self.advance();
                }
                '}' => {
                    if let Some(open) = stack.pop() {
                        if open != '{' {
                            let expected = matching_close(open);
                            return Err(LuffyError::lex(
                                format!("expected '{expected}' before '}}'"),
                                self.here(),
                            ));
                        }
                        expr.push(c);
                        self.advance();
                    } else {
                        self.advance();
                        break;
                    }
                }
                ':' if stack.is_empty() => {
                    spec = Some(String::new());
                    self.advance();
                }
                other => {
                    expr.push(other);
                    self.advance();
                }
            }
        }

        if expr.trim().is_empty() {
            return Err(LuffyError::lex("empty expression in f-string", brace_span));
        }
        let len = expr.chars().count().max(1);
        let span = Span::new(start_line, start_column, len);
        Ok(FStringPart::Expr {
            source: expr,
            spec,
            span,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::error::ErrorKind;

    fn lex_ok(source: &str) -> Vec<Token> {
        lex(source).unwrap_or_else(|err| panic!("expected clean lex, got: {err}"))
    }

    fn kinds(source: &str) -> Vec<TokenKind> {
        lex_ok(source).into_iter().map(|token| token.kind).collect()
    }

    fn lex_err(source: &str) -> LuffyError {
        match lex(source) {
            Ok(tokens) => panic!("expected a lex error, got {tokens:?}"),
            Err(err) => err,
        }
    }

    fn ident(name: &str) -> TokenKind {
        TokenKind::Ident(name.to_string())
    }

    fn lit(text: &str) -> FStringPart {
        FStringPart::Literal(text.to_string())
    }

    fn expr_part(
        source: &str,
        spec: Option<&str>,
        line: usize,
        column: usize,
        len: usize,
    ) -> FStringPart {
        FStringPart::Expr {
            source: source.to_string(),
            spec: spec.map(str::to_string),
            span: Span::new(line, column, len),
        }
    }

    #[test]
    fn lexes_assignment_expression() {
        use TokenKind::*;
        assert_eq!(
            kinds("x = 1 + 2 * 3"),
            vec![
                ident("x"),
                Assign,
                Int(1),
                Plus,
                Int(2),
                Star,
                Int(3),
                Newline,
                Eof
            ]
        );
    }

    #[test]
    fn emits_indent_and_dedent_for_blocks() {
        use TokenKind::*;
        let source = "if x > 0:\n    y = 1\n    z = 2\nprint(y)\n";
        assert_eq!(
            kinds(source),
            vec![
                If,
                ident("x"),
                Greater,
                Int(0),
                Colon,
                Newline,
                Indent,
                ident("y"),
                Assign,
                Int(1),
                Newline,
                ident("z"),
                Assign,
                Int(2),
                Newline,
                Dedent,
                ident("print"),
                LParen,
                ident("y"),
                RParen,
                Newline,
                Eof
            ]
        );
    }

    #[test]
    fn nested_blocks_emit_one_dedent_per_level() {
        use TokenKind::*;
        let source = "if a:\n    if b:\n        c\n    d\ne\n";
        assert_eq!(
            kinds(source),
            vec![
                If,
                ident("a"),
                Colon,
                Newline,
                Indent,
                If,
                ident("b"),
                Colon,
                Newline,
                Indent,
                ident("c"),
                Newline,
                Dedent,
                ident("d"),
                Newline,
                Dedent,
                ident("e"),
                Newline,
                Eof
            ]
        );
    }

    #[test]
    fn dedents_around_else_and_elif() {
        use TokenKind::*;
        let source = "if a:\n    b\nelif c:\n    d\nelse:\n    e\n";
        assert_eq!(
            kinds(source),
            vec![
                If,
                ident("a"),
                Colon,
                Newline,
                Indent,
                ident("b"),
                Newline,
                Dedent,
                Elif,
                ident("c"),
                Colon,
                Newline,
                Indent,
                ident("d"),
                Newline,
                Dedent,
                Else,
                Colon,
                Newline,
                Indent,
                ident("e"),
                Newline,
                Dedent,
                Eof
            ]
        );
    }

    #[test]
    fn blank_and_comment_lines_are_ignored() {
        use TokenKind::*;
        let source = "# header\nx = 1\n\n# note\nif x:  # trailing\n    # inner\n    y = 2\n";
        assert_eq!(
            kinds(source),
            vec![
                ident("x"),
                Assign,
                Int(1),
                Newline,
                If,
                ident("x"),
                Colon,
                Newline,
                Indent,
                ident("y"),
                Assign,
                Int(2),
                Newline,
                Dedent,
                Eof
            ]
        );
    }

    #[test]
    fn newlines_and_indentation_inside_brackets_are_ignored() {
        use TokenKind::*;
        let source = "total = add(\n    1,  # first\n    2,\n)\nxs = [\n    1,\n]\n";
        assert_eq!(
            kinds(source),
            vec![
                ident("total"),
                Assign,
                ident("add"),
                LParen,
                Int(1),
                Comma,
                Int(2),
                Comma,
                RParen,
                Newline,
                ident("xs"),
                Assign,
                LBracket,
                Int(1),
                Comma,
                RBracket,
                Newline,
                Eof
            ]
        );
    }

    #[test]
    fn tokens_carry_line_and_column_spans() {
        let tokens = lex_ok("x = 1\nprint(x)\n");
        let spans: Vec<Span> = tokens.iter().map(|token| token.span).collect();
        assert_eq!(
            spans,
            vec![
                Span::new(1, 1, 1),
                Span::new(1, 3, 1),
                Span::new(1, 5, 1),
                Span::new(1, 6, 1),
                Span::new(2, 1, 5),
                Span::new(2, 6, 1),
                Span::new(2, 7, 1),
                Span::new(2, 8, 1),
                Span::new(2, 9, 1),
                Span::new(3, 1, 0),
            ]
        );

        let int_token = lex_ok("add(\n    12)\n")
            .into_iter()
            .find(|token| matches!(token.kind, TokenKind::Int(_)))
            .expect("an integer token");
        assert_eq!(int_token.kind, TokenKind::Int(12));
        assert_eq!(int_token.span, Span::new(2, 5, 2));
    }

    #[test]
    fn lexes_all_operators_and_punctuation() {
        use TokenKind::*;
        let source = "+ - * / // % ** = += -= *= /= //= %= **= == != < <= > >= ( ) [ ] , : .";
        assert_eq!(
            kinds(source),
            vec![
                Plus,
                Minus,
                Star,
                Slash,
                DoubleSlash,
                Percent,
                DoubleStar,
                Assign,
                PlusAssign,
                MinusAssign,
                StarAssign,
                SlashAssign,
                DoubleSlashAssign,
                PercentAssign,
                DoubleStarAssign,
                EqualEqual,
                NotEqual,
                Less,
                LessEqual,
                Greater,
                GreaterEqual,
                LParen,
                RParen,
                LBracket,
                RBracket,
                Comma,
                Colon,
                Dot,
                Newline,
                Eof
            ]
        );
    }

    #[test]
    fn lexes_keywords_and_identifiers() {
        use TokenKind::*;
        let source =
            "and or not if elif else while for in def return break continue pass True False None";
        assert_eq!(
            kinds(source),
            vec![
                And, Or, Not, If, Elif, Else, While, For, In, Def, Return, Break, Continue, Pass,
                True, False, None, Newline, Eof
            ]
        );
        assert_eq!(
            kinds("android andy _x f1 golf"),
            vec![
                ident("android"),
                ident("andy"),
                ident("_x"),
                ident("f1"),
                ident("golf"),
                Newline,
                Eof
            ]
        );
    }

    #[test]
    fn lexes_dot_for_method_calls() {
        use TokenKind::*;
        assert_eq!(
            kinds("xs.append(1)"),
            vec![
                ident("xs"),
                Dot,
                ident("append"),
                LParen,
                Int(1),
                RParen,
                Newline,
                Eof
            ]
        );
    }

    #[test]
    fn lexes_integer_and_float_literals() {
        use TokenKind::*;
        assert_eq!(
            kinds("42 2.75 3e-4 1.5e2 7E3 0"),
            vec![
                Int(42),
                Float(2.75),
                Float(3e-4),
                Float(150.0),
                Float(7000.0),
                Int(0),
                Newline,
                Eof
            ]
        );
        assert_eq!(
            kinds("1e+2"),
            vec![Float(100.0), Newline, Eof],
            "explicit positive exponent"
        );
    }

    #[test]
    fn rejects_malformed_numbers() {
        let err = lex_err("x = 12abc");
        assert_eq!(err.kind, ErrorKind::Lex);
        assert!(
            err.message.contains("invalid number literal"),
            "{}",
            err.message
        );
        assert_eq!(err.span.line, 1);
        assert_eq!(err.span.column, 5);

        let err = lex_err("999999999999999999999999");
        assert!(err.message.contains("too large"), "{}", err.message);
    }

    #[test]
    fn lexes_strings_with_escapes() {
        use TokenKind::*;
        let source = r#""a\nb" 'it\'s' "back\\slash" "\q" "" "#;
        assert_eq!(
            kinds(source),
            vec![
                Str("a\nb".to_string()),
                Str("it's".to_string()),
                Str("back\\slash".to_string()),
                Str("\\q".to_string()),
                Str(String::new()),
                Newline,
                Eof
            ]
        );
    }

    #[test]
    fn reports_unterminated_and_unsupported_strings() {
        let err = lex_err("x = \"abc\n");
        assert_eq!(err.kind, ErrorKind::Lex);
        assert!(
            err.message.contains("unterminated string literal"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(1, 5, 1));

        let err = lex_err("'abc");
        assert!(
            err.message.contains("unterminated string literal"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(1, 1, 1));

        let err = lex_err("\"\"\"doc\"\"\"");
        assert!(err.message.contains("triple-quoted"), "{}", err.message);
        assert!(err.message.contains("not supported"), "{}", err.message);
        assert_eq!(err.span, Span::new(1, 1, 1));
    }

    #[test]
    fn lexes_fstrings_with_interpolation_and_format_specs() {
        use TokenKind::*;
        let tokens = lex_ok(r#"f"hi {name}!""#);
        assert_eq!(tokens[0].span, Span::new(1, 1, 13));
        assert_eq!(
            tokens[0].kind,
            FString(vec![
                lit("hi "),
                expr_part("name", Option::None, 1, 7, 4),
                lit("!")
            ])
        );

        assert_eq!(
            kinds(r#"f"{{x}} = {x}""#),
            vec![
                FString(vec![lit("{x} = "), expr_part("x", Option::None, 1, 12, 1)]),
                Newline,
                Eof
            ]
        );
        assert_eq!(
            kinds(r#"f"{x:.2f}""#),
            vec![
                FString(vec![expr_part("x", Some(".2f"), 1, 4, 1)]),
                Newline,
                Eof
            ]
        );
        assert_eq!(
            kinds(r#"f"{xs[0] + 1}""#),
            vec![
                FString(vec![expr_part("xs[0] + 1", Option::None, 1, 4, 9)]),
                Newline,
                Eof
            ]
        );
        assert_eq!(
            kinds(r#"f"{'}'}""#),
            vec![
                FString(vec![expr_part("'}'", Option::None, 1, 4, 3)]),
                Newline,
                Eof
            ]
        );
        assert_eq!(kinds(r#"f"""#), vec![FString(vec![]), Newline, Eof]);
        assert_eq!(
            kinds(r#"F"ok {1}""#),
            vec![
                FString(vec![lit("ok "), expr_part("1", Option::None, 1, 7, 1)]),
                Newline,
                Eof
            ]
        );
        assert_eq!(
            kinds(r#"f"a\tb{x}""#),
            vec![
                FString(vec![lit("a\tb"), expr_part("x", Option::None, 1, 8, 1)]),
                Newline,
                Eof
            ]
        );
    }

    #[test]
    fn reports_fstring_errors() {
        let err = lex_err("f\"oops");
        assert!(
            err.message
                .contains("unterminated f-string (missing closing quote)"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(1, 1, 1));

        let err = lex_err(r#"f"a } b""#);
        assert!(err.message.contains("single '}'"), "{}", err.message);
        assert_eq!(err.span, Span::new(1, 5, 1));

        let err = lex_err(r#"f"{}""#);
        assert!(
            err.message.contains("empty expression in f-string"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(1, 3, 1));

        let err = lex_err("f\"{x\n}\"");
        assert!(
            err.message.contains("newline inside f-string expression"),
            "{}",
            err.message
        );

        let err = lex_err(r#"f"{xs[0}""#);
        assert!(
            err.message.contains("expected ']' before '}'"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(1, 8, 1));

        let err = lex_err(r#"f"{x + 1""#);
        assert!(
            err.message
                .contains("unterminated string inside f-string expression"),
            "{}",
            err.message
        );

        let err = lex_err(r#"f"{x"#);
        assert!(
            err.message.contains("unterminated f-string expression"),
            "{}",
            err.message
        );

        let err = lex_err(r#"f"{x:{w}}""#);
        assert!(
            err.message.contains("nested replacement fields"),
            "{}",
            err.message
        );

        let err = lex_err(r#"f"{a) }""#);
        assert!(
            err.message.contains("unmatched ')' in f-string expression"),
            "{}",
            err.message
        );
    }

    #[test]
    fn reports_bad_dedent_and_tabs() {
        let err = lex_err("if x:\n    a = 1\n  b = 2\n");
        assert_eq!(err.kind, ErrorKind::Lex);
        assert!(
            err.message.contains("unindent does not match"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(3, 3, 1));

        let err = lex_err("if x:\n\ty = 1\n");
        assert!(
            err.message.contains("tab character in indentation"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(2, 1, 1));
    }

    #[test]
    fn reports_bracket_errors() {
        let err = lex_err("x = (1 + 2\n");
        assert!(err.message.contains("unclosed '('"), "{}", err.message);
        assert_eq!(err.span, Span::new(1, 5, 1));

        let err = lex_err("x = [1, 2))");
        assert!(
            err.message
                .contains("closing ')' does not match opening '[' on line 1"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(1, 10, 1));

        let err = lex_err("1 + 2)");
        assert!(
            err.message.contains("unmatched closing ')'"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(1, 6, 1));

        let err = lex_err("([)]");
        assert!(
            err.message
                .contains("closing ')' does not match opening '['"),
            "{}",
            err.message
        );
    }

    #[test]
    fn reports_bad_characters() {
        let err = lex_err("x = 1 @ 2");
        assert!(
            err.message.contains("unexpected character '@'"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(1, 7, 1));

        let err = lex_err("a ! b");
        assert!(
            err.message.contains("unexpected character '!'"),
            "{}",
            err.message
        );
        assert!(err.message.contains("!="), "{}", err.message);
    }

    #[test]
    fn handles_crlf_line_endings() {
        use TokenKind::*;
        let source = "if x:\r\n    y = 1\r\nprint(y)\r\n";
        assert_eq!(
            kinds(source),
            vec![
                If,
                ident("x"),
                Colon,
                Newline,
                Indent,
                ident("y"),
                Assign,
                Int(1),
                Newline,
                Dedent,
                ident("print"),
                LParen,
                ident("y"),
                RParen,
                Newline,
                Eof
            ]
        );
    }

    #[test]
    fn empty_or_comment_only_sources_produce_just_eof() {
        assert_eq!(kinds(""), vec![TokenKind::Eof]);
        assert_eq!(kinds("   \n\n"), vec![TokenKind::Eof]);
        assert_eq!(kinds("# nothing here\n\n# more\n"), vec![TokenKind::Eof]);
    }

    #[test]
    fn adds_implicit_newline_and_dedents_at_eof() {
        use TokenKind::*;
        let source = "if x:\n    pass";
        assert_eq!(
            kinds(source),
            vec![
                If,
                ident("x"),
                Colon,
                Newline,
                Indent,
                Pass,
                Newline,
                Dedent,
                Eof
            ]
        );
        assert_eq!(
            kinds("x = 1  # trailing"),
            vec![ident("x"), Assign, Int(1), Newline, Eof]
        );
    }

    #[test]
    fn rejects_bracket_nesting_deeper_than_the_limit() {
        let open = "[".repeat(MAX_BRACKET_DEPTH + 1);
        let close = "]".repeat(MAX_BRACKET_DEPTH + 1);
        let source = format!("x = {open}1{close}");
        let err = lex_err(&source);
        assert!(
            err.message.contains("nested brackets are too deep"),
            "{}",
            err.message
        );
    }

    #[test]
    fn accepts_bracket_nesting_up_to_the_limit() {
        let open = "[".repeat(MAX_BRACKET_DEPTH);
        let close = "]".repeat(MAX_BRACKET_DEPTH);
        let source = format!("x = {open}1{close}");
        assert!(!lex_ok(&source).is_empty());
    }

    #[test]
    fn rejects_float_literals_that_overflow() {
        let source = "x = 1e999";
        let err = lex_err(source);
        assert!(
            err.message.contains("float literal '1e999' is too large"),
            "{}",
            err.message
        );
    }
}
