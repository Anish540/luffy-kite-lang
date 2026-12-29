use crate::lang::ast::*;
use crate::lang::error::{ErrorKind, LuffyError, Span};
use crate::lang::lexer::{self, FStringPart as LexFStringPart, Token, TokenKind};

/// Parse Luffy source text into an abstract syntax tree.
pub fn parse(source: &str) -> Result<Program, LuffyError> {
    let tokens = lexer::lex(source)?;
    let mut parser = Parser::new(tokens);
    parser
        .parse_program()
        .map_err(LuffyError::with_default_suggestion)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        let index = self.pos.min(self.tokens.len() - 1);
        &self.tokens[index]
    }

    fn peek_n(&self, offset: usize) -> &Token {
        let index = (self.pos + offset).min(self.tokens.len() - 1);
        &self.tokens[index]
    }

    fn advance(&mut self) -> Token {
        let token = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        token
    }

    fn at_unit(&self, want: &TokenKind) -> bool {
        std::mem::discriminant(&self.peek().kind) == std::mem::discriminant(want)
    }

    fn eat_unit(&mut self, want: &TokenKind) -> Option<Token> {
        if self.at_unit(want) {
            Some(self.advance())
        } else {
            None
        }
    }

    fn expect_unit(&mut self, want: TokenKind, what: &str) -> Result<Token, LuffyError> {
        if self.at_unit(&want) {
            Ok(self.advance())
        } else {
            let token = self.peek();
            Err(LuffyError::syntax(
                format!("expected {what}, found {}", describe(&token.kind)),
                token.span,
            ))
        }
    }

    fn expect_ident(&mut self, what: &str) -> Result<(String, Span), LuffyError> {
        let token = self.peek().clone();
        match token.kind {
            TokenKind::Ident(name) => {
                self.advance();
                Ok((name, token.span))
            }
            other => Err(LuffyError::syntax(
                format!("expected {what}, found {}", describe(&other)),
                token.span,
            )),
        }
    }

    fn expect_newline(&mut self, what: &str) -> Result<(), LuffyError> {
        if self.eat_unit(&TokenKind::Newline).is_some() {
            Ok(())
        } else {
            let token = self.peek();
            Err(LuffyError::syntax(
                format!(
                    "expected newline after {what}, found {}",
                    describe(&token.kind)
                ),
                token.span,
            ))
        }
    }

    fn parse_program(&mut self) -> Result<Program, LuffyError> {
        let mut statements = Vec::new();
        loop {
            while self.eat_unit(&TokenKind::Newline).is_some() {}
            if self.eat_unit(&TokenKind::Eof).is_some() {
                break;
            }
            statements.push(self.parse_statement()?);
        }
        Ok(Program { statements })
    }

    fn parse_statement(&mut self) -> Result<Stmt, LuffyError> {
        let token = self.peek().clone();
        match &token.kind {
            TokenKind::If => self.parse_if(),
            TokenKind::While => self.parse_while(),
            TokenKind::For => self.parse_for(),
            TokenKind::Def => self.parse_def(),
            TokenKind::Budget => self.parse_budget(),
            TokenKind::Return => {
                let keyword = self.advance();
                let value = if self.at_unit(&TokenKind::Newline) {
                    None
                } else {
                    Some(self.parse_expr()?)
                };
                self.expect_newline("return statement")?;
                Ok(Stmt {
                    kind: StmtKind::Return { value },
                    span: keyword.span,
                })
            }
            TokenKind::Break => {
                let keyword = self.advance();
                self.expect_newline("break statement")?;
                Ok(Stmt {
                    kind: StmtKind::Break,
                    span: keyword.span,
                })
            }
            TokenKind::Continue => {
                let keyword = self.advance();
                self.expect_newline("continue statement")?;
                Ok(Stmt {
                    kind: StmtKind::Continue,
                    span: keyword.span,
                })
            }
            TokenKind::Pass => {
                let keyword = self.advance();
                self.expect_newline("pass statement")?;
                Ok(Stmt {
                    kind: StmtKind::Pass,
                    span: keyword.span,
                })
            }
            TokenKind::Indent => Err(LuffyError::syntax(
                "unexpected indentation (a block can only start after ':')",
                token.span,
            )),
            TokenKind::Dedent => Err(LuffyError::syntax("unexpected end of block", token.span)),
            TokenKind::Elif | TokenKind::Else => {
                let keyword = symbol(&token.kind).unwrap_or("?");
                Err(LuffyError::syntax(
                    format!("'{keyword}' without a matching 'if'"),
                    token.span,
                ))
            }
            TokenKind::Eof => Err(LuffyError::syntax("unexpected end of file", token.span)),
            _ => self.parse_simple_statement(),
        }
    }

    fn parse_budget(&mut self) -> Result<Stmt, LuffyError> {
        let keyword = self.advance();
        let mut ram_bytes = None;
        let mut vram_bytes = None;
        loop {
            let (key, key_span) = self.expect_ident("'ram' or 'vram' in budget")?;
            self.expect_unit(TokenKind::Assign, "'=' after budget setting")?;
            let value_token = self.peek().clone();
            let bytes = match value_token.kind {
                TokenKind::Size(bytes) => {
                    self.advance();
                    bytes
                }
                TokenKind::Int(number) => {
                    if number <= 0 {
                        return Err(LuffyError::syntax(
                            "budget value must be positive",
                            value_token.span,
                        ));
                    }
                    self.advance();
                    let mut bytes = number as u64;
                    if let TokenKind::Ident(unit) = &self.peek().kind {
                        let multiplier = match unit.to_ascii_uppercase().as_str() {
                            "KB" => Some(1024u64),
                            "MB" => Some(1024u64 * 1024),
                            "GB" => Some(1024u64 * 1024 * 1024),
                            _ => None,
                        };
                        let Some(multiplier) = multiplier else {
                            return Err(LuffyError::syntax(
                                format!("unknown budget unit '{unit}' (use KB, MB or GB)"),
                                self.peek().span,
                            ));
                        };
                        self.advance();
                        bytes = bytes.checked_mul(multiplier).ok_or_else(|| {
                            LuffyError::syntax("budget value is too large", value_token.span)
                        })?;
                    }
                    bytes
                }
                _ => {
                    return Err(LuffyError::syntax(
                        "budget value must be a size like 8GB or 512MB",
                        value_token.span,
                    ));
                }
            };
            if bytes == 0 {
                return Err(LuffyError::syntax(
                    "budget value must be positive",
                    value_token.span,
                ));
            }
            match key.as_str() {
                "ram" => {
                    if ram_bytes.is_some() {
                        return Err(LuffyError::syntax(
                            "duplicate ram setting in budget",
                            key_span,
                        ));
                    }
                    ram_bytes = Some(bytes);
                }
                "vram" => {
                    if vram_bytes.is_some() {
                        return Err(LuffyError::syntax(
                            "duplicate vram setting in budget",
                            key_span,
                        ));
                    }
                    vram_bytes = Some(bytes);
                }
                other => {
                    return Err(LuffyError::syntax(
                        format!("unknown budget setting '{other}' (use ram or vram)"),
                        key_span,
                    ));
                }
            }
            if self.eat_unit(&TokenKind::Comma).is_some() {
                continue;
            }
            break;
        }
        self.expect_newline("budget statement")?;
        Ok(Stmt {
            kind: StmtKind::Budget {
                ram_bytes,
                vram_bytes,
            },
            span: keyword.span,
        })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, LuffyError> {
        if !self.at_unit(&TokenKind::Newline) {
            let token = self.peek();
            return Err(LuffyError::syntax(
                format!(
                    "expected a new line and an indented block, found {}",
                    describe(&token.kind)
                ),
                token.span,
            ));
        }
        self.advance();
        if !self.at_unit(&TokenKind::Indent) {
            let token = self.peek();
            return Err(LuffyError::syntax(
                format!(
                    "expected an indented block, found {}",
                    describe(&token.kind)
                ),
                token.span,
            ));
        }
        self.advance();
        let mut body = Vec::new();
        loop {
            while self.eat_unit(&TokenKind::Newline).is_some() {}
            if self.eat_unit(&TokenKind::Dedent).is_some() {
                break;
            }
            if self.at_unit(&TokenKind::Eof) {
                break;
            }
            body.push(self.parse_statement()?);
        }
        if body.is_empty() {
            let token = self.peek();
            return Err(LuffyError::syntax("expected an indented block", token.span));
        }
        Ok(body)
    }

    fn parse_simple_statement(&mut self) -> Result<Stmt, LuffyError> {
        let start_span = self.peek().span;
        if let TokenKind::Ident(_) = &self.peek().kind
            && matches!(self.peek_n(1).kind, TokenKind::Colon)
        {
            let (target, target_span) = self.expect_ident("a variable name")?;
            self.expect_unit(TokenKind::Colon, "':' after variable name")?;
            let annotation = self.parse_type_expr()?;
            self.expect_unit(TokenKind::Assign, "'=' after type annotation")?;
            let value = self.parse_expr()?;
            self.expect_newline("statement")?;
            return Ok(Stmt {
                kind: StmtKind::AnnAssign {
                    target,
                    target_span,
                    annotation,
                    value,
                },
                span: start_span,
            });
        }
        let expr = self.parse_expr()?;
        let kind = if self.eat_unit(&TokenKind::Assign).is_some() {
            let target = expr_to_target(expr)?;
            let value = self.parse_expr()?;
            if self.at_unit(&TokenKind::Assign) {
                let token = self.peek();
                return Err(LuffyError::syntax(
                    "chained assignment is not supported yet",
                    token.span,
                ));
            }
            StmtKind::Assign { target, value }
        } else if let Some(op) = augmented_op(&self.peek().kind) {
            self.advance();
            let target = expr_to_target(expr)?;
            let value = self.parse_expr()?;
            StmtKind::AugAssign { target, op, value }
        } else {
            StmtKind::Expr(expr)
        };
        self.expect_newline("statement")?;
        Ok(Stmt {
            kind,
            span: start_span,
        })
    }

    fn parse_if(&mut self) -> Result<Stmt, LuffyError> {
        let span = self.advance().span;
        let condition = self.parse_expr()?;
        self.expect_unit(TokenKind::Colon, "':' after the condition")?;
        let body = self.parse_block()?;
        let mut branches = vec![(condition, body)];
        let mut else_body = Vec::new();
        loop {
            if self.eat_unit(&TokenKind::Elif).is_some() {
                let condition = self.parse_expr()?;
                self.expect_unit(TokenKind::Colon, "':' after the condition")?;
                let body = self.parse_block()?;
                branches.push((condition, body));
            } else if self.eat_unit(&TokenKind::Else).is_some() {
                self.expect_unit(TokenKind::Colon, "':' after 'else'")?;
                else_body = self.parse_block()?;
                break;
            } else {
                break;
            }
        }
        Ok(Stmt {
            kind: StmtKind::If {
                branches,
                else_body,
            },
            span,
        })
    }

    fn parse_while(&mut self) -> Result<Stmt, LuffyError> {
        let span = self.advance().span;
        let condition = self.parse_expr()?;
        self.expect_unit(TokenKind::Colon, "':' after the condition")?;
        let body = self.parse_block()?;
        Ok(Stmt {
            kind: StmtKind::While { condition, body },
            span,
        })
    }

    fn parse_for(&mut self) -> Result<Stmt, LuffyError> {
        let span = self.advance().span;
        let (target, target_span) = self.expect_ident("a variable name after 'for'")?;
        self.expect_unit(TokenKind::In, "'in' after the loop variable")?;
        let iterable = self.parse_expr()?;
        self.expect_unit(TokenKind::Colon, "':' after the loop header")?;
        let body = self.parse_block()?;
        Ok(Stmt {
            kind: StmtKind::For {
                target,
                target_span,
                iterable,
                body,
            },
            span,
        })
    }

    fn parse_def(&mut self) -> Result<Stmt, LuffyError> {
        let span = self.advance().span;
        let (name, name_span) = self.expect_ident("a function name after 'def'")?;
        self.expect_unit(TokenKind::LParen, "'(' after the function name")?;
        let mut params: Vec<Param> = Vec::new();
        let mut seen_default = false;
        while !self.at_unit(&TokenKind::RParen) {
            let (param_name, param_span) = self.expect_ident("a parameter name")?;
            if params.iter().any(|param| param.name == param_name) {
                return Err(LuffyError::syntax(
                    format!("duplicate parameter name '{param_name}'"),
                    param_span,
                ));
            }
            let annotation = if self.eat_unit(&TokenKind::Colon).is_some() {
                Some(self.parse_type_expr()?)
            } else {
                None
            };
            let default = if self.eat_unit(&TokenKind::Assign).is_some() {
                seen_default = true;
                Some(self.parse_expr()?)
            } else {
                if seen_default {
                    return Err(LuffyError::syntax(
                        format!(
                            "parameter '{param_name}' without a default follows a parameter with a default"
                        ),
                        param_span,
                    ));
                }
                None
            };
            params.push(Param {
                name: param_name,
                span: param_span,
                annotation,
                default,
            });
            if self.eat_unit(&TokenKind::Comma).is_none() {
                break;
            }
        }
        self.expect_unit(TokenKind::RParen, "')' to close the parameter list")?;
        let return_type = if self.eat_unit(&TokenKind::Arrow).is_some() {
            Some(self.parse_type_expr()?)
        } else {
            None
        };
        self.expect_unit(TokenKind::Colon, "':' after the function header")?;
        let body = self.parse_block()?;
        Ok(Stmt {
            kind: StmtKind::Def {
                name,
                name_span,
                params,
                return_type,
                body,
            },
            span,
        })
    }

    fn parse_type_expr(&mut self) -> Result<TypeExpr, LuffyError> {
        let token = self.peek().clone();
        let (name, span) = match token.kind {
            TokenKind::None => {
                self.advance();
                ("None".to_string(), token.span)
            }
            TokenKind::Ident(name) => {
                self.advance();
                (name, token.span)
            }
            other => {
                return Err(LuffyError::syntax(
                    format!("expected a type name, found {}", describe(&other)),
                    token.span,
                ));
            }
        };
        if self.eat_unit(&TokenKind::LBracket).is_none() {
            return Ok(TypeExpr::Named { name, span });
        }
        if name == "list" {
            let element = self.parse_type_expr()?;
            let close = self.expect_unit(TokenKind::RBracket, "']' after list element type")?;
            return Ok(TypeExpr::List {
                element: Box::new(element),
                span: merge_spans(span, close.span),
            });
        }
        if name != "Float" && name != "Int" {
            return Err(LuffyError::syntax(
                format!(
                    "only 'Float[...]', 'Int[...]', and 'list[...]' accept type parameters, not '{name}'"
                ),
                span,
            ));
        }
        let mut dims = Vec::new();
        while !self.at_unit(&TokenKind::RBracket) {
            let dim_token = self.peek().clone();
            match dim_token.kind {
                TokenKind::Int(n) if n > 0 => {
                    self.advance();
                    dims.push(ShapeDim::Const(n as usize));
                }
                TokenKind::Ident(dim_name) => {
                    self.advance();
                    dims.push(ShapeDim::Sym(dim_name));
                }
                other => {
                    return Err(LuffyError::syntax(
                        format!(
                            "expected a positive integer or dimension name, found {}",
                            describe(&other)
                        ),
                        dim_token.span,
                    ));
                }
            }
            if self.eat_unit(&TokenKind::Comma).is_none() {
                break;
            }
        }
        if dims.is_empty() {
            return Err(LuffyError::syntax(
                format!("'{name}[...]' must list at least one dimension"),
                span,
            ));
        }
        let close = self.expect_unit(TokenKind::RBracket, "']' after tensor shape")?;
        Ok(TypeExpr::Tensor {
            dtype: name,
            dims,
            span: merge_spans(span, close.span),
        })
    }

    fn parse_expr(&mut self) -> Result<Expr, LuffyError> {
        self.parse_ternary()
    }

    fn parse_ternary(&mut self) -> Result<Expr, LuffyError> {
        let then_expr = self.parse_or()?;
        if self.eat_unit(&TokenKind::If).is_some() {
            let condition = self.parse_or()?;
            self.expect_unit(TokenKind::Else, "'else' in the conditional expression")?;
            let else_expr = self.parse_ternary()?;
            let span = merge_spans(then_expr.span, else_expr.span);
            return Ok(Expr {
                kind: ExprKind::IfExpr {
                    condition: Box::new(condition),
                    then_expr: Box::new(then_expr),
                    else_expr: Box::new(else_expr),
                },
                span,
            });
        }
        Ok(then_expr)
    }

    fn parse_or(&mut self) -> Result<Expr, LuffyError> {
        let mut left = self.parse_and()?;
        while self.eat_unit(&TokenKind::Or).is_some() {
            let right = self.parse_and()?;
            let span = merge_spans(left.span, right.span);
            left = Expr {
                kind: ExprKind::BoolOp {
                    op: BoolOp::Or,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> Result<Expr, LuffyError> {
        let mut left = self.parse_not()?;
        while self.eat_unit(&TokenKind::And).is_some() {
            let right = self.parse_not()?;
            let span = merge_spans(left.span, right.span);
            left = Expr {
                kind: ExprKind::BoolOp {
                    op: BoolOp::And,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> Result<Expr, LuffyError> {
        if let Some(keyword) = self.eat_unit(&TokenKind::Not) {
            let operand = self.parse_not()?;
            let span = merge_spans(keyword.span, operand.span);
            return Ok(Expr {
                kind: ExprKind::Not(Box::new(operand)),
                span,
            });
        }
        self.parse_comparison()
    }

    fn parse_comparison(&mut self) -> Result<Expr, LuffyError> {
        let left = self.parse_additive()?;
        let mut ops = Vec::new();
        let mut comparators = Vec::new();
        loop {
            let kind = self.peek().kind.clone();
            let op = match kind {
                TokenKind::EqualEqual => CompareOp::Eq,
                TokenKind::NotEqual => CompareOp::NotEq,
                TokenKind::Less => CompareOp::Lt,
                TokenKind::LessEqual => CompareOp::LtEq,
                TokenKind::Greater => CompareOp::Gt,
                TokenKind::GreaterEqual => CompareOp::GtEq,
                TokenKind::In => CompareOp::In,
                TokenKind::Not => {
                    let not_token = self.advance();
                    if !self.at_unit(&TokenKind::In) {
                        let token = self.peek();
                        return Err(LuffyError::syntax(
                            format!(
                                "expected 'in' after 'not' in comparison, found {}",
                                describe(&token.kind)
                            ),
                            not_token.span,
                        ));
                    }
                    CompareOp::NotIn
                }
                _ => break,
            };
            self.advance();
            let right = self.parse_additive()?;
            ops.push(op);
            comparators.push(right);
        }
        if ops.is_empty() {
            return Ok(left);
        }
        let end_span = comparators
            .last()
            .map(|expr| expr.span)
            .unwrap_or(left.span);
        let span = merge_spans(left.span, end_span);
        Ok(Expr {
            kind: ExprKind::Compare {
                left: Box::new(left),
                ops,
                comparators,
            },
            span,
        })
    }

    fn parse_additive(&mut self) -> Result<Expr, LuffyError> {
        let mut left = self.parse_multiplicative()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let right = self.parse_multiplicative()?;
            let span = merge_spans(left.span, right.span);
            left = Expr {
                kind: ExprKind::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(left)
    }

    fn parse_multiplicative(&mut self) -> Result<Expr, LuffyError> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                TokenKind::DoubleSlash => BinOp::FloorDiv,
                TokenKind::Percent => BinOp::Mod,
                _ => break,
            };
            self.advance();
            let right = self.parse_unary()?;
            let span = merge_spans(left.span, right.span);
            left = Expr {
                kind: ExprKind::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
                span,
            };
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<Expr, LuffyError> {
        if let Some(keyword) = self.eat_unit(&TokenKind::Minus) {
            let operand = self.parse_unary()?;
            let span = merge_spans(keyword.span, operand.span);
            return Ok(Expr {
                kind: ExprKind::Unary {
                    op: UnaryOp::Neg,
                    operand: Box::new(operand),
                },
                span,
            });
        }
        self.parse_power()
    }

    fn parse_power(&mut self) -> Result<Expr, LuffyError> {
        let base = self.parse_postfix()?;
        if self.eat_unit(&TokenKind::DoubleStar).is_some() {
            let exponent = self.parse_unary()?;
            let span = merge_spans(base.span, exponent.span);
            return Ok(Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Pow,
                    left: Box::new(base),
                    right: Box::new(exponent),
                },
                span,
            });
        }
        Ok(base)
    }

    fn parse_postfix(&mut self) -> Result<Expr, LuffyError> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat_unit(&TokenKind::Dot).is_some() {
                let (name, name_span) = self.expect_ident("an attribute name after '.'")?;
                let span = merge_spans(expr.span, name_span);
                expr = Expr {
                    kind: ExprKind::Attr {
                        target: Box::new(expr),
                        name,
                    },
                    span,
                };
            } else if self.eat_unit(&TokenKind::LParen).is_some() {
                expr = self.parse_call_args(expr)?;
            } else if self.eat_unit(&TokenKind::LBracket).is_some() {
                expr = self.parse_subscript(expr)?;
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_call_args(&mut self, callee: Expr) -> Result<Expr, LuffyError> {
        let mut args: Vec<Arg> = Vec::new();
        let mut saw_keyword = false;
        while !self.at_unit(&TokenKind::RParen) {
            let keyword_here = matches!(self.peek().kind, TokenKind::Ident(_))
                && self.peek_n(1).kind == TokenKind::Assign;
            if keyword_here {
                let (name, name_span) = self.expect_ident("a keyword argument name")?;
                self.advance();
                let value = self.parse_expr()?;
                if args
                    .iter()
                    .any(|arg| arg.name.as_deref() == Some(name.as_str()))
                {
                    return Err(LuffyError::syntax(
                        format!("duplicate keyword argument '{name}'"),
                        name_span,
                    ));
                }
                saw_keyword = true;
                let span = merge_spans(name_span, value.span);
                args.push(Arg {
                    name: Some(name),
                    value,
                    span,
                });
            } else {
                let value = self.parse_expr()?;
                if saw_keyword {
                    return Err(LuffyError::syntax(
                        "positional argument follows keyword argument",
                        value.span,
                    ));
                }
                let span = value.span;
                args.push(Arg {
                    name: None,
                    value,
                    span,
                });
            }
            if self.eat_unit(&TokenKind::Comma).is_none() {
                break;
            }
        }
        let close = self.expect_unit(TokenKind::RParen, "')' to close the argument list")?;
        let span = merge_spans(callee.span, close.span);
        Ok(Expr {
            kind: ExprKind::Call {
                callee: Box::new(callee),
                args,
            },
            span,
        })
    }

    fn parse_subscript(&mut self, target: Expr) -> Result<Expr, LuffyError> {
        if self.eat_unit(&TokenKind::Colon).is_some() {
            if self.at_unit(&TokenKind::Colon) {
                let token = self.peek();
                return Err(LuffyError::syntax(
                    "slice step is not supported yet",
                    token.span,
                ));
            }
            let end = if self.at_unit(&TokenKind::RBracket) {
                None
            } else {
                Some(Box::new(self.parse_expr()?))
            };
            if self.at_unit(&TokenKind::Colon) {
                let token = self.peek();
                return Err(LuffyError::syntax(
                    "slice step is not supported yet",
                    token.span,
                ));
            }
            let close = self.expect_unit(TokenKind::RBracket, "']' to close the subscript")?;
            let span = merge_spans(target.span, close.span);
            return Ok(Expr {
                kind: ExprKind::Slice {
                    target: Box::new(target),
                    start: None,
                    end,
                },
                span,
            });
        }
        let first = self.parse_expr()?;
        if self.eat_unit(&TokenKind::Colon).is_some() {
            if self.at_unit(&TokenKind::Colon) {
                let token = self.peek();
                return Err(LuffyError::syntax(
                    "slice step is not supported yet",
                    token.span,
                ));
            }
            let end = if self.at_unit(&TokenKind::RBracket) {
                None
            } else {
                Some(Box::new(self.parse_expr()?))
            };
            if self.at_unit(&TokenKind::Colon) {
                let token = self.peek();
                return Err(LuffyError::syntax(
                    "slice step is not supported yet",
                    token.span,
                ));
            }
            let close = self.expect_unit(TokenKind::RBracket, "']' to close the subscript")?;
            let span = merge_spans(target.span, close.span);
            return Ok(Expr {
                kind: ExprKind::Slice {
                    target: Box::new(target),
                    start: Some(Box::new(first)),
                    end,
                },
                span,
            });
        }
        let close = self.expect_unit(TokenKind::RBracket, "']' to close the subscript")?;
        let span = merge_spans(target.span, close.span);
        Ok(Expr {
            kind: ExprKind::Index {
                target: Box::new(target),
                index: Box::new(first),
            },
            span,
        })
    }

    fn parse_primary(&mut self) -> Result<Expr, LuffyError> {
        let token = self.peek().clone();
        let span = token.span;
        match token.kind {
            TokenKind::Int(value) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Int(value),
                    span,
                })
            }
            TokenKind::Float(value) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Float(value),
                    span,
                })
            }
            TokenKind::Str(text) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Str(text),
                    span,
                })
            }
            TokenKind::FString(parts) => {
                self.advance();
                let parts = parse_fstring_parts(parts)?;
                Ok(Expr {
                    kind: ExprKind::FString(parts),
                    span,
                })
            }
            TokenKind::True => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Bool(true),
                    span,
                })
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Bool(false),
                    span,
                })
            }
            TokenKind::None => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::None,
                    span,
                })
            }
            TokenKind::Auto => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Auto,
                    span,
                })
            }
            TokenKind::Ident(name) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::Ident(name),
                    span,
                })
            }
            TokenKind::LParen => {
                self.advance();
                let mut inner = self.parse_expr()?;
                if self.at_unit(&TokenKind::Comma) {
                    let token = self.peek();
                    return Err(LuffyError::syntax(
                        "tuples are not supported yet (use a list like [a, b])",
                        token.span,
                    ));
                }
                let close = self.expect_unit(TokenKind::RParen, "')' to close the parenthesis")?;
                inner.span = merge_spans(span, close.span);
                Ok(inner)
            }
            TokenKind::LBracket => self.parse_list(),
            other => Err(LuffyError::syntax(
                format!("expected an expression, found {}", describe(&other)),
                span,
            )),
        }
    }

    fn parse_list(&mut self) -> Result<Expr, LuffyError> {
        let open = self.advance();
        if let Some(close) = self.eat_unit(&TokenKind::RBracket) {
            return Ok(Expr {
                kind: ExprKind::List(Vec::new()),
                span: merge_spans(open.span, close.span),
            });
        }
        let first = self.parse_expr()?;
        if self.eat_unit(&TokenKind::For).is_some() {
            let (target, target_span) = self.expect_ident("a variable name after 'for'")?;
            self.expect_unit(TokenKind::In, "'in' after the comprehension variable")?;
            let iterable = self.parse_or()?;
            let condition = if self.eat_unit(&TokenKind::If).is_some() {
                Some(Box::new(self.parse_expr()?))
            } else {
                None
            };
            let close = self.expect_unit(TokenKind::RBracket, "']' to close the list")?;
            return Ok(Expr {
                kind: ExprKind::ListComp {
                    element: Box::new(first),
                    target,
                    target_span,
                    iterable: Box::new(iterable),
                    condition,
                },
                span: merge_spans(open.span, close.span),
            });
        }
        let mut items = vec![first];
        while self.eat_unit(&TokenKind::Comma).is_some() {
            if self.at_unit(&TokenKind::RBracket) {
                break;
            }
            items.push(self.parse_expr()?);
        }
        let close = self.expect_unit(TokenKind::RBracket, "']' to close the list")?;
        Ok(Expr {
            kind: ExprKind::List(items),
            span: merge_spans(open.span, close.span),
        })
    }
}

fn merge_spans(start: Span, end: Span) -> Span {
    if start.line == end.line {
        let end_column = end.column.saturating_add(end.len);
        let len = end_column.saturating_sub(start.column).max(1);
        Span::new(start.line, start.column, len)
    } else {
        start
    }
}

fn expr_to_target(expr: Expr) -> Result<AssignTarget, LuffyError> {
    match expr.kind {
        ExprKind::Ident(name) => {
            let span = expr.span;
            Ok(AssignTarget::Var { name, span })
        }
        ExprKind::Index { target, index } => {
            let span = expr.span;
            Ok(AssignTarget::Index {
                target,
                index,
                span,
            })
        }
        _ => Err(LuffyError::syntax(
            "cannot assign to this expression (only variables and list elements can be assigned)",
            expr.span,
        )),
    }
}

fn augmented_op(kind: &TokenKind) -> Option<BinOp> {
    match kind {
        TokenKind::PlusAssign => Some(BinOp::Add),
        TokenKind::MinusAssign => Some(BinOp::Sub),
        TokenKind::StarAssign => Some(BinOp::Mul),
        TokenKind::SlashAssign => Some(BinOp::Div),
        TokenKind::DoubleSlashAssign => Some(BinOp::FloorDiv),
        TokenKind::PercentAssign => Some(BinOp::Mod),
        TokenKind::DoubleStarAssign => Some(BinOp::Pow),
        _ => None,
    }
}

fn parse_fstring_parts(parts: Vec<LexFStringPart>) -> Result<Vec<FStringPart>, LuffyError> {
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        match part {
            LexFStringPart::Literal(text) => out.push(FStringPart::Literal(text)),
            LexFStringPart::Expr { source, spec, span } => {
                let expr = parse_fstring_expr(&source, span)?;
                out.push(FStringPart::Expr { expr, spec });
            }
        }
    }
    Ok(out)
}

fn parse_fstring_expr(source: &str, outer: Span) -> Result<Expr, LuffyError> {
    let tokens = match lexer::lex(source) {
        Ok(tokens) => tokens,
        Err(err) => {
            let column = outer
                .column
                .saturating_add(err.span.column.saturating_sub(1));
            return Err(LuffyError::new(
                ErrorKind::Lex,
                format!("in f-string expression: {}", err.message),
                Span::new(outer.line, column, err.span.len),
            ));
        }
    };
    let shifted: Vec<Token> = tokens
        .into_iter()
        .map(|token| Token {
            span: Span::new(
                outer.line,
                outer
                    .column
                    .saturating_add(token.span.column.saturating_sub(1)),
                token.span.len,
            ),
            kind: token.kind,
        })
        .collect();
    let mut sub = Parser::new(shifted);
    parse_fstring_expr_inner(&mut sub).map_err(|err| {
        LuffyError::new(
            err.kind,
            format!("in f-string expression: {}", err.message),
            err.span,
        )
    })
}

fn parse_fstring_expr_inner(sub: &mut Parser) -> Result<Expr, LuffyError> {
    let expr = sub.parse_expr()?;
    if sub.eat_unit(&TokenKind::Newline).is_none() || !sub.at_unit(&TokenKind::Eof) {
        let token = sub.peek();
        return Err(LuffyError::syntax(
            format!("unexpected {}", describe(&token.kind)),
            token.span,
        ));
    }
    Ok(expr)
}

fn symbol(kind: &TokenKind) -> Option<&'static str> {
    Some(match kind {
        TokenKind::And => "and",
        TokenKind::Or => "or",
        TokenKind::Not => "not",
        TokenKind::If => "if",
        TokenKind::Elif => "elif",
        TokenKind::Else => "else",
        TokenKind::While => "while",
        TokenKind::For => "for",
        TokenKind::In => "in",
        TokenKind::Def => "def",
        TokenKind::Return => "return",
        TokenKind::Break => "break",
        TokenKind::Continue => "continue",
        TokenKind::Pass => "pass",
        TokenKind::True => "True",
        TokenKind::False => "False",
        TokenKind::None => "None",
        TokenKind::Budget => "budget",
        TokenKind::Auto => "auto",
        TokenKind::Plus => "+",
        TokenKind::Minus => "-",
        TokenKind::Star => "*",
        TokenKind::Slash => "/",
        TokenKind::DoubleSlash => "//",
        TokenKind::Percent => "%",
        TokenKind::DoubleStar => "**",
        TokenKind::Assign => "=",
        TokenKind::PlusAssign => "+=",
        TokenKind::MinusAssign => "-=",
        TokenKind::StarAssign => "*=",
        TokenKind::SlashAssign => "/=",
        TokenKind::DoubleSlashAssign => "//=",
        TokenKind::PercentAssign => "%=",
        TokenKind::DoubleStarAssign => "**=",
        TokenKind::EqualEqual => "==",
        TokenKind::NotEqual => "!=",
        TokenKind::Less => "<",
        TokenKind::LessEqual => "<=",
        TokenKind::Greater => ">",
        TokenKind::GreaterEqual => ">=",
        TokenKind::LParen => "(",
        TokenKind::RParen => ")",
        TokenKind::LBracket => "[",
        TokenKind::RBracket => "]",
        TokenKind::Comma => ",",
        TokenKind::Colon => ":",
        TokenKind::Dot => ".",
        TokenKind::Arrow => "->",
        _ => return None,
    })
}

fn describe(kind: &TokenKind) -> String {
    match kind {
        TokenKind::Int(value) => format!("'{value}'"),
        TokenKind::Size(value) => format!("'{value} bytes'"),
        TokenKind::Float(value) => format!("'{value}'"),
        TokenKind::Str(_) => "a string literal".to_string(),
        TokenKind::FString(_) => "an f-string".to_string(),
        TokenKind::Ident(name) => format!("'{name}'"),
        TokenKind::Newline => "end of line".to_string(),
        TokenKind::Indent => "an indent".to_string(),
        TokenKind::Dedent => "end of block".to_string(),
        TokenKind::Eof => "end of file".to_string(),
        other => format!("'{}'", symbol(other).unwrap_or("?")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_ok(source: &str) -> Program {
        parse(source).unwrap_or_else(|err| panic!("expected clean parse, got: {err}"))
    }

    fn parse_err(source: &str) -> LuffyError {
        match parse(source) {
            Ok(program) => panic!("expected a syntax error, got {program:?}"),
            Err(err) => err,
        }
    }

    fn single_expr(source: &str) -> Expr {
        let program = parse_ok(source);
        assert_eq!(
            program.statements.len(),
            1,
            "expected one statement in {source:?}"
        );
        match program.statements.into_iter().next().unwrap().kind {
            StmtKind::Expr(expr) => expr,
            other => panic!("expected an expression statement, got {other:?}"),
        }
    }

    fn single_assign(source: &str) -> (AssignTarget, Expr) {
        let program = parse_ok(source);
        match program.statements.into_iter().next().unwrap().kind {
            StmtKind::Assign { target, value } => (target, value),
            other => panic!("expected an assignment, got {other:?}"),
        }
    }

    #[test]
    fn parses_assignment_with_operator_precedence() {
        let (target, value) = single_assign("x = 1 + 2 * 3\n");
        assert_eq!(
            target,
            AssignTarget::Var {
                name: "x".to_string(),
                span: Span::new(1, 1, 1),
            }
        );
        assert_eq!(value.span, Span::new(1, 5, 9));
        match value.kind {
            ExprKind::Binary {
                op: BinOp::Add,
                left,
                right,
            } => {
                assert_eq!(left.kind, ExprKind::Int(1));
                assert_eq!(left.span, Span::new(1, 5, 1));
                match right.kind {
                    ExprKind::Binary {
                        op: BinOp::Mul,
                        left,
                        right,
                    } => {
                        assert_eq!(left.kind, ExprKind::Int(2));
                        assert_eq!(right.kind, ExprKind::Int(3));
                    }
                    other => panic!("expected multiplication, got {other:?}"),
                }
            }
            other => panic!("expected addition, got {other:?}"),
        }
    }

    #[test]
    fn respects_unary_and_power_precedence() {
        let expr = single_expr("-2 ** 2\n");
        assert_eq!(expr.span, Span::new(1, 1, 7));
        match expr.kind {
            ExprKind::Unary {
                op: UnaryOp::Neg,
                operand,
            } => {
                assert_eq!(operand.span, Span::new(1, 2, 6));
                match operand.kind {
                    ExprKind::Binary {
                        op: BinOp::Pow,
                        left,
                        right,
                    } => {
                        assert_eq!(left.kind, ExprKind::Int(2));
                        assert_eq!(right.kind, ExprKind::Int(2));
                    }
                    other => panic!("expected power, got {other:?}"),
                }
            }
            other => panic!("expected negation, got {other:?}"),
        }

        let expr = single_expr("2 ** 3 ** 2\n");
        match expr.kind {
            ExprKind::Binary {
                op: BinOp::Pow,
                left,
                right,
            } => {
                assert_eq!(left.kind, ExprKind::Int(2));
                match right.kind {
                    ExprKind::Binary {
                        op: BinOp::Pow,
                        left,
                        right,
                    } => {
                        assert_eq!(left.kind, ExprKind::Int(3));
                        assert_eq!(right.kind, ExprKind::Int(2));
                    }
                    other => panic!("expected nested power, got {other:?}"),
                }
            }
            other => panic!("expected power, got {other:?}"),
        }

        let expr = single_expr("2 ** -1\n");
        match expr.kind {
            ExprKind::Binary {
                op: BinOp::Pow,
                left,
                right,
            } => {
                assert_eq!(left.kind, ExprKind::Int(2));
                assert!(matches!(
                    right.kind,
                    ExprKind::Unary {
                        op: UnaryOp::Neg,
                        ..
                    }
                ));
            }
            other => panic!("expected power, got {other:?}"),
        }
    }

    #[test]
    fn parses_boolean_and_comparison_chains() {
        let expr = single_expr("not a == b and c or d\n");
        match expr.kind {
            ExprKind::BoolOp {
                op: BoolOp::Or,
                left,
                right,
            } => {
                assert_eq!(right.kind, ExprKind::Ident("d".to_string()));
                match left.kind {
                    ExprKind::BoolOp {
                        op: BoolOp::And,
                        left,
                        right,
                    } => {
                        assert_eq!(right.kind, ExprKind::Ident("c".to_string()));
                        match left.kind {
                            ExprKind::Not(inner) => match inner.kind {
                                ExprKind::Compare {
                                    left,
                                    ops,
                                    comparators,
                                } => {
                                    assert_eq!(left.kind, ExprKind::Ident("a".to_string()));
                                    assert_eq!(ops, vec![CompareOp::Eq]);
                                    assert_eq!(
                                        comparators[0].kind,
                                        ExprKind::Ident("b".to_string())
                                    );
                                }
                                other => panic!("expected comparison, got {other:?}"),
                            },
                            other => panic!("expected not, got {other:?}"),
                        }
                    }
                    other => panic!("expected and, got {other:?}"),
                }
            }
            other => panic!("expected or, got {other:?}"),
        }

        let expr = single_expr("0 <= x < 10\n");
        assert_eq!(expr.span, Span::new(1, 1, 11));
        match expr.kind {
            ExprKind::Compare {
                left,
                ops,
                comparators,
            } => {
                assert_eq!(left.kind, ExprKind::Int(0));
                assert_eq!(ops, vec![CompareOp::LtEq, CompareOp::Lt]);
                assert_eq!(comparators.len(), 2);
                assert_eq!(comparators[0].kind, ExprKind::Ident("x".to_string()));
                assert_eq!(comparators[1].kind, ExprKind::Int(10));
            }
            other => panic!("expected comparison, got {other:?}"),
        }

        let expr = single_expr("x not in ys\n");
        match expr.kind {
            ExprKind::Compare { ops, .. } => assert_eq!(ops, vec![CompareOp::NotIn]),
            other => panic!("expected comparison, got {other:?}"),
        }
    }

    #[test]
    fn parses_if_elif_else() {
        let source = "if x > 0:\n    y = 1\nelif x < 0:\n    y = -1\nelse:\n    y = 0\n";
        let program = parse_ok(source);
        assert_eq!(program.statements.len(), 1);
        assert_eq!(program.statements[0].span, Span::new(1, 1, 2));
        match &program.statements[0].kind {
            StmtKind::If {
                branches,
                else_body,
            } => {
                assert_eq!(branches.len(), 2);
                match &branches[0].0.kind {
                    ExprKind::Compare {
                        left,
                        ops,
                        comparators,
                    } => {
                        assert_eq!(left.kind, ExprKind::Ident("x".to_string()));
                        assert_eq!(ops, &vec![CompareOp::Gt]);
                        assert_eq!(comparators[0].kind, ExprKind::Int(0));
                    }
                    other => panic!("expected comparison, got {other:?}"),
                }
                assert_eq!(branches[0].0.span, Span::new(1, 4, 5));
                assert_eq!(branches[0].1.len(), 1);
                match &branches[0].1[0].kind {
                    StmtKind::Assign { target, value } => {
                        assert_eq!(
                            target,
                            &AssignTarget::Var {
                                name: "y".to_string(),
                                span: Span::new(2, 5, 1),
                            }
                        );
                        assert_eq!(value.kind, ExprKind::Int(1));
                    }
                    other => panic!("expected assignment, got {other:?}"),
                }
                assert_eq!(branches[1].0.span, Span::new(3, 6, 5));
                assert_eq!(branches[1].0.kind, {
                    ExprKind::Compare {
                        left: Box::new(Expr {
                            kind: ExprKind::Ident("x".to_string()),
                            span: Span::new(3, 6, 1),
                        }),
                        ops: vec![CompareOp::Lt],
                        comparators: vec![Expr {
                            kind: ExprKind::Int(0),
                            span: Span::new(3, 10, 1),
                        }],
                    }
                });
                assert_eq!(branches[1].1.len(), 1);
                match &branches[1].1[0].kind {
                    StmtKind::Assign { value, .. } => match &value.kind {
                        ExprKind::Unary {
                            op: UnaryOp::Neg,
                            operand,
                        } => assert_eq!(operand.kind, ExprKind::Int(1)),
                        other => panic!("expected negation, got {other:?}"),
                    },
                    other => panic!("expected assignment, got {other:?}"),
                }
                assert_eq!(else_body.len(), 1);
                match &else_body[0].kind {
                    StmtKind::Assign { value, .. } => assert_eq!(value.kind, ExprKind::Int(0)),
                    other => panic!("expected assignment, got {other:?}"),
                }
            }
            other => panic!("expected if statement, got {other:?}"),
        }
    }

    #[test]
    fn parses_while_for_and_jumps() {
        let source = "i = 0\nwhile i < 3:\n    i += 1\nfor n in [1, 2, 3]:\n    if n == 2:\n        continue\n    elif n == 3:\n        break\n    else:\n        pass\n";
        let program = parse_ok(source);
        assert_eq!(program.statements.len(), 3);

        match &program.statements[1].kind {
            StmtKind::While { condition, body } => {
                assert_eq!(condition.span, Span::new(2, 7, 5));
                match &condition.kind {
                    ExprKind::Compare { ops, .. } => assert_eq!(ops, &vec![CompareOp::Lt]),
                    other => panic!("expected comparison, got {other:?}"),
                }
                assert_eq!(body.len(), 1);
                match &body[0].kind {
                    StmtKind::AugAssign {
                        target,
                        op: BinOp::Add,
                        value,
                    } => {
                        assert_eq!(
                            target,
                            &AssignTarget::Var {
                                name: "i".to_string(),
                                span: Span::new(3, 5, 1),
                            }
                        );
                        assert_eq!(value.kind, ExprKind::Int(1));
                    }
                    other => panic!("expected augmented assignment, got {other:?}"),
                }
            }
            other => panic!("expected while statement, got {other:?}"),
        }

        match &program.statements[2].kind {
            StmtKind::For {
                target,
                target_span,
                iterable,
                body,
            } => {
                assert_eq!(target, "n");
                assert_eq!(*target_span, Span::new(4, 5, 1));
                assert_eq!(iterable.span, Span::new(4, 10, 9));
                match &iterable.kind {
                    ExprKind::List(items) => {
                        let values: Vec<&ExprKind> = items.iter().map(|item| &item.kind).collect();
                        assert_eq!(
                            values,
                            vec![&ExprKind::Int(1), &ExprKind::Int(2), &ExprKind::Int(3)]
                        );
                    }
                    other => panic!("expected list literal, got {other:?}"),
                }
                assert_eq!(body.len(), 1);
                match &body[0].kind {
                    StmtKind::If {
                        branches,
                        else_body,
                    } => {
                        assert_eq!(branches.len(), 2);
                        assert!(matches!(branches[0].1[0].kind, StmtKind::Continue));
                        assert!(matches!(branches[1].1[0].kind, StmtKind::Break));
                        assert_eq!(else_body.len(), 1);
                        assert!(matches!(else_body[0].kind, StmtKind::Pass));
                    }
                    other => panic!("expected if statement, got {other:?}"),
                }
            }
            other => panic!("expected for statement, got {other:?}"),
        }
    }

    #[test]
    fn parses_function_definitions() {
        let source = "def add(a, b=2):\n    return a + b\n\ndef noop():\n    pass\n\ndef outer(x):\n    def inner(y):\n        return x + y\n    return inner\n";
        let program = parse_ok(source);
        assert_eq!(program.statements.len(), 3);

        match &program.statements[0].kind {
            StmtKind::Def {
                name,
                name_span,
                params,
                body,
                ..
            } => {
                assert_eq!(name, "add");
                assert_eq!(*name_span, Span::new(1, 5, 3));
                assert_eq!(params.len(), 2);
                assert_eq!(params[0].name, "a");
                assert_eq!(params[0].span, Span::new(1, 9, 1));
                assert!(params[0].default.is_none());
                assert_eq!(params[1].name, "b");
                assert_eq!(params[1].span, Span::new(1, 12, 1));
                let default = params[1].default.as_ref().expect("default for b");
                assert_eq!(default.kind, ExprKind::Int(2));
                assert_eq!(default.span, Span::new(1, 14, 1));
                assert_eq!(body.len(), 1);
                match &body[0].kind {
                    StmtKind::Return { value: Some(value) } => match &value.kind {
                        ExprKind::Binary {
                            op: BinOp::Add,
                            left,
                            right,
                        } => {
                            assert_eq!(left.kind, ExprKind::Ident("a".to_string()));
                            assert_eq!(right.kind, ExprKind::Ident("b".to_string()));
                        }
                        other => panic!("expected addition, got {other:?}"),
                    },
                    other => panic!("expected return with a value, got {other:?}"),
                }
            }
            other => panic!("expected def statement, got {other:?}"),
        }

        match &program.statements[1].kind {
            StmtKind::Def {
                name, params, body, ..
            } => {
                assert_eq!(name, "noop");
                assert!(params.is_empty());
                assert_eq!(body.len(), 1);
                assert!(matches!(body[0].kind, StmtKind::Pass));
            }
            other => panic!("expected def statement, got {other:?}"),
        }

        match &program.statements[2].kind {
            StmtKind::Def { name, body, .. } => {
                assert_eq!(name, "outer");
                assert_eq!(body.len(), 2);
                match &body[0].kind {
                    StmtKind::Def {
                        name,
                        body: inner_body,
                        ..
                    } => {
                        assert_eq!(name, "inner");
                        assert_eq!(inner_body.len(), 1);
                    }
                    other => panic!("expected nested def, got {other:?}"),
                }
                match &body[1].kind {
                    StmtKind::Return { value: Some(value) } => {
                        assert_eq!(value.kind, ExprKind::Ident("inner".to_string()));
                    }
                    other => panic!("expected return of the inner function, got {other:?}"),
                }
            }
            other => panic!("expected def statement, got {other:?}"),
        }
    }

    #[test]
    fn parses_calls_keywords_and_methods() {
        let (_, value) = single_assign("result = add(1, b=3, a=4)\n");
        assert_eq!(value.span, Span::new(1, 10, 16));
        match value.kind {
            ExprKind::Call { callee, args } => {
                assert_eq!(callee.kind, ExprKind::Ident("add".to_string()));
                assert_eq!(args.len(), 3);
                assert_eq!(args[0].name, None);
                assert_eq!(args[0].value.kind, ExprKind::Int(1));
                assert_eq!(args[0].span, Span::new(1, 14, 1));
                assert_eq!(args[1].name, Some("b".to_string()));
                assert_eq!(args[1].value.kind, ExprKind::Int(3));
                assert_eq!(args[1].span, Span::new(1, 17, 3));
                assert_eq!(args[2].name, Some("a".to_string()));
                assert_eq!(args[2].value.kind, ExprKind::Int(4));
            }
            other => panic!("expected call, got {other:?}"),
        }

        let expr = single_expr("xs.append(5)\n");
        assert_eq!(expr.span, Span::new(1, 1, 12));
        match expr.kind {
            ExprKind::Call { callee, args } => {
                assert_eq!(args.len(), 1);
                let callee_span = callee.span;
                assert_eq!(callee_span, Span::new(1, 1, 9));
                match callee.kind {
                    ExprKind::Attr { target, name } => {
                        assert_eq!(target.kind, ExprKind::Ident("xs".to_string()));
                        assert_eq!(target.span, Span::new(1, 1, 2));
                        assert_eq!(name, "append");
                    }
                    other => panic!("expected attribute, got {other:?}"),
                }
            }
            other => panic!("expected call, got {other:?}"),
        }

        let expr = single_expr("f(1, 2,)\n");
        match expr.kind {
            ExprKind::Call { args, .. } => assert_eq!(args.len(), 2),
            other => panic!("expected call, got {other:?}"),
        }
    }

    #[test]
    fn parses_lists_indexing_slicing_and_assignment() {
        let program = parse_ok(
            "xs = [1, 2, 3]\nys = xs[1:]\nzs = xs[:2]\nw = xs[1:3]\nneg = xs[-1]\nxs[0] = 10\nxs[1] += 5\n",
        );
        assert_eq!(program.statements.len(), 7);

        match &program.statements[0].kind {
            StmtKind::Assign { value, .. } => match &value.kind {
                ExprKind::List(items) => assert_eq!(items.len(), 3),
                other => panic!("expected list literal, got {other:?}"),
            },
            other => panic!("expected assignment, got {other:?}"),
        }

        match &program.statements[1].kind {
            StmtKind::Assign { value, .. } => match &value.kind {
                ExprKind::Slice { target, start, end } => {
                    assert_eq!(target.kind, ExprKind::Ident("xs".to_string()));
                    assert_eq!(start.as_ref().expect("slice start").kind, ExprKind::Int(1));
                    assert!(end.is_none());
                }
                other => panic!("expected slice, got {other:?}"),
            },
            other => panic!("expected assignment, got {other:?}"),
        }

        match &program.statements[2].kind {
            StmtKind::Assign { value, .. } => match &value.kind {
                ExprKind::Slice { start, end, .. } => {
                    assert!(start.is_none());
                    assert_eq!(end.as_ref().expect("slice end").kind, ExprKind::Int(2));
                }
                other => panic!("expected slice, got {other:?}"),
            },
            other => panic!("expected assignment, got {other:?}"),
        }

        match &program.statements[3].kind {
            StmtKind::Assign { value, .. } => match &value.kind {
                ExprKind::Slice { start, end, .. } => {
                    assert_eq!(start.as_ref().expect("slice start").kind, ExprKind::Int(1));
                    assert_eq!(end.as_ref().expect("slice end").kind, ExprKind::Int(3));
                }
                other => panic!("expected slice, got {other:?}"),
            },
            other => panic!("expected assignment, got {other:?}"),
        }

        match &program.statements[4].kind {
            StmtKind::Assign { value, .. } => match &value.kind {
                ExprKind::Index { target, index } => {
                    assert_eq!(target.kind, ExprKind::Ident("xs".to_string()));
                    assert!(matches!(
                        index.kind,
                        ExprKind::Unary {
                            op: UnaryOp::Neg,
                            ..
                        }
                    ));
                }
                other => panic!("expected index, got {other:?}"),
            },
            other => panic!("expected assignment, got {other:?}"),
        }

        match &program.statements[5].kind {
            StmtKind::Assign { target, value } => {
                assert_eq!(value.kind, ExprKind::Int(10));
                match target {
                    AssignTarget::Index { target, index, .. } => {
                        assert_eq!(target.kind, ExprKind::Ident("xs".to_string()));
                        assert_eq!(index.kind, ExprKind::Int(0));
                    }
                    other => panic!("expected index target, got {other:?}"),
                }
            }
            other => panic!("expected assignment, got {other:?}"),
        }

        match &program.statements[6].kind {
            StmtKind::AugAssign {
                target,
                op: BinOp::Add,
                value,
            } => {
                assert_eq!(value.kind, ExprKind::Int(5));
                assert!(matches!(target, AssignTarget::Index { .. }));
            }
            other => panic!("expected augmented assignment, got {other:?}"),
        }
    }

    #[test]
    fn parses_list_comprehensions() {
        let program = parse_ok("ys = [n * n for n in xs if n > 1]\nzs = [x for x in xs]\n");
        assert_eq!(program.statements.len(), 2);
        match &program.statements[0].kind {
            StmtKind::Assign { value, .. } => {
                assert_eq!(value.span, Span::new(1, 6, 28));
                match &value.kind {
                    ExprKind::ListComp {
                        element,
                        target,
                        target_span,
                        iterable,
                        condition,
                    } => {
                        assert_eq!(target, "n");
                        assert_eq!(*target_span, Span::new(1, 17, 1));
                        assert_eq!(element.span, Span::new(1, 7, 5));
                        match &element.kind {
                            ExprKind::Binary {
                                op: BinOp::Mul,
                                left,
                                right,
                            } => {
                                assert_eq!(left.kind, ExprKind::Ident("n".to_string()));
                                assert_eq!(right.kind, ExprKind::Ident("n".to_string()));
                            }
                            other => panic!("expected multiplication, got {other:?}"),
                        }
                        assert_eq!(iterable.span, Span::new(1, 22, 2));
                        assert_eq!(iterable.kind, ExprKind::Ident("xs".to_string()));
                        let condition = condition.as_ref().expect("comprehension condition");
                        assert_eq!(condition.span, Span::new(1, 28, 5));
                        match &condition.kind {
                            ExprKind::Compare { ops, .. } => {
                                assert_eq!(ops, &vec![CompareOp::Gt]);
                            }
                            other => panic!("expected comparison, got {other:?}"),
                        }
                    }
                    other => panic!("expected list comprehension, got {other:?}"),
                }
            }
            other => panic!("expected assignment, got {other:?}"),
        }
        match &program.statements[1].kind {
            StmtKind::Assign { value, .. } => match &value.kind {
                ExprKind::ListComp { condition, .. } => assert!(condition.is_none()),
                other => panic!("expected list comprehension, got {other:?}"),
            },
            other => panic!("expected assignment, got {other:?}"),
        }
    }

    #[test]
    fn parses_fstrings_into_expressions() {
        let expr = single_expr("print(f\"hi {name}!\")\n");
        match expr.kind {
            ExprKind::Call { args, .. } => {
                assert_eq!(args.len(), 1);
                match &args[0].value.kind {
                    ExprKind::FString(parts) => {
                        assert_eq!(parts.len(), 3);
                        assert_eq!(parts[0], FStringPart::Literal("hi ".to_string()));
                        match &parts[1] {
                            FStringPart::Expr { expr, spec } => {
                                assert_eq!(expr.kind, ExprKind::Ident("name".to_string()));
                                assert_eq!(expr.span, Span::new(1, 13, 4));
                                assert!(spec.is_none());
                            }
                            other => panic!("expected f-string expression, got {other:?}"),
                        }
                        assert_eq!(parts[2], FStringPart::Literal("!".to_string()));
                    }
                    other => panic!("expected f-string, got {other:?}"),
                }
            }
            other => panic!("expected call, got {other:?}"),
        }

        let (_, value) = single_assign("x = f\"{n + 1:.2f} {d['k']} {{raw}}\"\n");
        match value.kind {
            ExprKind::FString(parts) => {
                assert_eq!(parts.len(), 4);
                match &parts[0] {
                    FStringPart::Expr { expr, spec } => {
                        assert_eq!(spec.as_deref(), Some(".2f"));
                        assert_eq!(expr.span, Span::new(1, 8, 5));
                        match &expr.kind {
                            ExprKind::Binary {
                                op: BinOp::Add,
                                left,
                                right,
                            } => {
                                assert_eq!(left.kind, ExprKind::Ident("n".to_string()));
                                assert_eq!(right.kind, ExprKind::Int(1));
                            }
                            other => panic!("expected addition, got {other:?}"),
                        }
                    }
                    other => panic!("expected f-string expression, got {other:?}"),
                }
                assert_eq!(parts[1], FStringPart::Literal(" ".to_string()));
                match &parts[2] {
                    FStringPart::Expr { expr, spec } => {
                        assert!(spec.is_none());
                        assert_eq!(expr.span, Span::new(1, 20, 6));
                        match &expr.kind {
                            ExprKind::Index { target, index } => {
                                assert_eq!(target.kind, ExprKind::Ident("d".to_string()));
                                assert_eq!(index.kind, ExprKind::Str("k".to_string()));
                                assert_eq!(index.span, Span::new(1, 22, 3));
                            }
                            other => panic!("expected index, got {other:?}"),
                        }
                    }
                    other => panic!("expected f-string expression, got {other:?}"),
                }
                assert_eq!(parts[3], FStringPart::Literal(" {raw}".to_string()));
            }
            other => panic!("expected f-string, got {other:?}"),
        }
    }

    #[test]
    fn parses_conditional_expressions() {
        let (_, value) = single_assign("label = \"yes\" if flag else \"no\"\n");
        match value.kind {
            ExprKind::IfExpr {
                condition,
                then_expr,
                else_expr,
            } => {
                assert_eq!(condition.kind, ExprKind::Ident("flag".to_string()));
                assert_eq!(then_expr.kind, ExprKind::Str("yes".to_string()));
                assert_eq!(else_expr.kind, ExprKind::Str("no".to_string()));
            }
            other => panic!("expected conditional expression, got {other:?}"),
        }

        let (_, value) = single_assign("a = 1 if x else 2 if y else 3\n");
        match &value.kind {
            ExprKind::IfExpr { else_expr, .. } => match &else_expr.kind {
                ExprKind::IfExpr { .. } => {}
                other => panic!("expected nested conditional expression, got {other:?}"),
            },
            other => panic!("expected conditional expression, got {other:?}"),
        }
    }

    #[test]
    fn parses_parenthesized_expressions() {
        let (_, value) = single_assign("x = (1 + 2) * 3\n");
        assert_eq!(value.span, Span::new(1, 5, 11));
        match value.kind {
            ExprKind::Binary {
                op: BinOp::Mul,
                left,
                right,
            } => {
                assert_eq!(left.span, Span::new(1, 5, 7));
                assert_eq!(right.kind, ExprKind::Int(3));
                match left.kind {
                    ExprKind::Binary {
                        op: BinOp::Add,
                        left,
                        right,
                    } => {
                        assert_eq!(left.kind, ExprKind::Int(1));
                        assert_eq!(right.kind, ExprKind::Int(2));
                    }
                    other => panic!("expected addition, got {other:?}"),
                }
            }
            other => panic!("expected multiplication, got {other:?}"),
        }
    }

    #[test]
    fn parses_multiline_calls_and_lists() {
        let program =
            parse_ok("total = add(\n    1,  # first\n    2,\n)\nxs = [\n    1,\n    2,\n]\n");
        assert_eq!(program.statements.len(), 2);
        match &program.statements[0].kind {
            StmtKind::Assign { value, .. } => match &value.kind {
                ExprKind::Call { args, .. } => {
                    assert_eq!(args.len(), 2);
                    assert_eq!(args[0].value.kind, ExprKind::Int(1));
                    assert_eq!(args[1].value.kind, ExprKind::Int(2));
                }
                other => panic!("expected call, got {other:?}"),
            },
            other => panic!("expected assignment, got {other:?}"),
        }
        match &program.statements[1].kind {
            StmtKind::Assign { value, .. } => match &value.kind {
                ExprKind::List(items) => {
                    assert_eq!(items.len(), 2);
                    assert_eq!(items[0].kind, ExprKind::Int(1));
                    assert_eq!(items[1].kind, ExprKind::Int(2));
                }
                other => panic!("expected list literal, got {other:?}"),
            },
            other => panic!("expected assignment, got {other:?}"),
        }
    }

    #[test]
    fn maps_augmented_assignments_to_binary_ops() {
        let cases = [
            ("x += 1\n", BinOp::Add),
            ("x -= 1\n", BinOp::Sub),
            ("x *= 1\n", BinOp::Mul),
            ("x /= 1\n", BinOp::Div),
            ("x //= 1\n", BinOp::FloorDiv),
            ("x %= 1\n", BinOp::Mod),
            ("x **= 1\n", BinOp::Pow),
        ];
        for (source, expected) in cases {
            let program = parse_ok(source);
            match &program.statements[0].kind {
                StmtKind::AugAssign { target, op, value } => {
                    assert_eq!(
                        target,
                        &AssignTarget::Var {
                            name: "x".to_string(),
                            span: Span::new(1, 1, 1),
                        }
                    );
                    assert_eq!(op, &expected, "wrong operator for {source:?}");
                    assert_eq!(value.kind, ExprKind::Int(1));
                }
                other => panic!("expected augmented assignment for {source:?}, got {other:?}"),
            }
        }
    }

    #[test]
    fn empty_program_has_no_statements() {
        assert!(parse_ok("").statements.is_empty());
        assert!(parse_ok("# only a comment\n\n").statements.is_empty());
    }

    #[test]
    fn parses_multiple_statements_types() {
        let program = parse_ok("x = 1\nprint(x)\nx\n");
        assert_eq!(program.statements.len(), 3);
        assert!(matches!(
            program.statements[0].kind,
            StmtKind::Assign { .. }
        ));
        assert!(matches!(program.statements[1].kind, StmtKind::Expr(_)));
        match &program.statements[2].kind {
            StmtKind::Expr(expr) => {
                assert_eq!(expr.kind, ExprKind::Ident("x".to_string()));
                assert_eq!(expr.span, Span::new(3, 1, 1));
            }
            other => panic!("expected expression statement, got {other:?}"),
        }
    }

    #[test]
    fn reports_missing_colons_and_blocks() {
        let err = parse_err("if x\n    pass\n");
        assert_eq!(err.kind, ErrorKind::Syntax);
        assert_eq!(
            err.message,
            "expected ':' after the condition, found end of line"
        );
        assert_eq!(err.span, Span::new(1, 5, 1));

        let err = parse_err("if x: pass\n");
        assert_eq!(
            err.message,
            "expected a new line and an indented block, found 'pass'"
        );
        assert_eq!(err.span, Span::new(1, 7, 4));

        let err = parse_err("if x:\npass\n");
        assert_eq!(err.message, "expected an indented block, found 'pass'");
        assert_eq!(err.span, Span::new(2, 1, 4));

        let err = parse_err("for x in xs\n    pass\n");
        assert_eq!(
            err.message,
            "expected ':' after the loop header, found end of line"
        );
        assert_eq!(err.span, Span::new(1, 12, 1));

        let err = parse_err("def f(x)\n    pass\n");
        assert_eq!(
            err.message,
            "expected ':' after the function header, found end of line"
        );
        assert_eq!(err.span, Span::new(1, 9, 1));
    }

    #[test]
    fn reports_misplaced_keywords_and_indentation() {
        let err = parse_err("else:\n    pass\n");
        assert_eq!(err.message, "'else' without a matching 'if'");
        assert_eq!(err.span, Span::new(1, 1, 4));

        let err = parse_err("elif x:\n    pass\n");
        assert_eq!(err.message, "'elif' without a matching 'if'");
        assert_eq!(err.span, Span::new(1, 1, 4));

        let err = parse_err("x = 1\n    y = 2\n");
        assert!(
            err.message.contains("unexpected indentation"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(2, 5, 1));

        let err = parse_err("if x:\n    y = 1\n        z = 2\n");
        assert!(
            err.message.contains("unexpected indentation"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(3, 9, 1));
    }

    #[test]
    fn reports_assignment_and_statement_errors() {
        let err = parse_err("1 = 2\n");
        assert!(
            err.message.contains("cannot assign to this expression"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(1, 1, 1));

        let err = parse_err("a = b = 1\n");
        assert_eq!(err.message, "chained assignment is not supported yet");
        assert_eq!(err.span, Span::new(1, 7, 1));

        let err = parse_err("x = 1 2\n");
        assert_eq!(err.message, "expected newline after statement, found '2'");
        assert_eq!(err.span, Span::new(1, 7, 1));

        let err = parse_err("x = * 2\n");
        assert_eq!(err.message, "expected an expression, found '*'");
        assert_eq!(err.span, Span::new(1, 5, 1));

        let err = parse_err("return 1 2\n");
        assert_eq!(
            err.message,
            "expected newline after return statement, found '2'"
        );
        assert_eq!(err.span, Span::new(1, 10, 1));

        let err = parse_err("break extra\n");
        assert_eq!(
            err.message,
            "expected newline after break statement, found 'extra'"
        );
        assert_eq!(err.span, Span::new(1, 7, 5));
    }

    #[test]
    fn reports_call_and_parameter_errors() {
        let err = parse_err("f(1, add=2, 3)\n");
        assert_eq!(err.message, "positional argument follows keyword argument");
        assert_eq!(err.span, Span::new(1, 13, 1));

        let err = parse_err("f(x=1, x=2)\n");
        assert_eq!(err.message, "duplicate keyword argument 'x'");
        assert_eq!(err.span, Span::new(1, 8, 1));

        let err = parse_err("f(1 2)\n");
        assert_eq!(
            err.message,
            "expected ')' to close the argument list, found '2'"
        );
        assert_eq!(err.span, Span::new(1, 5, 1));

        let err = parse_err("f(1, 2, 3]\n");
        assert_eq!(
            err.message,
            "closing ']' does not match opening '(' on line 1"
        );
        assert_eq!(err.kind, ErrorKind::Lex);
        assert_eq!(err.span, Span::new(1, 10, 1));

        let err = parse_err("def f(a=1, b):\n    pass\n");
        assert_eq!(
            err.message,
            "parameter 'b' without a default follows a parameter with a default"
        );
        assert_eq!(err.span, Span::new(1, 12, 1));

        let err = parse_err("def f(a, a):\n    pass\n");
        assert_eq!(err.message, "duplicate parameter name 'a'");
        assert_eq!(err.span, Span::new(1, 10, 1));

        let err = parse_err("x = (1, 2)\n");
        assert!(
            err.message.contains("tuples are not supported yet"),
            "{}",
            err.message
        );
        assert_eq!(err.span, Span::new(1, 7, 1));
    }

    #[test]
    fn reports_unsupported_slice_steps_and_bad_comparisons() {
        let err = parse_err("x = a[1:2:3]\n");
        assert_eq!(err.message, "slice step is not supported yet");
        assert_eq!(err.span, Span::new(1, 10, 1));

        let err = parse_err("x = a[::2]\n");
        assert_eq!(err.message, "slice step is not supported yet");
        assert_eq!(err.span, Span::new(1, 8, 1));

        let err = parse_err("x = a not b\n");
        assert_eq!(
            err.message,
            "expected 'in' after 'not' in comparison, found 'b'"
        );
        assert_eq!(err.span, Span::new(1, 7, 3));
    }

    #[test]
    fn reports_fstring_syntax_errors_with_source_positions() {
        let err = parse_err("x = f\"{1 +}\"\n");
        assert_eq!(err.kind, ErrorKind::Syntax);
        assert_eq!(
            err.message,
            "in f-string expression: expected an expression, found end of line"
        );
        assert_eq!(err.span, Span::new(1, 11, 1));

        let err = parse_err("x = f\"{a b}\"\n");
        assert_eq!(err.message, "in f-string expression: unexpected 'b'");
        assert_eq!(err.span, Span::new(1, 10, 1));

        let err = parse_err("x = f\"{@}\"\n");
        assert_eq!(err.kind, ErrorKind::Lex);
        assert_eq!(
            err.message,
            "in f-string expression: unexpected character '@'"
        );
        assert_eq!(err.span, Span::new(1, 8, 1));
    }

    #[test]
    fn parses_nested_fstrings_and_keyword_args_mixed_lines() {
        let program = parse_ok(
            "def greet(name, punct=\"!\"):\n    return f\"hi {name.upper()}{punct}\"\nmsg = greet(\"luffy\", punct=f\"{1 + 2}\")\n",
        );
        assert_eq!(program.statements.len(), 2);
        match &program.statements[0].kind {
            StmtKind::Def { params, body, .. } => {
                assert_eq!(params.len(), 2);
                assert!(params[1].default.is_some());
                match &body[0].kind {
                    StmtKind::Return { value: Some(value) } => match &value.kind {
                        ExprKind::FString(parts) => {
                            assert_eq!(parts.len(), 3);
                            assert_eq!(parts[0], FStringPart::Literal("hi ".to_string()));
                            match &parts[1] {
                                FStringPart::Expr { expr, .. } => match &expr.kind {
                                    ExprKind::Call { callee, args } => {
                                        assert!(args.is_empty());
                                        assert!(matches!(callee.kind, ExprKind::Attr { .. }));
                                    }
                                    other => panic!("expected call, got {other:?}"),
                                },
                                other => panic!("expected f-string expression, got {other:?}"),
                            }
                            assert_eq!(
                                parts[2],
                                FStringPart::Expr {
                                    expr: Expr {
                                        kind: ExprKind::Ident("punct".to_string()),
                                        span: Span::new(2, 32, 5),
                                    },
                                    spec: None,
                                }
                            );
                        }
                        other => panic!("expected f-string, got {other:?}"),
                    },
                    other => panic!("expected return, got {other:?}"),
                }
            }
            other => panic!("expected def statement, got {other:?}"),
        }
        match &program.statements[1].kind {
            StmtKind::Assign { value, .. } => match &value.kind {
                ExprKind::Call { args, .. } => {
                    assert_eq!(args.len(), 2);
                    assert_eq!(args[1].name, Some("punct".to_string()));
                    match &args[1].value.kind {
                        ExprKind::FString(parts) => {
                            assert_eq!(parts.len(), 1);
                            match &parts[0] {
                                FStringPart::Expr { expr, .. } => match &expr.kind {
                                    ExprKind::Binary { op: BinOp::Add, .. } => {}
                                    other => panic!("expected addition, got {other:?}"),
                                },
                                other => panic!("expected f-string expression, got {other:?}"),
                            }
                        }
                        other => panic!("expected f-string, got {other:?}"),
                    }
                }
                other => panic!("expected call, got {other:?}"),
            },
            other => panic!("expected assignment, got {other:?}"),
        }
    }
}
