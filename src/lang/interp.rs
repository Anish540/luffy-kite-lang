use std::cell::RefCell;
use std::cmp::Ordering;
use std::io::Write;
use std::path::PathBuf;
use std::rc::Rc;

use crate::lang::ast::*;
use crate::lang::env::{self, Env};
use crate::lang::error::{LuffyError, Span};
use crate::lang::parser;
use crate::lang::value::{Function, FunctionParam, Value};
use crate::llm::{self, LlmConfig, LlmError, ModelHandle};
use crate::tensor::{FloatTensor, GradStore, IntTensor, TensorDevice, TensorError};

const MAX_RECURSION_DEPTH: usize = 100;
const MAX_RANGE_LEN: i64 = 10_000_000;
const MAX_REPEAT_LEN: usize = 100_000_000;

const BUILTIN_NAMES: &[&str] = &[
    "print",
    "len",
    "range",
    "str",
    "int",
    "float",
    "bool",
    "abs",
    "min",
    "max",
    "sum",
    "mean",
    "tensor",
    "int_tensor",
    "zeros",
    "ones",
    "matmul",
    "add",
    "softmax",
    "layer_norm",
    "embedding",
    "cross_entropy",
    "backward",
    "grad",
    "reshape",
    "shape",
    "tolist",
    "GPT",
    "tokens",
    "train",
    "sample",
];

/// Run Luffy source text from start to finish and return everything it printed.
pub fn run(source: &str) -> Result<String, LuffyError> {
    let program = parser::parse(source)?;
    crate::types::check_compile_time(&program).map_err(LuffyError::with_default_suggestion)?;
    let mut interpreter = Interpreter::new();
    interpreter
        .execute(&program)
        .map_err(LuffyError::with_default_suggestion)?;
    Ok(interpreter.output)
}

/// Executes a parsed Luffy program, collecting printed output as it goes.
pub struct Interpreter {
    globals: Rc<RefCell<Env>>,
    output: String,
    depth: usize,
    budget_ram: Option<u64>,
    budget_vram: Option<u64>,
}

impl Default for Interpreter {
    fn default() -> Self {
        Self::new()
    }
}

impl Interpreter {
    /// Create an interpreter with an empty global scope and no output yet.
    pub fn new() -> Self {
        Self {
            globals: Env::root(),
            output: String::new(),
            depth: 0,
            budget_ram: None,
            budget_vram: None,
        }
    }

    /// Everything printed so far.
    pub fn output(&self) -> &str {
        &self.output
    }

    /// Run every statement in `program`, stopping at the first error.
    pub fn execute(&mut self, program: &Program) -> Result<(), LuffyError> {
        let env = Rc::clone(&self.globals);
        match self.exec_block(&program.statements, &env)? {
            Flow::Normal => Ok(()),
            Flow::Break(span) => Err(LuffyError::runtime("'break' outside loop", span)),
            Flow::Continue(span) => Err(LuffyError::runtime("'continue' outside loop", span)),
            Flow::Return(_, span) => Err(LuffyError::runtime("'return' outside function", span)),
        }
    }

    fn exec_block(
        &mut self,
        statements: &[Stmt],
        env: &Rc<RefCell<Env>>,
    ) -> Result<Flow, LuffyError> {
        for statement in statements {
            let flow = self.exec_stmt(statement, env)?;
            if !matches!(flow, Flow::Normal) {
                return Ok(flow);
            }
        }
        Ok(Flow::Normal)
    }

    fn exec_stmt(&mut self, stmt: &Stmt, env: &Rc<RefCell<Env>>) -> Result<Flow, LuffyError> {
        match &stmt.kind {
            StmtKind::Expr(expr) => {
                self.eval(expr, env)?;
                Ok(Flow::Normal)
            }
            StmtKind::Assign { target, value } => {
                self.exec_assign(target, value, env)?;
                Ok(Flow::Normal)
            }
            StmtKind::AnnAssign { target, value, .. } => {
                let evaluated = self.eval(value, env)?;
                env::assign(env, target.clone(), evaluated);
                Ok(Flow::Normal)
            }
            StmtKind::AugAssign { target, op, value } => {
                self.exec_aug_assign(target, *op, value, env)?;
                Ok(Flow::Normal)
            }
            StmtKind::If {
                branches,
                else_body,
            } => self.exec_if(branches, else_body, env),
            StmtKind::While { condition, body } => self.exec_while(condition, body, env),
            StmtKind::For {
                target,
                iterable,
                body,
                ..
            } => self.exec_for(target, iterable, body, env),
            StmtKind::Def {
                name, params, body, ..
            } => {
                self.exec_def(name, params, body, env)?;
                Ok(Flow::Normal)
            }
            StmtKind::Return { value } => {
                let value = match value {
                    Some(expr) => self.eval(expr, env)?,
                    None => Value::None,
                };
                Ok(Flow::Return(value, stmt.span))
            }
            StmtKind::Break => Ok(Flow::Break(stmt.span)),
            StmtKind::Continue => Ok(Flow::Continue(stmt.span)),
            StmtKind::Pass => Ok(Flow::Normal),
            StmtKind::Budget {
                ram_bytes,
                vram_bytes,
            } => {
                if let Some(bytes) = ram_bytes {
                    self.budget_ram = Some(*bytes);
                }
                if let Some(bytes) = vram_bytes {
                    self.budget_vram = Some(*bytes);
                }
                Ok(Flow::Normal)
            }
        }
    }

    fn exec_assign(
        &mut self,
        target: &AssignTarget,
        value: &Expr,
        env: &Rc<RefCell<Env>>,
    ) -> Result<(), LuffyError> {
        let value = self.eval(value, env)?;
        self.assign_target(target, value, env)
    }

    fn exec_if(
        &mut self,
        branches: &[(Expr, Vec<Stmt>)],
        else_body: &[Stmt],
        env: &Rc<RefCell<Env>>,
    ) -> Result<Flow, LuffyError> {
        for (condition, body) in branches {
            if self.eval(condition, env)?.truthy() {
                return self.exec_block(body, env);
            }
        }
        self.exec_block(else_body, env)
    }

    fn exec_while(
        &mut self,
        condition: &Expr,
        body: &[Stmt],
        env: &Rc<RefCell<Env>>,
    ) -> Result<Flow, LuffyError> {
        while self.eval(condition, env)?.truthy() {
            match self.exec_block(body, env)? {
                Flow::Normal => {}
                Flow::Break(_) => break,
                Flow::Continue(_) => continue,
                flow @ Flow::Return(..) => return Ok(flow),
            }
        }
        Ok(Flow::Normal)
    }

    fn exec_for(
        &mut self,
        target: &str,
        iterable: &Expr,
        body: &[Stmt],
        env: &Rc<RefCell<Env>>,
    ) -> Result<Flow, LuffyError> {
        let value = self.eval(iterable, env)?;
        let items = iterable_items(&value, iterable.span)?;
        for item in items {
            env::assign(env, target.to_string(), item);
            match self.exec_block(body, env)? {
                Flow::Normal => {}
                Flow::Break(_) => break,
                Flow::Continue(_) => continue,
                flow @ Flow::Return(..) => return Ok(flow),
            }
        }
        Ok(Flow::Normal)
    }

    fn exec_def(
        &mut self,
        name: &str,
        params: &[Param],
        body: &[Stmt],
        env: &Rc<RefCell<Env>>,
    ) -> Result<(), LuffyError> {
        let mut evaluated = Vec::with_capacity(params.len());
        for param in params {
            let default = match &param.default {
                Some(expr) => Some(self.eval(expr, env)?),
                None => None,
            };
            evaluated.push(FunctionParam {
                name: param.name.clone(),
                default,
            });
        }
        let function = Function {
            name: name.to_string(),
            params: evaluated,
            body: body.to_vec(),
            closure: Rc::clone(env),
        };
        env::assign(env, name.to_string(), Value::Function(Rc::new(function)));
        Ok(())
    }

    fn assign_target(
        &mut self,
        target: &AssignTarget,
        value: Value,
        env: &Rc<RefCell<Env>>,
    ) -> Result<(), LuffyError> {
        match target {
            AssignTarget::Var { name, .. } => {
                env::assign(env, name.clone(), value);
                Ok(())
            }
            AssignTarget::Index {
                target,
                index,
                span,
            } => {
                let container = self.eval(target, env)?;
                let key = self.eval(index, env)?;
                let Value::List(items) = &container else {
                    return Err(LuffyError::runtime(
                        format!(
                            "'{}' object does not support item assignment",
                            container.type_name()
                        ),
                        *span,
                    ));
                };
                let position = list_index(items, &key, *span)?;
                items.borrow_mut()[position] = value;
                Ok(())
            }
        }
    }

    fn exec_aug_assign(
        &mut self,
        target: &AssignTarget,
        op: BinOp,
        value: &Expr,
        env: &Rc<RefCell<Env>>,
    ) -> Result<(), LuffyError> {
        let target_span = match target {
            AssignTarget::Var { span, .. } | AssignTarget::Index { span, .. } => *span,
        };
        let op_span = span_through(target_span, value.span);
        match target {
            AssignTarget::Var { name, .. } => {
                let old = env::lookup(env, name).ok_or_else(|| {
                    LuffyError::runtime(format!("name '{name}' is not defined"), target_span)
                })?;
                let rhs = self.eval(value, env)?;
                let new_value = binary_op(op, &old, &rhs, op_span)?;
                env::assign(env, name.clone(), new_value);
                Ok(())
            }
            AssignTarget::Index { target, index, .. } => {
                let container = self.eval(target, env)?;
                let key = self.eval(index, env)?;
                let Value::List(items) = &container else {
                    return Err(LuffyError::runtime(
                        format!(
                            "'{}' object does not support item assignment",
                            container.type_name()
                        ),
                        target_span,
                    ));
                };
                let position = list_index(items, &key, target_span)?;
                let old = items.borrow()[position].clone();
                let rhs = self.eval(value, env)?;
                let new_value = binary_op(op, &old, &rhs, op_span)?;
                if position >= items.borrow().len() {
                    return Err(LuffyError::runtime("list index out of range", target_span));
                }
                items.borrow_mut()[position] = new_value;
                Ok(())
            }
        }
    }

    fn eval(&mut self, expr: &Expr, env: &Rc<RefCell<Env>>) -> Result<Value, LuffyError> {
        match &expr.kind {
            ExprKind::Int(value) => Ok(Value::Int(*value)),
            ExprKind::Float(value) => Ok(Value::Float(*value)),
            ExprKind::Str(text) => Ok(Value::Str(text.clone())),
            ExprKind::Bool(value) => Ok(Value::Bool(*value)),
            ExprKind::None => Ok(Value::None),
            ExprKind::Auto => Ok(Value::Auto),
            ExprKind::FString(parts) => self.eval_fstring(parts, env),
            ExprKind::Ident(name) => lookup_name(env, name, expr.span),
            ExprKind::List(items) => self.eval_list(items, env),
            ExprKind::ListComp {
                element,
                target,
                iterable,
                condition,
                ..
            } => self.eval_list_comp(element, target, iterable, condition.as_deref(), env),
            ExprKind::Unary { operand, .. } => self.eval_negate(operand, env, expr.span),
            ExprKind::Binary { op, left, right } => {
                self.eval_binary(*op, left, right, env, expr.span)
            }
            ExprKind::BoolOp { op, left, right } => self.eval_bool_op(*op, left, right, env),
            ExprKind::Compare {
                left,
                ops,
                comparators,
            } => self.eval_compare(left, ops, comparators, env, expr.span),
            ExprKind::Not(operand) => self.eval_not(operand, env),
            ExprKind::Call { callee, args } => self.eval_call(callee, args, env, expr.span),
            ExprKind::Index { target, index } => self.eval_index(target, index, env, expr.span),
            ExprKind::Slice { target, start, end } => {
                self.eval_slice(target, start.as_deref(), end.as_deref(), env, expr.span)
            }
            ExprKind::Attr { name, .. } => Err(attribute_as_value(name, expr.span)),
            ExprKind::IfExpr {
                condition,
                then_expr,
                else_expr,
            } => self.eval_if_expr(condition, then_expr, else_expr, env),
        }
    }

    fn eval_list(&mut self, items: &[Expr], env: &Rc<RefCell<Env>>) -> Result<Value, LuffyError> {
        let mut values = Vec::with_capacity(items.len());
        for item in items {
            values.push(self.eval(item, env)?);
        }
        Ok(Value::list(values))
    }

    fn eval_list_comp(
        &mut self,
        element: &Expr,
        target: &str,
        iterable: &Expr,
        condition: Option<&Expr>,
        env: &Rc<RefCell<Env>>,
    ) -> Result<Value, LuffyError> {
        let value = self.eval(iterable, env)?;
        let items = iterable_items(&value, iterable.span)?;
        let scope = Env::child(env);
        let mut values = Vec::new();
        for item in items {
            env::assign(&scope, target.to_string(), item);
            if let Some(condition) = condition
                && !self.eval(condition, &scope)?.truthy()
            {
                continue;
            }
            values.push(self.eval(element, &scope)?);
        }
        Ok(Value::list(values))
    }

    fn eval_negate(
        &mut self,
        operand: &Expr,
        env: &Rc<RefCell<Env>>,
        span: Span,
    ) -> Result<Value, LuffyError> {
        match self.eval(operand, env)? {
            Value::Int(number) => number
                .checked_neg()
                .map(Value::Int)
                .ok_or_else(|| LuffyError::runtime("integer overflow", span)),
            Value::Float(number) => Ok(Value::Float(-number)),
            other => Err(LuffyError::runtime(
                format!("bad operand type for unary -: '{}'", other.type_name()),
                span,
            )),
        }
    }

    fn eval_binary(
        &mut self,
        op: BinOp,
        left: &Expr,
        right: &Expr,
        env: &Rc<RefCell<Env>>,
        span: Span,
    ) -> Result<Value, LuffyError> {
        let left = self.eval(left, env)?;
        let right = self.eval(right, env)?;
        binary_op(op, &left, &right, span)
    }

    fn eval_bool_op(
        &mut self,
        op: BoolOp,
        left: &Expr,
        right: &Expr,
        env: &Rc<RefCell<Env>>,
    ) -> Result<Value, LuffyError> {
        let left = self.eval(left, env)?;
        match op {
            BoolOp::And => {
                if left.truthy() {
                    self.eval(right, env)
                } else {
                    Ok(left)
                }
            }
            BoolOp::Or => {
                if left.truthy() {
                    Ok(left)
                } else {
                    self.eval(right, env)
                }
            }
        }
    }

    fn eval_compare(
        &mut self,
        left: &Expr,
        ops: &[CompareOp],
        comparators: &[Expr],
        env: &Rc<RefCell<Env>>,
        span: Span,
    ) -> Result<Value, LuffyError> {
        let mut left_value = self.eval(left, env)?;
        for (op, comparator) in ops.iter().zip(comparators) {
            let right_value = self.eval(comparator, env)?;
            if !compare(*op, &left_value, &right_value, span)? {
                return Ok(Value::Bool(false));
            }
            left_value = right_value;
        }
        Ok(Value::Bool(true))
    }

    fn eval_not(&mut self, operand: &Expr, env: &Rc<RefCell<Env>>) -> Result<Value, LuffyError> {
        let value = self.eval(operand, env)?;
        Ok(Value::Bool(!value.truthy()))
    }

    fn eval_index(
        &mut self,
        target: &Expr,
        index: &Expr,
        env: &Rc<RefCell<Env>>,
        span: Span,
    ) -> Result<Value, LuffyError> {
        let container = self.eval(target, env)?;
        let key = self.eval(index, env)?;
        index_value(&container, &key, span)
    }

    fn eval_slice(
        &mut self,
        target: &Expr,
        start: Option<&Expr>,
        end: Option<&Expr>,
        env: &Rc<RefCell<Env>>,
        span: Span,
    ) -> Result<Value, LuffyError> {
        let container = self.eval(target, env)?;
        let start = match start {
            Some(expr) => Some(self.eval(expr, env)?),
            None => None,
        };
        let end = match end {
            Some(expr) => Some(self.eval(expr, env)?),
            None => None,
        };
        slice_value(&container, start.as_ref(), end.as_ref(), span)
    }

    fn eval_if_expr(
        &mut self,
        condition: &Expr,
        then_expr: &Expr,
        else_expr: &Expr,
        env: &Rc<RefCell<Env>>,
    ) -> Result<Value, LuffyError> {
        if self.eval(condition, env)?.truthy() {
            self.eval(then_expr, env)
        } else {
            self.eval(else_expr, env)
        }
    }

    fn eval_fstring(
        &mut self,
        parts: &[FStringPart],
        env: &Rc<RefCell<Env>>,
    ) -> Result<Value, LuffyError> {
        let mut out = String::new();
        for part in parts {
            match part {
                FStringPart::Literal(text) => out.push_str(text),
                FStringPart::Expr { expr, spec } => {
                    let value = self.eval(expr, env)?;
                    match spec {
                        Some(spec) => out.push_str(&format_spec(&value, spec, expr.span)?),
                        None => out.push_str(&value.str()),
                    }
                }
            }
        }
        Ok(Value::Str(out))
    }

    fn eval_call(
        &mut self,
        callee: &Expr,
        args: &[Arg],
        env: &Rc<RefCell<Env>>,
        span: Span,
    ) -> Result<Value, LuffyError> {
        match &callee.kind {
            ExprKind::Ident(name) => self.call_identifier(name, args, env, span, callee.span),
            ExprKind::Attr { target, name } => {
                let receiver = self.eval(target, env)?;
                let args = self.eval_args(args, env)?;
                call_method(&receiver, name, args, span)
            }
            _ => {
                let value = self.eval(callee, env)?;
                let args = self.eval_args(args, env)?;
                self.call_value(&value, args, span)
            }
        }
    }

    fn call_identifier(
        &mut self,
        name: &str,
        args: &[Arg],
        env: &Rc<RefCell<Env>>,
        span: Span,
        callee_span: Span,
    ) -> Result<Value, LuffyError> {
        if let Some(value) = env::lookup(env, name) {
            let args = self.eval_args(args, env)?;
            self.call_value(&value, args, span)
        } else if is_builtin(name) {
            let args = self.eval_args(args, env)?;
            self.call_builtin(name, args, span)
        } else {
            Err(LuffyError::runtime(
                format!("name '{name}' is not defined"),
                callee_span,
            ))
        }
    }

    fn eval_args(
        &mut self,
        args: &[Arg],
        env: &Rc<RefCell<Env>>,
    ) -> Result<EvaluatedArgs, LuffyError> {
        let mut evaluated = EvaluatedArgs {
            positional: Vec::new(),
            keywords: Vec::new(),
        };
        for arg in args {
            let value = self.eval(&arg.value, env)?;
            match &arg.name {
                Some(name) => evaluated.keywords.push((name.clone(), value, arg.span)),
                None => evaluated.positional.push(value),
            }
        }
        Ok(evaluated)
    }

    fn call_value(
        &mut self,
        callee: &Value,
        args: EvaluatedArgs,
        span: Span,
    ) -> Result<Value, LuffyError> {
        match callee {
            Value::Function(function) => self.call_function(function, args, span),
            other => Err(LuffyError::runtime(
                format!("'{}' object is not callable", other.type_name()),
                span,
            )),
        }
    }

    fn call_function(
        &mut self,
        function: &Rc<Function>,
        args: EvaluatedArgs,
        span: Span,
    ) -> Result<Value, LuffyError> {
        if self.depth >= MAX_RECURSION_DEPTH {
            return Err(recursion_error(function, span));
        }
        let local = bind_arguments(function, args, span)?;
        self.depth += 1;
        let result = self.exec_block(&function.body, &local);
        self.depth -= 1;
        match result? {
            Flow::Normal => Ok(Value::None),
            Flow::Return(value, _) => Ok(value),
            Flow::Break(span) => Err(LuffyError::runtime("'break' outside loop", span)),
            Flow::Continue(span) => Err(LuffyError::runtime("'continue' outside loop", span)),
        }
    }

    fn call_builtin(
        &mut self,
        name: &str,
        args: EvaluatedArgs,
        span: Span,
    ) -> Result<Value, LuffyError> {
        if is_tensor_builtin(name) {
            return call_tensor_builtin(name, args, span);
        }
        if is_llm_builtin(name) {
            return self.call_llm_builtin(name, args, span);
        }
        let EvaluatedArgs {
            positional: args,
            keywords,
        } = args;
        if !keywords.is_empty() {
            return Err(LuffyError::runtime(
                format!("function '{name}' does not accept keyword arguments"),
                span,
            ));
        }
        match name {
            "print" => {
                let line = args.iter().map(Value::str).collect::<Vec<_>>().join(" ");
                self.output.push_str(&line);
                self.output.push('\n');
                Ok(Value::None)
            }
            "len" => {
                check_arg_count("function", name, args.len(), 1, 1, span)?;
                match &args[0] {
                    Value::Str(text) => Ok(Value::Int(text.chars().count() as i64)),
                    Value::List(items) => Ok(Value::Int(items.borrow().len() as i64)),
                    other => Err(LuffyError::runtime(
                        format!("object of type '{}' has no len()", other.type_name()),
                        span,
                    )),
                }
            }
            "range" => {
                check_arg_count("function", name, args.len(), 1, 3, span)?;
                let mut numbers = Vec::with_capacity(args.len());
                for arg in &args {
                    match arg {
                        Value::Int(value) => numbers.push(*value),
                        other => {
                            return Err(LuffyError::runtime(
                                format!(
                                    "range() arguments must be integers, not '{}'",
                                    other.type_name()
                                ),
                                span,
                            ));
                        }
                    }
                }
                let (start, stop, step) = match numbers.as_slice() {
                    [stop] => (0, *stop, 1),
                    [start, stop] => (*start, *stop, 1),
                    [start, stop, step] => (*start, *stop, *step),
                    _ => unreachable!("argument count was checked above"),
                };
                if step == 0 {
                    return Err(LuffyError::runtime("range() arg 3 must not be zero", span));
                }
                let count = range_len(start, stop, step);
                if count > i128::from(MAX_RANGE_LEN) {
                    return Err(LuffyError::runtime(
                        format!("range() is too large (more than {MAX_RANGE_LEN} items)"),
                        span,
                    ));
                }
                let mut items = Vec::with_capacity(count as usize);
                let mut value = start;
                for _ in 0..count {
                    items.push(Value::Int(value));
                    value = value.saturating_add(step);
                }
                Ok(Value::list(items))
            }
            "str" => {
                check_arg_count("function", name, args.len(), 1, 1, span)?;
                Ok(Value::Str(args[0].str()))
            }
            "int" => {
                check_arg_count("function", name, args.len(), 1, 1, span)?;
                match &args[0] {
                    Value::Int(value) => Ok(Value::Int(*value)),
                    Value::Bool(value) => Ok(Value::Int(i64::from(*value))),
                    Value::Float(value) => float_to_int(*value, span),
                    Value::Str(text) => {
                        let trimmed = text.trim();
                        trimmed.parse::<i64>().map(Value::Int).map_err(|_| {
                            LuffyError::runtime(
                                format!("invalid literal for int() with base 10: '{trimmed}'"),
                                span,
                            )
                        })
                    }
                    other => Err(LuffyError::runtime(
                        format!(
                            "int() argument must be a string or a number, not '{}'",
                            other.type_name()
                        ),
                        span,
                    )),
                }
            }
            "float" => {
                check_arg_count("function", name, args.len(), 1, 1, span)?;
                match &args[0] {
                    Value::Float(value) => Ok(Value::Float(*value)),
                    Value::Int(value) => Ok(Value::Float(*value as f64)),
                    Value::Bool(value) => Ok(Value::Float(if *value { 1.0 } else { 0.0 })),
                    Value::Str(text) => {
                        let trimmed = text.trim();
                        trimmed.parse::<f64>().map(Value::Float).map_err(|_| {
                            LuffyError::runtime(
                                format!("could not convert string to float: '{trimmed}'"),
                                span,
                            )
                        })
                    }
                    other => Err(LuffyError::runtime(
                        format!(
                            "float() argument must be a string or a number, not '{}'",
                            other.type_name()
                        ),
                        span,
                    )),
                }
            }
            "bool" => {
                check_arg_count("function", name, args.len(), 1, 1, span)?;
                Ok(Value::Bool(args[0].truthy()))
            }
            "abs" => {
                check_arg_count("function", name, args.len(), 1, 1, span)?;
                match &args[0] {
                    Value::Int(value) => value
                        .checked_abs()
                        .map(Value::Int)
                        .ok_or_else(|| LuffyError::runtime("integer overflow", span)),
                    Value::Float(value) => Ok(Value::Float(value.abs())),
                    other => Err(LuffyError::runtime(
                        format!("bad operand type for abs(): '{}'", other.type_name()),
                        span,
                    )),
                }
            }
            "min" | "max" => {
                if args.is_empty() {
                    return Err(LuffyError::runtime(
                        format!("function '{name}' expects at least 1 argument, got 0"),
                        span,
                    ));
                }
                let candidates = if args.len() == 1 {
                    iterable_items(&args[0], span)?
                } else {
                    args
                };
                let mut iter = candidates.into_iter();
                let mut best = iter.next().ok_or_else(|| {
                    LuffyError::runtime(format!("{name}() argument is an empty sequence"), span)
                })?;
                let op = if name == "min" {
                    CompareOp::Lt
                } else {
                    CompareOp::Gt
                };
                for candidate in iter {
                    if compare(op, &candidate, &best, span)? {
                        best = candidate;
                    }
                }
                Ok(best)
            }
            "sum" => {
                check_arg_count("function", name, args.len(), 1, 2, span)?;
                if let Value::FloatTensor(t) = &args[0] {
                    if args.len() != 1 {
                        return Err(LuffyError::runtime(
                            "sum() on a FloatTensor takes only 1 argument",
                            span,
                        ));
                    }
                    return Ok(Value::FloatTensor(Rc::new(t.sum())));
                }
                let items = iterable_items(&args[0], span)?;
                let mut total = if args.len() == 2 {
                    args[1].clone()
                } else {
                    Value::Int(0)
                };
                for item in items {
                    total = binary_op(BinOp::Add, &total, &item, span)?;
                }
                Ok(total)
            }
            _ => Err(LuffyError::runtime(
                format!("name '{name}' is not defined"),
                span,
            )),
        }
    }

    fn call_llm_builtin(
        &mut self,
        name: &str,
        args: EvaluatedArgs,
        span: Span,
    ) -> Result<Value, LuffyError> {
        match name {
            "GPT" => {
                let slots = resolve_named_args(
                    args,
                    &["vocab", "context", "dim", "layers", "heads", "seed"],
                    name,
                    span,
                )?;
                let vocab = llm_int_arg(&slots[0], "GPT() vocab", 256, span)?;
                let context = llm_int_arg(&slots[1], "GPT() context", 256, span)?;
                let dim = llm_int_arg(&slots[2], "GPT() dim", 384, span)?;
                let layers = llm_int_arg(&slots[3], "GPT() layers", 6, span)?;
                let heads = match &slots[4] {
                    None => None,
                    Some(_) => Some(llm_int_arg(&slots[4], "GPT() heads", 1, span)?),
                };
                let seed = llm_int_arg(&slots[5], "GPT() seed", 1337, span)? as u64;
                let config = LlmConfig::new(vocab, context, dim, layers, heads)
                    .map_err(|err| llm_to_luffy_error(err, span))?;
                Ok(Value::Model(Rc::new(RefCell::new(ModelHandle::new(
                    config, seed,
                )))))
            }
            "tokens" => {
                let slots = resolve_named_args(args, &["path", "context"], name, span)?;
                let path = llm_str_arg(&slots[0], "tokens() path", None, span)?;
                let context = llm_int_arg(&slots[1], "tokens() context", 256, span)?;
                let data = llm::TokenData::open(std::path::Path::new(&path), context)
                    .map_err(|err| llm_to_luffy_error(err, span))?;
                Ok(Value::Tokens(Rc::new(data)))
            }
            "train" => {
                let slots = resolve_named_args(
                    args,
                    &[
                        "model",
                        "data",
                        "steps",
                        "batch",
                        "lr",
                        "checkpoint",
                        "checkpoint_dir",
                        "seed",
                        "log_every",
                        "effective",
                    ],
                    name,
                    span,
                )?;
                let model_value = slots[0].as_ref().ok_or_else(|| {
                    LuffyError::runtime("train() requires a model and data", span)
                })?;
                let Value::Model(model) = model_value else {
                    return Err(LuffyError::runtime(
                        format!(
                            "train() first argument must be a model, got '{}'",
                            model_value.type_name()
                        ),
                        span,
                    ));
                };
                let model = Rc::clone(model);
                let data_value = slots[1].as_ref().ok_or_else(|| {
                    LuffyError::runtime("train() requires a model and data", span)
                })?;
                let Value::Tokens(data) = data_value else {
                    return Err(LuffyError::runtime(
                        format!(
                            "train() second argument must be tokens(...), got '{}'",
                            data_value.type_name()
                        ),
                        span,
                    ));
                };
                let checkpoint_every = llm_int_arg(&slots[5], "train() checkpoint", 500, span)?;
                let dir = llm_str_arg(
                    &slots[6],
                    "train() checkpoint_dir",
                    Some("checkpoints"),
                    span,
                )?;
                let auto_batch = matches!(slots[3], Some(Value::Auto));
                let batch_size = if auto_batch {
                    1
                } else {
                    llm_int_arg(&slots[3], "train() batch", 8, span)?
                };
                let effective_batch = match &slots[9] {
                    None => None,
                    Some(Value::Int(_)) => {
                        Some(llm_int_arg(&slots[9], "train() effective", 8, span)?)
                    }
                    Some(other) => {
                        return Err(LuffyError::runtime(
                            format!(
                                "train() effective must be a positive integer, got '{}'",
                                other.type_name()
                            ),
                            span,
                        ));
                    }
                };
                let options = llm::TrainOptions {
                    steps: llm_int_arg(&slots[2], "train() steps", 1000, span)?,
                    batch_size,
                    learning_rate: llm_float_arg(&slots[4], "train() lr", 3e-4, span)?,
                    checkpoint_every,
                    checkpoint_dir: if checkpoint_every == 0 {
                        None
                    } else {
                        Some(PathBuf::from(dir))
                    },
                    seed: llm_int_arg(&slots[7], "train() seed", 1337, span)? as u64,
                    log_every: llm_int_arg(&slots[8], "train() log_every", 10, span)?,
                    auto_batch,
                    effective_batch,
                    budget_ram: self.budget_ram,
                    budget_vram: self.budget_vram,
                    ..llm::TrainOptions::default()
                };
                let mut model_ref = model.borrow_mut();
                let mut log = |line: &str| {
                    println!("{line}");
                    let _ = std::io::stdout().flush();
                };
                llm::train(&mut model_ref, data, &options, &mut log)
                    .map_err(|err| llm_to_luffy_error(err, span))?;
                Ok(Value::None)
            }
            "sample" => {
                let slots = resolve_named_args(
                    args,
                    &["model", "prompt", "length", "temperature", "seed"],
                    name,
                    span,
                )?;
                let model_value = slots[0]
                    .as_ref()
                    .ok_or_else(|| LuffyError::runtime("sample() requires a model", span))?;
                let Value::Model(model) = model_value else {
                    return Err(LuffyError::runtime(
                        format!(
                            "sample() first argument must be a model, got '{}'",
                            model_value.type_name()
                        ),
                        span,
                    ));
                };
                let model = Rc::clone(model);
                let prompt = llm_str_arg(&slots[1], "sample() prompt", Some(""), span)?;
                let length = llm_int_arg(&slots[2], "sample() length", 100, span)?;
                let temperature = llm_float_arg(&slots[3], "sample() temperature", 0.8, span)?;
                let seed = llm_int_arg(&slots[4], "sample() seed", 1337, span)? as u64;
                let model_ref = model.borrow();
                let text = llm::sample_text(
                    &model_ref.inner,
                    &model_ref.config,
                    &prompt,
                    length,
                    temperature,
                    seed,
                )
                .map_err(|err| llm_to_luffy_error(err, span))?;
                Ok(Value::Str(text))
            }
            _ => unreachable!("is_llm_builtin only accepts known LLM built-ins"),
        }
    }
}

fn is_llm_builtin(name: &str) -> bool {
    matches!(name, "GPT" | "tokens" | "train" | "sample")
}

fn llm_to_luffy_error(err: LlmError, span: Span) -> LuffyError {
    LuffyError::runtime(err.message, span).with_suggestion(err.fix)
}

fn llm_int_arg(
    slot: &Option<Value>,
    what: &str,
    default: usize,
    span: Span,
) -> Result<usize, LuffyError> {
    match slot {
        None => Ok(default),
        Some(Value::Int(n)) if *n >= 0 => usize::try_from(*n)
            .map_err(|_| LuffyError::runtime(format!("{what} is too large"), span)),
        Some(other) => Err(LuffyError::runtime(
            format!(
                "{what} must be a non-negative integer, got '{}'",
                other.type_name()
            ),
            span,
        )),
    }
}

fn llm_float_arg(
    slot: &Option<Value>,
    what: &str,
    default: f64,
    span: Span,
) -> Result<f64, LuffyError> {
    match slot {
        None => Ok(default),
        Some(value) => numeric(value).ok_or_else(|| {
            LuffyError::runtime(
                format!("{what} must be a number, got '{}'", value.type_name()),
                span,
            )
        }),
    }
}

fn llm_str_arg(
    slot: &Option<Value>,
    what: &str,
    default: Option<&str>,
    span: Span,
) -> Result<String, LuffyError> {
    match slot {
        Some(Value::Str(text)) => Ok(text.clone()),
        None => default
            .map(str::to_string)
            .ok_or_else(|| LuffyError::runtime(format!("{what} requires a string"), span)),
        Some(other) => Err(LuffyError::runtime(
            format!("{what} must be a string, got '{}'", other.type_name()),
            span,
        )),
    }
}

enum Flow {
    Normal,
    Break(Span),
    Continue(Span),
    Return(Value, Span),
}

struct EvaluatedArgs {
    positional: Vec<Value>,
    keywords: Vec<(String, Value, Span)>,
}

fn is_builtin(name: &str) -> bool {
    BUILTIN_NAMES.contains(&name)
}

fn lookup_name(env: &Rc<RefCell<Env>>, name: &str, span: Span) -> Result<Value, LuffyError> {
    env::lookup(env, name)
        .ok_or_else(|| LuffyError::runtime(format!("name '{name}' is not defined"), span))
}

fn attribute_as_value(name: &str, span: Span) -> LuffyError {
    LuffyError::runtime(
        format!("attribute '{name}' can only be used in a method call like value.{name}(...)"),
        span,
    )
}

fn recursion_error(function: &Function, span: Span) -> LuffyError {
    LuffyError::runtime(
        format!(
            "maximum recursion depth ({MAX_RECURSION_DEPTH}) exceeded while calling '{}'",
            function.name
        ),
        span,
    )
}

fn bind_arguments(
    function: &Function,
    args: EvaluatedArgs,
    span: Span,
) -> Result<Rc<RefCell<Env>>, LuffyError> {
    let local = Env::child(&function.closure);
    let EvaluatedArgs {
        positional,
        keywords,
    } = args;
    let given = positional.len();
    if given > function.params.len() {
        let expected = function.params.len();
        return Err(LuffyError::runtime(
            format!(
                "function '{}' takes {expected} positional {} but {given} {} given",
                function.name,
                argument_word(expected),
                if given == 1 { "was" } else { "were" },
            ),
            span,
        ));
    }
    let mut bound = vec![false; function.params.len()];
    for (index, value) in positional.into_iter().enumerate() {
        bound[index] = true;
        env::assign(&local, function.params[index].name.clone(), value);
    }
    for (name, value, arg_span) in keywords {
        let Some(index) = function.params.iter().position(|param| param.name == name) else {
            return Err(LuffyError::runtime(
                format!(
                    "function '{}' got an unexpected keyword argument '{name}'",
                    function.name
                ),
                arg_span,
            ));
        };
        if bound[index] {
            return Err(LuffyError::runtime(
                format!(
                    "function '{}' got multiple values for argument '{name}'",
                    function.name
                ),
                arg_span,
            ));
        }
        bound[index] = true;
        env::assign(&local, name, value);
    }
    let mut missing = Vec::new();
    for (index, param) in function.params.iter().enumerate() {
        if bound[index] {
            continue;
        }
        match &param.default {
            Some(default) => env::assign(&local, param.name.clone(), default.clone()),
            None => missing.push(param.name.clone()),
        }
    }
    if !missing.is_empty() {
        let names = missing
            .iter()
            .map(|name| format!("'{name}'"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(LuffyError::runtime(
            format!(
                "function '{}' missing required {} {names}",
                function.name,
                argument_word(missing.len()),
            ),
            span,
        ));
    }
    Ok(local)
}

fn argument_word(count: usize) -> &'static str {
    if count == 1 { "argument" } else { "arguments" }
}

fn check_arg_count(
    kind: &str,
    name: &str,
    got: usize,
    min: usize,
    max: usize,
    span: Span,
) -> Result<(), LuffyError> {
    if (min..=max).contains(&got) {
        return Ok(());
    }
    let message = if min == max {
        format!(
            "{kind} '{name}' expects {min} {}, got {got}",
            argument_word(min)
        )
    } else {
        format!("{kind} '{name}' expects between {min} and {max} arguments, got {got}")
    };
    Err(LuffyError::runtime(message, span))
}

fn span_through(start: Span, end: Span) -> Span {
    if start.line == end.line {
        let end_column = end.column.saturating_add(end.len);
        Span::new(
            start.line,
            start.column,
            end_column.saturating_sub(start.column).max(1),
        )
    } else {
        start
    }
}

fn unsupported(op: &str, left: &Value, right: &Value, span: Span) -> Result<Value, LuffyError> {
    Err(LuffyError::runtime(
        format!(
            "unsupported operand types for {op}: '{}' and '{}'",
            left.type_name(),
            right.type_name()
        ),
        span,
    ))
}

fn checked(result: Option<i64>, span: Span) -> Result<Value, LuffyError> {
    result
        .map(Value::Int)
        .ok_or_else(|| LuffyError::runtime("integer overflow", span))
}

fn numeric(value: &Value) -> Option<f64> {
    match value {
        Value::Int(number) => Some(*number as f64),
        Value::Float(number) => Some(*number),
        _ => None,
    }
}

fn binary_op(op: BinOp, left: &Value, right: &Value, span: Span) -> Result<Value, LuffyError> {
    match op {
        BinOp::Add => match (left, right) {
            (Value::Int(a), Value::Int(b)) => checked(a.checked_add(*b), span),
            (Value::Int(a), Value::Float(b)) => Ok(Value::Float(*a as f64 + b)),
            (Value::Float(a), Value::Int(b)) => Ok(Value::Float(a + *b as f64)),
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a + b)),
            (Value::Str(a), Value::Str(b)) => Ok(Value::Str(format!("{a}{b}"))),
            (Value::List(a), Value::List(b)) => {
                let mut items = a.borrow().clone();
                items.extend(b.borrow().iter().cloned());
                Ok(Value::list(items))
            }
            (Value::FloatTensor(a), Value::FloatTensor(b)) => {
                let out = a.add(b).map_err(|err| tensor_to_luffy_error(err, span))?;
                Ok(Value::FloatTensor(Rc::new(out)))
            }
            _ => unsupported("+", left, right, span),
        },
        BinOp::Sub => match (left, right) {
            (Value::Int(a), Value::Int(b)) => checked(a.checked_sub(*b), span),
            (Value::Int(a), Value::Float(b)) => Ok(Value::Float(*a as f64 - b)),
            (Value::Float(a), Value::Int(b)) => Ok(Value::Float(a - *b as f64)),
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a - b)),
            _ => unsupported("-", left, right, span),
        },
        BinOp::Mul => match (left, right) {
            (Value::Int(a), Value::Int(b)) => checked(a.checked_mul(*b), span),
            (Value::Int(a), Value::Float(b)) => Ok(Value::Float(*a as f64 * b)),
            (Value::Float(a), Value::Int(b)) => Ok(Value::Float(a * *b as f64)),
            (Value::Float(a), Value::Float(b)) => Ok(Value::Float(a * b)),
            (Value::Str(text), Value::Int(count)) => repeat_str(text, *count, span),
            (Value::Int(count), Value::Str(text)) => repeat_str(text, *count, span),
            (Value::List(items), Value::Int(count)) => repeat_list(items, *count, span),
            (Value::Int(count), Value::List(items)) => repeat_list(items, *count, span),
            _ => unsupported("*", left, right, span),
        },
        BinOp::Div => match (numeric(left), numeric(right)) {
            (Some(a), Some(b)) => {
                if b == 0.0 {
                    return Err(LuffyError::runtime("division by zero", span));
                }
                Ok(Value::Float(a / b))
            }
            _ => unsupported("/", left, right, span),
        },
        BinOp::FloorDiv => match (left, right) {
            (Value::Int(a), Value::Int(b)) => {
                if *b == 0 {
                    return Err(LuffyError::runtime("division by zero", span));
                }
                let (Some(mut quotient), Some(remainder)) = (a.checked_div(*b), a.checked_rem(*b))
                else {
                    return Err(LuffyError::runtime("integer overflow", span));
                };
                if remainder != 0 && (remainder < 0) != (*b < 0) {
                    quotient = quotient
                        .checked_sub(1)
                        .ok_or_else(|| LuffyError::runtime("integer overflow", span))?;
                }
                Ok(Value::Int(quotient))
            }
            _ => match (numeric(left), numeric(right)) {
                (Some(a), Some(b)) => {
                    if b == 0.0 {
                        return Err(LuffyError::runtime("division by zero", span));
                    }
                    Ok(Value::Float((a / b).floor()))
                }
                _ => unsupported("//", left, right, span),
            },
        },
        BinOp::Mod => match (left, right) {
            (Value::Int(a), Value::Int(b)) => {
                if *b == 0 {
                    return Err(LuffyError::runtime("division by zero", span));
                }
                let mut remainder = a
                    .checked_rem(*b)
                    .ok_or_else(|| LuffyError::runtime("integer overflow", span))?;
                if remainder != 0 && (remainder < 0) != (*b < 0) {
                    remainder = remainder
                        .checked_add(*b)
                        .ok_or_else(|| LuffyError::runtime("integer overflow", span))?;
                }
                Ok(Value::Int(remainder))
            }
            _ => match (numeric(left), numeric(right)) {
                (Some(a), Some(b)) => {
                    if b == 0.0 {
                        return Err(LuffyError::runtime("division by zero", span));
                    }
                    let mut remainder = a % b;
                    if remainder != 0.0 && (remainder < 0.0) != (b < 0.0) {
                        remainder += b;
                    }
                    Ok(Value::Float(remainder))
                }
                _ => unsupported("%", left, right, span),
            },
        },
        BinOp::Pow => match (left, right) {
            (Value::Int(base), Value::Int(exponent)) => int_pow(*base, *exponent, span),
            _ => match (numeric(left), numeric(right)) {
                (Some(base), Some(exponent)) => float_pow(base, exponent, span),
                _ => unsupported("**", left, right, span),
            },
        },
    }
}

fn repeat_str(text: &str, count: i64, span: Span) -> Result<Value, LuffyError> {
    if count <= 0 || text.is_empty() {
        return Ok(Value::Str(String::new()));
    }
    let total = text.chars().count().saturating_mul(count as usize);
    if total > MAX_REPEAT_LEN {
        return Err(LuffyError::runtime("repeated sequence is too large", span));
    }
    Ok(Value::Str(text.repeat(count as usize)))
}

fn repeat_list(
    items: &Rc<RefCell<Vec<Value>>>,
    count: i64,
    span: Span,
) -> Result<Value, LuffyError> {
    let borrowed = items.borrow();
    if count <= 0 || borrowed.is_empty() {
        return Ok(Value::list(Vec::new()));
    }
    let total = borrowed.len().saturating_mul(count as usize);
    if total > MAX_REPEAT_LEN {
        return Err(LuffyError::runtime("repeated sequence is too large", span));
    }
    let mut out = Vec::with_capacity(total);
    for _ in 0..count {
        out.extend(borrowed.iter().cloned());
    }
    Ok(Value::list(out))
}

fn int_pow(base: i64, exponent: i64, span: Span) -> Result<Value, LuffyError> {
    if exponent < 0 {
        if base == 0 {
            return Err(LuffyError::runtime(
                "zero cannot be raised to a negative power",
                span,
            ));
        }
        return Ok(Value::Float((base as f64).powf(exponent as f64)));
    }
    if let Ok(exponent) = u32::try_from(exponent) {
        return match base.checked_pow(exponent) {
            Some(value) => Ok(Value::Int(value)),
            None => Err(LuffyError::runtime("integer overflow", span)),
        };
    }
    match base {
        0 => Ok(Value::Int(0)),
        1 => Ok(Value::Int(1)),
        -1 => Ok(Value::Int(if exponent % 2 == 0 { 1 } else { -1 })),
        _ => Err(LuffyError::runtime("integer overflow", span)),
    }
}

fn float_pow(base: f64, exponent: f64, span: Span) -> Result<Value, LuffyError> {
    if base == 0.0 && exponent < 0.0 {
        return Err(LuffyError::runtime(
            "zero cannot be raised to a negative power",
            span,
        ));
    }
    Ok(Value::Float(base.powf(exponent)))
}

fn float_to_int(value: f64, span: Span) -> Result<Value, LuffyError> {
    if value.is_nan() {
        return Err(LuffyError::runtime(
            "cannot convert float NaN to integer",
            span,
        ));
    }
    if value.is_infinite() {
        return Err(LuffyError::runtime(
            "cannot convert float infinity to integer",
            span,
        ));
    }
    let truncated = value.trunc();
    if truncated < i64::MIN as f64 || truncated >= i64::MAX as f64 {
        return Err(LuffyError::runtime("integer overflow", span));
    }
    Ok(Value::Int(truncated as i64))
}

fn range_len(start: i64, stop: i64, step: i64) -> i128 {
    let start = i128::from(start);
    let stop = i128::from(stop);
    let step = i128::from(step);
    if step > 0 {
        if start >= stop {
            0
        } else {
            (stop - start - 1) / step + 1
        }
    } else if start <= stop {
        0
    } else {
        (start - stop - 1) / (-step) + 1
    }
}

fn compare(op: CompareOp, left: &Value, right: &Value, span: Span) -> Result<bool, LuffyError> {
    match op {
        CompareOp::Eq => Ok(left.equals(right)),
        CompareOp::NotEq => Ok(!left.equals(right)),
        CompareOp::In => contains(right, left, span),
        CompareOp::NotIn => Ok(!contains(right, left, span)?),
        CompareOp::Lt => Ok(order(left, right, "<", span)?.is_some_and(|o| o.is_lt())),
        CompareOp::LtEq => Ok(order(left, right, "<=", span)?.is_some_and(|o| o.is_le())),
        CompareOp::Gt => Ok(order(left, right, ">", span)?.is_some_and(|o| o.is_gt())),
        CompareOp::GtEq => Ok(order(left, right, ">=", span)?.is_some_and(|o| o.is_ge())),
    }
}

fn order(
    left: &Value,
    right: &Value,
    symbol: &str,
    span: Span,
) -> Result<Option<Ordering>, LuffyError> {
    match (left, right) {
        (Value::Int(a), Value::Int(b)) => Ok(Some(a.cmp(b))),
        (Value::Float(a), Value::Float(b)) => Ok(a.partial_cmp(b)),
        (Value::Int(a), Value::Float(b)) => Ok((*a as f64).partial_cmp(b)),
        (Value::Float(a), Value::Int(b)) => Ok(a.partial_cmp(&(*b as f64))),
        (Value::Str(a), Value::Str(b)) => Ok(Some(a.cmp(b))),
        _ => Err(LuffyError::runtime(
            format!(
                "'{symbol}' not supported between instances of '{}' and '{}'",
                left.type_name(),
                right.type_name()
            ),
            span,
        )),
    }
}

fn contains(container: &Value, item: &Value, span: Span) -> Result<bool, LuffyError> {
    match container {
        Value::List(items) => Ok(items.borrow().iter().any(|element| element.equals(item))),
        Value::Str(text) => match item {
            Value::Str(needle) => Ok(text.contains(needle.as_str())),
            other => Err(LuffyError::runtime(
                format!(
                    "'in <string>' requires string as left operand, not {}",
                    other.type_name()
                ),
                span,
            )),
        },
        other => Err(LuffyError::runtime(
            format!("argument of type '{}' is not iterable", other.type_name()),
            span,
        )),
    }
}

fn iterable_items(value: &Value, span: Span) -> Result<Vec<Value>, LuffyError> {
    match value {
        Value::List(items) => Ok(items.borrow().clone()),
        Value::Str(text) => Ok(text
            .chars()
            .map(|character| Value::Str(character.to_string()))
            .collect()),
        other => Err(LuffyError::runtime(
            format!("'{}' object is not iterable", other.type_name()),
            span,
        )),
    }
}

fn resolve_index(index: i64, len: usize) -> Option<usize> {
    let len = len as i64;
    let index = if index < 0 {
        index.saturating_add(len)
    } else {
        index
    };
    if index < 0 || index >= len {
        None
    } else {
        Some(index as usize)
    }
}

fn list_index(
    items: &Rc<RefCell<Vec<Value>>>,
    key: &Value,
    span: Span,
) -> Result<usize, LuffyError> {
    match key {
        Value::Int(index) => {
            let len = items.borrow().len();
            resolve_index(*index, len)
                .ok_or_else(|| LuffyError::runtime("list index out of range", span))
        }
        other => Err(LuffyError::runtime(
            format!("list indices must be integers, not '{}'", other.type_name()),
            span,
        )),
    }
}

fn string_index(text: &str, key: &Value, span: Span) -> Result<char, LuffyError> {
    match key {
        Value::Int(index) => {
            let chars: Vec<char> = text.chars().collect();
            let position = resolve_index(*index, chars.len())
                .ok_or_else(|| LuffyError::runtime("string index out of range", span))?;
            Ok(chars[position])
        }
        other => Err(LuffyError::runtime(
            format!(
                "string indices must be integers, not '{}'",
                other.type_name()
            ),
            span,
        )),
    }
}

fn index_value(container: &Value, key: &Value, span: Span) -> Result<Value, LuffyError> {
    match container {
        Value::List(items) => {
            let position = list_index(items, key, span)?;
            Ok(items.borrow()[position].clone())
        }
        Value::Str(text) => string_index(text, key, span).map(|c| Value::Str(c.to_string())),
        other => Err(LuffyError::runtime(
            format!("'{}' object is not subscriptable", other.type_name()),
            span,
        )),
    }
}

fn slice_bound(
    value: Option<&Value>,
    default: i64,
    len: i64,
    span: Span,
) -> Result<i64, LuffyError> {
    match value {
        None => Ok(default),
        Some(Value::Int(index)) => {
            let index = if *index < 0 {
                index.saturating_add(len)
            } else {
                *index
            };
            Ok(index.clamp(0, len))
        }
        Some(other) => Err(LuffyError::runtime(
            format!(
                "slice indices must be integers, not '{}'",
                other.type_name()
            ),
            span,
        )),
    }
}

fn slice_value(
    container: &Value,
    start: Option<&Value>,
    end: Option<&Value>,
    span: Span,
) -> Result<Value, LuffyError> {
    match container {
        Value::List(items) => {
            let items = items.borrow();
            let len = items.len() as i64;
            let from = slice_bound(start, 0, len, span)?;
            let to = slice_bound(end, len, len, span)?.max(from);
            Ok(Value::list(items[from as usize..to as usize].to_vec()))
        }
        Value::Str(text) => {
            let chars: Vec<char> = text.chars().collect();
            let len = chars.len() as i64;
            let from = slice_bound(start, 0, len, span)?;
            let to = slice_bound(end, len, len, span)?.max(from);
            Ok(Value::Str(
                chars[from as usize..to as usize].iter().collect(),
            ))
        }
        other => Err(LuffyError::runtime(
            format!("'{}' object is not subscriptable", other.type_name()),
            span,
        )),
    }
}

fn call_method(
    receiver: &Value,
    name: &str,
    args: EvaluatedArgs,
    span: Span,
) -> Result<Value, LuffyError> {
    let EvaluatedArgs {
        positional: args,
        keywords,
    } = args;
    if !keywords.is_empty() {
        return Err(LuffyError::runtime(
            format!("method '{name}' does not accept keyword arguments"),
            span,
        ));
    }
    match receiver {
        Value::List(items) => call_list_method(items, name, &args, span),
        Value::Str(text) => call_str_method(text, name, &args, span),
        Value::FloatTensor(t) => call_float_tensor_method(t, name, &args, span),
        Value::IntTensor(t) => call_int_tensor_method(t, name, &args, span),
        Value::GradStore(g) => call_grad_store_method(g, name, &args, span),
        other => Err(LuffyError::runtime(
            format!("'{}' object has no attribute '{name}'", other.type_name()),
            span,
        )),
    }
}

fn is_tensor_builtin(name: &str) -> bool {
    matches!(
        name,
        "mean"
            | "tensor"
            | "int_tensor"
            | "zeros"
            | "ones"
            | "matmul"
            | "add"
            | "softmax"
            | "layer_norm"
            | "embedding"
            | "cross_entropy"
            | "backward"
            | "grad"
            | "reshape"
            | "shape"
            | "tolist"
    )
}

fn tensor_to_luffy_error(err: TensorError, span: Span) -> LuffyError {
    LuffyError::runtime(err.message, span).with_suggestion(err.fix)
}

fn expect_float_tensor(value: &Value, op: &str, span: Span) -> Result<Rc<FloatTensor>, LuffyError> {
    match value {
        Value::FloatTensor(t) => Ok(Rc::clone(t)),
        other => Err(LuffyError::runtime(
            format!("{op} expects a FloatTensor, got '{}'", other.type_name()),
            span,
        )),
    }
}

fn expect_int_tensor(value: &Value, op: &str, span: Span) -> Result<Rc<IntTensor>, LuffyError> {
    match value {
        Value::IntTensor(t) => Ok(Rc::clone(t)),
        other => Err(LuffyError::runtime(
            format!("{op} expects an IntTensor, got '{}'", other.type_name()),
            span,
        )),
    }
}

fn expect_grad_store(value: &Value, op: &str, span: Span) -> Result<Rc<GradStore>, LuffyError> {
    match value {
        Value::GradStore(g) => Ok(Rc::clone(g)),
        other => Err(LuffyError::runtime(
            format!("{op} expects a GradStore, got '{}'", other.type_name()),
            span,
        )),
    }
}

fn resolve_named_args(
    args: EvaluatedArgs,
    param_names: &[&str],
    op: &str,
    span: Span,
) -> Result<Vec<Option<Value>>, LuffyError> {
    if args.positional.len() > param_names.len() {
        return Err(LuffyError::runtime(
            format!(
                "function '{op}' takes at most {} arguments, got {}",
                param_names.len(),
                args.positional.len()
            ),
            span,
        ));
    }
    let mut slots: Vec<Option<Value>> = vec![None; param_names.len()];
    for (idx, val) in args.positional.into_iter().enumerate() {
        slots[idx] = Some(val);
    }
    for (kw, val, kw_span) in args.keywords {
        let Some(idx) = param_names.iter().position(|&p| p == kw) else {
            return Err(LuffyError::runtime(
                format!("function '{op}' got an unexpected keyword argument '{kw}'"),
                kw_span,
            ));
        };
        if slots[idx].is_some() {
            return Err(LuffyError::runtime(
                format!("function '{op}' got multiple values for argument '{kw}'"),
                kw_span,
            ));
        }
        slots[idx] = Some(val);
    }
    Ok(slots)
}

fn extract_bool_opt(
    slot: Option<Value>,
    default: bool,
    name: &str,
    span: Span,
) -> Result<bool, LuffyError> {
    match slot {
        None => Ok(default),
        Some(Value::Bool(b)) => Ok(b),
        Some(other) => Err(LuffyError::runtime(
            format!("'{name}' must be a bool, got '{}'", other.type_name()),
            span,
        )),
    }
}

fn extract_shape_vec(value: &Value, op: &str, span: Span) -> Result<Vec<usize>, LuffyError> {
    let Value::List(items) = value else {
        return Err(LuffyError::runtime(
            format!(
                "{op} expects a shape list of positive integers, got '{}'",
                value.type_name()
            ),
            span,
        ));
    };
    let items = items.borrow();
    if items.is_empty() {
        return Err(LuffyError::runtime(
            format!("{op} shape list cannot be empty"),
            span,
        ));
    }
    let mut shape = Vec::with_capacity(items.len());
    for item in items.iter() {
        match item {
            Value::Int(n) if *n > 0 => shape.push(*n as usize),
            Value::Int(n) => {
                return Err(LuffyError::runtime(
                    format!("{op} dimensions must be positive, got {n}"),
                    span,
                ));
            }
            other => {
                return Err(LuffyError::runtime(
                    format!(
                        "{op} shape dimensions must be integers, got '{}'",
                        other.type_name()
                    ),
                    span,
                ));
            }
        }
    }
    Ok(shape)
}

fn extract_float_nested(value: &Value, span: Span) -> Result<(Vec<f32>, Vec<usize>), LuffyError> {
    let Value::List(items) = value else {
        return Err(LuffyError::runtime(
            format!(
                "tensor() expects a nested list of numbers, got '{}'",
                value.type_name()
            ),
            span,
        ));
    };
    let items = items.borrow();
    if items.is_empty() {
        return Err(LuffyError::runtime("tensor() data cannot be empty", span));
    }
    if let Value::List(_) = &items[0] {
        let mut flat = Vec::new();
        let mut sub_shape: Option<Vec<usize>> = None;
        for item in items.iter() {
            let (sub_data, s) = extract_float_nested(item, span)?;
            match &sub_shape {
                None => sub_shape = Some(s),
                Some(expected) if *expected != s => {
                    return Err(LuffyError::runtime(
                        "tensor() data has inconsistent inner list lengths",
                        span,
                    ));
                }
                _ => {}
            }
            flat.extend(sub_data);
        }
        let mut shape = vec![items.len()];
        shape.extend(sub_shape.unwrap_or_default());
        Ok((flat, shape))
    } else {
        let mut flat = Vec::with_capacity(items.len());
        for item in items.iter() {
            match numeric(item) {
                Some(v) => flat.push(v as f32),
                None => {
                    return Err(LuffyError::runtime(
                        format!(
                            "tensor() elements must be numbers, got '{}'",
                            item.type_name()
                        ),
                        span,
                    ));
                }
            }
        }
        Ok((flat, vec![items.len()]))
    }
}

fn extract_int_nested(value: &Value, span: Span) -> Result<(Vec<i32>, Vec<usize>), LuffyError> {
    let Value::List(items) = value else {
        return Err(LuffyError::runtime(
            format!(
                "int_tensor() expects a nested list of ints, got '{}'",
                value.type_name()
            ),
            span,
        ));
    };
    let items = items.borrow();
    if items.is_empty() {
        return Err(LuffyError::runtime(
            "int_tensor() data cannot be empty",
            span,
        ));
    }
    if let Value::List(_) = &items[0] {
        let mut flat = Vec::new();
        let mut sub_shape: Option<Vec<usize>> = None;
        for item in items.iter() {
            let (sub_data, s) = extract_int_nested(item, span)?;
            match &sub_shape {
                None => sub_shape = Some(s),
                Some(expected) if *expected != s => {
                    return Err(LuffyError::runtime(
                        "int_tensor() data has inconsistent inner list lengths",
                        span,
                    ));
                }
                _ => {}
            }
            flat.extend(sub_data);
        }
        let mut shape = vec![items.len()];
        shape.extend(sub_shape.unwrap_or_default());
        Ok((flat, shape))
    } else {
        let mut flat = Vec::with_capacity(items.len());
        for item in items.iter() {
            match item {
                Value::Int(v) => {
                    let v32 = i32::try_from(*v).map_err(|_| {
                        LuffyError::runtime("int_tensor() integer out of i32 range", span)
                    })?;
                    flat.push(v32);
                }
                other => {
                    return Err(LuffyError::runtime(
                        format!(
                            "int_tensor() elements must be integers, got '{}'",
                            other.type_name()
                        ),
                        span,
                    ));
                }
            }
        }
        Ok((flat, vec![items.len()]))
    }
}

fn float_tensor_tolist(t: &FloatTensor, span: Span) -> Result<Value, LuffyError> {
    let flat = t.to_vec().map_err(|err| tensor_to_luffy_error(err, span))?;
    let shape = t.shape();
    fn nest(slice: &[f32], shape: &[usize]) -> Value {
        if shape.len() == 1 {
            Value::list(slice.iter().map(|&v| Value::Float(f64::from(v))).collect())
        } else {
            let stride: usize = shape[1..].iter().product();
            Value::list(
                slice
                    .chunks(stride)
                    .map(|chunk| nest(chunk, &shape[1..]))
                    .collect(),
            )
        }
    }
    Ok(nest(&flat, &shape))
}

fn int_tensor_tolist(t: &IntTensor, span: Span) -> Result<Value, LuffyError> {
    let flat = t.to_vec().map_err(|err| tensor_to_luffy_error(err, span))?;
    let shape = t.shape();
    fn nest(slice: &[i32], shape: &[usize]) -> Value {
        if shape.len() == 1 {
            Value::list(slice.iter().map(|&v| Value::Int(i64::from(v))).collect())
        } else {
            let stride: usize = shape[1..].iter().product();
            Value::list(
                slice
                    .chunks(stride)
                    .map(|chunk| nest(chunk, &shape[1..]))
                    .collect(),
            )
        }
    }
    Ok(nest(&flat, &shape))
}

fn call_tensor_builtin(name: &str, args: EvaluatedArgs, span: Span) -> Result<Value, LuffyError> {
    let dev = TensorDevice::cpu_autodiff();
    match name {
        "tensor" => {
            let slots = resolve_named_args(args, &["data", "requires_grad"], name, span)?;
            let data_val = slots[0].as_ref().ok_or_else(|| {
                LuffyError::runtime("function 'tensor' expects 1 argument, got 0", span)
            })?;
            let req_grad = extract_bool_opt(slots[1].clone(), false, "requires_grad", span)?;
            let (data, shape) = extract_float_nested(data_val, span)?;
            let t = FloatTensor::from_f32(data, &shape, req_grad, &dev)
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::FloatTensor(Rc::new(t)))
        }
        "int_tensor" => {
            let slots = resolve_named_args(args, &["data"], name, span)?;
            let data_val = slots[0].as_ref().ok_or_else(|| {
                LuffyError::runtime("function 'int_tensor' expects 1 argument, got 0", span)
            })?;
            let (data, shape) = extract_int_nested(data_val, span)?;
            let t = IntTensor::from_i32(data, &shape, &dev)
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::IntTensor(Rc::new(t)))
        }
        "zeros" | "ones" => {
            let slots = resolve_named_args(args, &["shape", "requires_grad"], name, span)?;
            let shape_val = slots[0].as_ref().ok_or_else(|| {
                LuffyError::runtime(format!("function '{name}' expects 1 argument, got 0"), span)
            })?;
            let shape = extract_shape_vec(shape_val, name, span)?;
            let req_grad = extract_bool_opt(slots[1].clone(), false, "requires_grad", span)?;
            let t = if name == "zeros" {
                FloatTensor::zeros(&shape, req_grad, &dev)
            } else {
                FloatTensor::ones(&shape, req_grad, &dev)
            }
            .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::FloatTensor(Rc::new(t)))
        }
        "matmul" => {
            let slots = resolve_named_args(args, &["a", "b"], name, span)?;
            let a = expect_float_tensor(
                slots[0].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'matmul' expects 2 arguments, got 0", span)
                })?,
                "matmul()",
                span,
            )?;
            let b = expect_float_tensor(
                slots[1].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'matmul' expects 2 arguments, got 1", span)
                })?,
                "matmul()",
                span,
            )?;
            let out = a
                .matmul(&b)
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::FloatTensor(Rc::new(out)))
        }
        "add" => {
            let slots = resolve_named_args(args, &["a", "b"], name, span)?;
            let a = expect_float_tensor(
                slots[0].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'add' expects 2 arguments, got 0", span)
                })?,
                "add()",
                span,
            )?;
            let b = expect_float_tensor(
                slots[1].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'add' expects 2 arguments, got 1", span)
                })?,
                "add()",
                span,
            )?;
            let out = a.add(&b).map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::FloatTensor(Rc::new(out)))
        }
        "softmax" => {
            let slots = resolve_named_args(args, &["x", "dim"], name, span)?;
            let x = expect_float_tensor(
                slots[0].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'softmax' expects at least 1 argument", span)
                })?,
                "softmax()",
                span,
            )?;
            let dim = match &slots[1] {
                None => -1isize,
                Some(Value::Int(d)) => isize::try_from(*d)
                    .map_err(|_| LuffyError::runtime("softmax() dim out of range", span))?,
                Some(other) => {
                    return Err(LuffyError::runtime(
                        format!("softmax() dim must be an int, got '{}'", other.type_name()),
                        span,
                    ));
                }
            };
            let out = x
                .softmax(dim)
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::FloatTensor(Rc::new(out)))
        }
        "layer_norm" => {
            let slots = resolve_named_args(args, &["x", "gamma", "beta", "eps"], name, span)?;
            let x = expect_float_tensor(
                slots[0].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'layer_norm' requires x and gamma", span)
                })?,
                "layer_norm()",
                span,
            )?;
            let gamma = expect_float_tensor(
                slots[1].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'layer_norm' requires x and gamma", span)
                })?,
                "layer_norm()",
                span,
            )?;
            let beta = match &slots[2] {
                None | Some(Value::None) => None,
                Some(val) => Some(expect_float_tensor(val, "layer_norm() beta", span)?),
            };
            let eps = match &slots[3] {
                None => 1e-5,
                Some(val) => numeric(val).ok_or_else(|| {
                    LuffyError::runtime(
                        format!(
                            "layer_norm() eps must be a number, got '{}'",
                            val.type_name()
                        ),
                        span,
                    )
                })?,
            };
            let out = x
                .layer_norm(&gamma, beta.as_deref(), eps)
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::FloatTensor(Rc::new(out)))
        }
        "embedding" => {
            let slots = resolve_named_args(args, &["weights", "indices"], name, span)?;
            let weights = expect_float_tensor(
                slots[0].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'embedding' expects 2 arguments, got 0", span)
                })?,
                "embedding()",
                span,
            )?;
            let indices = expect_int_tensor(
                slots[1].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'embedding' expects 2 arguments, got 1", span)
                })?,
                "embedding()",
                span,
            )?;
            let out = FloatTensor::embedding(&weights, &indices)
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::FloatTensor(Rc::new(out)))
        }
        "cross_entropy" => {
            let slots = resolve_named_args(args, &["logits", "targets"], name, span)?;
            let logits = expect_float_tensor(
                slots[0].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'cross_entropy' expects 2 arguments, got 0", span)
                })?,
                "cross_entropy()",
                span,
            )?;
            let targets = expect_int_tensor(
                slots[1].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'cross_entropy' expects 2 arguments, got 1", span)
                })?,
                "cross_entropy()",
                span,
            )?;
            let out = FloatTensor::cross_entropy(&logits, &targets)
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::FloatTensor(Rc::new(out)))
        }
        "backward" => {
            let slots = resolve_named_args(args, &["loss"], name, span)?;
            let loss = expect_float_tensor(
                slots[0].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'backward' expects 1 argument, got 0", span)
                })?,
                "backward()",
                span,
            )?;
            let grads = loss
                .backward()
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::GradStore(Rc::new(grads)))
        }
        "grad" => {
            let slots = resolve_named_args(args, &["grads", "tensor"], name, span)?;
            let grads = expect_grad_store(
                slots[0].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'grad' expects 2 arguments, got 0", span)
                })?,
                "grad()",
                span,
            )?;
            let tensor = expect_float_tensor(
                slots[1].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'grad' expects 2 arguments, got 1", span)
                })?,
                "grad()",
                span,
            )?;
            let maybe = grads
                .grad(&tensor)
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(match maybe {
                Some(g) => Value::FloatTensor(Rc::new(g)),
                None => Value::None,
            })
        }
        "reshape" => {
            let slots = resolve_named_args(args, &["x", "shape"], name, span)?;
            let x = expect_float_tensor(
                slots[0].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'reshape' expects 2 arguments, got 0", span)
                })?,
                "reshape()",
                span,
            )?;
            let shape_val = slots[1].as_ref().ok_or_else(|| {
                LuffyError::runtime("function 'reshape' expects 2 arguments, got 1", span)
            })?;
            let shape = extract_shape_vec(shape_val, "reshape()", span)?;
            let out = x
                .reshape(&shape)
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::FloatTensor(Rc::new(out)))
        }
        "mean" => {
            let slots = resolve_named_args(args, &["x"], name, span)?;
            let x = expect_float_tensor(
                slots[0].as_ref().ok_or_else(|| {
                    LuffyError::runtime("function 'mean' expects 1 argument, got 0", span)
                })?,
                "mean()",
                span,
            )?;
            Ok(Value::FloatTensor(Rc::new(x.mean())))
        }
        "shape" => {
            let slots = resolve_named_args(args, &["x"], name, span)?;
            let val = slots[0].as_ref().ok_or_else(|| {
                LuffyError::runtime("function 'shape' expects 1 argument, got 0", span)
            })?;
            let dims = match val {
                Value::FloatTensor(t) => t.shape(),
                Value::IntTensor(t) => t.shape(),
                other => {
                    return Err(LuffyError::runtime(
                        format!("shape() expects a tensor, got '{}'", other.type_name()),
                        span,
                    ));
                }
            };
            Ok(Value::list(
                dims.into_iter().map(|d| Value::Int(d as i64)).collect(),
            ))
        }
        "tolist" => {
            let slots = resolve_named_args(args, &["x"], name, span)?;
            let val = slots[0].as_ref().ok_or_else(|| {
                LuffyError::runtime("function 'tolist' expects 1 argument, got 0", span)
            })?;
            match val {
                Value::FloatTensor(t) => float_tensor_tolist(t, span),
                Value::IntTensor(t) => int_tensor_tolist(t, span),
                other => Err(LuffyError::runtime(
                    format!("tolist() expects a tensor, got '{}'", other.type_name()),
                    span,
                )),
            }
        }
        _ => Err(LuffyError::runtime(
            format!("name '{name}' is not defined"),
            span,
        )),
    }
}

fn call_float_tensor_method(
    t: &Rc<FloatTensor>,
    name: &str,
    args: &[Value],
    span: Span,
) -> Result<Value, LuffyError> {
    match name {
        "shape" => {
            check_arg_count("method", name, args.len(), 0, 0, span)?;
            Ok(Value::list(
                t.shape()
                    .into_iter()
                    .map(|d| Value::Int(d as i64))
                    .collect(),
            ))
        }
        "tolist" => {
            check_arg_count("method", name, args.len(), 0, 0, span)?;
            float_tensor_tolist(t, span)
        }
        "sum" => {
            check_arg_count("method", name, args.len(), 0, 0, span)?;
            Ok(Value::FloatTensor(Rc::new(t.sum())))
        }
        "mean" => {
            check_arg_count("method", name, args.len(), 0, 0, span)?;
            Ok(Value::FloatTensor(Rc::new(t.mean())))
        }
        "softmax" => {
            check_arg_count("method", name, args.len(), 0, 1, span)?;
            let dim = match args.first() {
                None => -1isize,
                Some(Value::Int(d)) => isize::try_from(*d)
                    .map_err(|_| LuffyError::runtime("softmax() dim out of range", span))?,
                Some(other) => {
                    return Err(LuffyError::runtime(
                        format!("softmax() dim must be an int, got '{}'", other.type_name()),
                        span,
                    ));
                }
            };
            let out = t
                .softmax(dim)
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::FloatTensor(Rc::new(out)))
        }
        "reshape" => {
            check_arg_count("method", name, args.len(), 1, 1, span)?;
            let shape = extract_shape_vec(&args[0], "reshape()", span)?;
            let out = t
                .reshape(&shape)
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::FloatTensor(Rc::new(out)))
        }
        "backward" => {
            check_arg_count("method", name, args.len(), 0, 0, span)?;
            let grads = t
                .backward()
                .map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(Value::GradStore(Rc::new(grads)))
        }
        "require_grad" => {
            check_arg_count("method", name, args.len(), 0, 0, span)?;
            Ok(Value::FloatTensor(Rc::new((**t).clone().require_grad())))
        }
        _ => Err(LuffyError::runtime(
            format!("'FloatTensor' object has no attribute '{name}'"),
            span,
        )),
    }
}

fn call_int_tensor_method(
    t: &Rc<IntTensor>,
    name: &str,
    args: &[Value],
    span: Span,
) -> Result<Value, LuffyError> {
    match name {
        "shape" => {
            check_arg_count("method", name, args.len(), 0, 0, span)?;
            Ok(Value::list(
                t.shape()
                    .into_iter()
                    .map(|d| Value::Int(d as i64))
                    .collect(),
            ))
        }
        "tolist" => {
            check_arg_count("method", name, args.len(), 0, 0, span)?;
            int_tensor_tolist(t, span)
        }
        _ => Err(LuffyError::runtime(
            format!("'IntTensor' object has no attribute '{name}'"),
            span,
        )),
    }
}

fn call_grad_store_method(
    g: &Rc<GradStore>,
    name: &str,
    args: &[Value],
    span: Span,
) -> Result<Value, LuffyError> {
    match name {
        "grad" => {
            check_arg_count("method", name, args.len(), 1, 1, span)?;
            let t = expect_float_tensor(&args[0], "grad()", span)?;
            let maybe = g.grad(&t).map_err(|err| tensor_to_luffy_error(err, span))?;
            Ok(match maybe {
                Some(grad_t) => Value::FloatTensor(Rc::new(grad_t)),
                None => Value::None,
            })
        }
        _ => Err(LuffyError::runtime(
            format!("'GradStore' object has no attribute '{name}'"),
            span,
        )),
    }
}

fn call_list_method(
    items: &Rc<RefCell<Vec<Value>>>,
    name: &str,
    args: &[Value],
    span: Span,
) -> Result<Value, LuffyError> {
    match name {
        "append" => {
            check_arg_count("method", name, args.len(), 1, 1, span)?;
            items.borrow_mut().push(args[0].clone());
            Ok(Value::None)
        }
        "pop" => {
            check_arg_count("method", name, args.len(), 0, 1, span)?;
            if items.borrow().is_empty() {
                return Err(LuffyError::runtime("pop from empty list", span));
            }
            let index = match args.first() {
                None => -1,
                Some(Value::Int(index)) => *index,
                Some(other) => {
                    return Err(LuffyError::runtime(
                        format!("list indices must be integers, not '{}'", other.type_name()),
                        span,
                    ));
                }
            };
            let len = items.borrow().len();
            let position = resolve_index(index, len)
                .ok_or_else(|| LuffyError::runtime("pop index out of range", span))?;
            Ok(items.borrow_mut().remove(position))
        }
        _ => Err(LuffyError::runtime(
            format!("'list' object has no attribute '{name}'"),
            span,
        )),
    }
}

fn string_arg<'a>(method: &str, value: &'a Value, span: Span) -> Result<&'a str, LuffyError> {
    match value {
        Value::Str(text) => Ok(text),
        other => Err(LuffyError::runtime(
            format!(
                "method '{method}' expects a string argument, not '{}'",
                other.type_name()
            ),
            span,
        )),
    }
}

fn call_str_method(
    text: &str,
    name: &str,
    args: &[Value],
    span: Span,
) -> Result<Value, LuffyError> {
    match name {
        "upper" => {
            check_arg_count("method", name, args.len(), 0, 0, span)?;
            Ok(Value::Str(text.to_uppercase()))
        }
        "lower" => {
            check_arg_count("method", name, args.len(), 0, 0, span)?;
            Ok(Value::Str(text.to_lowercase()))
        }
        "strip" => {
            check_arg_count("method", name, args.len(), 0, 0, span)?;
            Ok(Value::Str(text.trim().to_string()))
        }
        "split" => {
            check_arg_count("method", name, args.len(), 0, 1, span)?;
            let parts: Vec<Value> = match args.first() {
                None => text
                    .split_whitespace()
                    .map(|part| Value::Str(part.to_string()))
                    .collect(),
                Some(Value::Str(separator)) => {
                    if separator.is_empty() {
                        return Err(LuffyError::runtime("empty separator", span));
                    }
                    text.split(separator.as_str())
                        .map(|part| Value::Str(part.to_string()))
                        .collect()
                }
                Some(other) => {
                    return Err(LuffyError::runtime(
                        format!(
                            "method '{name}' expects a string argument, not '{}'",
                            other.type_name()
                        ),
                        span,
                    ));
                }
            };
            Ok(Value::list(parts))
        }
        "join" => {
            check_arg_count("method", name, args.len(), 1, 1, span)?;
            let Value::List(items) = &args[0] else {
                return Err(LuffyError::runtime(
                    format!(
                        "method 'join' expects a list of strings, not '{}'",
                        args[0].type_name()
                    ),
                    span,
                ));
            };
            let items = items.borrow();
            let mut pieces = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                match item {
                    Value::Str(piece) => pieces.push(piece.clone()),
                    other => {
                        return Err(LuffyError::runtime(
                            format!(
                                "sequence item {index}: expected str instance, {} found",
                                other.type_name()
                            ),
                            span,
                        ));
                    }
                }
            }
            Ok(Value::Str(pieces.join(text)))
        }
        "replace" => {
            check_arg_count("method", name, args.len(), 2, 2, span)?;
            let old = string_arg(name, &args[0], span)?;
            let new = string_arg(name, &args[1], span)?;
            Ok(Value::Str(text.replace(old, new)))
        }
        "startswith" => {
            check_arg_count("method", name, args.len(), 1, 1, span)?;
            let prefix = string_arg(name, &args[0], span)?;
            Ok(Value::Bool(text.starts_with(prefix)))
        }
        "endswith" => {
            check_arg_count("method", name, args.len(), 1, 1, span)?;
            let suffix = string_arg(name, &args[0], span)?;
            Ok(Value::Bool(text.ends_with(suffix)))
        }
        _ => Err(LuffyError::runtime(
            format!("'str' object has no attribute '{name}'"),
            span,
        )),
    }
}

fn parse_spec_number(chars: &[char], index: &mut usize) -> Result<Option<usize>, ()> {
    let start = *index;
    while *index < chars.len() && chars[*index].is_ascii_digit() {
        *index += 1;
    }
    if *index == start {
        return Ok(None);
    }
    let text: String = chars[start..*index].iter().collect();
    text.parse::<usize>().map(Some).map_err(|_| ())
}

fn truncate_chars(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

fn format_spec(value: &Value, spec: &str, span: Span) -> Result<String, LuffyError> {
    let chars: Vec<char> = spec.chars().collect();
    let invalid = || LuffyError::runtime(format!("invalid format spec '{spec}'"), span);
    let mut index = 0;
    let mut align = None;
    if let Some(&c) = chars.first()
        && matches!(c, '<' | '>' | '^')
    {
        align = Some(c);
        index = 1;
    }
    let width = parse_spec_number(&chars, &mut index).map_err(|()| invalid())?;
    let mut precision = None;
    if chars.get(index) == Some(&'.') {
        index += 1;
        match parse_spec_number(&chars, &mut index).map_err(|()| invalid())? {
            Some(number) => precision = Some(number),
            None => return Err(invalid()),
        }
    }
    let mut ty = None;
    if let Some(&c) = chars.get(index) {
        ty = Some(c);
        index += 1;
    }
    if index != chars.len() {
        return Err(invalid());
    }
    let text = match ty {
        None => {
            if precision.is_some() && !matches!(value, Value::Str(_)) {
                return Err(LuffyError::runtime(
                    format!(
                        "format spec '{spec}' needs a type code (for example 'f') when precision is given"
                    ),
                    span,
                ));
            }
            let text = value.str();
            match precision {
                Some(limit) => truncate_chars(&text, limit),
                None => text,
            }
        }
        Some('s') => {
            let text = value.str();
            match precision {
                Some(limit) => truncate_chars(&text, limit),
                None => text,
            }
        }
        Some('d') => match value {
            Value::Int(number) => number.to_string(),
            Value::Bool(true) => "1".to_string(),
            Value::Bool(false) => "0".to_string(),
            other => {
                return Err(LuffyError::runtime(
                    format!(
                        "unknown format code 'd' for object of type '{}'",
                        other.type_name()
                    ),
                    span,
                ));
            }
        },
        Some('f') => match numeric(value) {
            Some(number) => format!("{:.*}", precision.unwrap_or(6), number),
            None => {
                return Err(LuffyError::runtime(
                    format!(
                        "unknown format code 'f' for object of type '{}'",
                        value.type_name()
                    ),
                    span,
                ));
            }
        },
        Some(other) => {
            return Err(LuffyError::runtime(
                format!(
                    "unknown format code '{other}' for object of type '{}'",
                    value.type_name()
                ),
                span,
            ));
        }
    };
    let default_right = matches!(ty, Some('d' | 'f'))
        || (ty.is_none() && matches!(value, Value::Int(_) | Value::Float(_)));
    let width = width.unwrap_or(0);
    let length = text.chars().count();
    if length >= width {
        return Ok(text);
    }
    let pad = width - length;
    let align = align.unwrap_or(if default_right { '>' } else { '<' });
    let left = match align {
        '>' => pad,
        '^' => pad / 2,
        _ => 0,
    };
    let right = pad - left;
    Ok(format!("{}{}{}", " ".repeat(left), text, " ".repeat(right)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::error::ErrorKind;

    fn run_ok(source: &str) -> String {
        match run(source) {
            Ok(output) => output,
            Err(err) => panic!("expected the program to run, got {err:?}"),
        }
    }

    fn run_err(source: &str) -> LuffyError {
        match run(source) {
            Ok(output) => panic!("expected an error, but the program printed {output:?}"),
            Err(err) => err,
        }
    }

    #[track_caller]
    fn assert_runtime(source: &str, message: &str, line: usize, column: usize) {
        let err = run_err(source);
        assert_eq!(err.kind, ErrorKind::Runtime, "{err:?}");
        assert_eq!(err.message, message, "{err:?}");
        assert_eq!((err.span.line, err.span.column), (line, column), "{err:?}");
    }

    #[test]
    fn arithmetic_and_precedence() {
        let source = "\
print(1 + 2 * 3)
print((1 + 2) * 3)
print(7 / 2)
print(7 // 2)
print(-7 // 2)
print(7 // -2)
print(7 % 3)
print(-7 % 3)
print(7 % -3)
print(2 ** 3 ** 2)
print(-2 ** 2)
print(2 ** -1)
print(7.0 // 2)
print(7.5 % 2)
print(2 * 3.5)
print(10 - 4 - 3)
print(1 + 2.5)
print(--3)
";
        assert_eq!(
            run_ok(source),
            "7\n9\n3.5\n3\n-4\n-4\n1\n2\n-2\n512\n-4\n0.5\n3.0\n1.5\n7.0\n3\n3.5\n3\n"
        );
    }

    #[test]
    fn division_and_power_errors() {
        assert_runtime("print(1 / 0)\n", "division by zero", 1, 7);
        assert_runtime("print(1 // 0)\n", "division by zero", 1, 7);
        assert_runtime("print(1 % 0)\n", "division by zero", 1, 7);
        assert_runtime("print(1.0 / 0.0)\n", "division by zero", 1, 7);
        assert_runtime("print(1 // 0.0)\n", "division by zero", 1, 7);
        assert_runtime(
            "print(0 ** -1)\n",
            "zero cannot be raised to a negative power",
            1,
            7,
        );
        assert_runtime(
            "print(0.0 ** -2.0)\n",
            "zero cannot be raised to a negative power",
            1,
            7,
        );
    }

    #[test]
    fn overflow_and_size_errors() {
        assert_runtime("print(9223372036854775807 + 1)\n", "integer overflow", 1, 7);
        assert_runtime("print(2 ** 100)\n", "integer overflow", 1, 7);
        assert_runtime(
            "print(-9223372036854775807 - 2)\n",
            "integer overflow",
            1,
            7,
        );
        assert_runtime(
            "x = -9223372036854775807 - 1\nprint(-x)\n",
            "integer overflow",
            2,
            7,
        );
        assert_runtime(
            "print(abs(-9223372036854775807 - 1))\n",
            "integer overflow",
            1,
            7,
        );
        assert_runtime("x = 2\nx **= 100\n", "integer overflow", 2, 1);
        assert_runtime(
            "print(\"a\" * 100000001)\n",
            "repeated sequence is too large",
            1,
            7,
        );
        assert_runtime(
            "print([0] * 100000001)\n",
            "repeated sequence is too large",
            1,
            7,
        );
    }

    #[test]
    fn strings_and_fstrings() {
        let source = "\
name = \"luffy\"
print(\"hello, \" + name + \"!\")
print(\"ab\" * 3, 3 * \"ab\")
print(len(\"héllo\"))
print(f\"{name} has {len(name)} letters\")
print(f\"{name:>6}|{name:<6}|{name:^6}|\")
print(f\"{42:5d}|{42:<5d}|{42:^5d}|\")
print(f\"{3.14159:.2f}|{3.0:.1f}|{2.5:f}|{7:5.2f}|\")
print(f\"{2.5:^7.1f}|\")
print(f\"{'hello':.3}|{name:s}|{7:d}\")
print(f\"{{literal}} and {name}\")
";
        let expected = "\
hello, luffy!
ababab ababab
5
luffy has 5 letters
 luffy|luffy |luffy |
   42|42   | 42  |
3.14|3.0|2.500000| 7.00|
  2.5  |
hel|luffy|7
{literal} and luffy
";
        assert_eq!(run_ok(source), expected);
    }

    #[test]
    fn string_indexing_slicing_and_methods() {
        let source = "\
s = \"luffy\"
print(s[0], s[-1])
print(s[1:3], s[:2], s[2:])
print(s[-2:], s[5:], len(s[3:1]))
t = \"  Hello, World  \"
print(t.strip())
print(t.strip().lower())
print(\"luffy\".upper(), \"ABC\".lower())
print(\"a,b,,c\".split(\",\"))
print(\"a b  c\".split())
print(\"-\".join([\"a\", \"b\", \"c\"]))
print(\"luffy\".replace(\"f\", \"b\"))
print(\"luffy\".startswith(\"lu\"), \"luffy\".endswith(\"fy\"), \"luffy\".startswith(\"x\"))
";
        let expected = "\
l y
uf lu ffy
fy  0
Hello, World
hello, world
LUFFY abc
['a', 'b', '', 'c']
['a', 'b', 'c']
a-b-c
lubby
True True False
";
        assert_eq!(run_ok(source), expected);
    }

    #[test]
    fn string_formatting_errors() {
        assert_runtime(
            "print(f\"{5:.2}\")\n",
            "format spec '.2' needs a type code (for example 'f') when precision is given",
            1,
            10,
        );
        assert_runtime(
            "x = \"a\"\nprint(f\"{x:d}\")\n",
            "unknown format code 'd' for object of type 'str'",
            2,
            10,
        );
        assert_runtime(
            "print(f\"{5:q}\")\n",
            "unknown format code 'q' for object of type 'int'",
            1,
            10,
        );
        assert_runtime(
            "x = [1]\nprint(f\"{x:f}\")\n",
            "unknown format code 'f' for object of type 'list'",
            2,
            10,
        );
        assert_runtime("print(f\"{5:5dd}\")\n", "invalid format spec '5dd'", 1, 10);
        assert_runtime("print(f\"{5:.f}\")\n", "invalid format spec '.f'", 1, 10);
        assert_runtime("print(f\"{5:<<5}\")\n", "invalid format spec '<<5'", 1, 10);
    }

    #[test]
    fn booleans_comparisons_and_membership() {
        let source = "\
print(True and False, True or False, not True)
print(0 or 5, 1 and 7, \"\" or \"fallback\")
print(1 < 2, 2 <= 2, 3 > 4, 4 >= 4, 1 == 1.0, 1 != 2)
print(0 <= 5 < 10, 0 <= 5 < 3)
print(\"a\" in \"cat\", \"z\" not in \"cat\", 2 in [1, 2, 3], 4 not in [1, 2, 3])
print(1 < 2 < 3 < 4, [1, 2] == [1, 2], \"a\" == \"a\", None == None, None == False)
print(\"yes\" if 2 > 1 else \"no\", \"a\" if 0 else \"b\")
";
        let expected = "\
False True False
5 7 fallback
True True False True True True
True False
True True True True
True True True True False
yes b
";
        assert_eq!(run_ok(source), expected);
    }

    #[test]
    fn short_circuit_boolean_operators() {
        let source = "\
def loud(value):
    print(value)
    return value

print(loud(1) or loud(2))
print(loud(0) and loud(3))
";
        assert_eq!(run_ok(source), "1\n1\n0\n0\n");
    }

    #[test]
    fn comparison_errors() {
        assert_runtime(
            "print(1 < \"a\")\n",
            "'<' not supported between instances of 'int' and 'str'",
            1,
            7,
        );
        assert_runtime(
            "print(\"a\" <= 2)\n",
            "'<=' not supported between instances of 'str' and 'int'",
            1,
            7,
        );
        assert_runtime(
            "print([1] < [2])\n",
            "'<' not supported between instances of 'list' and 'list'",
            1,
            7,
        );
        assert_runtime(
            "print(1 in 5)\n",
            "argument of type 'int' is not iterable",
            1,
            7,
        );
        assert_runtime(
            "print(5 in \"abc\")\n",
            "'in <string>' requires string as left operand, not int",
            1,
            7,
        );
        assert_runtime(
            "print(5 not in \"abc\")\n",
            "'in <string>' requires string as left operand, not int",
            1,
            7,
        );
    }

    #[test]
    fn augmented_assignment() {
        let source = "\
x = 10
x += 5
x -= 3
x *= 2
x //= 5
x **= 2
x %= 7
print(x)
xs = [1, 2, 3]
xs[0] += 10
xs[-1] *= 4
print(xs)
s = \"a\"
s += \"b\"
print(s)
";
        assert_eq!(run_ok(source), "2\n[11, 2, 12]\nab\n");
        assert_runtime(
            "x = 1\nx += \"a\"\n",
            "unsupported operand types for +: 'int' and 'str'",
            2,
            1,
        );
        assert_runtime("x += 1\n", "name 'x' is not defined", 1, 1);
        assert_runtime(
            "xs = [1]\nxs[5] += 1\n",
            "list index out of range",
            1 + 1,
            1,
        );
        assert_runtime(
            "x = 5\nx[0] += 1\n",
            "'int' object does not support item assignment",
            2,
            1,
        );
    }

    #[test]
    fn if_elif_else_and_ternary() {
        let source = "\
def classify(n):
    if n < 0:
        return \"negative\"
    elif n == 0:
        return \"zero\"
    elif n < 10:
        return \"small\"
    else:
        return \"big\"

print(classify(-5), classify(0), classify(7), classify(99))

if False:
    print(\"not printed\")
elif 1:
    print(\"elif runs\")

label = \"big\" if 100 > 10 else \"small\"
print(label)
";
        assert_eq!(run_ok(source), "negative zero small big\nelif runs\nbig\n");
    }

    #[test]
    fn loops_with_break_continue_and_pass() {
        let source = "\
total = 0
i = 1
while i <= 5:
    total += i
    i += 1
print(total)

for i in range(1, 6):
    if i == 3:
        continue
    if i == 5:
        break
    print(i)

for ch in \"abc\":
    print(ch)

for i in range(3):
    for j in range(3):
        if j == 1:
            break
        print(i, j)

for i in range(3):
    pass
print(i)
";
        let expected = "\
15
1
2
4
a
b
c
0 0
1 0
2 0
2
";
        assert_eq!(run_ok(source), expected);
    }

    #[test]
    fn lists_slicing_and_methods() {
        let source = "\
xs = [1, 2, 3]
xs.append(4)
print(xs, len(xs), xs[0], xs[-1])
print(xs[1:3], xs[:2], xs[2:], xs[-2:], xs[1:100], xs[3:1])
print(xs.pop(), xs.pop(0), xs)
print([1, 2] + [3], [0] * 3, 2 * [1, 2])
ys = xs
ys[0] = 77
print(xs, ys == [77, 3], xs == ys, [1, 2] == [1, 2, 3])
print([], [1] * 0, \"ab\" * -1 == \"\")
nested = [[1], [2]]
nested[0].append(9)
print(nested)
";
        let expected = "\
[1, 2, 3, 4] 4 1 4
[2, 3] [1, 2] [3, 4] [3, 4] [2, 3, 4] []
4 1 [2, 3]
[1, 2, 3] [0, 0, 0] [1, 2, 1, 2]
[77, 3] True True False
[] [] True
[[1, 9], [2]]
";
        assert_eq!(run_ok(source), expected);
    }

    #[test]
    fn list_comprehensions() {
        let source = "\
squares = [n * n for n in range(5)]
print(squares)
evens = [n for n in range(10) if n % 2 == 0]
print(evens)
print([c.upper() for c in \"abc\"])
print([n for n in [1, 2]] + [9])
";
        assert_eq!(
            run_ok(source),
            "[0, 1, 4, 9, 16]\n[0, 2, 4, 6, 8]\n['A', 'B', 'C']\n[1, 2, 9]\n"
        );
    }

    #[test]
    fn functions_defaults_keywords_and_recursion() {
        let source = "\
def greet(name, greeting=\"hello\", punctuation=\"!\"):
    return greeting + \", \" + name + punctuation

print(greet(\"luffy\"))
print(greet(\"luffy\", \"hi\"))
print(greet(\"luffy\", punctuation=\"?\"))
print(greet(greeting=\"yo\", name=\"world\"))

factor = 2

def scale(value, amount=factor):
    return value * amount

factor = 10
print(scale(3), scale(3, 4))

def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)

print(factorial(5))

def first_even(numbers):
    for n in numbers:
        if n % 2 == 0:
            return n
    return -1

print(first_even([1, 3, 6, 8]), first_even([1, 3]))

def do_nothing():
    pass

print(do_nothing())

def no_return(value):
    value + 1

print(no_return(5))
";
        let expected = "\
hello, luffy!
hi, luffy!
hello, luffy?
yo, world!
6 12
120
6 -1
None
None
";
        assert_eq!(run_ok(source), expected);
    }

    #[test]
    fn closures_and_scoping() {
        let source = "\
x = 1

def read_global():
    return x

def shadow():
    x = 2
    return x

print(read_global(), shadow(), x)

def make_adder(n):
    def add(value):
        return value + n
    return add

add5 = make_adder(5)
print(add5(3), make_adder(10)(4))

def make_collector():
    items = []
    def add(value, target=items):
        target.append(value)
        return target
    return add

collect = make_collector()
print(collect(1))
print(collect(2))

for i in range(3):
    pass
print(i)

if True:
    made_inside = 7
print(made_inside)

def add_item(items, item):
    items.append(item)
    return items

data = []
result = add_item(data, \"a\")
result.append(\"b\")
print(data, result)
";
        let expected = "\
1 2 1
8 14
[1]
[1, 2]
2
7
['a', 'b'] ['a', 'b']
";
        assert_eq!(run_ok(source), expected);
    }

    #[test]
    fn function_argument_errors() {
        assert_runtime(
            "def add(a, b):\n    return a + b\nprint(add(1))\n",
            "function 'add' missing required argument 'b'",
            3,
            7,
        );
        assert_runtime(
            "def f(a, b, c):\n    pass\nf(1)\n",
            "function 'f' missing required arguments 'b', 'c'",
            3,
            1,
        );
        assert_runtime(
            "def add(a, b):\n    return a + b\nadd(1, 2, 3)\n",
            "function 'add' takes 2 positional arguments but 3 were given",
            3,
            1,
        );
        assert_runtime(
            "def one(a):\n    return a\none(1, 2)\n",
            "function 'one' takes 1 positional argument but 2 were given",
            3,
            1,
        );
        assert_runtime(
            "def zero():\n    pass\nzero(1)\n",
            "function 'zero' takes 0 positional arguments but 1 was given",
            3,
            1,
        );
        assert_runtime(
            "def add(a, b):\n    return a + b\nadd(1, a=2)\n",
            "function 'add' got multiple values for argument 'a'",
            3,
            8,
        );
        assert_runtime(
            "def add(a, b):\n    return a + b\nadd(1, 2, c=3)\n",
            "function 'add' got an unexpected keyword argument 'c'",
            3,
            11,
        );
        assert_runtime(
            "def forever(n):\n    return forever(n + 1)\nprint(forever(0))\n",
            "maximum recursion depth (100) exceeded while calling 'forever'",
            2,
            12,
        );
        assert_runtime(
            "print(len(\"a\", x=1))\n",
            "function 'len' does not accept keyword arguments",
            1,
            7,
        );
        assert_runtime(
            "xs = [1]\nxs.append(1, x=2)\n",
            "method 'append' does not accept keyword arguments",
            2,
            1,
        );
    }

    #[test]
    fn builtin_functions() {
        let source = "\
print(len([1, 2, 3]), len(\"hello\"))
print(str(42), str(3.5), int(\"42\"), int(3.9), int(True), int(-2.9))
print(float(\"2.5\"), float(3), float(True), bool(0), bool([1]))
print(abs(-7), abs(-2.5), min(3, 1, 2), max([4, 9, 2]), sum([1, 2, 3]), sum([1, 2], 10))
print(min(\"cab\"), max(\"cab\"), sum([]))
print(int(\"-12\"), float(\"  1.5  \"))
print(str(True), str(None), str([1, \"a\"]))
print(range(4), range(1, 5), range(0, 10, 3), range(5, 0, -2), range(3, 1))
";
        let expected = "\
3 5
42 3.5 42 3 1 -2
2.5 3.0 1.0 False True
7 2.5 1 9 6 13
a c 0
-12 1.5
True None [1, 'a']
[0, 1, 2, 3] [1, 2, 3, 4] [0, 3, 6, 9] [5, 3, 1] []
";
        assert_eq!(run_ok(source), expected);
    }

    #[test]
    fn builtin_errors() {
        assert_runtime(
            "print(int(\"abc\"))\n",
            "invalid literal for int() with base 10: 'abc'",
            1,
            7,
        );
        assert_runtime(
            "print(int(\" 12x \"))\n",
            "invalid literal for int() with base 10: '12x'",
            1,
            7,
        );
        assert_runtime(
            "print(float(\"abc\"))\n",
            "could not convert string to float: 'abc'",
            1,
            7,
        );
        assert_runtime("print(len(5))\n", "object of type 'int' has no len()", 1, 7);
        assert_runtime(
            "print(len(None))\n",
            "object of type 'NoneType' has no len()",
            1,
            7,
        );
        assert_runtime(
            "print(range(1, 2, 0))\n",
            "range() arg 3 must not be zero",
            1,
            7,
        );
        assert_runtime(
            "print(range(\"a\"))\n",
            "range() arguments must be integers, not 'str'",
            1,
            7,
        );
        assert_runtime(
            "print(range())\n",
            "function 'range' expects between 1 and 3 arguments, got 0",
            1,
            7,
        );
        assert_runtime(
            "print(range(0, 9223372036854775807, 1))\n",
            "range() is too large (more than 10000000 items)",
            1,
            7,
        );
        assert_runtime(
            "x = float(\"inf\")\nprint(int(x))\n",
            "cannot convert float infinity to integer",
            2,
            7,
        );
        assert_runtime(
            "x = float(\"nan\")\nprint(int(x))\n",
            "cannot convert float NaN to integer",
            2,
            7,
        );
        assert_runtime("x = 1e300\nprint(int(x))\n", "integer overflow", 2, 7);
        assert_runtime(
            "print(len(1, 2))\n",
            "function 'len' expects 1 argument, got 2",
            1,
            7,
        );
        assert_runtime(
            "print(sum([1], 2, 3))\n",
            "function 'sum' expects between 1 and 2 arguments, got 3",
            1,
            7,
        );
        assert_runtime(
            "print(int())\n",
            "function 'int' expects 1 argument, got 0",
            1,
            7,
        );
        assert_runtime(
            "print(min())\n",
            "function 'min' expects at least 1 argument, got 0",
            1,
            7,
        );
        assert_runtime(
            "print(min([]))\n",
            "min() argument is an empty sequence",
            1,
            7,
        );
        assert_runtime(
            "print(max([]))\n",
            "max() argument is an empty sequence",
            1,
            7,
        );
        assert_runtime(
            "print(abs(\"x\"))\n",
            "bad operand type for abs(): 'str'",
            1,
            7,
        );
        assert_runtime(
            "print(int([1]))\n",
            "int() argument must be a string or a number, not 'list'",
            1,
            7,
        );
        assert_runtime(
            "print(float([1]))\n",
            "float() argument must be a string or a number, not 'list'",
            1,
            7,
        );
    }

    #[test]
    fn method_errors() {
        assert_runtime(
            "xs = [1]\nxs.append()\n",
            "method 'append' expects 1 argument, got 0",
            2,
            1,
        );
        assert_runtime(
            "xs = [1]\nxs.append(1, 2)\n",
            "method 'append' expects 1 argument, got 2",
            2,
            1,
        );
        assert_runtime("xs = []\nxs.pop()\n", "pop from empty list", 2, 1);
        assert_runtime("xs = [1]\nxs.pop(5)\n", "pop index out of range", 2, 1);
        assert_runtime(
            "xs = [1]\nxs.pop(\"a\")\n",
            "list indices must be integers, not 'str'",
            2,
            1,
        );
        assert_runtime(
            "xs = [1, 2]\nxs.pop(0, 1)\n",
            "method 'pop' expects between 0 and 1 arguments, got 2",
            2,
            1,
        );
        assert_runtime(
            "print(\"a\".startswith(1))\n",
            "method 'startswith' expects a string argument, not 'int'",
            1,
            7,
        );
        assert_runtime("print(\"a\".split(\"\"))\n", "empty separator", 1, 7);
        assert_runtime(
            "print(\"-\".join([1]))\n",
            "sequence item 0: expected str instance, int found",
            1,
            7,
        );
        assert_runtime(
            "print(\"-\".join([\"a\", 2, \"b\"]))\n",
            "sequence item 1: expected str instance, int found",
            1,
            7,
        );
        assert_runtime(
            "print(\"-\".join(\"ab\"))\n",
            "method 'join' expects a list of strings, not 'str'",
            1,
            7,
        );
        assert_runtime(
            "print([1].foo())\n",
            "'list' object has no attribute 'foo'",
            1,
            7,
        );
        assert_runtime(
            "print(\"a\".foo())\n",
            "'str' object has no attribute 'foo'",
            1,
            7,
        );
        assert_runtime(
            "print((5).foo())\n",
            "'int' object has no attribute 'foo'",
            1,
            7,
        );
        assert_runtime(
            "print(\"abc\".upper)\n",
            "attribute 'upper' can only be used in a method call like value.upper(...)",
            1,
            7,
        );
    }

    #[test]
    fn indexing_and_operand_errors() {
        assert_runtime(
            "xs = [1, 2]\nprint(xs[5])\n",
            "list index out of range",
            2,
            7,
        );
        assert_runtime(
            "xs = [1, 2]\nprint(xs[-3])\n",
            "list index out of range",
            2,
            7,
        );
        assert_runtime(
            "xs = [1, 2]\nprint(xs[\"a\"])\n",
            "list indices must be integers, not 'str'",
            2,
            7,
        );
        assert_runtime(
            "xs = [1]\nxs[\"a\"] = 2\n",
            "list indices must be integers, not 'str'",
            2,
            1,
        );
        assert_runtime(
            "xs = [1, 2]\nprint(xs[0:\"a\"])\n",
            "slice indices must be integers, not 'str'",
            2,
            7,
        );
        assert_runtime(
            "s = \"abc\"\nprint(s[3])\n",
            "string index out of range",
            2,
            7,
        );
        assert_runtime(
            "s = \"abc\"\nprint(s[\"a\"])\n",
            "string indices must be integers, not 'str'",
            2,
            7,
        );
        assert_runtime(
            "x = 5\nprint(x[0])\n",
            "'int' object is not subscriptable",
            2,
            7,
        );
        assert_runtime(
            "x = 5\nprint(x[0:1])\n",
            "'int' object is not subscriptable",
            2,
            7,
        );
        assert_runtime(
            "x = 5\nx[0] = 1\n",
            "'int' object does not support item assignment",
            2,
            1,
        );
        assert_runtime(
            "print(undefined_name)\n",
            "name 'undefined_name' is not defined",
            1,
            7,
        );
        assert_runtime(
            "x = [n for n in [1, 2]]\nprint(n)\n",
            "name 'n' is not defined",
            2,
            7,
        );
        assert_runtime(
            "for x in 5:\n    pass\n",
            "'int' object is not iterable",
            1,
            10,
        );
        assert_runtime(
            "print([x for x in 5])\n",
            "'int' object is not iterable",
            1,
            19,
        );
        assert_runtime("x = 5\nx()\n", "'int' object is not callable", 2, 1);
        assert_runtime("print(1(2))\n", "'int' object is not callable", 1, 7);
        assert_runtime("print(missing(1))\n", "name 'missing' is not defined", 1, 7);
        assert_runtime(
            "print(1 + \"a\")\n",
            "unsupported operand types for +: 'int' and 'str'",
            1,
            7,
        );
        assert_runtime(
            "print(\"a\" - \"b\")\n",
            "unsupported operand types for -: 'str' and 'str'",
            1,
            7,
        );
        assert_runtime(
            "print(-\"x\")\n",
            "bad operand type for unary -: 'str'",
            1,
            7,
        );
        assert_runtime(
            "print(True + 1)\n",
            "unsupported operand types for +: 'bool' and 'int'",
            1,
            7,
        );
        assert_runtime(
            "print(None + None)\n",
            "unsupported operand types for +: 'NoneType' and 'NoneType'",
            1,
            7,
        );
    }

    #[test]
    fn flow_errors() {
        assert_runtime("return 1\n", "'return' outside function", 1, 1);
        assert_runtime("break\n", "'break' outside loop", 1, 1);
        assert_runtime("continue\n", "'continue' outside loop", 1, 1);
        assert_runtime(
            "def f():\n    continue\nf()\n",
            "'continue' outside loop",
            2,
            5,
        );
        assert_runtime("def f():\n    break\nf()\n", "'break' outside loop", 2, 5);
        assert_runtime(
            "for i in range(1):\n    def f():\n        break\n    f()\n",
            "'break' outside loop",
            3,
            9,
        );
    }

    #[test]
    fn print_writes_lines_and_returns_none() {
        let source = "print()\nx = print(\"hi\", 1)\nprint(x)\n";
        assert_eq!(run_ok(source), "\nhi 1\nNone\n");
    }

    #[test]
    fn execute_keeps_output_produced_before_an_error() {
        let program = parser::parse("print(1)\nprint(2 / 0)\nprint(3)\n").expect("valid program");
        let mut interpreter = Interpreter::new();
        let err = interpreter.execute(&program).expect_err("must fail");
        assert_eq!(err.message, "division by zero");
        assert_eq!(interpreter.output(), "1\n");
        assert!(Interpreter::default().output().is_empty());
    }
}
