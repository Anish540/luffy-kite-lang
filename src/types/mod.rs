//! Type inference and compile-time shape checking for Luffy.
//!
//! Types are optional in Luffy: programs without annotations work via inference,
//! and tensor shape mismatches or explicit annotation mismatches are reported
//! before execution with `type error:` messages.

use std::collections::HashMap;
use std::fmt;

use crate::lang::ast::*;
use crate::lang::error::{LuffyError, Span};

/// Tensor element kind tracked by the type checker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDType {
    Float,
    Int,
}

impl fmt::Display for TensorDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorDType::Float => write!(f, "Float"),
            TensorDType::Int => write!(f, "Int"),
        }
    }
}

/// One dimension of a tensor type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dim {
    Const(usize),
    Sym(String),
    Unknown,
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dim::Const(n) => write!(f, "{n}"),
            Dim::Sym(name) => write!(f, "{name}"),
            Dim::Unknown => write!(f, "_"),
        }
    }
}

/// Tensor type with element kind and shape parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorType {
    pub dtype: TensorDType,
    pub shape: Vec<Dim>,
}

impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let dims: Vec<String> = self.shape.iter().map(ToString::to_string).collect();
        write!(f, "{}[{}]", self.dtype, dims.join(", "))
    }
}

/// Inferred or annotated type of a Luffy expression or binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    Unknown,
    None,
    Bool,
    Int,
    Float,
    Str,
    List(Box<Type>),
    Tensor(TensorType),
    GradStore,
    Function { params: Vec<Type>, ret: Box<Type> },
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Unknown => write!(f, "any"),
            Type::None => write!(f, "None"),
            Type::Bool => write!(f, "bool"),
            Type::Int => write!(f, "int"),
            Type::Float => write!(f, "float"),
            Type::Str => write!(f, "str"),
            Type::List(elem) => write!(f, "list[{elem}]"),
            Type::Tensor(t) => write!(f, "{t}"),
            Type::GradStore => write!(f, "GradStore"),
            Type::Function { params, ret } => {
                let ps: Vec<String> = params.iter().map(ToString::to_string).collect();
                write!(f, "({}) -> {ret}", ps.join(", "))
            }
        }
    }
}

/// Inferred top-level bindings produced by `infer_program` / `check_compile_time`.
#[derive(Debug, Clone, Default)]
pub struct TypeReport {
    pub globals: HashMap<String, Type>,
}

#[derive(Debug, Clone)]
struct FuncSig {
    param_names: Vec<String>,
    param_types: Vec<Option<Type>>,
    has_default: Vec<bool>,
    ret_type: Option<Type>,
}

/// Infer types for all top-level bindings and check tensor shapes and annotations.
pub fn infer_program(program: &Program) -> Result<TypeReport, LuffyError> {
    run_checker(program, false)
}

/// Run compile-time shape and annotation checks before executing a program.
///
/// Tensor shape/dtype errors and explicit annotation mismatches are rejected
/// before runtime, while dynamic unannotated scalar programs keep runtime
/// Python semantics.
pub fn check_compile_time(program: &Program) -> Result<TypeReport, LuffyError> {
    run_checker(program, true)
}

fn run_checker(program: &Program, allow_dynamic_scalars: bool) -> Result<TypeReport, LuffyError> {
    let mut checker = Checker {
        scopes: vec![HashMap::new()],
        funcs: HashMap::new(),
        allow_dynamic_scalars,
    };
    checker.check_block(&program.statements, None)?;
    let globals = checker.scopes.pop().unwrap_or_default();
    Ok(TypeReport { globals })
}

struct Checker {
    scopes: Vec<HashMap<String, Type>>,
    funcs: HashMap<String, FuncSig>,
    allow_dynamic_scalars: bool,
}

impl Checker {
    fn lookup(&self, name: &str) -> Option<Type> {
        for scope in self.scopes.iter().rev() {
            if let Some(ty) = scope.get(name) {
                return Some(ty.clone());
            }
        }
        None
    }

    fn assign(&mut self, name: String, ty: Type) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, ty);
        }
    }

    fn check_block(
        &mut self,
        stmts: &[Stmt],
        expected_ret: Option<&Type>,
    ) -> Result<Option<Type>, LuffyError> {
        let mut returned: Option<Type> = None;
        for stmt in stmts {
            if let Some(ty) = self.check_stmt(stmt, expected_ret)? {
                returned = Some(match returned {
                    Some(prev) => unify_types(&prev, &ty),
                    None => ty,
                });
            }
        }
        Ok(returned)
    }

    fn check_stmt(
        &mut self,
        stmt: &Stmt,
        expected_ret: Option<&Type>,
    ) -> Result<Option<Type>, LuffyError> {
        match &stmt.kind {
            StmtKind::Expr(expr) => {
                self.infer_expr(expr)?;
                Ok(None)
            }
            StmtKind::Assign { target, value } => {
                let val_ty = self.infer_expr(value)?;
                if let AssignTarget::Var { name, .. } = target {
                    self.assign(name.clone(), val_ty);
                } else if let AssignTarget::Index { target, index, .. } = target {
                    self.infer_expr(target)?;
                    self.infer_expr(index)?;
                }
                Ok(None)
            }
            StmtKind::AnnAssign {
                target,
                annotation,
                value,
                ..
            } => {
                let expected = resolve_type_expr(annotation)?;
                let actual = self.infer_expr(value)?;
                check_assignable(&expected, &actual, value.span, "type annotation")?;
                self.assign(target.clone(), expected);
                Ok(None)
            }
            StmtKind::AugAssign { target, op, value } => {
                let rhs = self.infer_expr(value)?;
                if let AssignTarget::Var { name, span } = target {
                    let lhs = self.lookup(name).unwrap_or(Type::Unknown);
                    let result = self.check_binary(*op, &lhs, &rhs, *span)?;
                    self.assign(name.clone(), result);
                } else if let AssignTarget::Index { target, index, .. } = target {
                    self.infer_expr(target)?;
                    self.infer_expr(index)?;
                }
                Ok(None)
            }
            StmtKind::If {
                branches,
                else_body,
            } => {
                let mut ret_ty: Option<Type> = None;
                for (cond, body) in branches {
                    self.infer_expr(cond)?;
                    if let Some(r) = self.check_block(body, expected_ret)? {
                        ret_ty = Some(match ret_ty {
                            Some(prev) => unify_types(&prev, &r),
                            None => r,
                        });
                    }
                }
                if !else_body.is_empty()
                    && let Some(r) = self.check_block(else_body, expected_ret)?
                {
                    ret_ty = Some(match ret_ty {
                        Some(prev) => unify_types(&prev, &r),
                        None => r,
                    });
                }
                Ok(ret_ty)
            }
            StmtKind::While { condition, body } => {
                self.infer_expr(condition)?;
                self.check_block(body, expected_ret)
            }
            StmtKind::For {
                target,
                iterable,
                body,
                ..
            } => {
                let iter_ty = self.infer_expr(iterable)?;
                let elem_ty = match iter_ty {
                    Type::List(elem) => *elem,
                    Type::Str => Type::Str,
                    _ => Type::Unknown,
                };
                self.assign(target.clone(), elem_ty);
                self.check_block(body, expected_ret)
            }
            StmtKind::Def {
                name,
                params,
                return_type,
                body,
                ..
            } => {
                let mut param_names = Vec::with_capacity(params.len());
                let mut param_types = Vec::with_capacity(params.len());
                let mut has_default = Vec::with_capacity(params.len());
                let mut fn_param_tys = Vec::with_capacity(params.len());

                for p in params {
                    param_names.push(p.name.clone());
                    has_default.push(p.default.is_some());
                    let ann_ty = match &p.annotation {
                        Some(ann) => Some(resolve_type_expr(ann)?),
                        None => None,
                    };
                    if let Some(default_expr) = &p.default {
                        let def_ty = self.infer_expr(default_expr)?;
                        if let Some(expected) = &ann_ty {
                            check_assignable(
                                expected,
                                &def_ty,
                                default_expr.span,
                                "default argument annotation",
                            )?;
                        }
                    }
                    fn_param_tys.push(ann_ty.clone().unwrap_or(Type::Unknown));
                    param_types.push(ann_ty);
                }

                let ret_ann = match return_type {
                    Some(ann) => Some(resolve_type_expr(ann)?),
                    None => None,
                };

                let sig = FuncSig {
                    param_names: param_names.clone(),
                    param_types: param_types.clone(),
                    has_default,
                    ret_type: ret_ann.clone(),
                };
                self.funcs.insert(name.clone(), sig);
                self.assign(
                    name.clone(),
                    Type::Function {
                        params: fn_param_tys.clone(),
                        ret: Box::new(ret_ann.clone().unwrap_or(Type::Unknown)),
                    },
                );

                // Check function body in an inner scope
                self.scopes.push(HashMap::new());
                for (pname, pty) in param_names.into_iter().zip(fn_param_tys) {
                    self.assign(pname, pty);
                }
                let inferred_ret = self.check_block(body, ret_ann.as_ref())?;
                self.scopes.pop();

                let final_ret = match (ret_ann, inferred_ret) {
                    (Some(ann), _) => ann,
                    (None, Some(r)) => r,
                    (None, None) => Type::None,
                };
                self.assign(
                    name.clone(),
                    Type::Function {
                        params: param_types
                            .into_iter()
                            .map(|t| t.unwrap_or(Type::Unknown))
                            .collect(),
                        ret: Box::new(final_ret.clone()),
                    },
                );
                if let Some(sig) = self.funcs.get_mut(name)
                    && sig.ret_type.is_none()
                {
                    sig.ret_type = Some(final_ret);
                }
                Ok(None)
            }
            StmtKind::Return { value } => {
                let ty = match value {
                    Some(expr) => self.infer_expr(expr)?,
                    None => Type::None,
                };
                if let Some(expected) = expected_ret {
                    check_assignable(expected, &ty, stmt.span, "return type annotation")?;
                }
                Ok(Some(ty))
            }
            StmtKind::Break | StmtKind::Continue | StmtKind::Pass | StmtKind::Budget { .. } => {
                Ok(None)
            }
        }
    }

    fn infer_expr(&mut self, expr: &Expr) -> Result<Type, LuffyError> {
        match &expr.kind {
            ExprKind::Int(_) => Ok(Type::Int),
            ExprKind::Float(_) => Ok(Type::Float),
            ExprKind::Str(_) | ExprKind::FString(_) => Ok(Type::Str),
            ExprKind::Bool(_) => Ok(Type::Bool),
            ExprKind::None | ExprKind::Auto => Ok(Type::None),
            ExprKind::Ident(name) => Ok(self.lookup(name).unwrap_or(Type::Unknown)),
            ExprKind::List(items) => {
                if items.is_empty() {
                    return Ok(Type::List(Box::new(Type::Unknown)));
                }
                let mut elem_ty = self.infer_expr(&items[0])?;
                for item in &items[1..] {
                    let next_ty = self.infer_expr(item)?;
                    elem_ty = unify_types(&elem_ty, &next_ty);
                }
                Ok(Type::List(Box::new(elem_ty)))
            }
            ExprKind::ListComp {
                element,
                target,
                iterable,
                condition,
                ..
            } => {
                let iter_ty = self.infer_expr(iterable)?;
                let item_ty = match iter_ty {
                    Type::List(elem) => *elem,
                    Type::Str => Type::Str,
                    _ => Type::Unknown,
                };
                self.scopes.push(HashMap::new());
                self.assign(target.clone(), item_ty);
                if let Some(cond) = condition {
                    self.infer_expr(cond)?;
                }
                let out_elem = self.infer_expr(element)?;
                self.scopes.pop();
                Ok(Type::List(Box::new(out_elem)))
            }
            ExprKind::Unary { operand, .. } => {
                let ty = self.infer_expr(operand)?;
                match ty {
                    Type::Int | Type::Bool => Ok(Type::Int),
                    Type::Float => Ok(Type::Float),
                    Type::Unknown => Ok(Type::Unknown),
                    other => {
                        if self.allow_dynamic_scalars {
                            Ok(Type::Unknown)
                        } else {
                            Err(LuffyError::type_err(
                                format!("unary '-' cannot be applied to '{other}'"),
                                expr.span,
                            ))
                        }
                    }
                }
            }
            ExprKind::Binary { op, left, right } => {
                let l = self.infer_expr(left)?;
                let r = self.infer_expr(right)?;
                self.check_binary(*op, &l, &r, expr.span)
            }
            ExprKind::BoolOp { left, right, .. } => {
                let l = self.infer_expr(left)?;
                let r = self.infer_expr(right)?;
                Ok(unify_types(&l, &r))
            }
            ExprKind::Compare {
                left, comparators, ..
            } => {
                self.infer_expr(left)?;
                for comp in comparators {
                    self.infer_expr(comp)?;
                }
                Ok(Type::Bool)
            }
            ExprKind::Not(operand) => {
                self.infer_expr(operand)?;
                Ok(Type::Bool)
            }
            ExprKind::IfExpr {
                condition,
                then_expr,
                else_expr,
            } => {
                self.infer_expr(condition)?;
                let a = self.infer_expr(then_expr)?;
                let b = self.infer_expr(else_expr)?;
                Ok(unify_types(&a, &b))
            }
            ExprKind::Index { target, index } => {
                let t = self.infer_expr(target)?;
                self.infer_expr(index)?;
                match t {
                    Type::Str => Ok(Type::Str),
                    Type::List(elem) => Ok(*elem),
                    _ => Ok(Type::Unknown),
                }
            }
            ExprKind::Slice { target, start, end } => {
                let t = self.infer_expr(target)?;
                if let Some(s) = start {
                    self.infer_expr(s)?;
                }
                if let Some(e) = end {
                    self.infer_expr(e)?;
                }
                match t {
                    Type::Str => Ok(Type::Str),
                    Type::List(elem) => Ok(Type::List(elem)),
                    _ => Ok(Type::Unknown),
                }
            }
            ExprKind::Attr { target, .. } => {
                self.infer_expr(target)?;
                Ok(Type::Unknown)
            }
            ExprKind::Call { callee, args } => self.infer_call(callee, args, expr.span),
        }
    }

    fn check_binary(
        &self,
        op: BinOp,
        left: &Type,
        right: &Type,
        span: Span,
    ) -> Result<Type, LuffyError> {
        if let (Type::Tensor(a), Type::Tensor(b)) = (left, right) {
            if op == BinOp::Add {
                return check_tensor_add(a, b, span);
            }
            return Err(LuffyError::type_err(
                format!("unsupported tensor operator for {a} and {b}"),
                span,
            ));
        }
        if matches!(left, Type::Tensor(_)) || matches!(right, Type::Tensor(_)) {
            return Err(LuffyError::type_err(
                format!("cannot combine '{left}' and '{right}' with binary operator"),
                span,
            ));
        }
        if *left == Type::Unknown || *right == Type::Unknown {
            return Ok(Type::Unknown);
        }
        match op {
            BinOp::Add => match (left, right) {
                (Type::Int, Type::Int)
                | (Type::Int, Type::Bool)
                | (Type::Bool, Type::Int)
                | (Type::Bool, Type::Bool) => Ok(Type::Int),
                (Type::Float, Type::Int | Type::Float | Type::Bool)
                | (Type::Int | Type::Bool, Type::Float) => Ok(Type::Float),
                (Type::Str, Type::Str) => Ok(Type::Str),
                (Type::List(a), Type::List(b)) => Ok(Type::List(Box::new(unify_types(a, b)))),
                _ if self.allow_dynamic_scalars => Ok(Type::Unknown),
                _ => Err(LuffyError::type_err(
                    format!("unsupported operand types for +: '{left}' and '{right}'"),
                    span,
                )),
            },
            BinOp::Sub | BinOp::Mod | BinOp::Pow => match (left, right) {
                (Type::Int | Type::Bool, Type::Int | Type::Bool) => Ok(Type::Int),
                (Type::Float, Type::Int | Type::Float | Type::Bool)
                | (Type::Int | Type::Bool, Type::Float) => Ok(Type::Float),
                _ if self.allow_dynamic_scalars => Ok(Type::Unknown),
                _ => Err(LuffyError::type_err(
                    format!("unsupported operand types for arithmetic: '{left}' and '{right}'"),
                    span,
                )),
            },
            BinOp::Mul => match (left, right) {
                (Type::Int | Type::Bool, Type::Int | Type::Bool) => Ok(Type::Int),
                (Type::Float, Type::Int | Type::Float | Type::Bool)
                | (Type::Int | Type::Bool, Type::Float) => Ok(Type::Float),
                (Type::Str, Type::Int | Type::Bool) | (Type::Int | Type::Bool, Type::Str) => {
                    Ok(Type::Str)
                }
                (Type::List(elem), Type::Int | Type::Bool)
                | (Type::Int | Type::Bool, Type::List(elem)) => Ok(Type::List(elem.clone())),
                _ if self.allow_dynamic_scalars => Ok(Type::Unknown),
                _ => Err(LuffyError::type_err(
                    format!("unsupported operand types for *: '{left}' and '{right}'"),
                    span,
                )),
            },
            BinOp::Div => match (left, right) {
                (Type::Int | Type::Float | Type::Bool, Type::Int | Type::Float | Type::Bool) => {
                    Ok(Type::Float)
                }
                _ if self.allow_dynamic_scalars => Ok(Type::Unknown),
                _ => Err(LuffyError::type_err(
                    format!("unsupported operand types for /: '{left}' and '{right}'"),
                    span,
                )),
            },
            BinOp::FloorDiv => match (left, right) {
                (Type::Int | Type::Bool, Type::Int | Type::Bool) => Ok(Type::Int),
                (Type::Float, Type::Int | Type::Float | Type::Bool)
                | (Type::Int | Type::Bool, Type::Float) => Ok(Type::Float),
                _ if self.allow_dynamic_scalars => Ok(Type::Unknown),
                _ => Err(LuffyError::type_err(
                    format!("unsupported operand types for //: '{left}' and '{right}'"),
                    span,
                )),
            },
        }
    }

    fn infer_call(&mut self, callee: &Expr, args: &[Arg], span: Span) -> Result<Type, LuffyError> {
        if let ExprKind::Attr { target, name } = &callee.kind {
            let receiver_ty = self.infer_expr(target)?;
            let mut arg_tys = Vec::with_capacity(args.len());
            for a in args {
                arg_tys.push(self.infer_expr(&a.value)?);
            }
            return self.infer_method(&receiver_ty, name, args, &arg_tys, span);
        }

        let ExprKind::Ident(name) = &callee.kind else {
            self.infer_expr(callee)?;
            for a in args {
                self.infer_expr(&a.value)?;
            }
            return Ok(Type::Unknown);
        };

        let mut arg_tys = Vec::with_capacity(args.len());
        for a in args {
            arg_tys.push(self.infer_expr(&a.value)?);
        }

        if let Some(sig) = self.funcs.get(name).cloned() {
            return check_user_call(name, &sig, args, &arg_tys, self.allow_dynamic_scalars, span);
        }

        self.infer_builtin_call(name, args, &arg_tys, span)
    }

    fn infer_method(
        &self,
        receiver: &Type,
        name: &str,
        args: &[Arg],
        arg_tys: &[Type],
        span: Span,
    ) -> Result<Type, LuffyError> {
        match receiver {
            Type::Str => match name {
                "upper" | "lower" | "strip" | "join" | "replace" => Ok(Type::Str),
                "split" => Ok(Type::List(Box::new(Type::Str))),
                _ => Ok(Type::Unknown),
            },
            Type::List(_) => match name {
                "append" => Ok(Type::None),
                _ => Ok(Type::Unknown),
            },
            Type::Tensor(t) => match name {
                "shape" => Ok(Type::List(Box::new(Type::Int))),
                "tolist" => Ok(Type::List(Box::new(Type::Unknown))),
                "sum" | "mean" => {
                    if t.dtype != TensorDType::Float {
                        return Err(LuffyError::type_err(
                            format!("method '{name}' requires a Float tensor, got {t}"),
                            span,
                        ));
                    }
                    Ok(Type::Tensor(TensorType {
                        dtype: TensorDType::Float,
                        shape: vec![Dim::Const(1)],
                    }))
                }
                "softmax" => {
                    let dim_arg = args.first().map(|a| &a.value);
                    check_softmax(t, dim_arg, span)
                }
                "reshape" => {
                    let Some(shape_arg) = args.first() else {
                        return Err(LuffyError::type_err(
                            "reshape() requires a target shape list",
                            span,
                        ));
                    };
                    check_reshape(t, &shape_arg.value, span)
                }
                "backward" => check_backward(t, span),
                "require_grad" => Ok(Type::Tensor(t.clone())),
                _ => Err(LuffyError::type_err(
                    format!("'{t}' has no method '{name}'"),
                    span,
                )),
            },
            Type::GradStore => match name {
                "grad" => {
                    let Some(arg_ty) = arg_tys.first() else {
                        return Err(LuffyError::type_err(
                            "grad() requires a tensor argument",
                            span,
                        ));
                    };
                    match arg_ty {
                        Type::Tensor(t) => Ok(Type::Tensor(t.clone())),
                        Type::Unknown => Ok(Type::Unknown),
                        other => Err(LuffyError::type_err(
                            format!("grad() expects a Float tensor, got '{other}'"),
                            span,
                        )),
                    }
                }
                _ => Err(LuffyError::type_err(
                    format!("'GradStore' has no method '{name}'"),
                    span,
                )),
            },
            _ => Ok(Type::Unknown),
        }
    }

    fn infer_builtin_call(
        &self,
        name: &str,
        args: &[Arg],
        arg_tys: &[Type],
        span: Span,
    ) -> Result<Type, LuffyError> {
        match name {
            "print" => Ok(Type::None),
            "len" => Ok(Type::Int),
            "range" => Ok(Type::List(Box::new(Type::Int))),
            "str" => Ok(Type::Str),
            "int" => Ok(Type::Int),
            "float" => Ok(Type::Float),
            "bool" => Ok(Type::Bool),
            "abs" => Ok(arg_tys.first().cloned().unwrap_or(Type::Unknown)),
            "min" | "max" => Ok(arg_tys.first().cloned().unwrap_or(Type::Unknown)),
            "sum" => match arg_tys.first() {
                Some(Type::Tensor(t)) => {
                    if t.dtype != TensorDType::Float {
                        return Err(LuffyError::type_err(
                            format!("sum() requires a Float tensor, got {t}"),
                            span,
                        ));
                    }
                    Ok(Type::Tensor(TensorType {
                        dtype: TensorDType::Float,
                        shape: vec![Dim::Const(1)],
                    }))
                }
                Some(Type::List(elem)) => Ok((**elem).clone()),
                _ => Ok(Type::Unknown),
            },
            "mean" => match arg_tys.first() {
                Some(Type::Tensor(t)) => {
                    if t.dtype != TensorDType::Float {
                        return Err(LuffyError::type_err(
                            format!("mean() requires a Float tensor, got {t}"),
                            span,
                        ));
                    }
                    Ok(Type::Tensor(TensorType {
                        dtype: TensorDType::Float,
                        shape: vec![Dim::Const(1)],
                    }))
                }
                Some(Type::Unknown) => Ok(Type::Tensor(TensorType {
                    dtype: TensorDType::Float,
                    shape: vec![Dim::Const(1)],
                })),
                Some(other) => Err(LuffyError::type_err(
                    format!("mean() expects a Float tensor, got '{other}'"),
                    span,
                )),
                None => Err(LuffyError::type_err("mean() requires 1 argument", span)),
            },
            "tensor" => {
                let Some(data_arg) = args.first() else {
                    return Err(LuffyError::type_err(
                        "tensor() requires a data list argument",
                        span,
                    ));
                };
                if let Some(shape) = infer_nested_list_shape(&data_arg.value, false, span)? {
                    return Ok(Type::Tensor(TensorType {
                        dtype: TensorDType::Float,
                        shape: shape.into_iter().map(Dim::Const).collect(),
                    }));
                }
                Ok(Type::Unknown)
            }
            "int_tensor" => {
                let Some(data_arg) = args.first() else {
                    return Err(LuffyError::type_err(
                        "int_tensor() requires a data list argument",
                        span,
                    ));
                };
                if let Some(shape) = infer_nested_list_shape(&data_arg.value, true, span)? {
                    if !(1..=2).contains(&shape.len()) {
                        return Err(LuffyError::type_err(
                            format!("int_tensor() supports 1D or 2D lists, got {}D", shape.len()),
                            data_arg.span,
                        ));
                    }
                    return Ok(Type::Tensor(TensorType {
                        dtype: TensorDType::Int,
                        shape: shape.into_iter().map(Dim::Const).collect(),
                    }));
                }
                Ok(Type::Unknown)
            }
            "zeros" | "ones" => {
                let Some(shape_arg) = args.first() else {
                    return Err(LuffyError::type_err(
                        format!("{name}() requires a shape list argument"),
                        span,
                    ));
                };
                if let Some(shape) = extract_const_shape(&shape_arg.value, span)? {
                    return Ok(Type::Tensor(TensorType {
                        dtype: TensorDType::Float,
                        shape: shape.into_iter().map(Dim::Const).collect(),
                    }));
                }
                Ok(Type::Unknown)
            }
            "matmul" => {
                if arg_tys.len() != 2 {
                    return Err(LuffyError::type_err(
                        format!("matmul() expects 2 arguments, got {}", arg_tys.len()),
                        span,
                    ));
                }
                match (&arg_tys[0], &arg_tys[1]) {
                    (Type::Tensor(a), Type::Tensor(b)) => check_matmul(a, b, span),
                    (Type::Unknown, _) | (_, Type::Unknown) => Ok(Type::Unknown),
                    (a, b) => Err(LuffyError::type_err(
                        format!("matmul() expects two Float tensors, got '{a}' and '{b}'"),
                        span,
                    )),
                }
            }
            "add" => {
                if arg_tys.len() != 2 {
                    return Err(LuffyError::type_err(
                        format!("add() expects 2 arguments, got {}", arg_tys.len()),
                        span,
                    ));
                }
                match (&arg_tys[0], &arg_tys[1]) {
                    (Type::Tensor(a), Type::Tensor(b)) => check_tensor_add(a, b, span),
                    (Type::Unknown, _) | (_, Type::Unknown) => Ok(Type::Unknown),
                    (a, b) => Err(LuffyError::type_err(
                        format!("add() expects two Float tensors, got '{a}' and '{b}'"),
                        span,
                    )),
                }
            }
            "softmax" => {
                let Some(x_ty) = arg_tys.first() else {
                    return Err(LuffyError::type_err(
                        "softmax() expects at least 1 argument",
                        span,
                    ));
                };
                let dim_arg = args.get(1).map(|a| &a.value);
                match x_ty {
                    Type::Tensor(t) => check_softmax(t, dim_arg, span),
                    Type::Unknown => Ok(Type::Unknown),
                    other => Err(LuffyError::type_err(
                        format!("softmax() expects a Float tensor, got '{other}'"),
                        span,
                    )),
                }
            }
            "layer_norm" => {
                if arg_tys.len() < 2 {
                    return Err(LuffyError::type_err(
                        "layer_norm() requires at least (x, gamma)",
                        span,
                    ));
                }
                let x = match &arg_tys[0] {
                    Type::Tensor(t) => t,
                    Type::Unknown => return Ok(Type::Unknown),
                    other => {
                        return Err(LuffyError::type_err(
                            format!("layer_norm() expects a Float tensor for x, got '{other}'"),
                            span,
                        ));
                    }
                };
                let gamma = match &arg_tys[1] {
                    Type::Tensor(t) => t,
                    Type::Unknown => return Ok(Type::Tensor(x.clone())),
                    other => {
                        return Err(LuffyError::type_err(
                            format!(
                                "layer_norm() expects a 1D Float tensor for gamma, got '{other}'"
                            ),
                            span,
                        ));
                    }
                };
                let beta = match arg_tys.get(2) {
                    Some(Type::Tensor(t)) => Some(t),
                    Some(Type::None) | None => None,
                    Some(Type::Unknown) => None,
                    Some(other) => {
                        return Err(LuffyError::type_err(
                            format!(
                                "layer_norm() beta must be a 1D Float tensor or None, got '{other}'"
                            ),
                            span,
                        ));
                    }
                };
                check_layer_norm(x, gamma, beta, span)
            }
            "embedding" => {
                if arg_tys.len() != 2 {
                    return Err(LuffyError::type_err(
                        format!("embedding() expects 2 arguments, got {}", arg_tys.len()),
                        span,
                    ));
                }
                match (&arg_tys[0], &arg_tys[1]) {
                    (Type::Tensor(w), Type::Tensor(idx)) => check_embedding(w, idx, span),
                    (Type::Unknown, _) | (_, Type::Unknown) => Ok(Type::Unknown),
                    (w, idx) => Err(LuffyError::type_err(
                        format!(
                            "embedding() expects (Float[vocab, dim], Int[batch, seq]), got ('{w}', '{idx}')"
                        ),
                        span,
                    )),
                }
            }
            "cross_entropy" => {
                if arg_tys.len() != 2 {
                    return Err(LuffyError::type_err(
                        format!("cross_entropy() expects 2 arguments, got {}", arg_tys.len()),
                        span,
                    ));
                }
                match (&arg_tys[0], &arg_tys[1]) {
                    (Type::Tensor(logits), Type::Tensor(targets)) => {
                        check_cross_entropy(logits, targets, span)
                    }
                    (Type::Unknown, _) | (_, Type::Unknown) => Ok(Type::Tensor(TensorType {
                        dtype: TensorDType::Float,
                        shape: vec![Dim::Const(1)],
                    })),
                    (l, t) => Err(LuffyError::type_err(
                        format!(
                            "cross_entropy() expects (Float[N, C], Int[N]), got ('{l}', '{t}')"
                        ),
                        span,
                    )),
                }
            }
            "backward" => {
                let Some(loss_ty) = arg_tys.first() else {
                    return Err(LuffyError::type_err("backward() requires 1 argument", span));
                };
                match loss_ty {
                    Type::Tensor(t) => check_backward(t, span),
                    Type::Unknown => Ok(Type::GradStore),
                    other => Err(LuffyError::type_err(
                        format!("backward() expects a scalar Float tensor, got '{other}'"),
                        span,
                    )),
                }
            }
            "grad" => {
                if arg_tys.len() != 2 {
                    return Err(LuffyError::type_err(
                        format!("grad() expects 2 arguments, got {}", arg_tys.len()),
                        span,
                    ));
                }
                match (&arg_tys[0], &arg_tys[1]) {
                    (Type::GradStore | Type::Unknown, Type::Tensor(t)) => {
                        Ok(Type::Tensor(t.clone()))
                    }
                    (Type::GradStore | Type::Unknown, Type::Unknown) => Ok(Type::Unknown),
                    (g, t) => Err(LuffyError::type_err(
                        format!("grad() expects (GradStore, Float tensor), got ('{g}', '{t}')"),
                        span,
                    )),
                }
            }
            "reshape" => {
                if arg_tys.len() != 2 {
                    return Err(LuffyError::type_err(
                        format!("reshape() expects 2 arguments, got {}", arg_tys.len()),
                        span,
                    ));
                }
                match &arg_tys[0] {
                    Type::Tensor(t) => check_reshape(t, &args[1].value, span),
                    Type::Unknown => Ok(Type::Unknown),
                    other => Err(LuffyError::type_err(
                        format!("reshape() expects a Float tensor, got '{other}'"),
                        span,
                    )),
                }
            }
            "shape" => Ok(Type::List(Box::new(Type::Int))),
            "tolist" => Ok(Type::List(Box::new(Type::Unknown))),
            _ => Ok(Type::Unknown),
        }
    }
}

fn resolve_type_expr(ann: &TypeExpr) -> Result<Type, LuffyError> {
    match ann {
        TypeExpr::Named { name, span } => match name.as_str() {
            "int" => Ok(Type::Int),
            "float" => Ok(Type::Float),
            "bool" => Ok(Type::Bool),
            "str" => Ok(Type::Str),
            "None" => Ok(Type::None),
            "GradStore" => Ok(Type::GradStore),
            "list" => Ok(Type::List(Box::new(Type::Unknown))),
            other => Err(LuffyError::type_err(
                format!("unknown type name '{other}' in annotation"),
                *span,
            )),
        },
        TypeExpr::List { element, .. } => Ok(Type::List(Box::new(resolve_type_expr(element)?))),
        TypeExpr::Tensor { dtype, dims, span } => {
            let dt = match dtype.as_str() {
                "Float" => TensorDType::Float,
                "Int" => TensorDType::Int,
                other => {
                    return Err(LuffyError::type_err(
                        format!("unknown tensor dtype '{other}'"),
                        *span,
                    ));
                }
            };
            if !(1..=4).contains(&dims.len()) {
                return Err(LuffyError::type_err(
                    format!(
                        "tensor annotation rank {} must be between 1 and 4",
                        dims.len()
                    ),
                    *span,
                ));
            }
            let shape = dims
                .iter()
                .map(|d| match d {
                    ShapeDim::Const(n) => Dim::Const(*n),
                    ShapeDim::Sym(s) => Dim::Sym(s.clone()),
                })
                .collect();
            Ok(Type::Tensor(TensorType { dtype: dt, shape }))
        }
    }
}

fn unify_types(a: &Type, b: &Type) -> Type {
    if a == b {
        return a.clone();
    }
    match (a, b) {
        (Type::Unknown, _) | (_, Type::Unknown) => Type::Unknown,
        (Type::Int, Type::Float) | (Type::Float, Type::Int) => Type::Float,
        (Type::List(x), Type::List(y)) => Type::List(Box::new(unify_types(x, y))),
        _ => Type::Unknown,
    }
}

fn check_assignable(
    expected: &Type,
    actual: &Type,
    span: Span,
    context: &str,
) -> Result<(), LuffyError> {
    if *actual == Type::Unknown || *expected == Type::Unknown {
        return Ok(());
    }
    match (expected, actual) {
        (a, b) if a == b => Ok(()),
        (Type::Float, Type::Int) => Ok(()),
        (Type::List(e), Type::List(a)) => check_assignable(e, a, span, context),
        (Type::Tensor(exp), Type::Tensor(act)) => {
            if exp.dtype != act.dtype || exp.shape.len() != act.shape.len() {
                return Err(LuffyError::type_err(
                    format!("{context} mismatch: expected {exp}, got {act}"),
                    span,
                ));
            }
            let mut syms: HashMap<String, usize> = HashMap::new();
            for (ed, ad) in exp.shape.iter().zip(act.shape.iter()) {
                match (ed, ad) {
                    (Dim::Const(e), Dim::Const(a)) if e != a => {
                        return Err(LuffyError::type_err(
                            format!("{context} shape mismatch: expected {exp}, got {act}"),
                            span,
                        ));
                    }
                    (Dim::Sym(name), Dim::Const(a)) => {
                        if let Some(&prev) = syms.get(name)
                            && prev != *a
                        {
                            return Err(LuffyError::type_err(
                                format!(
                                    "{context} shape mismatch for '{name}': expected {prev}, got {a} ({exp} vs {act})"
                                ),
                                span,
                            ));
                        }
                        syms.insert(name.clone(), *a);
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        _ => Err(LuffyError::type_err(
            format!("{context} mismatch: expected '{expected}', got '{actual}'"),
            span,
        )),
    }
}

fn check_user_call(
    name: &str,
    sig: &FuncSig,
    args: &[Arg],
    arg_tys: &[Type],
    allow_dynamic_scalars: bool,
    span: Span,
) -> Result<Type, LuffyError> {
    let has_param_annotations = sig.param_types.iter().any(Option::is_some);
    if allow_dynamic_scalars && !has_param_annotations {
        return Ok(sig.ret_type.clone().unwrap_or(Type::Unknown));
    }
    let mut syms: HashMap<String, Dim> = HashMap::new();
    let mut bound_count = 0usize;
    for (idx, (arg, arg_ty)) in args.iter().zip(arg_tys.iter()).enumerate() {
        let param_idx = if let Some(kw) = &arg.name {
            sig.param_names
                .iter()
                .position(|p| p == kw)
                .ok_or_else(|| {
                    LuffyError::type_err(
                        format!("function '{name}' got an unexpected keyword argument '{kw}'"),
                        arg.span,
                    )
                })?
        } else {
            if idx >= sig.param_names.len() {
                return Err(LuffyError::type_err(
                    format!(
                        "function '{name}' takes at most {} arguments, got {}",
                        sig.param_names.len(),
                        args.len()
                    ),
                    span,
                ));
            }
            idx
        };
        bound_count += 1;
        if let Some(expected) = &sig.param_types[param_idx] {
            match_call_type(expected, arg_ty, &mut syms, arg.span)?;
        }
    }
    let required = sig.has_default.iter().filter(|&&d| !d).count();
    if bound_count < required && args.iter().all(|a| a.name.is_none()) {
        return Err(LuffyError::type_err(
            format!("function '{name}' expects at least {required} arguments, got {bound_count}"),
            span,
        ));
    }
    let ret = sig.ret_type.clone().unwrap_or(Type::Unknown);
    Ok(substitute_syms(&ret, &syms))
}

fn match_call_type(
    expected: &Type,
    actual: &Type,
    syms: &mut HashMap<String, Dim>,
    span: Span,
) -> Result<(), LuffyError> {
    if *actual == Type::Unknown || *expected == Type::Unknown {
        return Ok(());
    }
    match (expected, actual) {
        (Type::Tensor(exp), Type::Tensor(act)) => {
            if exp.dtype != act.dtype || exp.shape.len() != act.shape.len() {
                return Err(LuffyError::type_err(
                    format!("argument type mismatch: expected {exp}, got {act}"),
                    span,
                ));
            }
            for (ed, ad) in exp.shape.iter().zip(act.shape.iter()) {
                match (ed, ad) {
                    (Dim::Const(e), Dim::Const(a)) if e != a => {
                        return Err(LuffyError::type_err(
                            format!("argument shape mismatch: expected {exp}, got {act}"),
                            span,
                        ));
                    }
                    (Dim::Sym(name), actual_dim) if *actual_dim != Dim::Unknown => {
                        if let Some(prev) = syms.get(name) {
                            if *prev != *actual_dim {
                                return Err(LuffyError::type_err(
                                    format!(
                                        "shape parameter '{name}' mismatch: got {prev} and {actual_dim}"
                                    ),
                                    span,
                                ));
                            }
                        } else {
                            syms.insert(name.clone(), actual_dim.clone());
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        (Type::List(e), Type::List(a)) => match_call_type(e, a, syms, span),
        _ => check_assignable(expected, actual, span, "argument type"),
    }
}

fn substitute_syms(ty: &Type, syms: &HashMap<String, Dim>) -> Type {
    match ty {
        Type::Tensor(t) => Type::Tensor(TensorType {
            dtype: t.dtype,
            shape: t
                .shape
                .iter()
                .map(|d| match d {
                    Dim::Sym(s) => syms.get(s).cloned().unwrap_or_else(|| d.clone()),
                    other => other.clone(),
                })
                .collect(),
        }),
        Type::List(elem) => Type::List(Box::new(substitute_syms(elem, syms))),
        other => other.clone(),
    }
}

fn dims_compatible(a: &Dim, b: &Dim) -> bool {
    match (a, b) {
        (Dim::Unknown, _) | (_, Dim::Unknown) => true,
        (Dim::Const(x), Dim::Const(y)) => x == y,
        (Dim::Sym(x), Dim::Sym(y)) => x == y,
        // Symbolic dim compared against concrete dim could match at call time unless
        // bound in the same scope; only flag clear mismatches (Const vs Const or Sym vs Sym).
        (Dim::Sym(_), Dim::Const(_)) | (Dim::Const(_), Dim::Sym(_)) => false,
    }
}

fn check_matmul(a: &TensorType, b: &TensorType, span: Span) -> Result<Type, LuffyError> {
    if a.dtype != TensorDType::Float || b.dtype != TensorDType::Float {
        return Err(LuffyError::type_err(
            format!("matmul() requires two Float tensors, got {a} and {b}"),
            span,
        ));
    }
    if a.shape.len() != b.shape.len() || a.shape.len() < 2 {
        return Err(LuffyError::type_err(
            format!("matmul() rank mismatch: {a} and {b} (need matching rank >= 2)"),
            span,
        ));
    }
    let rank = a.shape.len();
    let k_left = &a.shape[rank - 1];
    let k_right = &b.shape[rank - 2];
    if !dims_compatible(k_left, k_right) {
        return Err(LuffyError::type_err(
            format!("matmul inner dimension mismatch: {a} vs {b} ({k_left} != {k_right})"),
            span,
        ));
    }
    let mut out_shape = Vec::with_capacity(rank);
    for axis in 0..(rank - 2) {
        let da = &a.shape[axis];
        let db = &b.shape[axis];
        if *da == Dim::Const(1) {
            out_shape.push(db.clone());
        } else if *db == Dim::Const(1) || dims_compatible(da, db) {
            out_shape.push(da.clone());
        } else {
            return Err(LuffyError::type_err(
                format!("matmul batch shape mismatch at axis {axis}: {a} vs {b}"),
                span,
            ));
        }
    }
    out_shape.push(a.shape[rank - 2].clone());
    out_shape.push(b.shape[rank - 1].clone());
    Ok(Type::Tensor(TensorType {
        dtype: TensorDType::Float,
        shape: out_shape,
    }))
}

fn check_tensor_add(a: &TensorType, b: &TensorType, span: Span) -> Result<Type, LuffyError> {
    if a.dtype != TensorDType::Float || b.dtype != TensorDType::Float {
        return Err(LuffyError::type_err(
            format!("tensor addition requires two Float tensors, got {a} and {b}"),
            span,
        ));
    }
    if a.shape.len() != b.shape.len() {
        return Err(LuffyError::type_err(
            format!("add rank mismatch: {a} vs {b}"),
            span,
        ));
    }
    let mut out = Vec::with_capacity(a.shape.len());
    for (axis, (da, db)) in a.shape.iter().zip(b.shape.iter()).enumerate() {
        if *da == Dim::Const(1) {
            out.push(db.clone());
        } else if *db == Dim::Const(1) || dims_compatible(da, db) {
            out.push(da.clone());
        } else {
            return Err(LuffyError::type_err(
                format!("add shape mismatch at axis {axis}: {a} vs {b}"),
                span,
            ));
        }
    }
    Ok(Type::Tensor(TensorType {
        dtype: TensorDType::Float,
        shape: out,
    }))
}

fn check_softmax(x: &TensorType, dim_arg: Option<&Expr>, span: Span) -> Result<Type, LuffyError> {
    if x.dtype != TensorDType::Float {
        return Err(LuffyError::type_err(
            format!("softmax() requires a Float tensor, got {x}"),
            span,
        ));
    }
    if let Some(dim_expr) = dim_arg
        && let Some(dim_val) = eval_const_isize(dim_expr)
    {
        let rank = x.shape.len() as isize;
        let resolved = if dim_val < 0 { rank + dim_val } else { dim_val };
        if resolved < 0 || resolved >= rank {
            return Err(LuffyError::type_err(
                format!(
                    "softmax() dimension {dim_val} is out of range for rank-{} tensor {x}",
                    x.shape.len()
                ),
                dim_expr.span,
            ));
        }
    }
    Ok(Type::Tensor(x.clone()))
}

fn check_layer_norm(
    x: &TensorType,
    gamma: &TensorType,
    beta: Option<&TensorType>,
    span: Span,
) -> Result<Type, LuffyError> {
    if x.dtype != TensorDType::Float {
        return Err(LuffyError::type_err(
            format!("layer_norm() requires a Float tensor for x, got {x}"),
            span,
        ));
    }
    let last_dim = x.shape.last().cloned().unwrap_or(Dim::Unknown);
    if gamma.dtype != TensorDType::Float
        || gamma.shape.len() != 1
        || !dims_compatible(&gamma.shape[0], &last_dim)
    {
        return Err(LuffyError::type_err(
            format!("layer_norm() gamma shape mismatch: expected Float[{last_dim}], got {gamma}"),
            span,
        ));
    }
    if let Some(b) = beta
        && (b.dtype != TensorDType::Float
            || b.shape.len() != 1
            || !dims_compatible(&b.shape[0], &last_dim))
    {
        return Err(LuffyError::type_err(
            format!("layer_norm() beta shape mismatch: expected Float[{last_dim}], got {b}"),
            span,
        ));
    }
    Ok(Type::Tensor(x.clone()))
}

fn check_embedding(
    weights: &TensorType,
    indices: &TensorType,
    span: Span,
) -> Result<Type, LuffyError> {
    if weights.dtype != TensorDType::Float || weights.shape.len() != 2 {
        return Err(LuffyError::type_err(
            format!("embedding() weights must be Float[vocab, dim], got {weights}"),
            span,
        ));
    }
    if indices.dtype != TensorDType::Int || indices.shape.len() != 2 {
        return Err(LuffyError::type_err(
            format!("embedding() indices must be Int[batch, seq], got {indices}"),
            span,
        ));
    }
    Ok(Type::Tensor(TensorType {
        dtype: TensorDType::Float,
        shape: vec![
            indices.shape[0].clone(),
            indices.shape[1].clone(),
            weights.shape[1].clone(),
        ],
    }))
}

fn check_cross_entropy(
    logits: &TensorType,
    targets: &TensorType,
    span: Span,
) -> Result<Type, LuffyError> {
    if logits.dtype != TensorDType::Float || logits.shape.len() != 2 {
        return Err(LuffyError::type_err(
            format!("cross_entropy() logits must be Float[N, classes], got {logits}"),
            span,
        ));
    }
    if targets.dtype != TensorDType::Int || targets.shape.len() != 1 {
        return Err(LuffyError::type_err(
            format!("cross_entropy() targets must be Int[N], got {targets}"),
            span,
        ));
    }
    if !dims_compatible(&logits.shape[0], &targets.shape[0]) {
        return Err(LuffyError::type_err(
            format!(
                "cross_entropy() batch size mismatch: logits has {}, targets has {}",
                logits.shape[0], targets.shape[0]
            ),
            span,
        ));
    }
    Ok(Type::Tensor(TensorType {
        dtype: TensorDType::Float,
        shape: vec![Dim::Const(1)],
    }))
}

fn check_backward(loss: &TensorType, span: Span) -> Result<Type, LuffyError> {
    if loss.dtype != TensorDType::Float {
        return Err(LuffyError::type_err(
            format!("backward() requires a scalar Float tensor, got {loss}"),
            span,
        ));
    }
    if loss.shape.iter().all(|d| matches!(d, Dim::Const(_))) {
        let elems: usize = loss
            .shape
            .iter()
            .map(|d| match d {
                Dim::Const(n) => *n,
                _ => 1,
            })
            .product();
        if elems != 1 {
            return Err(LuffyError::type_err(
                format!("backward() requires a scalar tensor with 1 element, got {loss}"),
                span,
            ));
        }
    }
    Ok(Type::GradStore)
}

fn check_reshape(x: &TensorType, shape_expr: &Expr, span: Span) -> Result<Type, LuffyError> {
    if x.dtype != TensorDType::Float {
        return Err(LuffyError::type_err(
            format!("reshape() requires a Float tensor, got {x}"),
            span,
        ));
    }
    let Some(new_dims) = extract_const_shape(shape_expr, span)? else {
        return Ok(Type::Unknown);
    };
    if x.shape.iter().all(|d| matches!(d, Dim::Const(_))) {
        let cur_elems: usize = x
            .shape
            .iter()
            .map(|d| match d {
                Dim::Const(n) => *n,
                _ => 1,
            })
            .product();
        let new_elems: usize = new_dims.iter().product();
        if cur_elems != new_elems {
            return Err(LuffyError::type_err(
                format!(
                    "reshape() shape mismatch: cannot reshape {x} ({cur_elems} elements) into {new_dims:?} ({new_elems} elements)"
                ),
                span,
            ));
        }
    }
    Ok(Type::Tensor(TensorType {
        dtype: TensorDType::Float,
        shape: new_dims.into_iter().map(Dim::Const).collect(),
    }))
}

fn eval_const_isize(expr: &Expr) -> Option<isize> {
    match &expr.kind {
        ExprKind::Int(n) => isize::try_from(*n).ok(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            operand,
        } => eval_const_isize(operand).and_then(|v| v.checked_neg()),
        _ => None,
    }
}

fn extract_const_shape(expr: &Expr, span: Span) -> Result<Option<Vec<usize>>, LuffyError> {
    let ExprKind::List(items) = &expr.kind else {
        return Ok(None);
    };
    if !(1..=4).contains(&items.len()) {
        return Err(LuffyError::type_err(
            format!("tensor shape rank {} must be between 1 and 4", items.len()),
            span,
        ));
    }
    let mut dims = Vec::with_capacity(items.len());
    for item in items {
        let Some(n) = eval_const_isize(item) else {
            return Ok(None);
        };
        if n <= 0 {
            return Err(LuffyError::type_err(
                format!("tensor dimension must be positive, got {n}"),
                item.span,
            ));
        }
        dims.push(n as usize);
    }
    Ok(Some(dims))
}

fn infer_nested_list_shape(
    expr: &Expr,
    int_only: bool,
    span: Span,
) -> Result<Option<Vec<usize>>, LuffyError> {
    let ExprKind::List(items) = &expr.kind else {
        return Ok(None);
    };
    if items.is_empty() {
        return Err(LuffyError::type_err("tensor data cannot be empty", span));
    }
    let first_is_list = matches!(items[0].kind, ExprKind::List(_));
    if !first_is_list {
        for item in items {
            if matches!(item.kind, ExprKind::List(_)) {
                return Err(LuffyError::type_err(
                    "tensor data has ragged nested lists",
                    item.span,
                ));
            }
            if int_only && !is_int_literal(item) && is_float_or_str_literal(item) {
                return Err(LuffyError::type_err(
                    "int_tensor() elements must be integers",
                    item.span,
                ));
            }
        }
        return Ok(Some(vec![items.len()]));
    }

    let Some(first_sub) = infer_nested_list_shape(&items[0], int_only, items[0].span)? else {
        return Ok(None);
    };
    for item in &items[1..] {
        if !matches!(item.kind, ExprKind::List(_)) {
            return Err(LuffyError::type_err(
                "tensor data has ragged nested lists",
                item.span,
            ));
        }
        let Some(sub) = infer_nested_list_shape(item, int_only, item.span)? else {
            return Ok(None);
        };
        if sub != first_sub {
            return Err(LuffyError::type_err(
                format!("tensor data has inconsistent row shapes: {first_sub:?} vs {sub:?}"),
                item.span,
            ));
        }
    }
    let mut shape = Vec::with_capacity(1 + first_sub.len());
    shape.push(items.len());
    shape.extend(first_sub);
    if shape.len() > 4 {
        return Err(LuffyError::type_err(
            format!(
                "tensor rank {} exceeds maximum supported rank 4",
                shape.len()
            ),
            span,
        ));
    }
    Ok(Some(shape))
}

fn is_int_literal(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Int(_) => true,
        ExprKind::Unary {
            op: UnaryOp::Neg,
            operand,
        } => is_int_literal(operand),
        _ => false,
    }
}

fn is_float_or_str_literal(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Bool(_) => true,
        ExprKind::Unary {
            op: UnaryOp::Neg,
            operand,
        } => is_float_or_str_literal(operand),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::parser;

    #[test]
    fn infers_numbers_strings_lists_and_functions() {
        let src = "\
x = 1 + 2
y = x / 2
s = \"hi\"
nums = [1, 2, 3]
def greet(name):
    return f\"hello {name}\"
";
        let program = parser::parse(src).unwrap();
        let report = infer_program(&program).unwrap();
        assert_eq!(report.globals.get("x"), Some(&Type::Int));
        assert_eq!(report.globals.get("y"), Some(&Type::Float));
        assert_eq!(report.globals.get("s"), Some(&Type::Str));
        assert_eq!(
            report.globals.get("nums"),
            Some(&Type::List(Box::new(Type::Int)))
        );
        assert_eq!(
            report.globals.get("greet"),
            Some(&Type::Function {
                params: vec![Type::Unknown],
                ret: Box::new(Type::Str),
            })
        );
    }

    #[test]
    fn infers_and_checks_tensor_shapes_at_compile_time() {
        let ok_src = "\
a = tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
b = zeros([3, 4])
c = matmul(a, b)
bias = ones([1, 4])
out = c + bias
probs = softmax(out, -1)
";
        let program = parser::parse(ok_src).unwrap();
        let report = check_compile_time(&program).unwrap();
        assert_eq!(
            report.globals.get("out"),
            Some(&Type::Tensor(TensorType {
                dtype: TensorDType::Float,
                shape: vec![Dim::Const(2), Dim::Const(4)],
            }))
        );
        assert_eq!(
            report.globals.get("probs"),
            Some(&Type::Tensor(TensorType {
                dtype: TensorDType::Float,
                shape: vec![Dim::Const(2), Dim::Const(4)],
            }))
        );

        let bad_src = "\
a = zeros([2, 3])
b = zeros([4, 2])
c = matmul(a, b)
";
        let bad_program = parser::parse(bad_src).unwrap();
        let err = check_compile_time(&bad_program).unwrap_err();
        assert_eq!(err.kind, crate::lang::error::ErrorKind::Type);
        assert!(err.message.contains("matmul inner dimension mismatch"));
        assert_eq!(err.span.line, 3);
    }

    #[test]
    fn checks_symbolic_shape_annotations_across_defs_and_calls() {
        let ok_src = "\
def step(x: Float[batch, dim], w: Float[dim, vocab]) -> Float[batch, vocab]:
    return matmul(x, w)

a = zeros([2, 3])
b = zeros([3, 5])
out = step(a, b)
";
        let program = parser::parse(ok_src).unwrap();
        let report = check_compile_time(&program).unwrap();
        assert_eq!(
            report.globals.get("out"),
            Some(&Type::Tensor(TensorType {
                dtype: TensorDType::Float,
                shape: vec![Dim::Const(2), Dim::Const(5)],
            }))
        );

        // Symbolic mismatch inside def body
        let bad_def = "\
def bad(x: Float[batch, dim], w: Float[vocab, dim]) -> Float[batch, vocab]:
    return matmul(x, w)
";
        let err = check_compile_time(&parser::parse(bad_def).unwrap()).unwrap_err();
        assert!(err.message.contains("matmul inner dimension mismatch"));

        // Symbolic mismatch at call site (`dim` gets 3 and 4)
        let bad_call = "\
def step(x: Float[batch, dim], w: Float[dim, vocab]) -> Float[batch, vocab]:
    return matmul(x, w)

step(zeros([2, 3]), zeros([4, 5]))
";
        let err = check_compile_time(&parser::parse(bad_call).unwrap()).unwrap_err();
        assert!(err.message.contains("shape parameter 'dim' mismatch"));
    }

    #[test]
    fn rejects_non_scalar_backward_at_compile_time() {
        let bad_src = "\
x = ones([2, 3])
g = backward(x)
";
        let err = check_compile_time(&parser::parse(bad_src).unwrap()).unwrap_err();
        assert!(err.message.contains("scalar tensor"));
    }
}
