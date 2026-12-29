use std::cell::RefCell;
use std::rc::Rc;

use crate::lang::ast::Stmt;
use crate::lang::env::Env;
use crate::llm::{ModelHandle, TokenData};
use crate::tensor::{FloatTensor, GradStore, IntTensor};

/// A runtime value in Luffy.
#[derive(Debug, Clone)]
pub enum Value {
    None,
    Bool(bool),
    Auto,
    Int(i64),
    Float(f64),
    Str(String),
    List(Rc<RefCell<Vec<Value>>>),
    FloatTensor(Rc<FloatTensor>),
    IntTensor(Rc<IntTensor>),
    GradStore(Rc<GradStore>),
    Tokens(Rc<TokenData>),
    Model(Rc<RefCell<ModelHandle>>),
    Function(Rc<Function>),
}

/// A user-defined function: its parameters, body, and the scope where `def` ran.
#[derive(Debug)]
pub struct Function {
    pub name: String,
    pub params: Vec<FunctionParam>,
    pub body: Vec<Stmt>,
    pub closure: Rc<RefCell<Env>>,
}

/// One parameter of a user-defined function, with its default value (if any)
/// already evaluated where and when the function was defined.
#[derive(Debug)]
pub struct FunctionParam {
    pub name: String,
    pub default: Option<Value>,
}

impl Value {
    /// Create a list value from its initial items.
    pub fn list(items: Vec<Value>) -> Value {
        Value::List(Rc::new(RefCell::new(items)))
    }

    /// The Python-style name of this value's type, used in error messages.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::None => "NoneType",
            Value::Bool(_) => "bool",
            Value::Auto => "auto",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::List(_) => "list",
            Value::FloatTensor(_) => "FloatTensor",
            Value::IntTensor(_) => "IntTensor",
            Value::GradStore(_) => "GradStore",
            Value::Tokens(_) => "Tokens",
            Value::Model(_) => "Model",
            Value::Function(_) => "function",
        }
    }

    /// Whether the value counts as true in conditions and boolean operators.
    pub fn truthy(&self) -> bool {
        match self {
            Value::None => false,
            Value::Bool(value) => *value,
            Value::Auto => true,
            Value::Int(value) => *value != 0,
            Value::Float(value) => *value != 0.0,
            Value::Str(text) => !text.is_empty(),
            Value::List(items) => !items.borrow().is_empty(),
            Value::FloatTensor(_) | Value::IntTensor(_) | Value::GradStore(_) => true,
            Value::Tokens(_) | Value::Model(_) => true,
            Value::Function(_) => true,
        }
    }

    /// Human-readable text, like Python's `str()` (used by `print` and f-strings).
    pub fn str(&self) -> String {
        match self {
            Value::Str(text) => text.clone(),
            other => other.repr(),
        }
    }

    /// Unambiguous text, like Python's `repr()`.
    pub fn repr(&self) -> String {
        match self {
            Value::None => "None".to_string(),
            Value::Bool(true) => "True".to_string(),
            Value::Bool(false) => "False".to_string(),
            Value::Auto => "auto".to_string(),
            Value::Int(value) => value.to_string(),
            Value::Float(value) => format_float(*value),
            Value::Str(text) => repr_string(text),
            Value::List(items) => {
                let items = items.borrow();
                let mut out = String::from("[");
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&item.repr());
                }
                out.push(']');
                out
            }
            Value::FloatTensor(t) => format!("FloatTensor(shape={:?})", t.shape()),
            Value::IntTensor(t) => format!("IntTensor(shape={:?})", t.shape()),
            Value::GradStore(_) => "<GradStore>".to_string(),
            Value::Tokens(data) => format!(
                "<Tokens path={:?} tokens={} context={}>",
                data.path(),
                data.len(),
                data.context()
            ),
            Value::Model(model) => {
                let model = model.borrow();
                format!(
                    "<Model params={} context={} dim={} layers={}>",
                    model.parameter_count(),
                    model.config.context,
                    model.config.dim,
                    model.config.layers
                )
            }
            Value::Function(function) => format!("<function {}>", function.name),
        }
    }

    /// Equality for the `==` operator. Values of unrelated types are simply unequal.
    pub fn equals(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::None, Value::None) => true,
            (Value::Auto, Value::Auto) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a == b,
            (Value::Int(a), Value::Float(b)) => *a as f64 == *b,
            (Value::Float(a), Value::Int(b)) => *a == *b as f64,
            (Value::Str(a), Value::Str(b)) => a == b,
            (Value::List(a), Value::List(b)) => {
                if Rc::ptr_eq(a, b) {
                    return true;
                }
                let a = a.borrow();
                let b = b.borrow();
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.equals(y))
            }
            (Value::Function(a), Value::Function(b)) => Rc::ptr_eq(a, b),
            (Value::FloatTensor(a), Value::FloatTensor(b)) => Rc::ptr_eq(a, b),
            (Value::IntTensor(a), Value::IntTensor(b)) => Rc::ptr_eq(a, b),
            (Value::GradStore(a), Value::GradStore(b)) => Rc::ptr_eq(a, b),
            (Value::Tokens(a), Value::Tokens(b)) => Rc::ptr_eq(a, b),
            (Value::Model(a), Value::Model(b)) => Rc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// Format a float the way Python's `str()` does: whole numbers keep a trailing `.0`.
pub fn format_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let text = format!("{value}");
    if text.contains('.') {
        text
    } else {
        format!("{text}.0")
    }
}

fn repr_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('\'');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
    out.push('\'');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(items: Vec<Value>) -> Value {
        Value::list(items)
    }

    #[test]
    fn truthiness_matches_python_rules() {
        assert!(!Value::None.truthy());
        assert!(!Value::Bool(false).truthy());
        assert!(Value::Bool(true).truthy());
        assert!(!Value::Int(0).truthy());
        assert!(Value::Int(-3).truthy());
        assert!(!Value::Float(0.0).truthy());
        assert!(Value::Float(0.5).truthy());
        assert!(Value::Float(f64::NAN).truthy());
        assert!(!Value::Str(String::new()).truthy());
        assert!(Value::Str(" ".to_string()).truthy());
        assert!(!list(Vec::new()).truthy());
        assert!(list(vec![Value::None]).truthy());
    }

    #[test]
    fn type_names_are_python_like() {
        assert_eq!(Value::None.type_name(), "NoneType");
        assert_eq!(Value::Bool(true).type_name(), "bool");
        assert_eq!(Value::Int(1).type_name(), "int");
        assert_eq!(Value::Float(1.0).type_name(), "float");
        assert_eq!(Value::Str(String::new()).type_name(), "str");
        assert_eq!(list(Vec::new()).type_name(), "list");
    }

    #[test]
    fn floats_format_like_python_strings() {
        assert_eq!(format_float(2.0), "2.0");
        assert_eq!(format_float(2.5), "2.5");
        assert_eq!(format_float(-0.0), "-0.0");
        assert_eq!(format_float(0.001), "0.001");
        assert_eq!(format_float(f64::INFINITY), "inf");
        assert_eq!(format_float(f64::NEG_INFINITY), "-inf");
        assert_eq!(format_float(f64::NAN), "nan");
        assert_eq!(Value::Float(3.0).str(), "3.0");
        assert_eq!(Value::Float(3.0).repr(), "3.0");
    }

    #[test]
    fn str_and_repr_differ_for_strings_only() {
        let text = Value::Str("hi\nthere".to_string());
        assert_eq!(text.str(), "hi\nthere");
        assert_eq!(text.repr(), "'hi\\nthere'");

        assert_eq!(Value::Int(42).str(), "42");
        assert_eq!(Value::Int(42).repr(), "42");
        assert_eq!(Value::Bool(true).str(), "True");
        assert_eq!(Value::Bool(false).str(), "False");
        assert_eq!(Value::None.str(), "None");
        assert_eq!(Value::Float(1.5).str(), "1.5");
    }

    #[test]
    fn lists_render_with_repr_of_items() {
        let value = list(vec![
            Value::Int(1),
            Value::Str("a".to_string()),
            list(vec![Value::Bool(true), Value::None]),
        ]);
        assert_eq!(value.str(), "[1, 'a', [True, None]]");
        assert_eq!(value.repr(), "[1, 'a', [True, None]]");
        assert_eq!(list(Vec::new()).repr(), "[]");
    }

    #[test]
    fn repr_escapes_quotes_backslashes_and_control_characters() {
        let value = Value::Str("it's a\\b\tc\rd".to_string());
        assert_eq!(value.repr(), "'it\\'s a\\\\b\\tc\\rd'");
    }

    #[test]
    fn equality_handles_numbers_strings_lists_and_none() {
        assert!(Value::None.equals(&Value::None));
        assert!(Value::Int(3).equals(&Value::Int(3)));
        assert!(Value::Int(3).equals(&Value::Float(3.0)));
        assert!(Value::Float(3.0).equals(&Value::Int(3)));
        assert!(!Value::Int(3).equals(&Value::Float(3.5)));
        assert!(!Value::Bool(true).equals(&Value::Int(1)));
        assert!(!Value::Int(1).equals(&Value::Str("1".to_string())));
        assert!(Value::Str("a".to_string()).equals(&Value::Str("a".to_string())));
        assert!(!Value::Str("a".to_string()).equals(&Value::Str("b".to_string())));
        assert!(
            list(vec![Value::Int(1), Value::Str("a".to_string())])
                .equals(&list(vec![Value::Int(1), Value::Str("a".to_string())]))
        );
        assert!(!list(vec![Value::Int(1)]).equals(&list(vec![Value::Int(2)])));
        assert!(!list(vec![Value::Int(1)]).equals(&list(Vec::new())));
        assert!(!Value::None.equals(&Value::Bool(false)));
    }

    #[test]
    fn lists_are_shared_between_clones() {
        let original = list(vec![Value::Int(1)]);
        let alias = original.clone();
        if let Value::List(items) = &alias {
            items.borrow_mut().push(Value::Int(2));
        }
        assert!(original.equals(&list(vec![Value::Int(1), Value::Int(2)])));
    }

    #[test]
    fn list_equality_short_circuits_on_identity() {
        let value = list(vec![Value::Int(1)]);
        assert!(value.equals(&value));
    }
}
