use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::lang::value::Value;

/// A lexical scope: variable bindings plus a link to the enclosing scope.
#[derive(Debug)]
pub struct Env {
    values: HashMap<String, Value>,
    parent: Option<Rc<RefCell<Env>>>,
}

impl Env {
    /// Create a fresh top-level (global) scope.
    pub fn root() -> Rc<RefCell<Env>> {
        Rc::new(RefCell::new(Env {
            values: HashMap::new(),
            parent: None,
        }))
    }

    /// Create a nested scope whose lookups fall back to `parent`.
    pub fn child(parent: &Rc<RefCell<Env>>) -> Rc<RefCell<Env>> {
        Rc::new(RefCell::new(Env {
            values: HashMap::new(),
            parent: Some(Rc::clone(parent)),
        }))
    }

    /// Bind `name` in this scope, replacing any previous binding in the same scope.
    pub fn set(&mut self, name: impl Into<String>, value: Value) {
        self.values.insert(name.into(), value);
    }

    /// Read a binding from this scope only (no parent lookup).
    pub fn get_local(&self, name: &str) -> Option<Value> {
        self.values.get(name).cloned()
    }

    /// The enclosing scope, if any.
    pub fn parent(&self) -> Option<Rc<RefCell<Env>>> {
        self.parent.clone()
    }
}

/// Look up `name` in `env` or any enclosing scope.
pub fn lookup(env: &Rc<RefCell<Env>>, name: &str) -> Option<Value> {
    let mut current = Some(Rc::clone(env));
    while let Some(scope) = current {
        let borrowed = scope.borrow();
        if let Some(value) = borrowed.get_local(name) {
            return Some(value);
        }
        current = borrowed.parent();
    }
    None
}

/// Assign `name` in the scope `env` itself (never in a parent scope).
pub fn assign(env: &Rc<RefCell<Env>>, name: impl Into<String>, value: Value) {
    env.borrow_mut().set(name, value);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_up_bindings_in_the_current_scope() {
        let env = Env::root();
        assert!(lookup(&env, "x").is_none());
        assign(&env, "x", Value::Int(1));
        let found = lookup(&env, "x").expect("x should be bound");
        assert!(found.equals(&Value::Int(1)));
        assert!(env.borrow().get_local("x").is_some());
    }

    #[test]
    fn child_sees_parent_bindings() {
        let parent = Env::root();
        assign(&parent, "x", Value::Int(1));
        let child = Env::child(&parent);
        let found = lookup(&child, "x").expect("x should be visible from child");
        assert!(found.equals(&Value::Int(1)));
    }

    #[test]
    fn assigning_in_child_shadows_instead_of_mutating_parent() {
        let parent = Env::root();
        assign(&parent, "x", Value::Int(1));
        let child = Env::child(&parent);
        assign(&child, "x", Value::Int(2));

        assert!(lookup(&child, "x").unwrap().equals(&Value::Int(2)));
        assert!(lookup(&parent, "x").unwrap().equals(&Value::Int(1)));
        assert!(
            child
                .borrow()
                .get_local("x")
                .unwrap()
                .equals(&Value::Int(2))
        );
        assert!(
            parent
                .borrow()
                .get_local("x")
                .unwrap()
                .equals(&Value::Int(1))
        );
    }

    #[test]
    fn lookup_walks_multiple_levels() {
        let global = Env::root();
        assign(&global, "g", Value::Str("global".to_string()));
        let outer = Env::child(&global);
        assign(&outer, "o", Value::Int(5));
        let inner = Env::child(&outer);

        assert!(
            lookup(&inner, "g")
                .unwrap()
                .equals(&Value::Str("global".to_string()))
        );
        assert!(lookup(&inner, "o").unwrap().equals(&Value::Int(5)));
        assert!(lookup(&inner, "missing").is_none());
        assert!(lookup(&outer, "o").unwrap().equals(&Value::Int(5)));
    }

    #[test]
    fn child_keeps_parent_alive_after_handle_is_dropped() {
        let captured = {
            let parent = Env::root();
            assign(&parent, "x", Value::Int(7));
            Env::child(&parent)
        };
        let found = lookup(&captured, "x").expect("parent scope must stay alive");
        assert!(found.equals(&Value::Int(7)));
        assert!(captured.borrow().parent().is_some());
        assert!(Env::root().borrow().parent().is_none());
    }
}
