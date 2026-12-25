use luffy::lang::interp::run;

macro_rules! error_tests {
    ($($name:ident = $source:expr => $expected:expr),* $(,)?) => {
        $(
            #[test]
            fn $name() {
                let source = $source;
                let Err(err) = run(source) else {
                    panic!("expected an error from the program");
                };
                let rendered = err.render(source);
                assert!(
                    rendered.ends_with($expected),
                    "error for {:?}
---
{rendered}
---
should end with:
{}",
                    stringify!($name),
                    $expected,
                );
            }
        )*
    };
}

error_tests!(
    // 1 - undefined name
    undefined_name = "print(x)
" => "has no value yet",
    // 2 - missing colon
    missing_colon = "if True
print(1)
" => "Add ':' at the end of the line",
    // 3 - wrong indentation
    wrong_indentation = "if True:
print(1)
" => "Move the indented block",
    // 4 - unmatched bracket
    unmatched_paren = "print(len((1, 2)
" => "Pair every '(' with a ')'",
    // 5 - bad character
    bad_character = "print(@)
" => "Delete or replace the unknown character",
    // 6 - type error in +
    type_error_plus = "print(1 + \"hi\")
" => "Convert the values to the same type first",
    // 7 - calling a non-function
    calling_non_function = "x = 5
print(x())
" => "Use a function call where the left side is a function name",
    // 8 - wrong number of arguments
    wrong_arguments = "print(abs())
" => "Check the function's required arguments",
    // 9 - index out of range
    index_out_of_range = "print(\"hi\"[5])
" => "Use a valid index between 0 and len(text)-1",
    // 10 - division by zero
    division_by_zero = "print(1 / 0)
" => "Avoid the exact value that causes the problem"
);
