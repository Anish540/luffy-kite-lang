// Broken-program tests for the interpreter.
//
// Every source in BROKEN must make the interpreter return a Luffy
// error. The rendered message must use the three-part error format:
// a header line, the offending source line with a caret, and a
// one-line fix.

const BROKEN: &[&str] = &[
    "x = ",                                                             // unfinished_x_equals
    "def f(:",                                                          // unfinished_def
    "if True:",                                                         // unfinished_if
    "for i in range(:",                                                 // unfinished_for
    "x = (",                                                            // unfinished_paren
    "x = [",                                                            // unclosed_x_bracket
    "print(\"abc",                                                      // unterminated_string_print
    "x = \"abc",                            // unterminated_string_assign
    "x = (1 + 2",                           // unclosed_paren_expr
    "x = [1, 2",                            // unclosed_list_expr
    "print(1 + )",                          // empty_call_args_expr
    "x = ,",                                // comma_alone
    "x = 1 +",                              // x_plus
    "x = [1",                               // unclosed_list_after
    "if True:\nprint(1)",                   // bad_indent_block
    "if True:\n  print(1)\n print(2)",      // bad_indent_mixed
    "if True:\n print(1)\n  print(2)",      // bad_indent_back
    "  print(1)",                           // top_level_indent
    "for i in range(3):\nprint(1)",         // bad_indent_for
    "while True:\nprint(1)",                // bad_indent_while
    "def f():\nreturn 1",                   // bad_indent_def
    "print(x)",                             // unknown_name_print
    "y = x + 1",                            // unknown_name_y
    "x = y",                                // unknown_name_x
    "print(y)",                             // unknown_name_print_y
    "x = 99999999999999999999999999999999", // huge_int
    "x = 1e999",                            // huge_float
    "x = 123456789012345678901234567890123456789012345678901234567890", // huge_int_long
    "x = [1]]",                             // extra_bracket
    "x = [1, 2]]",                          // extra_bracket2
    "x = (1))",                             // extra_paren
    "len(1, 2)",                            // len_two_args
    "len()",                                // len_no_args
    "x = 5\nx()",                           // call_int_x
    "x = [1]\nprint(x[5])",                 // index_oob_list
    "x = \"ab\"\nprint(x[9])",              // index_oob_str
    "print(1 / 0)",                         // div_zero
    "x = 5 % 0",                            // mod_zero
    "foo(1)",                               // undefined_func
    "if True",                              // missing_colon_if
    "def f(x)",                             // missing_colon_def
    "for i in range(3)",                    // missing_colon_for
    "budget = 5",                           // keyword_budget_var
    "auto = 3",                             // keyword_auto_var
    "x = 1\ny = x + \"a\"",                 // type_int_plus_str
    "x = [1] + \"a\"",                      // type_list_plus_str
    "x = \"a\" + 1",                        // type_str_plus_int
    "x = 5\nx[0]",                          // index_on_int
    "x = [1]\nprint(x + 1)",                // list_plus_int
    "return 1",                             // top_level_return
    "if True:",                             // block_no_body_if
    "def f():",                             // block_no_body_def
    "x = (",                                // unclosed_paren_1
    "x = ((",                               // unclosed_paren_2
    "x = (((",                              // unclosed_paren_3
    "x = ((((",                             // unclosed_paren_4
    "x = (((((",                            // unclosed_paren_5
    "x = ((((((",                           // unclosed_paren_6
    "x = (((((((",                          // unclosed_paren_7
    "x = ((((((((",                         // unclosed_paren_8
    "x = (((((((((",                        // unclosed_paren_9
    "x = ((((((((((",                       // unclosed_paren_10
    "x = (((((((((((",                      // unclosed_paren_11
    "x = ((((((((((((",                     // unclosed_paren_12
    "x = (((((((((((((",                    // unclosed_paren_13
    "x = ((((((((((((((",                   // unclosed_paren_14
    "x = (((((((((((((((",                  // unclosed_paren_15
    "x = [",                                // unclosed_bracket_1
    "x = [[",                               // unclosed_bracket_2
    "x = [[[",                              // unclosed_bracket_3
    "x = [[[[",                             // unclosed_bracket_4
    "x = [[[[[",                            // unclosed_bracket_5
    "x = [[[[[[",                           // unclosed_bracket_6
    "x = [[[[[[[",                          // unclosed_bracket_7
    "x = [[[[[[[[",                         // unclosed_bracket_8
    "x = [[[[[[[[[",                        // unclosed_bracket_9
    "x = [[[[[[[[[[",                       // unclosed_bracket_10
    "x = [[[[[[[[[[[",                      // unclosed_bracket_11
    "x = [[[[[[[[[[[[",                     // unclosed_bracket_12
    "x = [[[[[[[[[[[[[",                    // unclosed_bracket_13
    "x = [[[[[[[[[[[[[[",                   // unclosed_bracket_14
    "x = [[[[[[[[[[[[[[[",                  // unclosed_bracket_15
    "print((",                              // unclosed_print_1
    "print(((",                             // unclosed_print_2
    "print((((",                            // unclosed_print_3
    "print(((((",                           // unclosed_print_4
    "print((((((",                          // unclosed_print_5
    "print(((((((",                         // unclosed_print_6
    "print((((((((",                        // unclosed_print_7
    "print(((((((((",                       // unclosed_print_8
    "print((((((((((",                      // unclosed_print_9
    "print(((((((((((",                     // unclosed_print_10
    "print((((((((((((",                    // unclosed_print_11
    "print(((((((((((((",                   // unclosed_print_12
    "print((((((((((((((",                  // unclosed_print_13
    "print(((((((((((((((",                 // unclosed_print_14
    "print((((((((((((((((",                // unclosed_print_15
    "x = [[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[", // deep_nesting_unclosed_bracket
    "x = ((((((((((((((((((((((((((((((",   // deep_nesting_unclosed_paren
    "x = ((((((((((((((((",                 // unclosed_paren_16
    "x = [[[[[[[[[[[[[[[[",                 // unclosed_bracket_16
    "print(((((((((((((((((",               // unclosed_print_16
    "x = (((((((((((((((((",                // unclosed_paren_17
    "x = [[[[[[[[[[[[[[[[[",                // unclosed_bracket_17
    "print((((((((((((((((((",              // unclosed_print_17
    "x = ((((((((((((((((((",               // unclosed_paren_18
    "x = [[[[[[[[[[[[[[[[[[",               // unclosed_bracket_18
    "print(((((((((((((((((((",             // unclosed_print_18
    "x = (((((((((((((((((((",              // unclosed_paren_19
    "x = [[[[[[[[[[[[[[[[[[[",              // unclosed_bracket_19
    "print((((((((((((((((((((",            // unclosed_print_19
    "x = ((((((((((((((((((((",             // unclosed_paren_20
    "x = [[[[[[[[[[[[[[[[[[[[",             // unclosed_bracket_20
    "print(((((((((((((((((((((",           // unclosed_print_20
    "x = (((((((((((((((((((((",            // unclosed_paren_21
    "x = [[[[[[[[[[[[[[[[[[[[[",            // unclosed_bracket_21
    "print((((((((((((((((((((((",          // unclosed_print_21
    "x = ((((((((((((((((((((((",           // unclosed_paren_22
    "x = [[[[[[[[[[[[[[[[[[[[[[",           // unclosed_bracket_22
    "print(((((((((((((((((((((((",         // unclosed_print_22
    "x = (((((((((((((((((((((((",          // unclosed_paren_23
    "x = [[[[[[[[[[[[[[[[[[[[[[[",          // unclosed_bracket_23
    "print((((((((((((((((((((((((",        // unclosed_print_23
    "x = ((((((((((((((((((((((((",         // unclosed_paren_24
    "x = [[[[[[[[[[[[[[[[[[[[[[[[",         // unclosed_bracket_24
    "print(((((((((((((((((((((((((",       // unclosed_print_24
    "x = (((((((((((((((((((((((((",        // unclosed_paren_25
    "x = [[[[[[[[[[[[[[[[[[[[[[[[[",        // unclosed_bracket_25
    "print((((((((((((((((((((((((((",      // unclosed_print_25
];

fn error_message(source: &str) -> String {
    match luffy::lang::interp::run(source) {
        Ok(out) => panic!("expected an error for {source:?}, got output: {out:?}"),
        Err(err) => err.render(source),
    }
}

#[test]
fn every_broken_program_returns_a_luffy_error() {
    assert!(
        BROKEN.len() >= 100,
        "expected at least 100 broken programs, found {}",
        BROKEN.len()
    );
    for source in BROKEN {
        let message = error_message(source);
        assert!(
            message.contains("error:"),
            "missing error header in: {message}"
        );
        if !source.trim().is_empty() {
            assert!(
                message.contains('|'),
                "missing source line block in: {message}"
            );
            assert!(message.contains('^'), "missing caret in: {message}");
        }
        assert!(message.contains("fix: "), "missing fix line in: {message}");
    }
}

#[test]
fn the_same_program_gives_the_same_output_on_every_run() {
    let sources = [
        "print(1)",
        "x = 2\nprint(x + 1)",
        "xs = [1, 2, 3]\nfor i in range(len(xs)):\n    print(xs[i])",
    ];
    for source in sources {
        let first = luffy::lang::interp::run(source)
            .unwrap_or_else(|err| panic!("program failed: {}", err.render(source)));
        for _ in 0..3 {
            let again = luffy::lang::interp::run(source)
                .unwrap_or_else(|err| panic!("program failed: {}", err.render(source)));
            assert_eq!(first, again, "output changed for {source:?}");
        }
    }
}
