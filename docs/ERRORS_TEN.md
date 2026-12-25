# Ten most common Luffy mistakes (Phase 2 error work)

Record the list here before writing error messages. This mirrors the existing
runtime, syntax, and lex paths in `src/lang/*.rs` and guides the one-line
fix line in each error. The same list lives in `docs/DECISIONS.md`.

## 1 — Undefined name

Source text uses a name that was never defined, for example `print(x)` with no
assignment to `x`.

One-line fix: `Define the name before you use it: it has no value yet`

## 2 — Missing colon at the end of if / while / for / def

The header of `if`, `while`, `for` or `def` ends without a `:` on the logical
line.

One-line fix: `Add ':' at the end of the line`

## 3 — Wrong indentation (blocks)

An indented block starts in the wrong place, or a dedent ends earlier than the
matching block.

One-line fix: `Fix the indentation. Move the indented block`

## 4 — Parentheses, brackets, or braces not matched

A `(`, `[`, or `{` is missing its matching close, or closes with the wrong
character.

One-line fix: `Pair every '(' with a ')'`

## 5 — Bad character in source

A character the lexer does not know, such as `@`, appears in the source.

One-line fix: `Delete or replace the unknown character`

## 6 — Type error in a binary operator

Adding, subtracting, multiplying, dividing, or comparing values of
incompatible types, for example `"hi" + 1`.

One-line fix: `Convert the values to the same type first`

## 7 — Calling a non-function or non-callable value

Calling something that is not a function, for example `5()` or assigning first
then calling `x()` when `x` holds a number.

One-line fix: `Use a function call where the left side is a function name`

## 8 — Wrong number of arguments

Calling a function with too many or too few arguments, for example
`abs()` or `pow(2)` where 2 arguments are needed.

One-line fix: `Check the function's required arguments`

## 9 — Index or slice out of range

Using an index or slice outside the length of a string or list, for example
`"hi"[5]`.

One-line fix: `Use a valid index between 0 and len(text)-1`

## 10 — Division by zero and related arithmetic limits

Dividing by zero, raising zero to a negative power, or an integer overflow in
a builtin arithmetic.

One-line fix: `Avoid the exact value that causes the problem`
