# Luffy error messages

This page indexes the errors the implemented Luffy can show and what to do about
each one. For the ten most common learner mistakes, see `docs/ERRORS_TEN.md`.

The lists below give the message body. In a terminal the message also carries
its location as `(line L, column C)`.

## How an error is printed

Source errors have one of four kinds: `lex`, `syntax`, `type`, or `runtime`.
They render as a header, the source line with a caret, and a one-line fix:

```text
runtime error: division by zero (line 2, column 7)
  |
2 | print(1 / 0)
  |       ^^^^^
fix: Avoid the exact value that causes the problem
```

The four header prefixes are `lex error: `, `syntax error: `, `type error: `,
and `runtime error: `. For example, a missing colon is reported as:

```text
syntax error: expected ':' after the condition, found end of line (line 2, column 8)
  |
2 | if True
  |        ^
fix: Add ':' at the end of the line
```

- `luffy run` lexes, parses, and type-checks before running any statement.
- Output already printed before a runtime error stays on stdout; the error goes
  to stderr and the exit code is 1.
- Command-line usage errors print `error: ...` without a source caret.
- Tabs in indentation are rejected. Lines and columns are 1-based character
  positions, and a line number containing two digits stays aligned.

## Ten common mistakes

These are checked by `tests/ten_errors.rs`. Each entry lists the message body
and the exact `fix:` line appended by `default_suggestion` in
`src/lang/error.rs`.

1. **Undefined name** — `print(x)` produces `name 'x' is not defined`.
   Fix: `Define the name before you use it: it has no value yet`.
2. **Missing colon** — `if True` without `:` produces
   `expected ':' after the condition, found end of line`.
   Fix: `Add ':' at the end of the line`.
3. **Wrong indentation** — a block not indented after `if True:` produces
   `expected an indented block, found 'print'`.
   Fix: `Fix the indentation. Move the indented block`.
4. **Unmatched bracket** — `print(len((1, 2)` produces
   `unclosed '(' (missing ')')`.
   Fix: `Pair every '(' with a ')'`.
5. **Bad character** — `print(@)` produces `unexpected character '@'`.
   Fix: `Delete or replace the unknown character`.
6. **Type error in a binary operator** — `print(1 + "hi")` produces
   `unsupported operand types for +: 'int' and 'str'`.
   Fix: `Convert the values to the same type first`.
7. **Calling a non-function** — `x = 5` then `x()` produces
   `'int' object is not callable`.
   Fix: `Use a function call where the left side is a function name`.
8. **Wrong number of arguments** — `print(abs())` produces
   `function 'abs' expects 1 argument, got 0`.
   Fix: `Check the function's required arguments`.
9. **Index out of range** — `print("hi"[5])` produces
   `string index out of range`.
   Fix: `Use a valid index between 0 and len(text)-1`.
10. **Division by zero** — `print(1 / 0)` produces `division by zero`.
    Fix: `Avoid the exact value that causes the problem`.

## Command-line errors

Checked by `tests/cli.rs`.

- `error: missing FILE for 'luffy run'` followed by `usage: luffy run FILE` —
  no path was given. Fix: run `luffy run FILE.luffy`.
- `error: unexpected argument 'b.luffy'` followed by `usage: luffy run FILE` —
  more than one path was given. Fix: pass one file; quote paths with spaces.
- `error: could not read '/definitely/not/here.luffy': <os error>` — the file
  is missing or cannot be read. Fix: check the path, permissions, and quoting.
- `error: unknown command 'bogus' (try --help)` — the first word is not `run`
  or `train`. Fix: use `luffy run FILE.luffy`, `luffy train ...`, or `--help`.

`luffy train` also reports these followed by `try 'luffy train --help'`:
`missing value for <flag>`, `invalid value '<value>' for <flag>`,
`unknown option '<option>' (try --help)`,
`unknown device '<device>' (expected auto, cuda or flex)`, and
`dataset is too small (<count> tokens) for --block <block>`.

## Lexer errors

Checked by the tests in `src/lang/lexer.rs`.

### Numbers and strings

- `invalid number literal (unexpected 'a' after digits)` (`12abc`) — digits are
  followed by a letter. Fix: separate the number from the following name or use
  a valid numeric literal.
- `integer literal '999999999999999999999999' is too large (max 9223372036854775807)`
  — the integer does not fit in 64 bits. Fix: use a smaller integer or a float.
- `unterminated string literal (missing closing quote)` — a quote is never
  closed. Fix: add the matching quote on the same line.
- `triple-quoted strings are not supported yet` — `"""..."""` is used. Fix: use
  ordinary quotes with `\n` escapes.

### F-strings

- `unterminated f-string (missing closing quote)` — the closing quote after an
  f-string is missing. Fix: close the whole f-string.
- `single '}' is not allowed in f-string (use '}}' for a literal brace)` — a
  lone `}` appears in literal text. Fix: write `}}` for a literal brace.
- `empty expression in f-string` — `{}` has no expression. Fix: put an
  expression between the braces.
- `newline inside f-string expression is not supported` — the replacement field
  spans lines. Fix: keep the whole `{...}` on one line.
- `expected ']' before '}'` — an index inside an f-string is not closed. Fix:
  close the bracket before the replacement field ends.
- `unterminated string inside f-string expression (or missing '}')` — a quote
  or replacement field inside an f-string is not closed. Fix: close the inner
  string and the `}`.
- `unterminated f-string expression (missing '}')` — the opening `{` is never
  closed. Fix: add the matching `}`.
- `nested replacement fields in format specs are not supported` — a format spec
  contains another `{...}`. Fix: write the width or precision as a literal.
- `unmatched ')' in f-string expression` — a closing bracket has no opener
  inside the expression. Fix: add the opener or remove the extra bracket.

### Indentation and brackets

- `unindent does not match any outer indentation level` — a dedent lands
  between two outer block levels. Fix: line the statement up with an enclosing
  block (`Fix the indentation. Move the indented block`).
- `tab character in indentation (use spaces)` — a tab starts a line. Fix:
  replace tabs with four spaces per level.
- `unclosed '(' (missing ')')` (also `[` / `]`) — an opening bracket is never
  closed. Fix: `Pair every '(' with a ')'`.
- `closing ')' does not match opening '[' on line 1` — brackets close in the
  wrong order or with the wrong type. Fix: close the most recent opening
  bracket with its match (`Pair every '(' with a ')'`).
- `unmatched closing ')'` — a closing bracket has no opening bracket. Fix:
  remove it or add its matching opener.
- `unexpected character '@'` — the character is not part of Luffy. Fix:
  `Delete or replace the unknown character`.
- `unexpected character '!' (use '!=' for not equal)` — `!` is not an operator
  in Luffy. Fix: write `!=` for not equal or `not` for logic negation.

Other lexer messages: `unclosed '[' (missing ']')`, `unmatched closing ']'`,
`invalid float literal '<text>'`, `invalid size literal '<text><suffix>'`, and
`size literal is too large`. Fix the literal so it is a complete number or a
size such as `8GB` within the supported range.

## Syntax errors

Checked by the tests in `src/lang/parser.rs`.

### Colons, blocks, and indentation

- `expected ':' after the condition, found end of line` — an `if`/`elif`
  header has no colon. Fix: `Add ':' at the end of the line`.
- `expected ':' after the loop header, found end of line` — a `while`/`for`
  header has no colon. Fix: add `:` at the end of the header.
- `expected ':' after the function header, found end of line` — a `def` header
  has no colon. Fix: add `:` at the end of the header.
- `expected a new line and an indented block, found 'pass'` — the body follows
  `:` on the same line. Fix: start the body on a new, indented line.
- `expected an indented block, found 'pass'` — the next line is not indented.
  Fix: indent the block after the header.
- `unexpected indentation (a block can only start after ':')` — a line is
  indented where no block is expected. Fix: outdent it to the surrounding block.
- `'else' without a matching 'if'` and `'elif' without a matching 'if'` — the
  branch has no preceding `if`. Fix: add an `if` or remove the stray branch.

### Statements and expressions

- `cannot assign to this expression (only variables and list elements can be assigned)`
  — the left of `=` is not a name or list element. Fix: assign to a variable or
  list element.
- `chained assignment is not supported yet` — `a = b = 1` is used. Fix: write
  two assignments on separate lines.
- `expected newline after statement, found '2'` — extra tokens follow a
  completed statement. Fix: remove them or put the next statement on its own
  line.
- `expected newline after return statement, found '2'` — tokens follow
  `return <value>`. Fix: keep one value after `return` and move extra work to a
  new line.
- `expected newline after break statement, found 'extra'` — `break` is followed
  by more tokens. Fix: put `break` alone on its line.
- `expected an expression, found '*'` — an operator or token appears where a
  value is needed. Fix: replace it with a value.
- `tuples are not supported yet (use a list like [a, b])` — `(1, 2)` is used.
  Fix: use `[1, 2]`; parentheses only group expressions.
- `slice step is not supported yet` — `a[1:2:3]` or `a[::2]` is used. Fix: use
  a slice without a step (`a[start:stop]`).
- `expected 'in' after 'not' in comparison, found 'b'` — `not` in a comparison
  is not followed by `in`. Fix: write `x not in xs` or use `not (x in xs)`.

### Calls and parameters

- `positional argument follows keyword argument` — a positional value comes
  after `name=value` in a call. Fix: put positional arguments before keyword
  arguments.
- `duplicate keyword argument 'x'` — the same keyword is passed twice. Fix:
  pass it once.
- `expected ')' to close the argument list, found '2'` — arguments are not
  separated by commas or the call is missing `)`. Fix: add commas and close the
  call.
- `closing ']' does not match opening '(' on line 1` — a call closes with `]`.
  Fix: match each opening bracket with its own closing bracket.
- `parameter 'b' without a default follows a parameter with a default` — a
  required parameter comes after a defaulted one in `def`. Fix: move required
  parameters before defaulted ones.
- `duplicate parameter name 'a'` — the same parameter is listed twice. Fix:
  rename or remove the duplicate.

### F-string syntax

- `in f-string expression: expected an expression, found end of line` — an
  f-string replacement field ends with an operator. Fix: complete the
  expression inside `{...}`.
- `in f-string expression: unexpected 'b'` — two expressions are next to each
  other inside a replacement field. Fix: join them with an operator or use one
  expression.
- `in f-string expression: unexpected character '@'` — an unknown character
  appears inside a replacement field. Fix: remove or replace it.

Other parser messages use plain templates such as `expected <what>, found
<token>`, `expected newline after <what>, found <token>`, `expected a type
name, found <token>`, `expected a positive integer or dimension name, found
<token>`, `'<name>[...]' must list at least one dimension`, `unexpected end of
block`, `unexpected end of file`, and `unexpected <token>`. Check the named
statement, annotation, or literal at the caret.

Budget lines add `budget value must be positive`, `unknown budget unit '<unit>'
(use KB, MB or GB)`, `budget value is too large`, `budget value must be a size
like 8GB or 512MB`, and `unknown budget setting '<name>' (use ram or vram)`.
Use a positive size with a supported unit and only the `ram` or `vram` setting.

## Compile-time type and shape errors

Checked by `src/types/mod.rs` and `tests/tensors.rs`. These are `type error:`
headers raised before the program runs.

- `matmul inner dimension mismatch: Float[2, 3] vs Float[4, 2] (3 != 2)` —
  matrix multiplication shapes do not line up. Fix: `Match the inner
  dimensions of the two matrices: [M, K] and [K, N]`. The same message also
  appears for a mismatch inside a function body.
- `shape parameter 'dim' mismatch: got 3 and 4` — a named annotation dimension
  gets two different sizes at the call site. Fix: pass tensors whose shared
  shape parameters have the same size.
- `backward() requires a scalar tensor with 1 element, got Float[2, 3]` — a
  loss with more than one value is passed to `backward()`. Fix: reduce the loss
  to a scalar first (`Reduce the loss to a scalar tensor (for example with
  .sum() or cross_entropy) before calling backward()`).

Other compile-time messages include `<context> mismatch: expected <type>, got
<type>`, `<context> shape mismatch: expected <shape>, got <shape>`, `argument
type mismatch: ...`, `argument shape mismatch: ...`, `matmul() rank mismatch:
...`, `matmul batch shape mismatch at axis <n>: ...`, `add rank mismatch: ...`,
`add shape mismatch at axis <n>: ...`, `softmax() dimension <n> is out of range
...`, `reshape() shape mismatch: ...`, `unknown type name '<name>' in
annotation`, `tensor annotation rank <n> must be between 1 and 4`, `tensor
dimension must be positive, got <n>`, `tensor data cannot be empty`, and
`int_tensor() elements must be integers`. Match the annotation and argument
types/shapes, use ranked shapes from 1 to 4, and give tensors at least one
element.

## Runtime errors

Checked by tests in `src/lang/interp.rs`. In the interpreter, errors are
`runtime error:` headers.

### Arithmetic and limits

- `division by zero` — `/`, `//`, or `%` uses a zero divisor, integer or float.
  Fix: `Avoid the exact value that causes the problem` (guard the divisor).
- `zero cannot be raised to a negative power` — `0 ** -1` or `0.0 ** -2.0`.
  Fix: use a positive base or a non-negative exponent.
- `integer overflow` — an integer arithmetic result (including power, unary
  negation, `abs`, or float-to-int conversion) does not fit in 64 bits. Fix:
  use a smaller value, a float, or avoid the overflow boundary.
- `repeated sequence is too large` — a string or list repeat exceeds the size
  limit. Fix: lower the repeat count or build the result in smaller pieces.

### F-string format specs

- `format spec '.2' needs a type code (for example 'f') when precision is given`
  — precision is used without a type code. Fix: write `{value:.2f}` or another
  matching type code.
- `unknown format code 'd' for object of type 'str'` — the type code does not
  fit the value. Fix: use a code the value supports (`s` for strings, `d` for
  ints, `f` for floats).
- `unknown format code 'q' for object of type 'int'` — `q` is not a format
  code. Fix: use `s`, `d`, or `f` as appropriate.
- `unknown format code 'f' for object of type 'list'` — a list has no float
  format code. Fix: format a number or convert the element first.
- `invalid format spec '5dd'`, `invalid format spec '.f'`, and `invalid format spec '<<5'` — the spec does not follow `[[align]<width>[.precision][type]]`.
  Fix: use one alignment (`<`, `>`, or `^`), digits for width/precision, and
  one type code.

### Comparisons and membership

- `'<' not supported between instances of 'int' and 'str'` — comparing an int
  and a string. Fix: convert both values to the same comparable type.
- `'<=' not supported between instances of 'str' and 'int'` — same problem in
  the other order. Fix: compare matching types.
- `'<' not supported between instances of 'list' and 'list'` — lists are not
  ordered in Luffy. Fix: compare lengths or elements individually.
- `argument of type 'int' is not iterable` — membership tests the right operand
  for `in`, and an int cannot be iterated. Fix: put the right operand in a
  string, list, or other iterable value.
- `'in <string>' requires string as left operand, not int` — checking a
  non-string inside a string. Fix: search for a string (`"2" in text`) or
  convert the needle first (`str(n) in text`).

### Function calls and recursion

- `function 'add' missing required argument 'b'` — a required argument was not
  passed. Fix: pass every required argument, in order or by keyword.
- `function 'f' missing required arguments 'b', 'c'` — the plural form for
  several missing required arguments. Fix: supply all listed parameters.
- `function 'add' takes 2 positional arguments but 3 were given` — too many
  positional values. Fix: pass no more than the declared number of positional
  parameters.
- `function 'one' takes 1 positional argument but 2 were given` and
  `function 'zero' takes 0 positional arguments but 1 was given` — the same
  count error with one or zero declared positional parameters. Fix: remove
  extra arguments.
- `function 'add' got multiple values for argument 'a'` — the same parameter is
  supplied positionally and by keyword. Fix: pass it only once.
- `function 'add' got an unexpected keyword argument 'c'` — the function has no
  parameter named `c`. Fix: check the spelling or remove that keyword.
- `maximum recursion depth (100) exceeded while calling 'forever'` — a
  function calls itself without a reached base case. Fix: add or fix the
  stopping condition.
- `function 'len' does not accept keyword arguments` — a built-in is called
  with `name=value`. Fix: pass built-in arguments positionally.
- `method 'append' does not accept keyword arguments` — a method is called with
  `name=value`. Fix: pass method arguments positionally.

### Built-in functions

- `function 'abs' expects 1 argument, got 0` — `abs` was called with no value.
  Fix: pass one number. Other counts use the same templates:
  `function 'len' expects 1 argument, got 2`,
  `function 'int' expects 1 argument, got 0`,
  `function 'sum' expects between 1 and 2 arguments, got 3`,
  `function 'range' expects between 1 and 3 arguments, got 0`, and
  `function 'min' expects at least 1 argument, got 0` (also `max`).
  Fix: match the count shown in the message.
- `invalid literal for int() with base 10: 'abc'` (the trimmed text is shown,
  for example `'12x'` from `" 12x "`) — the string is not a base-10 integer.
  Fix: pass only optional whitespace/sign and decimal digits.
- `could not convert string to float: 'abc'` — the string is not a float. Fix:
  pass a valid number such as `"1.5"`.
- `object of type 'int' has no len()` and `object of type 'NoneType' has no len()` — `len()` received a value with no length. Fix: pass a string or list.
- `int() argument must be a string or a number, not 'list'` and `float() argument must be a string or a number, not 'list'` — the conversion cannot
  handle a list. Fix: convert one element or pass a string/number.
- `bad operand type for abs(): 'str'` — `abs()` needs a number. Fix: pass an
  int or float.
- `cannot convert float infinity to integer` and `cannot convert float NaN to integer` — `int()` cannot convert a non-finite float. Fix: guard non-finite
  values or use a finite number.
- `range() arguments must be integers, not 'str'` — a range bound or step is not
  an integer. Fix: pass integers.
- `range() arg 3 must not be zero` — a range step of `0` never advances. Fix:
  use a non-zero step.
- `range() is too large (more than 10000000 items)` — the range would build too
  many items. Fix: iterate a smaller range or use a loop bound you need.
- `min() argument is an empty sequence` and `max() argument is an empty sequence` — there is nothing to choose from. Fix: pass a non-empty list or
  use a fallback.

### Methods and attributes

- `method 'append' expects 1 argument, got 0` and `method 'append' expects 1 argument, got 2` — `append` takes exactly one value. Fix: pass one item.
- `pop from empty list` — `pop()` has nothing to remove. Fix: check the list is
  non-empty, or test `len(xs)` first.
- `pop index out of range` — the requested position is outside the list. Fix:
  pass an index from `0` to `len(xs)-1`, or negative within that length.
- `method 'pop' expects between 0 and 1 arguments, got 2` — `pop` takes at most
  one index. Fix: pass zero arguments or one index.
- `list indices must be integers, not 'str'` — a string is used as an index or
  pop argument. Fix: use an integer index.
- `method 'startswith' expects a string argument, not 'int'` — prefix/suffix
  tests need text. Fix: pass a string.
- `empty separator` — `split("")` has no delimiter to split on. Fix: pass a
  non-empty string or call `split()` with no argument.
- `sequence item 0: expected str instance, int found` and `sequence item 1: expected str instance, int found` — the number is the bad position and `join` found a non-string. Fix: convert every element with `str(x)`.
- `method 'join' expects a list of strings, not 'str'` — `join` needs a list,
  not a string to iterate character by character. Fix: pass a list of strings.
- `'list' object has no attribute 'foo'`, `'str' object has no attribute 'foo'`,
  and `'int' object has no attribute 'foo'` — the method name is misspelled or
  unsupported for that type. Fix: check the methods in
  `docs/language-reference.md` or the spelling.
- `attribute 'upper' can only be used in a method call like value.upper(...)` —
  a method was read without calling it. Fix: add parentheses and arguments.

### Indexing, names, operands, and flow

- `list index out of range` — a list index is outside the list (also raised for
  `pop(index)` and indexed augmented assignment). Fix: use an index from `0`
  to `len(list)-1` or a valid negative index.
- `string index out of range` — a string index is outside its characters. Fix:
  `Use a valid index between 0 and len(text)-1`.
- `list indices must be integers, not 'str'`, `slice indices must be integers, not 'str'`, and `string indices must be integers, not 'str'` — a non-integer
  is used as an index or slice bound. Fix: use integer indices/bounds.
- `'int' object is not subscriptable` — indexing a number. Fix: index a string,
  list, or tensor instead.
- `'int' object does not support item assignment` — assigning to `x[0]` when
  `x` is a number. Fix: assign into a list or tensor.
- `name 'undefined_name' is not defined`, `name 'n' is not defined`, and `name
  'x' is not defined` — a name is used before any value exists (including a
  loop variable used after the loop/list comprehension). Fix: `Define the name
  before you use it: it has no value yet`.
- `'int' object is not iterable` — a `for` loop or comprehension iterates over a
  number. Fix: iterate a string, list, or range.
- `'int' object is not callable` — `5()` or `x()` where `x` holds a number.
  Fix: `Use a function call where the left side is a function name`.
- `unsupported operand types for +: 'int' and 'str'`, `unsupported operand types for +: 'bool' and 'int'`, `unsupported operand types for +: 'NoneType' and 'NoneType'`, and `unsupported operand types for -: 'str' and 'str'` — the
  two operands cannot be combined with that operator. Fix: `Convert the values
  to the same type first`.
- `bad operand type for unary -: 'str'` — unary minus is applied to a string.
  Fix: negate a number or convert the value first.
- `'return' outside function` — `return` is used at top level. Fix: move the
  `return` into a `def` or remove it.
- `'break' outside loop` and `'continue' outside loop` — the statement is not
  inside a loop (including inside a function defined inside a loop). Fix: put
  it directly inside a `for`/`while` body or remove it.

## Token, model, checkpoint, and memory errors

Checked by `tests/llm.rs`, `tests/memory.rs`, and the LLM built-in tests.

- `token file '<path>' has a wrong header (expected LUFFY1)` — the file is not
  a Luffy token file. Fix: `Create the file with scripts/prepare_tokens.py`.
- Related token-file errors: `could not open token file '<path>': <os error>`
  (check the path; fix: `Create the file first with scripts/prepare_tokens.py`),
  `could not map token file '<path>': <os error>` (fix: `Check that the file is
  readable and not locked`), `token file '<path>' is too small to be a Luffy
  token file` (recreate it with the script), `token file '<path>' has
  vocab=<count>, but the byte-level tokenizer needs 256` (rebuild with the
  script), and `dataset '<path>' has <count> tokens, which is too small for
  context=<context>` (use more text or a smaller context).
- `checkpoint in '<dir>' was saved for GPT(context=8, dim=16, layers=1,
  heads=2), but the model has GPT(context=8, dim=32, layers=1, heads=2)` — the
  model shape differs from the saved checkpoint. Fix: `Use the same GPT(...)
  settings or a new checkpoint_dir`.
- `model does not fit in the memory budget` — the planner cannot fit any batch
  or the requested batch under the `budget` line. The message continues with:
  `weights: ...`, `gradients: ...`, `optimizer state: ...`, `activations
  (batch=<n>, checkpointing=<on|off>): ...`, `budget capacity: ...`, and
  `estimated total: ...`. Fix: `use a smaller model (reduce GPT
  dim/layers/context from <dim>, <layers>, <context>) or raise the budget
  (budget ram=..., vram=...)`. The tests verify the breakdown, `batch=4`,
  `checkpointing=`, both suggestions, and `fix:`.

Other model and training errors:

- `GPT(vocab=<n>) is not supported; the byte-level tokenizer uses vocab=256`
  (use `vocab=256`); `GPT(context=0) has no context window` (use positive
  context); `GPT(dim=0) has no hidden size` (use positive dim);
  `GPT(layers=0) has no transformer blocks` (use at least one layer);
  `GPT(heads=0) has no attention heads` (use positive heads); and
  `GPT(dim=<d>, heads=<h>): dim must be divisible by heads` (choose a divisor).
- `train() steps must be at least 1`, `train() batch must be at least 1` (use
  `batch=8` or `batch=auto`), `train() lr must be positive` (use `lr=0.0003`),
  `train() effective batch must be at least 1` (use a positive `effective`),
  `train() requires a model and data`, and `train() first argument must be a
  model, got '<type>'` / `train() second argument must be tokens(...), got
  '<type>'` — pass a `GPT(...)` model and `tokens(...)` data, or fix the value.
- `tokens() context=<a> does not match model context=<b>` — use the same
  `context` in both calls; `data vocab=<a> does not match model vocab=<b>` — use
  a byte-level token file and the default `vocab=256`.
- `sample() temperature must be positive` — use `temperature=0.8`;
  `sample() length <n> is too large` — use `length=200` or less; and
  `sample() first argument must be a model, got '<type>'` — pass a `GPT(...)`.
- Checkpoint read/write failures: `could not create checkpoint folder '<dir>':
  <error>` (check the path), `could not save model checkpoint: <error>`,
  `could not save optimizer checkpoint: <error>`, `could not save checkpoint
  state: <error>` (check free space), `could not read checkpoint state:
  <error>`, `checkpoint state '<path>' is incomplete`, `could not read model
  checkpoint: <error>`, and `could not read optimizer checkpoint: <error>`
  (remove the broken checkpoint folder and train again), plus `could not apply
  model checkpoint: <error>` (use the same `GPT(...)` settings or a new
  `checkpoint_dir`).
- Argument checks for the LLM built-ins use `{what} must be a non-negative
  integer, got '<type>'`, `{what} requires a string`, `{what} must be a
  string, got '<type>'`, `{what} must be a number, got '<type>'`, and `{what}
  is too large` (for example `GPT() context`, `tokens() path`, `train()
  lr`). Check the named argument and pass the right type/value.

## Tensor library errors

The raw tensor API in `src/tensor/mod.rs` reports `TensorError` values; Luffy
programs see them as runtime errors with a suggestion. Tests in that module
check:

- `cannot build tensor of shape [2, 2] from 2 values (expected 4)` — the data
  length does not match the shape. Fix: pass exactly `product(shape)` values.
- `matmul inner dimension mismatch: [2, 3] vs [4, 2] (3 != 2)` — inner
  dimensions differ. Fix: use shapes `[M, K]` and `[K, N]`.
- `add shape mismatch at axis 0: [2, 3] vs [4, 2]` — the shapes cannot be
  broadcast. Fix: use equal shapes or a dimension of `1` where broadcasting is
  allowed.

Other tensor messages include `tensor rank <n> is not supported (expected 1 to
4)`, `tensor shape <shape> cannot contain a 0 dimension`, `tensor shape <shape>
is too large`, `<op> dimension <n> is out of range for rank-<r> tensor`, `<op>:
tensors must be on the same device mode`, `<op> rank mismatch: ...`, `<op>
shape mismatch at axis <axis>: ...`, `layer_norm gamma ...` / `beta ...` shape
errors, `embedding weights must be 2D [vocab, dim]` / `embedding indices must
be 2D [batch, seq]`, `embedding index <n> is out of range for vocab size
<vocab>`, `cross_entropy logits must be 2D [N, C]` / `targets must be 1D [N]`,
`cross_entropy batch size mismatch: ...`, `cross_entropy target <n> is out of
range for <classes> classes`, and `cannot read gradients from a non-autodiff
tensor`. Match the operation's documented shapes, classes, and device mode.

## How the `fix:` line is chosen

`LuffyError::with_default_suggestion` picks a specific fix for common message
patterns in `src/lang/error.rs`: undefined names, missing colons, indentation,
unclosed/unmatched brackets, unexpected characters, unsupported operand types,
non-callables, argument counts, out-of-range indexes, matmul mismatches,
shape/rank mismatches, annotation/return-type mismatches, non-scalar
`backward()`, and division/modulo/overflow/negative-power/zero-step errors.
Otherwise it appends one of these kind-specific fallbacks:

- lex: `Check the quotes, brackets, and characters near this spot`
- syntax: `Check the statement's spelling, colons, and indentation`
- type: `Check that the value types and tensor shapes match`
- runtime: `Check the names and values used on this line`

## Tests that pin these messages

- `tests/ten_errors.rs`: ten common errors and their `fix:` lines.
- `tests/cli.rs`: command-line usage, lex, syntax, and runtime rendering.
- `src/lang/lexer.rs`: number, string, f-string, indentation, bracket, and
  character errors.
- `src/lang/parser.rs`: syntax errors, calls, parameters, slices, and
  f-string syntax.
- `src/lang/interp.rs`: runtime arithmetic, formatting, comparisons, calls,
  built-ins, methods, indexing, operands, and flow errors.
- `src/types/mod.rs` and `tests/tensors.rs`: compile-time shape, annotation,
  and scalar-backward errors.
- `src/tensor/mod.rs`: raw tensor shape and creation errors.
- `tests/llm.rs` and `tests/memory.rs`: token files, checkpoint mismatch, and
  memory-budget errors.
