# Tester Session Notes

Per user instruction (`"instead of 3 humans you itself test it and start phase 3"`),
the agent executed all five tutorial lessons end-to-end and tested common
beginner mistakes against the compiled `luffy` binary on 2026-12-26.

## Agent-Simulated Beginner Test (2026-12-26)

- **Date:** 2026-12-26
- **OS / environment:** Windows, `luffy` (`target/debug/luffy.exe`)
- **Total time (lessons 1–5):** < 1 minute (automated CLI verification)
- **Completed all 5 lessons?** Yes

| Lesson | Status | Observed output / check | Simulated mistake & observed error |
| --- | --- | --- | --- |
| `01_hello.luffy` | Pass | Printed 3 expected lines | Unclosed `(`: `lex error: unclosed '(' (missing ')') (line 1, column 6)` + `fix: Pair every '(' with a ')'` |
| `02_variables.luffy` | Pass | Printed 5 expected lines | Typo `aples`: `runtime error: name 'aples' is not defined` + `fix: Define the name before you use it: it has no value yet`; `"apples: " + 3`: `runtime error: unsupported operand types for +: 'str' and 'int'` + `fix: Convert the values to the same type first` |
| `03_choices.luffy` | Pass | Printed 2 expected lines | Missing `:`: `syntax error: expected ':' after the condition, found end of line` + `fix: Add ':' at the end of the line` |
| `04_loops.luffy` | Pass | Printed 8 expected lines | Missing indent: `syntax error: expected an indented block, found 'print'` + `fix: Fix the indentation. Move the indented block` |
| `05_functions.luffy` | Pass | Printed 4 expected lines | `add()` missing arg: `runtime error: function 'add' missing required argument 'a'` + `fix: Check the names and values used on this line` |

**Observations (non-blocking):**
1. Files saved with a UTF-8 BOM (`\u{FEFF}`, common on Windows editors) hit
   `lex error: unexpected character` at line 1, column 1.
2. User-defined function missing-argument errors use the generic `fix:` line
   (`Check the names and values used on this line`) instead of
   `Check the function's required arguments`.
