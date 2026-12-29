# Interpreter test script

Use the `luffy` CLI: `luffy run <file.luffy>`. Valid programs print to stdout
and exit with code 0. Broken programs print the three-part error to stderr
and exit with a nonzero code.

Every valid program starts with `print("Hello")`.

## Valid programs (five hand programs)

### Program 1: variables and arithmetic

```luffy
print("Hello")
x = 4
print(x * 3)
```

Expected output:

```text
Hello
12
```

### Program 2: lists

```luffy
print("Hello")
xs = [1, 2, 3]
print(xs)
```

Expected output:

```text
Hello
[1, 2, 3]
```

### Program 3: if block

```luffy
print("Hello")
x = 5
if x > 3:
    print("big")
print("done")
```

Expected output:

```text
Hello
big
done
```

### Program 4: for loop

```luffy
print("Hello")
for i in range(2):
    print(i)
```

Expected output:

```text
Hello
0
1
```

### Program 5: function

```luffy
print("Hello")
def add(a, b):
    return a + b
print(add(2, 3))
```

Expected output:

```text
Hello
5
```

## Broken programs (type on purpose)

Broken programs must produce the three-part error format: a header line,
the source line with a caret, and a one-line `fix:` hint.

### Broken program 1: unterminated string

```luffy
print("unclosed
```

Expected stderr:

```text
lex error: unterminated string literal (missing closing quote) (line 1, column 7)
  |
1 | print("unclosed
  |       ^
fix: Check the quotes, brackets, and characters near this spot
```

### Broken program 2: block without indentation

```luffy
if True:
print(1)
```

Expected stderr:

```text
syntax error: expected an indented block, found 'print' (line 2, column 1)
  |
2 | print(1)
  | ^^^^
fix: Fix the indentation. Move the indented block
```

### Broken program 3: use of an undefined name

```luffy
print(x)
```

Expected stderr:

```text
runtime error: name 'x' is not defined (line 1, column 7)
  |
1 | print(x)
  |       ^
fix: Define the name before you use it: it has no value yet
```

## What confused me?

Space to write what confused you.
