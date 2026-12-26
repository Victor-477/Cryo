"""
Cryo — diagnostic rendering (roadmap 11.24)

Before this, an error was a line number and a sentence:

    - Line 6: [Semantic Error] unknown function 'lenght'

which is enough to find the line and not enough to see the mistake. This module
renders the same information against the source, so the problem is visible
rather than described:

    [Semantic Error] unknown function 'lenght'
      --> app.cryo:6:13
       |
     6 | int total = lenght(items);
       |             ^^^^^^
       = did you mean `len`?

Two things it does, both deliberately small:

  * `render` finds the offending text ON the reported line and underlines it.
    AST nodes carry a line but almost never a column, and threading columns
    through every node would touch the whole front end for a caret. Searching
    the line for the name that is already in the message gets the same result
    and costs nothing.

  * `suggest` proposes a near name. The one that existed (10.12's structure
    parameters) compared the first three characters, which finds `total` from
    `totl` but not `length` from `lenght` — a transposition, the single most
    common typo. Edit distance handles both.
"""
import difflib
import os
from typing import Iterable, List, Optional, Sequence

# Wide enough to be useful, narrow enough that a long line does not push the
# caret off the terminal.
_MAX_LINE = 200


def suggest(name: str, candidates: Iterable[str], limit: int = 2) -> List[str]:
    """Names close to `name`, best first.

    Edit-distance based, so a transposition (`lenght` -> `length`) and a
    dropped character (`totl` -> `total`) are both found. The cutoff is high
    enough that an unrelated name is not offered — a wrong suggestion sends
    the reader looking in the wrong place, which is worse than none.
    """
    if not name:
        return []
    pool = [c for c in dict.fromkeys(candidates) if c and c != name]
    if not pool:
        return []
    close = difflib.get_close_matches(name, pool, n=limit, cutoff=0.72)
    if close:
        return close
    # A short name is a hard case for ratio-based matching: `xs` against `x`
    # scores poorly. Fall back to a case-insensitive prefix, which is what a
    # reader would notice anyway.
    low = name.lower()
    pre = sorted(c for c in pool if c.lower().startswith(low[:2]))
    return pre[:limit]


def hint(name: str, candidates: Iterable[str]) -> str:
    """`did you mean …` as a sentence fragment, or ''."""
    near = suggest(name, candidates)
    if not near:
        return ''
    if len(near) == 1:
        return f"did you mean `{near[0]}`?"
    return "did you mean " + " or ".join(f"`{n}`" for n in near) + "?"


def render(source: Optional[str], line: int, message: str,
           path: Optional[str] = None, needle: Optional[str] = None,
           note: str = '') -> str:
    """One diagnostic, with the source line and a caret under `needle`.

    Falls back to `message` alone when there is no source to point at — the
    compiler must still be able to report something when it is handed a string
    rather than a file.
    """
    head = message
    if not source or not line or line < 1:
        return head + (f"\n  = {note}" if note else '')

    lines = source.splitlines()
    if line > len(lines):
        return head + (f"\n  = {note}" if note else '')

    text = lines[line - 1]
    col, width = _locate(text, needle)
    where = f"{os.path.basename(path)}:{line}:{col + 1}" if path else f"line {line}:{col + 1}"

    shown = text[:_MAX_LINE]
    truncated = len(text) > _MAX_LINE
    gutter = str(line)
    pad = ' ' * len(gutter)

    out = [head,
           f"  --> {where}",
           f"  {pad} |",
           f"  {gutter} | {shown}" + ('  …' if truncated else ''),
           f"  {pad} | {' ' * col}{'^' * max(1, width)}"]
    if note:
        out.append(f"  {pad} = {note}")
    return '\n'.join(out)


def _locate(text: str, needle: Optional[str]):
    """(column, width) of `needle` in `text`, as a whole word where possible."""
    if not needle:
        stripped = text.lstrip()
        return (len(text) - len(stripped), max(1, len(stripped)))
    start = _find_word(text, needle)
    if start < 0:
        start = text.find(needle)
    if start < 0:
        stripped = text.lstrip()
        return (len(text) - len(stripped), max(1, len(stripped)))
    return (start, len(needle))


def _ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == '_'


def _find_word(text: str, needle: str) -> int:
    """First occurrence of `needle` that is not part of a longer identifier.

    Without this, reporting `n` would underline the `n` inside `int`.
    """
    i = text.find(needle)
    while i >= 0:
        before = text[i - 1] if i > 0 else ''
        after_i = i + len(needle)
        after = text[after_i] if after_i < len(text) else ''
        if not _ident_char(before) and not _ident_char(after):
            return i
        i = text.find(needle, i + 1)
    return -1


def render_all(source: Optional[str], items: Sequence, path: Optional[str] = None,
               limit: int = 20) -> str:
    """Several diagnostics at once.

    `items` are (line, message, needle, note) tuples. Reporting every problem
    in a pass rather than the first is the point of batching — one recompile
    per mistake is the slowest way to fix a file.
    """
    blocks = []
    for it in items[:limit]:
        line, message, needle, note, file = (list(it) + [None, None, '', None])[:5]
        src, where = source, path
        if file:
            # A finding inside an imported module carries that module's line
            # numbers; quoting the importer's text at them shows a stranger.
            try:
                with open(file, encoding='utf-8') as f:
                    src, where = f.read(), file
            except OSError:
                src = None
        blocks.append(render(src, line, message, where, needle, note or ''))
    out = '\n\n'.join(blocks)
    if len(items) > limit:
        out += f"\n\n  … and {len(items) - limit} more"
    return out


# ── Phase 16 / A2: Stable error codes, explain, and JSON diagnostics ──

ERROR_CATALOG = {
    # Lexical (CRY-E0001..E0099)
    "CRY-E0001": {
        "category": "lexical",
        "severity": "error",
        "title": "Unterminated string or block literal",
        "explanation": "A string literal or foreign block was opened without a matching closing delimiter before the end of the line or file.",
        "bad_example": 'string s = "hello;\nprint(s);',
        "good_example": 'string s = "hello";\nprint(s);',
    },
    "CRY-E0002": {
        "category": "lexical",
        "severity": "error",
        "title": "Unexpected character in source",
        "explanation": "The lexer encountered a character that is not valid in Cryo tokens outside strings or comments.",
        "bad_example": "int x = 1 @ 2;",
        "good_example": "int x = 1 + 2;",
    },
    "CRY-E0003": {
        "category": "lexical",
        "severity": "error",
        "title": "Invalid numeric or escape literal",
        "explanation": "A number literal or string escape sequence is malformed (for example, an invalid hex/binary digit).",
        "bad_example": "int x = 0xZZ;",
        "good_example": "int x = 0xFF;",
    },
    # Syntax (CRY-E0100..E0199)
    "CRY-E0100": {
        "category": "syntax",
        "severity": "error",
        "title": "Unexpected token",
        "explanation": "The parser found a token that does not fit the grammar rule at this position.",
        "bad_example": "int x = ;",
        "good_example": "int x = 42;",
    },
    "CRY-E0101": {
        "category": "syntax",
        "severity": "error",
        "title": "Missing delimiter or semicolon",
        "explanation": "A required `;`, `,`, `)` or `}` is missing at the end of a statement, argument list, or expression.",
        "bad_example": "int x = 1\nprint(x);",
        "good_example": "int x = 1;\nprint(x);",
    },
    "CRY-E0102": {
        "category": "syntax",
        "severity": "error",
        "title": "Unclosed block or delimiter",
        "explanation": "An opening `{`, `(` or `[` has no matching closing delimiter before EOF.",
        "bad_example": "fn f() ={\n    print(1);",
        "good_example": "fn f() ={\n    print(1);\n}",
    },
    "CRY-E0103": {
        "category": "syntax",
        "severity": "error",
        "title": "Invalid format or interpolation syntax",
        "explanation": "An interpolated expression `${...}` or format specifier inside a string literal could not be parsed.",
        "bad_example": 'print("${x:>4q}");',
        "good_example": 'print("${x:>4d}");',
    },
    # Semantic (CRY-E0200..E0299)
    "CRY-E0200": {
        "category": "semantic",
        "severity": "error",
        "title": "Semantic error",
        "explanation": "The program parsed cleanly but violates a static semantic rule of Cryo.",
        "bad_example": "return 1;",
        "good_example": "fn main() -> int ={\n    return 1;\n}",
    },
    "CRY-E0201": {
        "category": "semantic",
        "severity": "error",
        "title": "Undeclared variable",
        "explanation": "An identifier was read or assigned without a visible `var`, `const`, parameter, or loop-variable declaration in scope.",
        "bad_example": "int total = 10;\nprint(totl);",
        "good_example": "int total = 10;\nprint(total);",
    },
    "CRY-E0202": {
        "category": "semantic",
        "severity": "error",
        "title": "Unknown function",
        "explanation": "A call names a function that is neither a Cryo builtin nor declared/imported in this program.",
        "bad_example": 'print(lenght("abc"));',
        "good_example": 'print(len("abc"));',
    },
    "CRY-E0203": {
        "category": "semantic",
        "severity": "error",
        "title": "Argument count mismatch",
        "explanation": "A function was called with fewer or more arguments than its declaration expects.",
        "bad_example": "fn add(int a, int b) -> int ={ return a + b; }\nprint(add(1));",
        "good_example": "fn add(int a, int b) -> int ={ return a + b; }\nprint(add(1, 2));",
    },
    "CRY-E0204": {
        "category": "semantic",
        "severity": "error",
        "title": "Invalid operator or type usage",
        "explanation": "An operator such as `??` was applied to a value whose static type does not support it (for example, a data-carrying enum).",
        "bad_example": "enum R { Ok(int), Err(string) }\nR r = Ok(1);\nprint(r ?? 0);",
        "good_example": "int? x = null;\nprint(x ?? 0);",
    },
    "CRY-E0205": {
        "category": "semantic",
        "severity": "error",
        "title": "Duplicate declaration",
        "explanation": "Two top-level declarations (functions, structs, enums, or variables in the same scope) share the same name.",
        "bad_example": "fn foo() ={}\nfn foo() ={}",
        "good_example": "fn foo() ={}\nfn bar() ={}",
    },
    "CRY-E0206": {
        "category": "semantic",
        "severity": "error",
        "title": "Invalid struct field assignment",
        "explanation": "Field assignment `obj.field = val` requires `obj` to have a struct type that declares `field`.",
        "bad_example": "struct S { int x; }\nS s = S { x: 1 };\ns.y = 2;",
        "good_example": "struct S { int x; }\nS s = S { x: 1 };\ns.x = 2;",
    },
    "CRY-E0207": {
        "category": "semantic",
        "severity": "error",
        "title": "Invalid control flow statement",
        "explanation": "`break` or `continue` appeared outside a loop (or `break` outside a `switch`).",
        "bad_example": "fn f() ={ break; }",
        "good_example": "fn f() ={\n    for (int i = 0; i < 3; i++) { break; }\n}",
    },
    "CRY-E0208": {
        "category": "semantic",
        "severity": "error",
        "title": "Mutation of immutable value",
        "explanation": "Strings in Cryo are immutable (`s[i] = ...` is forbidden) and `const` bindings cannot be reassigned.",
        "bad_example": 'string s = "abc";\ns[0] = "z";',
        "good_example": 'string s = "abc";\ns = "z" + substr(s, 1, 2);',
    },
    "CRY-E0210": {
        "category": "semantic",
        "severity": "error",
        "title": 'Type mismatch',
        "explanation": 'A value of one type was put where another is declared: an initialiser, an assignment, an argument, a returned value, an element or a field. An `int` is accepted where a `number` is expected; every other conversion is written out.',
        "bad_example": 'int total = "12";',
        "good_example": 'int total = to_int("12");',
    },
    "CRY-E0211": {
        "category": "semantic",
        "severity": "error",
        "title": 'Value may be null',
        "explanation": 'An optional (`T?`) was used where a value that is always there is needed. Test it first, give a default with `??`, or assert it with `!`.',
        "bad_example": 'fn find(int id) -> int? ={ return null; }\nint x = find(1);',
        "good_example": 'fn find(int id) -> int? ={ return null; }\nint x = find(1) ?? 0;',
    },
    "CRY-E0212": {
        "category": "semantic",
        "severity": "error",
        "title": 'Unknown type',
        "explanation": 'A declaration names a type that is neither built in nor declared or imported in this program.',
        "bad_example": 'struct Order { int id; }\nOrdr o = null;',
        "good_example": 'struct Order { int id; }\nOrder o = Order { id: 1 };',
    },
    "CRY-E0213": {
        "category": "semantic",
        "severity": "error",
        "title": 'Missing return',
        "explanation": 'A function that declares a return type can reach its end without returning.',
        "bad_example": 'fn sign(int x) -> int ={\n    if (x > 0) { return 1; }\n}',
        "good_example": 'fn sign(int x) -> int ={\n    if (x > 0) { return 1; }\n    return -1;\n}',
    },
    # Traits & Generics (CRY-E0300..E0399)
    "CRY-E0300": {
        "category": "traits",
        "severity": "error",
        "title": "Trait or generic constraint error",
        "explanation": "A trait implementation or generic instantiation failed static checking.",
        "bad_example": "trait Show { fn show() -> string; }\nstruct A { int x; }\nimpl Show for A {}",
        "good_example": 'trait Show { fn show() -> string; }\nstruct A { int x; }\nimpl Show for A {\n    fn show() -> string ={ return to_string(this.x); }\n}',
    },
    "CRY-E0301": {
        "category": "traits",
        "severity": "error",
        "title": "Missing trait method in impl",
        "explanation": "An `impl Trait for Type` block does not implement every method required by `Trait`.",
        "bad_example": "trait Greet { fn hi() -> string; }\nstruct P { string n; }\nimpl Greet for P {}",
        "good_example": 'trait Greet { fn hi() -> string; }\nstruct P { string n; }\nimpl Greet for P {\n    fn hi() -> string ={ return this.n; }\n}',
    },
    "CRY-E0302": {
        "category": "traits",
        "severity": "error",
        "title": "Trait method signature mismatch",
        "explanation": "An implemented method does not match the parameter count or return type declared by the trait.",
        "bad_example": "trait Calc { fn run(int x) -> int; }\nstruct C {}\nimpl Calc for C { fn run() -> int ={ return 0; } }",
        "good_example": "trait Calc { fn run(int x) -> int; }\nstruct C {}\nimpl Calc for C { fn run(int x) -> int ={ return x; } }",
    },
    "CRY-E0303": {
        "category": "traits",
        "severity": "error",
        "title": "Unknown trait or unsatisfied trait bound",
        "explanation": "A trait name does not exist or a type argument does not implement the trait required by `<T: Trait>`.",
        "bad_example": "trait Show { fn show() -> string; }\nstruct Box { int v; }\nfn display<T: Show>(T x) ={ print(x.show()); }\ndisplay<Box>(Box { v: 1 });",
        "good_example": 'trait Show { fn show() -> string; }\nstruct Box { int v; }\nimpl Show for Box { fn show() -> string ={ return to_string(this.v); } }\nfn display<T: Show>(T x) ={ print(x.show()); }\ndisplay<Box>(Box { v: 1 });',
    },
    "CRY-E0304": {
        "category": "generics",
        "severity": "error",
        "title": "Generic instantiation error",
        "explanation": "A generic function or struct received the wrong number of type arguments or exceeded recursion depth.",
        "bad_example": "fn id<T>(T x) -> T ={ return x; }\nprint(id<int, string>(1));",
        "good_example": "fn id<T>(T x) -> T ={ return x; }\nprint(id<int>(1));",
    },
    # Modules & Foreign (CRY-E0400..E0499)
    "CRY-E0400": {
        "category": "modules",
        "severity": "error",
        "title": "Module resolution error",
        "explanation": "An `import` statement could not be resolved or violated module rules.",
        "bad_example": 'import "missing.cryo";',
        "good_example": 'import "./math_utils.cryo";',
    },
    "CRY-E0401": {
        "category": "modules",
        "severity": "error",
        "title": "Module file not found",
        "explanation": "The file referenced by `import \"...\"` does not exist relative to the importing file or package root.",
        "bad_example": 'import "does_not_exist.cryo";',
        "good_example": 'import "existing_module.cryo";',
    },
    "CRY-E0402": {
        "category": "modules",
        "severity": "error",
        "title": "Circular module import",
        "explanation": "Two or more Cryo modules import each other directly or indirectly in a cycle.",
        "bad_example": '// a.cryo: import "b.cryo";\n// b.cryo: import "a.cryo";',
        "good_example": '// Extract shared types into common.cryo imported by both a.cryo and b.cryo.',
    },
    "CRY-E0403": {
        "category": "modules",
        "severity": "error",
        "title": "Private module item accessed",
        "explanation": "An item in an imported module is private; mark it with `pub` to expose it across module boundaries.",
        "bad_example": '// m.cryo: fn helper() -> int ={ return 1; }\n// main.cryo: import "m.cryo" as m; print(m::helper());',
        "good_example": '// m.cryo: pub fn helper() -> int ={ return 1; }\n// main.cryo: import "m.cryo" as m; print(m::helper());',
    },
    "CRY-E0404": {
        "category": "modules",
        "severity": "error",
        "title": "Module symbol collision",
        "explanation": "An unqualified import introduces a symbol name that collides with another declaration.",
        "bad_example": 'import "a.cryo";\nimport "b.cryo"; // both define fn calc()',
        "good_example": 'import "a.cryo" as a;\nimport "b.cryo" as b;',
    },
    "CRY-E0405": {
        "category": "foreign",
        "severity": "error",
        "title": "Foreign block verification error",
        "explanation": "A foreign language block (`>Lang( ... )`) was used without `import >Lang<` or referenced an invalid structure parameter.",
        "bad_example": '>Go( fmt.Println("hi") )',
        "good_example": 'import >Go<\n>Go( fmt.Println("hi") )',
    },
    # Security (CRY-E0500..E0599)
    "CRY-E0500": {
        "category": "security",
        "severity": "warning",
        "title": "Static security audit finding",
        "explanation": "The static security auditor flagged a potentially risky operation or pattern.",
        "bad_example": 'unsafe { print(1); }',
        "good_example": 'print(1);',
    },
    "CRY-E0501": {
        "category": "security",
        "severity": "error",
        "title": "Tainted command execution",
        "explanation": "Untrusted data flows into `exec()` or `pyro_exec()`, creating a command injection risk.",
        "bad_example": 'string cmd = input("cmd: ");\nexec(cmd);',
        "good_example": 'string cmd = input("cmd: ");\nif (cmd == "status") { exec("git status"); }',
    },
    "CRY-E0502": {
        "category": "security",
        "severity": "error",
        "title": "Tainted file path",
        "explanation": "Untrusted data flows into a file operation (`write_file`, `delete_file`, `read_file`), risking path traversal.",
        "bad_example": 'string p = input("file: ");\nwrite_file(p, "data");',
        "good_example": 'write_file("output.txt", "data");',
    },
    "CRY-E0503": {
        "category": "security",
        "severity": "error",
        "title": "Tainted network request (SSRF)",
        "explanation": "Untrusted data flows into the URL of `http_get()` or `http_post()`, risking Server-Side Request Forgery.",
        "bad_example": 'string u = input("url: ");\nhttp_get(u);',
        "good_example": 'http_get("https://api.example.com/health");',
    },
    "CRY-E0504": {
        "category": "security",
        "severity": "error",
        "title": "Tainted OS open target",
        "explanation": "Untrusted data flows into `pyro_open()`, which launches OS handlers.",
        "bad_example": 'string u = input("open: ");\npyro_open(u);',
        "good_example": 'pyro_open("https://example.com");',
    },
    "CRY-E0505": {
        "category": "security",
        "severity": "error",
        "title": "Hardcoded secret in source code",
        "explanation": "A credential, API token, or private key appears literally in Cryo source code.",
        "bad_example": 'string api_key = "sk-1234567890abcdefghijklmnop";',
        "good_example": 'string api_key = env("API_KEY");',
    },
    "CRY-E0506": {
        "category": "security",
        "severity": "warning",
        "title": "Sensitive operation or broad permission",
        "explanation": "The program invokes a sensitive operation (`exec`, `write_file`, `http_get`, `unsafe`, wildcard permission) that warrants review.",
        "bad_example": 'permissions { exec = ["*"]; }',
        "good_example": 'permissions { exec = ["git"]; }',
    },
    # CodeGen (CRY-E0600..E0699)
    "CRY-E0600": {
        "category": "codegen",
        "severity": "error",
        "title": "Unsupported construct for selected backend",
        "explanation": "The chosen backend intentionally refuses a Cryo feature instead of emitting broken code. Switch to a backend suggested in the message (or `--backend auto`).",
        "bad_example": '// Compiling a string program with --backend wasm',
        "good_example": '// Compile with --backend pyro, --backend go, or --backend auto',
    },
}

_SECURITY_RULE_CODES = {
    "tainted-exec": "CRY-E0501",
    "tainted-path": "CRY-E0502",
    "tainted-ssrf": "CRY-E0503",
    "tainted-open": "CRY-E0504",
    "hardcoded-secret": "CRY-E0505",
    "command-exec": "CRY-E0506",
    "file-write": "CRY-E0506",
    "shell-open": "CRY-E0506",
    "net-egress": "CRY-E0506",
    "llm-egress": "CRY-E0506",
    "process-exit": "CRY-E0506",
    "broad-permission": "CRY-E0506",
    "unsafe-block": "CRY-E0506",
    "unbounded-allocation": "CRY-E0506",
    "toctou-path": "CRY-E0506",
    "untrusted-input": "CRY-E0506",
}


def classify_error(category: str, message: str, rule: Optional[str] = None) -> str:
    """Map an error category + message (or security rule) to a stable CRY-E#### code."""
    low = (message or "").lower()
    cat = (category or "").lower()

    if cat == "security":
        if rule and rule in _SECURITY_RULE_CODES:
            return _SECURITY_RULE_CODES[rule]
        return "CRY-E0500"

    if cat == "lexical":
        if "unterminated" in low or "nao fechad" in low or "não fechad" in low:
            return "CRY-E0001"
        if "escape" in low or "number" in low or "hex" in low or "binary" in low or "octal" in low:
            return "CRY-E0003"
        return "CRY-E0002"

    if cat == "syntax":
        if "format" in low or "interpolat" in low:
            return "CRY-E0103"
        if "eof" in low or "unclosed" in low or "end of file" in low:
            return "CRY-E0102"
        if "unexpected" in low:
            return "CRY-E0100"
        if "expected" in low and any(t in low for t in ("semicolon", "';'", "','", "')'", "'}'", "']'")):
            return "CRY-E0101"
        return "CRY-E0100"

    if cat == "traits" or "[traits error]" in low:
        if "does not implement" in low or "missing" in low:
            return "CRY-E0301"
        if "signature" in low or "parameter" in low or "return type" in low or "arity" in low:
            return "CRY-E0302"
        if "unknown trait" in low or "bound" in low or "not implement" in low:
            return "CRY-E0303"
        return "CRY-E0300"

    if cat == "generics" or "[generics error]" in low:
        return "CRY-E0304"

    if cat == "modules" or "[module error]" in low:
        if "not found" in low or "no such file" in low or "cannot find" in low:
            return "CRY-E0401"
        if "circular" in low or "cycle" in low:
            return "CRY-E0402"
        if "not pub" in low or "private" in low:
            return "CRY-E0403"
        if "collision" in low or "duplicate" in low or "already defined" in low:
            return "CRY-E0404"
        return "CRY-E0400"

    if cat == "foreign" or "[foreign error]" in low:
        return "CRY-E0405"

    if cat == "codegen":
        return "CRY-E0600"

    if "[type error]" in low:
        if "unknown type" in low or "unknown struct" in low:
            return "CRY-E0212"
        if "may be null" in low or " null" in low:
            return "CRY-E0211"
        if "can reach its end" in low:
            return "CRY-E0213"
        if "no field" in low or "given twice in" in low:
            return "CRY-E0206"
        return "CRY-E0210"

    # Semantic (default)
    if "undeclared" in low or "not declared" in low:
        return "CRY-E0201"
    if "unknown function" in low or "unknown method" in low:
        return "CRY-E0202"
    if "argument" in low and ("expect" in low or "arity" in low):
        return "CRY-E0203"
    if "duplicate" in low or "already declared" in low:
        return "CRY-E0205"
    if "field" in low or "not a struct" in low or "has no field" in low:
        return "CRY-E0206"
    if "outside" in low and ("loop" in low or "switch" in low or "function" in low):
        return "CRY-E0207"
    if "immutable" in low or "cannot assign to string" in low or "const" in low:
        return "CRY-E0208"
    if "??" in low or "type" in low or "optional" in low:
        return "CRY-E0204"
    return "CRY-E0200"


def _build_fix(source: Optional[str], line: int, needle: Optional[str],
               suggestion: str):
    """Build a machine-applicable fix when there is a single unambiguous replacement."""
    import re as _re
    if not source or not line or line < 1 or not needle or not suggestion:
        return None
    # Only offer an auto-fix for a single `did you mean \`X\`?` suggestion.
    m = _re.fullmatch(r"did you mean `([^`]+)`\?", suggestion.strip())
    if not m:
        return None
    replacement = m.group(1)
    lines = source.splitlines()
    if line > len(lines):
        return None
    col0, width = _locate(lines[line - 1], needle)
    if lines[line - 1][col0:col0 + width] != needle:
        return None
    return {
        "description": f"Replace `{needle}` with `{replacement}`",
        "line": line,
        "start_column": col0 + 1,
        "end_column": col0 + 1 + width,
        "replacement": replacement,
    }


def make_diagnostic(path: Optional[str], line: int, message: str, *,
                    category: str, source: Optional[str] = None,
                    column: Optional[int] = None, needle: Optional[str] = None,
                    suggestion: str = '', severity: Optional[str] = None,
                    rule: Optional[str] = None, code: Optional[str] = None) -> dict:
    """Create a canonical JSON-serializable diagnostic dictionary."""
    code = code or classify_error(category, message, rule=rule)
    meta = ERROR_CATALOG.get(code, {})
    sev = severity or meta.get("severity", "error")
    line = max(1, int(line)) if line and int(line) > 0 else 1

    col1 = int(column) if column and int(column) > 0 else 1
    end_col1 = col1 + 1
    if source:
        lines = source.splitlines()
        if 1 <= line <= len(lines):
            if column and int(column) > 0:
                col1 = int(column)
                end_col1 = col1 + (len(needle) if needle else 1)
            else:
                col0, width = _locate(lines[line - 1], needle)
                col1 = col0 + 1
                end_col1 = col1 + max(1, width)

    clean_suggestion = (suggestion or '').strip()
    fix = _build_fix(source, line, needle, clean_suggestion)
    return {
        "file": path or "<input>",
        "line": line,
        "column": col1,
        "end_column": end_col1,
        "code": code,
        "severity": sev,
        "category": category,
        "message": message.strip(),
        "suggestion": clean_suggestion or None,
        "fix": fix,
    }


def explain(code: str) -> Optional[str]:
    """Return a formatted explanation for `code` (e.g. 'CRY-E0202'), or None."""
    key = (code or "").strip().upper()
    entry = ERROR_CATALOG.get(key)
    if not entry:
        return None
    return "\n".join([
        f"{key} [{entry['category']}] — {entry['title']}",
        "",
        "Explanation:",
        f"  {entry['explanation']}",
        "",
        "Wrong example:",
        *[f"  {ln}" for ln in entry["bad_example"].splitlines()],
        "",
        "Corrected example:",
        *[f"  {ln}" for ln in entry["good_example"].splitlines()],
    ])


def list_codes() -> str:
    """Return a formatted index of all registered CRY-E#### diagnostic codes."""
    lines = ["Cryo diagnostic error codes:"]
    for code in sorted(ERROR_CATALOG):
        e = ERROR_CATALOG[code]
        lines.append(f"  {code}  [{e['category']:<8}]  {e['title']}")
    return "\n".join(lines)


def _extract_line_col(msg: str):
    """Recover (line, col, needle) from front-end exception text when needed."""
    import re as _re
    m = _re.search(r"Line (\d+)(?:,\s*Col (\d+))?", msg)
    line = int(m.group(1)) if m else 1
    col = int(m.group(2)) if (m and m.group(2)) else None
    tok = _re.search(r"\((['\"])(.+?)\1\)", msg)
    needle = tok.group(2) if tok else None
    if not needle:
        q = _re.search(r"'([^']+)'", msg)
        needle = q.group(1) if q else None
    return line, col, needle


def collect_diagnostics(source: str, path: Optional[str] = None,
                        audit: bool = False,
                        base_dir: Optional[str] = None) -> List[dict]:
    """Run the front-end analysis pipeline and return structured diagnostics.

    Used by `--diagnostics=json` and `Burnout/lsp.py` so both consume the exact
    same structured representation instead of parsing formatted error text.
    """
    from lexer import Lexer, LexerError
    from parser import Parser, ParseError
    import modules
    import generics
    import traits
    import semantic
    import foreign
    import security

    out: List[dict] = []
    bdir = base_dir or (os.path.dirname(os.path.abspath(path)) if path else None)

    # 1. Lexical
    try:
        tokens = Lexer(source).tokenize()
    except LexerError as e:
        epath = getattr(e, 'path', None) or path
        line, col, needle = _extract_line_col(str(e))
        out.append(make_diagnostic(epath, line, str(e), category="lexical",
                                   source=source, column=col, needle=needle))
        return out

    # 2. Syntax
    try:
        ast = Parser(tokens).parse()
    except ParseError as e:
        epath = getattr(e, 'path', None) or path
        errs = getattr(e, 'errors', None) or [str(e)]
        for msg in errs:
            line, col, needle = _extract_line_col(msg)
            out.append(make_diagnostic(epath, line, msg, category="syntax",
                                       source=source, column=col, needle=needle))
        return out

    # 3. Modules
    resolved = ast
    try:
        resolved = modules.resolve_modules(ast, bdir)
    except modules.ModuleError as e:
        epath = getattr(e, 'path', None) or path
        line, col, needle = _extract_line_col(str(e))
        out.append(make_diagnostic(epath, line, str(e), category="modules",
                                   source=source, column=col, needle=needle))
    except (LexerError, ParseError) as e:
        epath = getattr(e, 'path', None) or path
        esrc = None
        if epath and os.path.isfile(epath):
            try:
                esrc = open(epath, encoding='utf-8').read()
            except OSError:
                esrc = None
        cat = "lexical" if isinstance(e, LexerError) else "syntax"
        errs = getattr(e, 'errors', None) or [str(e)]
        for msg in errs:
            line, col, needle = _extract_line_col(msg)
            out.append(make_diagnostic(epath, line, msg, category=cat,
                                       source=esrc, column=col, needle=needle))
        return out

    # 4. Generics + Traits
    try:
        resolved = generics.monomorphize(resolved)
    except RuntimeError as e:
        line, col, needle = _extract_line_col(str(e))
        out.append(make_diagnostic(path, line, str(e), category="generics",
                                   source=source, column=col, needle=needle))
        return out

    try:
        resolved = traits.lower_traits(resolved)
    except RuntimeError as e:
        line, col, needle = _extract_line_col(str(e))
        out.append(make_diagnostic(path, line, str(e), category="traits",
                                   source=source, column=col, needle=needle))
        return out

    # 5. Semantic
    for item in semantic.detailed_findings(resolved):
        line, msg, needle, note, file = (list(item) + [None, None, '', None])[:5]
        esrc = source
        if file:
            try:
                with open(file, encoding='utf-8') as f:
                    esrc = f.read()
            except OSError:
                esrc = None
        out.append(make_diagnostic(file or path, line or 1, msg, category="semantic",
                                   source=esrc, needle=needle,
                                   suggestion=note or ''))

    # 6. Foreign blocks
    try:
        foreign.verify(resolved)
    except foreign.ForeignError as e:
        line, col, needle = _extract_line_col(str(e))
        out.append(make_diagnostic(path, line, str(e), category="foreign",
                                   source=source, column=col, needle=needle))

    # 7. Security audit (when requested)
    if audit:
        sev_map = {'HIGH': 'error', 'MEDIUM': 'warning', 'LOW': 'info'}
        for f in security.audit_ast(resolved):
            out.append(make_diagnostic(
                path, getattr(f, 'line', 0) or 1,
                f"[{f.level}] {f.rule}: {f.message}",
                category="security", source=source,
                severity=sev_map.get(f.level, 'warning'),
                rule=f.rule))

    return out
