# ============================================================
#  Cryo Compiler - Type strings, parsed
#
#  The front end carries types as the text the program wrote: `int`,
#  `map<string,Box<int>>[]`, `fn(int)->bool?`. That is compact and every code
#  generator reads it, but asking a question about one ("is this optional?",
#  "what does it hold?") by slicing the text gets the nested cases wrong —
#  `map<string,Box<int>>` split at its commas is three pieces, and
#  `Box<int>[]` does not end in '>'.
#
#  This module is the one place that takes a type apart. A parsed type is a
#  plain tuple, so it compares and hashes by value:
#
#      ('name', 'int')            any single name: primitive, struct, enum
#      ('gen',  'Box', (T, ...))  a generic applied to arguments
#      ('map',  K, V)             ('fut', T)      ('arr', T)     ('opt', T)
#      ('fn',   (P, ...), R)
# ============================================================
from functools import lru_cache
from typing import Callable, Optional, Tuple

T = Tuple


class TypeSyntaxError(ValueError):
    pass


def _tokens(s: str):
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
        elif c.isalnum() or c == '_':
            j = i
            while j < n and (s[j].isalnum() or s[j] == '_'
                             or (s[j] == ':' and s[j:j + 2] == '::')
                             or (s[j] == ':' and s[j - 1] == ':')):
                j += 1
            out.append(s[i:j])
            i = j
        elif s.startswith('->', i) or s.startswith('[]', i):
            out.append(s[i:i + 2])
            i += 2
        elif c in '<>(),?':
            out.append(c)
            i += 1
        else:
            raise TypeSyntaxError(s)
    return out


class _P:
    def __init__(self, s: str):
        self.s, self.t, self.i = s, _tokens(s), 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, want=None):
        tok = self.peek()
        if tok is None or (want is not None and tok != want):
            raise TypeSyntaxError(self.s)
        self.i += 1
        return tok

    def args(self, close: str):
        out = []
        while self.peek() != close:
            out.append(self.type())
            if self.peek() == ',':
                self.take()
        self.take(close)
        return tuple(out)

    def type(self):
        tok = self.take()
        if tok == '(':
            base = self.type()
            self.take(')')
        elif tok == 'fn' and self.peek() == '(':
            self.take('(')
            ps = self.args(')')
            ret = ('name', 'void')
            if self.peek() == '->':
                self.take()
                ret = self.type()
            base = ('fn', ps, ret)
        elif not (tok[0].isalnum() or tok[0] == '_'):
            raise TypeSyntaxError(self.s)
        elif self.peek() == '<':
            self.take()
            a = self.args('>')
            if tok == 'map' and len(a) == 2:
                base = ('map', a[0], a[1])
            elif tok == 'future' and len(a) == 1:
                base = ('fut', a[0])
            else:
                base = ('gen', tok, a)
        else:
            base = ('name', tok)
        while self.peek() in ('[]', '?'):
            base = ('arr', base) if self.take() == '[]' else ('opt', base)
        return base


@lru_cache(maxsize=4096)
def parse(s: Optional[str]):
    """The parsed form of a type string, or None when it is not one."""
    if not s:
        return None
    try:
        p = _P(s)
        t = p.type()
        return t if p.peek() is None else None
    except TypeSyntaxError:
        return None


def show(t) -> str:
    """Back to the text form. `parse(show(t)) == t` for every type."""
    if t is None:
        return 'any'
    k = t[0]
    if k == 'name':
        return t[1]
    if k == 'gen':
        return f"{t[1]}<{','.join(show(a) for a in t[2])}>"
    if k == 'map':
        return f"map<{show(t[1])},{show(t[2])}>"
    if k == 'fut':
        return f"future<{show(t[1])}>"
    if k == 'fn':
        return f"fn({','.join(show(p) for p in t[1])})->{show(t[2])}"
    # A function type's own result swallows a suffix: `fn()->int[]` is a
    # function returning an array, so an ARRAY OF FUNCTIONS needs the parens.
    inner = f"({show(t[1])})" if t[1] and t[1][0] == 'fn' else show(t[1])
    return inner + ('[]' if k == 'arr' else '?')


def rewrite(s: str, fn: Callable) -> str:
    """Apply `fn` to every part of a type string, innermost first.

    `fn` receives a parsed type and returns the one that replaces it. A string
    this module cannot parse is returned untouched.
    """
    t = parse(s)
    if t is None:
        return s

    def go(x):
        k = x[0]
        if k == 'gen':
            x = ('gen', x[1], tuple(go(a) for a in x[2]))
        elif k == 'map':
            x = ('map', go(x[1]), go(x[2]))
        elif k == 'fn':
            x = ('fn', tuple(go(p) for p in x[1]), go(x[2]))
        elif k in ('arr', 'opt', 'fut'):
            x = (k, go(x[1]))
        return fn(x)

    new = go(t)
    # Unchanged text stays EXACTLY as written: `(int)` and `fn(int)` are valid
    # spellings `show` would normalise, and artifacts are compared bytewise.
    return s if new == t else show(new)


def names(t):
    """Every type NAME mentioned inside `t` (primitives included)."""
    if t is None:
        return
    k = t[0]
    if k == 'name':
        yield t[1]
        return
    if k == 'gen':
        yield t[1]
        parts = t[2]
    elif k == 'fn':
        parts = t[1] + (t[2],)
    else:
        parts = t[1:]
    for p in parts:
        yield from names(p)
