# ============================================================
#  Cryo Compiler - Static types
#
#  One walk over the tree that knows the type of every expression it can, and
#  uses it for three things:
#
#    resolve()    `shape.area()` calls the `area` of the RECEIVER's type, and
#                 `var x = …` gets the type of its initialiser. Runs at the end
#                 of trait lowering, so every driver gets it.
#    analyze()    reports what cannot be right: a string where an int was
#                 declared, a field the struct does not have, a function that
#                 falls off its end without returning.
#    elaborate()  makes `int -> number` a CONVERSION rather than a label. The
#                 dynamic engines (pyro, node, python) store whatever they are
#                 given, so `number custo = 7; custo / 2` was 3 there and 3.5 on
#                 go and c++ — the same program, two answers, no diagnostic.
#
#  THE RULE FOR REPORTING: only what is wrong whatever happens at run time.
#  Where a type is not known the answer is None, None is compatible with
#  everything, and nothing is said. `any` is None by definition. A false alarm
#  rejects a working program, which costs more than a missed mistake.
# ============================================================
import copy
import re
from typing import Dict, List, Optional, Set, Tuple

import diagnostics as _dx
import typesys
from ast_nodes import (
    ArrayLiteral, Assert, Assignment, AwaitExpr, BinaryExpr, Block, Break,
    CallExpr, CallValueExpr, CastExpr, CompoundAssignment, ConstDecl, Continue,
    DoWhile, EnumDecl, FieldAccess, FieldAssignment, For, ForEach, ForeignBlock,
    FunctionDecl, Identifier, If, ImplDecl, Increment, IndexAccess,
    IndexAssignment, Lambda, Literal, MapLiteral, MatchCase, MatchStatement,
    MethodCallExpr, ModuleImport, NamedArg, Node, Program, Return, SafetyBlock,
    SkillDecl, SpawnExpr, StructDecl, StructInit, Switch, SwitchCase, TernaryExpr,
    TraitDecl, TryCatch, TypeAliasDecl, TryExpr, UnaryExpr, UnwrapExpr, VarDecl, While,
)

INT, NUM = ('name', 'int'), ('name', 'number')
STR, BOOL = ('name', 'string'), ('name', 'bool')
VOID, NULL = ('name', 'void'), ('null',)
_PRIMS = {'int', 'number', 'string', 'bool'}
_KNOWN = _PRIMS | {'void', 'any', 'Skill', 'Tool'}
INFERRED = ('var', 'let')          # `var x = …` / `let x = …`

# What each builtin returns. Only the ones with ONE answer: a builtin that may
# hand back null, or whose result follows its argument, is in _call_type or
# left out — an omission is silent, a wrong entry is a false alarm.
_RET: Dict[str, tuple] = {}
for _t, _names in (
    (NUM, 'sqrt pow floor ceil round to_number hypot random sin cos tan atan2 '
          'exp log input_num fbuf_get'),
    (INT, 'len to_int find index_of count sign gcd now_ms monotonic_ms '
          'monotonic_us random_int byte_len input_int cpu_count surf_get '
          'fbuf_len atomic_load atomic_add db_open db_exec http_start'),
    (STR, 'to_string upper lower trim replace substr join repeat pad_start '
          'pad_end json_encode input url_encode url_decode sha256 hmac_sha256 '
          'sha512 pbkdf2_sha256 random_token base64url_encode typeof '
          'schema_of digest_b64 pfx_sign'),
    (BOOL, 'has contains starts_with ends_with file_exists is_dir'),
    (('arr', STR), 'split list_dir args asset_names'),
    (('arr', INT), 'read_bytes'),
    (('map', STR, STR), 'pfx_info http_request http_poll'),
    (('arr', ('map', STR, STR)), 'db_query'),
):
    for _n in _names.split():
        _RET[_n] = _t

_INTEGRAL = {'floor', 'ceil', 'round'}     # number-typed, whole-valued
_FROM_ARG = {'abs', 'min', 'max', 'clamp'}
_NEVER_RETURNS = {'throw', 'pyro_exit'}


def written(name):
    """`x`, for the variable the arms of `int x = match … { … }` fill."""
    return re.sub(r'^__match_value_\d+_', '', name)


def _strip(t):
    return t[1] if t and t[0] == 'opt' else t


def _is(t, *names):
    return t is not None and t[0] == 'name' and t[1] in names


class Checker:
    def __init__(self, program: Program, methods=None, report=False, coerce=False,
                 lower=False, unwrap=False):
        self.program = program
        # Set by resolve(): also expand what only exists in source — defaults,
        # named arguments, `...base`, the reflection builtins.
        self.lower = lower
        self.decls: Dict[str, Node] = {}      # structs and functions, by name
        self.made: Dict[str, FunctionDecl] = {}
        self.methods: Dict[Tuple[str, str], str] = methods or {}
        self.report, self.coerce_nums = report, coerce
        self.unwrap = unwrap                  # set by unwrap_narrowed()
        self.errors: List[tuple] = []
        self.structs: Dict[str, Dict[str, Optional[tuple]]] = {}
        self.enums: Dict[str, EnumDecl] = {}
        self.data_enums: Set[str] = set()
        self.type_aliases: Set[str] = set()   # only on a tree not yet expanded
        self.members: Dict[str, Tuple[str, object]] = {}
        self.homonyms: Dict[str, List[str]] = {}       # member -> the enums that have it
        self.fns: Dict[str, tuple] = {}       # name -> ([param types], ret)
        self.scopes: List[Dict[str, Optional[tuple]]] = [{}]
        self.nonnull: Set[str] = set()
        self.ret = None                       # declared return of this function
        self.in_fn = False
        self.line = 0
        self.file = None
        self.type_params: Set[str] = set()
        # A module that is still to be resolved may define any type at all.
        self.open_world = any(isinstance(s, ModuleImport) for s in program.statements)

    # ── reporting ───────────────────────────────────────────

    def err(self, msg, needle=None, note='', line=0):
        if self.report:
            self.errors.append((line or self.line, f"[Type Error] {msg}",
                                needle, note, self.file))

    @staticmethod
    def show(t):
        # `cad__Produto` is how an aliased import is stored; the program wrote
        # `cad::Produto`, and a message has to name what the reader can find.
        return ('null' if t == NULL else
                typesys.show(t).replace('__', '::') if t else 'any')

    # ── types ───────────────────────────────────────────────

    def norm(self, s):
        """A type string as this pass uses it: names it cannot vouch for
        become None, so they are compatible with everything."""
        def go(t):
            if t is None:
                return None
            k = t[0]
            if k == 'name':
                n = t[1]
                return t if (n in _PRIMS or n == 'void' or n in self.structs
                             or n in self.enums) else None
            if k == 'gen':
                return None
            if k == 'fn':
                return ('fn', tuple(go(p) for p in t[1]), go(t[2]))
            return (k,) + tuple(go(x) for x in t[1:])
        t = go(typesys.parse(s) if isinstance(s, str) else s)
        # `any?` says nothing `any` does not
        return None if t == ('opt', None) else t

    def check_type(self, s, line=0):
        if not self.report or self.open_world or not isinstance(s, str):
            return
        for n in typesys.names(typesys.parse(s)):
            if (n in _KNOWN or n in INFERRED or n in self.structs or n in self.enums
                    or n in self.type_params or n in self.type_aliases or '::' in n):
                continue
            pool = list(_KNOWN) + list(self.structs) + list(self.enums)
            self.err(f"unknown type '{n}'", needle=n, note=_dx.hint(n, pool), line=line)

    def compat(self, src, dst, deep=False) -> bool:
        """May a `src` go where a `dst` is declared? True when in doubt.

        `deep` is set inside a container, where int does NOT become number:
        an int[] handed over as number[] is not rebuilt, so its elements would
        still be ints on the other side.
        """
        if src is None or dst is None or src == dst or src == NULL:
            return True
        src, dst = _strip(src), _strip(dst)
        if src is None or dst is None or src == dst:
            return True
        ks, kd = src[0], dst[0]
        if ks == 'name' and kd == 'name':
            a, b = src[1], dst[1]
            if a == 'int' and b == 'number':
                return not deep
            # An enum with no data IS an integer on every backend.
            for x, y in ((a, b), (b, a)):
                if x in self.enums and x not in self.data_enums and y == 'int':
                    return True
            return False
        if ks != kd:
            return False
        if ks == 'fn':
            if len(src[1]) != len(dst[1]):
                return False
            return all(self.compat(p, q, True) or self.compat(q, p, True)
                       for p, q in zip(src[1] + (src[2],), dst[1] + (dst[2],)))
        return all(self.compat(a, b, True) for a, b in zip(src[1:], dst[1:]))

    def join(self, a, b):
        """The one type that covers both, or None."""
        if a == b:
            return a
        if a == NULL or b == NULL:
            o = b if a == NULL else a
            return None if o is None else o if o[0] == 'opt' else ('opt', o)
        if a is None or b is None:
            return None
        if a[0] == 'opt' or b[0] == 'opt':
            j = self.join(_strip(a), _strip(b))
            return ('opt', j) if j else None
        if {a, b} == {INT, NUM}:
            return NUM
        if a[0] == 'arr' and b[0] == 'arr':
            return ('arr', a[1] if b[1] is None else b[1] if a[1] is None else None)
        return None

    # ── scopes and null facts ───────────────────────────────

    def lookup(self, name):
        for s in reversed(self.scopes):
            if name in s:
                return s[name]
        return None

    def in_scope(self, name):
        return any(name in s for s in self.scopes)

    def declare(self, name, t):
        self.scopes[-1][name] = t
        self.nonnull.discard(name)

    @staticmethod
    def path(n):
        parts = []
        while isinstance(n, FieldAccess):
            parts.append(n.field)
            n = n.obj
            if isinstance(n, UnwrapExpr):       # `p!.nome` is about p.nome too
                n = n.operand
        if not isinstance(n, Identifier):
            return None
        return '.'.join([n.name] + parts[::-1])

    def facts(self, cond, truth: bool) -> Set[str]:
        """The names known not to be null once `cond` came out `truth`."""
        if isinstance(cond, UnaryExpr) and cond.op == '!':
            return self.facts(cond.operand, not truth)
        if not isinstance(cond, BinaryExpr):
            return set()
        if cond.op == ('&&' if truth else '||'):
            return self.facts(cond.left, truth) | self.facts(cond.right, truth)
        if cond.op == ('!=' if truth else '=='):
            for a, b in ((cond.left, cond.right), (cond.right, cond.left)):
                if isinstance(b, Literal) and b.kind == 'null':
                    p = self.path(a)
                    return {p} if p else set()
        elif truth and cond.op in ('==', '<', '>', '<=', '>='):
            # `x == 3` answers the null question too
            return {p for p in (self.path(cond.left), self.path(cond.right)) if p}
        return set()

    def forget(self, name):
        self.nonnull = {p for p in self.nonnull
                        if p != name and not p.startswith(name + '.')}

    # ── declarations ────────────────────────────────────────

    def collect(self):
        for n in self.program.statements:
            if isinstance(n, (StructDecl, FunctionDecl)):
                self.decls[n.name] = n
            if isinstance(n, TypeAliasDecl):
                self.type_aliases.add(n.name)
            if isinstance(n, StructDecl):
                self.structs[n.name] = {}
            elif isinstance(n, EnumDecl):
                self.enums[n.name] = n
                if any(m.fields for m in n.members):
                    self.data_enums.add(n.name)
        for n in self.program.statements:
            if isinstance(n, StructDecl):
                self.structs[n.name] = {f.name: self.norm(f.field_type) for f in n.fields}
            elif isinstance(n, EnumDecl):
                for m in n.members:
                    for spelled in (m.name, f"{n.name}_{m.name}"):
                        self.members[spelled] = (n.name, m)
                    self.homonyms.setdefault(m.name, []).append(n.name)
            elif isinstance(n, FunctionDecl):
                self.fns[n.name] = ([self.norm(pt) for pt, _ in n.params],
                                    self.norm(n.return_type) if n.return_type else None)
        # Module state is visible inside every function, whichever comes first.
        # An inferred one needs its initialiser typed, quietly: the real visit
        # comes later and reports then.
        report, coerce = self.report, self.coerce_nums
        self.report = self.coerce_nums = False
        for n in self.program.statements:
            if isinstance(n, (VarDecl, ConstDecl)):
                t = self.norm(n.var_type)
                if n.var_type in INFERRED:
                    t = self.inferred(self.expr(n.value)[1])
                self.scopes[0][n.name] = t
        self.report, self.coerce_nums = report, coerce

    def run(self):
        self.collect()
        for i, n in enumerate(self.program.statements):
            self.file = getattr(n, 'src_file', None)
            # What a statement of the module proves holds for the next ones, as
            # inside a function: `if (x == null) { throw(…); }  int y = x;`.
            # self.function() starts each function knowing nothing.
            if isinstance(n, FunctionDecl):
                self.function(n)
            elif isinstance(n, ImplDecl):
                for m in n.methods:
                    self.function(m, this=n.target_type)
            elif isinstance(n, StructDecl):
                self.type_params = set(n.type_params)
                for f in n.fields:
                    self.check_type(f.field_type, f.line or n.line)
                    if f.default is not None:
                        self.line = f.line or n.line
                        ft = self.norm(f.field_type)
                        f.default, t = self.expr(f.default, ft)
                        f.default = self.fit(f.default, t, ft,
                                             f"default field '{f.name}', which is {{1}}, to {{0}}",
                                             f.name)
                self.type_params = set()
            elif isinstance(n, EnumDecl):
                for m in n.members:
                    for f in m.fields:
                        self.check_type(f, m.line or n.line)
            elif not isinstance(n, (TraitDecl, SkillDecl)):
                self.stmt(n)
        self.program.statements.extend(self.made.values())
        return self.errors

    def fatal(self, msg, line=0):
        """An error that leaves nothing sensible to go on with. Raised even
        when not reporting, because the lowering itself cannot be done."""
        raise RuntimeError(f"[Semantic Error] Line {line or self.line}: {msg}")

    def function(self, fn: FunctionDecl, this=None):
        saved = self.scopes, self.nonnull, self.ret, self.in_fn, self.type_params
        self.scopes = [self.scopes[0], {}]
        self.nonnull = set()
        self.type_params = set(fn.type_params)
        self.ret = self.norm(fn.return_type) if fn.return_type else None
        self.in_fn = True
        self.line = fn.line
        if this:
            self.declare('this', self.norm(this))
        for pt, pn in fn.params:
            self.check_type(pt, fn.line)
            self.declare(pn, self.norm(pt))
        if fn.return_type:
            self.check_type(fn.return_type, fn.line)
        self.block(fn.body)
        if (self.ret is not None and self.ret != VOID and self.ret[0] != 'opt'
                and not self.ends(fn.body) and not _has_foreign(fn.body)):
            self.err(f"function '{self.pretty(fn.name)}' returns "
                     f"'{self.show(self.ret)}' but can reach its end without a return",
                     needle=fn.name.split('__')[-1], line=fn.line,
                     note="add a `return` (or a `throw`) on every path")
        self.scopes, self.nonnull, self.ret, self.in_fn, self.type_params = saved

    @staticmethod
    def pretty(name):
        if name.startswith('__cryo_'):          # `parse_int`, as the program wrote it
            return name[len('__cryo_'):]
        return name.replace('__', '::') if not name.startswith('__') else name

    # ── control flow ────────────────────────────────────────

    def ends(self, body) -> bool:
        """True when control cannot run off the end of `body`."""
        return any(self.stmt_ends(s) for s in body or [])

    def stmt_ends(self, s) -> bool:
        if isinstance(s, (Return, Break, Continue)):
            return True
        if isinstance(s, CallExpr):
            return s.callee in _NEVER_RETURNS and s.callee not in self.fns
        if isinstance(s, Assert):
            return isinstance(s.condition, Literal) and s.condition.value is False
        if isinstance(s, If):
            return bool(s.else_body) and self.ends(s.then_body) and self.ends(s.else_body)
        if isinstance(s, (Block, SafetyBlock)):
            return self.ends(s.body)
        if isinstance(s, While):
            return (isinstance(s.condition, Literal) and s.condition.value is True
                    and not _breaks(s.body))
        if isinstance(s, For):
            return ((s.condition is None or (isinstance(s.condition, Literal)
                                             and s.condition.value is True))
                    and not _breaks(s.body))
        if isinstance(s, DoWhile):
            return self.ends(s.body) and not _breaks(s.body)
        if isinstance(s, TryCatch):
            if s.finally_body and self.ends(s.finally_body):
                return True
            return self.ends(s.try_body) and (s.catch_body is None
                                              or self.ends(s.catch_body))
        if isinstance(s, Switch):
            bodies = [c.body for c in s.cases] + [s.default_body or []]
            # `case 1: case 2: return 0;` — an empty case goes on into the next
            return bool(s.default_body) and all(
                (not b or self.ends(b)) and not _breaks(b) for b in bodies)
        if isinstance(s, MatchStatement):   # exhaustive, or semantic refused it
            return bool(s.cases) and all(self.ends(c.body) for c in s.cases)
        return False

    # ── statements ──────────────────────────────────────────

    def block(self, body, extra: Set[str] = frozenset(), names=None):
        saved = self.nonnull
        self.nonnull = saved | extra
        self.scopes.append(dict(names or {}))
        for s in body or []:
            self.stmt(s)
        self.scopes.pop()
        # What the block learned holds only inside it; what it INVALIDATED
        # (a reassignment) is left alone — erring towards silence.
        self.nonnull = saved

    def inferred(self, t):
        return None if t == NULL else t

    def stmt(self, n):
        ln = getattr(n, 'line', 0)
        if ln:
            self.line = ln
        if isinstance(n, (VarDecl, ConstDecl)):
            self.var_decl(n)
        elif isinstance(n, Assignment):
            t = self.lookup(n.name)
            n.value, vt = self.expr(n.value, t)
            n.value = self.fit(n.value, vt, t, f"assign {{}} to '{written(n.name)}', which is {{}}",
                               written(n.name))
            self.forget(n.name)
            if vt is not None and vt != NULL and vt[0] != 'opt':
                self.nonnull = self.nonnull | {n.name}
        elif isinstance(n, CompoundAssignment):
            n.value, vt = self.expr(n.value)
            t = self.lookup(n.name)
            if t and t[0] == 'opt' and n.name in self.nonnull:
                t = t[1]                        # `if (x != null) { x += 1; }`
                if self.unwrap:
                    self.binop(n.op[:-1], t, vt, n)
                    self.become(n, Assignment(n.name, BinaryExpr(
                        n.op[:-1], UnwrapExpr(Identifier(n.name), True), n.value)))
                    return
            rt = self.binop(n.op[:-1], t, vt, n)
            if _strip(t) == INT and rt == NUM:
                self.err(f"'{n.name} {n.op}' would store a number in '{n.name}', "
                         f"which is int", n.name, _TO_INT)
            elif rt is not None and not self.compat(rt, t):
                self.err(f"'{n.name} {n.op}' would store a {self.show(rt)} in "
                         f"'{n.name}', which is {self.show(t)}", n.name)
        elif isinstance(n, IndexAssignment):
            n.obj, ot = self.expr(n.obj)
            n.index, it = self.expr(n.index)
            base = _strip(ot)
            et = None
            if base and base[0] == 'arr':
                et = base[1]
                self.check_index(it)
            elif base and base[0] == 'map':
                et = base[2]
                n.index = self.fit(n.index, it, base[1], "use {} as a key of a map keyed by {}")
            n.value, vt = self.expr(n.value, et)
            n.value = self.fit(n.value, vt, et, "store {} in a collection of {}")
        elif isinstance(n, FieldAssignment):
            n.obj, ot = self.expr(n.obj)
            ft = self.field_type(ot, n.field)
            n.value, vt = self.expr(n.value, ft)
            n.value = self.fit(n.value, vt, ft,
                               f"assign {{}} to field '{n.field}', which is {{}}", n.field)
            p = self.path(FieldAccess(n.obj, n.field))
            if p:
                self.forget(p)
                if vt is not None and vt != NULL and vt[0] != 'opt':
                    self.nonnull = self.nonnull | {p}
        elif isinstance(n, Return):
            self.return_(n)
        elif isinstance(n, If):
            n.condition, _ = self.expr(n.condition)
            yes, no = self.facts(n.condition, True), self.facts(n.condition, False)
            self.block(n.then_body, yes)
            self.block(n.else_body, no)
            if self.ends(n.then_body):
                self.nonnull = self.nonnull | no
            elif n.else_body and self.ends(n.else_body):
                self.nonnull = self.nonnull | yes
            elif len(n.then_body) == 1 and isinstance(n.then_body[0], Assignment):
                # `x ??= v` and its longhand: null on neither path afterwards
                self.nonnull = self.nonnull | (no & {n.then_body[0].name})
        elif isinstance(n, While):
            n.condition, _ = self.expr(n.condition)
            self.block(n.body, self.facts(n.condition, True))
        elif isinstance(n, DoWhile):
            self.block(n.body)
            n.condition, _ = self.expr(n.condition)
        elif isinstance(n, For):
            self.scopes.append({})
            if n.init is not None:
                self.stmt(n.init)
            if n.condition is not None:
                n.condition, _ = self.expr(n.condition)
            if n.update is not None:
                self.stmt(n.update)
            self.block(n.body, self.facts(n.condition, True) if n.condition else set())
            self.scopes.pop()
        elif isinstance(n, ForEach):
            self.for_each(n)
        elif isinstance(n, Switch):
            n.subject, st = self.expr(n.subject)
            for c in n.cases:
                c.values = [self.expr(v, st)[0] for v in c.values]
                self.block(c.body)
            self.block(n.default_body)
        elif isinstance(n, MatchStatement):
            n.subject, st = self.expr(n.subject)
            for c in n.cases:
                c.pattern_name = self.which(c.pattern_name, st)
                _, m = self.members.get(c.pattern_name, (None, None))
                types = [self.norm(f) for f in m.fields] if m else []
                types += [None] * len(c.pattern_vars)
                self.block(c.body, names=dict(zip(c.pattern_vars, types)))
            if self.lower:
                self.plain_match(n, st)
        elif isinstance(n, TryCatch):
            self.block(n.try_body)
            if n.catch_type:
                self.check_type(n.catch_type)
            names = {n.catch_name: self.norm(n.catch_type)} if n.catch_name else None
            self.block(n.catch_body, names=names)
            self.block(n.finally_body)
        elif isinstance(n, Assert):
            n.condition, _ = self.expr(n.condition)
            if n.message is not None:
                n.message, _ = self.expr(n.message)
            self.nonnull = self.nonnull | self.facts(n.condition, True)
        elif isinstance(n, (Block, SafetyBlock)):
            self.block(n.body)
        elif isinstance(n, Increment):
            t = _strip(self.lookup(n.name))
            if t is not None and not _is(t, 'int', 'number'):
                self.err(f"'{n.op}' needs a number, and '{n.name}' is {self.show(t)}", n.name)
            if self.unwrap and (self.lookup(n.name) or ('',))[0] == 'opt' and n.name in self.nonnull:
                self.become(n, Assignment(n.name, BinaryExpr(
                    n.op[0], UnwrapExpr(Identifier(n.name), True), Literal('int', 1))))
        elif isinstance(n, (CallExpr, MethodCallExpr, CallValueExpr)):
            new, _ = self.expr(n)
            if new is not n:
                self.become(n, new)
        elif isinstance(n, FunctionDecl):
            self.function(n)
        elif isinstance(n, Node) and hasattr(n, 'operand'):
            n.operand, _ = self.expr(n.operand)
        elif isinstance(n, Node) and hasattr(n, 'expr'):
            n.expr, _ = self.expr(n.expr)

    @staticmethod
    def become(n, new):
        """Turn a statement into another: its parent cannot swap it."""
        n.__class__ = new.__class__
        keep = getattr(n, 'line', 0)
        n.__dict__.clear()
        n.__dict__.update(new.__dict__)
        n.line = getattr(n, 'line', 0) or keep

    def plain_match(self, n, st):
        """`match c { VERDE => … }` on an enum without data, as the `switch` it is.

        A member of one is a number, and the backends' `match` reads the tag of
        a value that carries data: they aborted, refused it or did not compile.
        """
        owners = {self.members[c.pattern_name][0] for c in n.cases
                  if c.pattern_name in self.members}
        if len(owners) != 1 or owners & self.data_enums:
            return
        enum, = owners
        said = {self.members[c.pattern_name][1].name for c in n.cases
                if c.pattern_name in self.members}
        if all(c.pattern_name != '_' for c in n.cases) and said != {
                m.name for e, m in self.members.values() if e == enum}:
            return                  # semantic.py says which members have no arm
        pre, subject = [], n.subject
        if not isinstance(subject, Identifier):
            self.plain_matches = getattr(self, 'plain_matches', 0) + 1
            subject = Identifier(f"__enum{self.plain_matches}")
            pre = [VarDecl(typesys.show(st) if st else enum, subject.name, n.subject)]
        cases = [c for c in n.cases if c.pattern_name != '_']
        wild = [c.body for c in n.cases if c.pattern_name == '_']
        rest = wild[0] if wild else None
        if rest is None and _strip(st) == st and all(self.ends(c.body) for c in cases):
            # Every member has its arm. The last one is the default, which shows
            # a compiler underneath that nothing comes after the whole.
            rest = cases.pop().body
        if any(_breaks(c.body) for c in n.cases):
            # a `break` here is the loop's, and in a `switch` it would not be
            for c in reversed(cases):
                node = If(BinaryExpr('==', subject, Identifier(c.pattern_name)), c.body, rest)
                node.line = c.line
                rest = [node]
        elif cases:
            node = Switch(subject, [SwitchCase([Identifier(c.pattern_name)], c.body) for c in cases], rest)
            node.line = n.line
            rest = [node]
        body = pre + (rest or [])
        if len(body) != 1:
            body = [Block(body)]
            body[0].line = n.line
        n.__class__ = body[0].__class__           # its parent holds this node
        n.__dict__.clear()
        n.__dict__.update(body[0].__dict__)

    def var_decl(self, n):
        self.check_type(n.var_type)
        if n.var_type in INFERRED:
            if n.value is None:
                self.err(f"'{n.var_type} {n.name}' needs an initial value to take "
                         f"its type from", n.name)
                self.declare(n.name, None)
                return
            n.value, t = self.expr(n.value)
            t = self.inferred(t)
            n.var_type = typesys.show(t)
            self.declare(n.name, t)
            return
        t = self.norm(n.var_type)
        vt = None
        if re.match(r'__match_\d+$', n.name):
            # what a `match` is on: the parser went by the patterns, and
            # `match sqrt(x) { 2 => … }` is on a number
            n.value, vt = self.expr(n.value)
            if vt is not None and vt != NULL:
                n.var_type = typesys.show(vt)
                self.declare(n.name, vt)
                return
        if n.value is None and self.lower:
            n.value = self.zero(t)
        if n.value is not None:
            n.value, vt = self.expr(n.value, t)
            n.value = self.fit(n.value, vt, t,
                               f"initialise '{n.name}', which is {{1}}, with {{0}}", n.name)
        self.declare(n.name, t)
        if vt is not None and vt != NULL and vt[0] != 'opt':
            self.nonnull = self.nonnull | {n.name}

    def return_(self, n):
        if n.value is None:
            if (self.in_fn and self.ret is not None and self.ret != VOID
                    and self.ret[0] != 'opt'):
                self.err(f"empty return in a function that returns '{self.show(self.ret)}'",
                         'return')
            return
        want = None if self.ret == VOID else self.ret
        n.value, t = self.expr(n.value, want)
        if self.ret == VOID and t is not None and t != VOID:
            self.err(f"a function that returns void cannot return {self.show(t)}", 'return')
        n.value = self.fit(n.value, t, want, "return {} from a function that returns {}")

    def for_each(self, n):
        n.iterable, it = self.expr(n.iterable)
        base = _strip(it)
        if base and base[0] == 'name' and (base[1], 'iter') in self.methods:
            fn = self.methods[(base[1], 'iter')]          # 11.5
            n.iterable = CallExpr(fn, [n.iterable], line=self.line)
            base = _strip(self.fns.get(fn, ([], None))[1])
        elem = None
        if base and base[0] == 'arr':
            elem = base[1]
        elif base and base[0] == 'map':
            elem = base[1]
            if self.lower:
                # A map is walked by its keys, and each target does something of
                # its own with a bare one: the VM read null, node threw, go gave
                # the values' type.
                n.iterable = CallExpr('keys', [n.iterable], line=self.line)
        elif base == STR:
            elem = STR
        elif _is(base, 'int', 'number', 'bool'):
            self.err(f"cannot iterate over {self.show(base)}")
        if n.var_type in INFERRED:
            n.var_type = typesys.show(elem)
        t = self.norm(n.var_type)
        self.check_type(n.var_type)
        if elem is not None and not self.compat(elem, t):
            self.err(f"'{n.var_name}' is declared {self.show(t)}, but the collection "
                     f"holds {self.show(elem)}", n.var_name)
        self.block(n.body, names={n.var_name: t if t is not None else elem})

    # ── putting a value where a type was declared ───────────

    def fit(self, node, src, dst, what: str, needle=None):
        """Check `src` against `dst` and return the node to use in its place."""
        if dst is None or src is None:
            return self.loose(node)
        if self.unwrap and dst == ('opt', src):
            return self.whole(node)
        if src == NULL:
            if _is(dst, 'int', 'number', 'bool'):
                self.err("cannot " + what.format('null', self.show(dst)), needle,
                         f"declare it `{self.show(dst)}?` if it can be absent")
            return node
        if src[0] == 'opt' and dst[0] != 'opt':
            p = self.path(node)
            if not (p and p in self.nonnull) and self.compat(src, dst):
                self.err("cannot " + what.format(f"{self.show(src)}, which may be null",
                                                 self.show(dst)),
                         needle, "handle the null first: `x ?? default`, `x!`, "
                                 "or `if (x != null) { … }`")
                return node
        a, b = _strip(src), _strip(dst)
        if a == NUM and b == INT:
            if isinstance(node, CallExpr) and node.callee in _INTEGRAL:
                return self.convert(node, 'to_int')
            self.err("cannot " + what.format('a number', self.show(dst)), needle, _TO_INT)
            return node
        if a == INT and b == NUM and src[0] != 'opt':
            return self.to_number(node)
        if not self.compat(src, dst):
            note = ''
            if b == STR and _is(a, 'int', 'number', 'bool'):
                note = 'convert it with to_string(…)'
            elif a == STR and _is(b, 'int', 'number'):
                note = f"convert it with to_{'int' if b == INT else 'number'}(…)"
            self.err("cannot " + what.format(self.show(src), self.show(dst)), needle, note)
        return node

    def convert(self, node, fn):
        if not self.coerce_nums or fn in self.fns:
            return node
        return CallExpr(fn, [node], line=getattr(node, 'line', 0) or self.line)

    def to_number(self, node):
        if not self.coerce_nums:
            return node
        if isinstance(node, Literal) and node.kind == 'int' and abs(node.value) <= 2 ** 53:
            return Literal('float', float(node.value))
        if isinstance(node, UnaryExpr) and node.op == '-':
            node.operand = self.to_number(node.operand)
            return node
        if isinstance(node, TernaryExpr):
            node.then_value = self.to_number(node.then_value)
            node.else_value = self.to_number(node.else_value)
            return node
        return self.convert(node, 'to_number')

    # ── expressions: (replacement node, type) ───────────────

    def expr(self, n, want=None):
        """`want` is the declared type of the place this value is going to. It
        gives literals their element types; it is never itself checked here."""
        if n is None:
            return None, None
        ln = getattr(n, 'line', 0)
        if ln:
            self.line = ln
        if isinstance(n, Literal):
            return n, {'int': INT, 'float': NUM, 'number': NUM, 'string': STR,
                       'bool': BOOL, 'null': NULL}.get(n.kind)
        if isinstance(n, Identifier):
            n.name = self.which(n.name, want)
            t = self.ident_type(n)
            if self.unwrap and t is not None and (self.lookup(n.name) or t)[0] == 'opt' != t[0]:
                return UnwrapExpr(n, True), t
            return n, t
        if isinstance(n, BinaryExpr):
            return self.binary(n, want)
        if isinstance(n, CallExpr):
            return self.call(n, want)
        if isinstance(n, MethodCallExpr):
            return self.method(n)
        if isinstance(n, FieldAccess):
            n.obj, ot = self.expr(n.obj)
            t = self.field_type(ot, n.field)
            if t and t[0] == 'opt' and self.path(n) in self.nonnull:
                t = t[1]
                if self.unwrap:
                    return UnwrapExpr(n, True), t
            return n, t
        if isinstance(n, IndexAccess):
            n.obj, ot = self.expr(n.obj)
            n.index, it = self.expr(n.index)
            base = _strip(ot)
            if base is None:
                return n, None
            if base[0] == 'arr':
                self.check_index(it)
                return n, base[1]
            if base == STR:
                self.check_index(it)
                return n, STR
            if base[0] == 'map':
                n.index = self.fit(n.index, it, base[1], "use {} as a key of a map keyed by {}")
                return n, base[2]
            return n, None
        if isinstance(n, UnaryExpr):
            n.operand, t = self.expr(n.operand)
            if n.op == '!':
                return n, BOOL
            if _is(t, 'string', 'bool') or (t and t[0] in ('arr', 'map')):
                self.err(f"'{n.op}' needs a number, got {self.show(t)}")
                return n, None
            return n, INT if n.op == '~' else t
        if isinstance(n, TernaryExpr):
            n.condition, _ = self.expr(n.condition)
            saved = self.nonnull
            self.nonnull = saved | self.facts(n.condition, True)
            n.then_value, a = self.expr(n.then_value, want)
            self.nonnull = saved | self.facts(n.condition, False)
            n.else_value, b = self.expr(n.else_value, want)
            self.nonnull = saved
            t = self.join(a, b)
            if t == NUM or t == ('opt', NUM):
                if a == INT:
                    n.then_value = self.to_number(n.then_value)
                if b == INT:
                    n.else_value = self.to_number(n.else_value)
            return n, t
        if isinstance(n, StructInit):
            return self.struct_init(n)
        if isinstance(n, ArrayLiteral):
            et = _strip(want)[1] if want and _strip(want) and _strip(want)[0] == 'arr' else None
            types = []
            for i, e in enumerate(n.elements):
                n.elements[i], t = self.expr(e, et)
                if et is not None:
                    n.elements[i] = self.fit(n.elements[i], t, et, "put {} in an array of {}")
                types.append(t)
            return n, ('arr', et if et is not None else self.join_all(n.elements, types))
        if isinstance(n, MapLiteral):
            w = _strip(want)
            if (self.lower and w and w[0] == 'name' and w[1] in self.structs
                    and all(isinstance(k, Literal) and k.kind == 'string' for k, _v in n.pairs)):
                # `M m = {"nome": "x"}`: a struct IS a map on the VM, so this
                # always ran there. Written as the literal it means, it has its
                # fields checked and compiles on the typed backends too.
                return self.expr(StructInit(w[1], [(k.value, v) for k, v in n.pairs]), want)
            kt, vt = (w[1], w[2]) if w and w[0] == 'map' else (None, None)
            ks, vs = [], []
            for i, (k, v) in enumerate(n.pairs):
                k, a = self.expr(k, kt)
                v, b = self.expr(v, vt)
                k = self.fit(k, a, kt, "use {} as a key of a map keyed by {}")
                v = self.fit(v, b, vt, "put {} in a map of {}")
                n.pairs[i] = (k, v)
                ks.append(a)
                vs.append(b)
            return n, ('map', kt or self.join_all(None, ks), vt or self.join_all(None, vs))
        if isinstance(n, Lambda):
            return n, self.lambda_(n, want)
        if isinstance(n, NamedArg):
            n.value, t = self.expr(n.value)
            return n, t
        if isinstance(n, CastExpr):
            self.check_type(n.target_type)
            n.expr, _ = self.expr(n.expr)
            return n, self.norm(n.target_type)
        if isinstance(n, UnwrapExpr):
            n.operand, t = self.expr(n.operand)
            n.operand = self.whole(n.operand)       # `x!` after the test: once is enough
            return n, _strip(t) if t != NULL else None
        if isinstance(n, TryExpr):
            n.operand, t = self.expr(n.operand)
            if t and t[0] == 'opt':
                return n, t[1]
            if t and t[0] == 'name' and t[1] in self.enums:
                ok = [m for m in self.enums[t[1]].members if m.name == 'Ok']
                if ok and len(ok[0].fields) == 1:
                    return n, self.norm(ok[0].fields[0])
            return n, None
        if isinstance(n, SpawnExpr):
            n.expr, t = self.expr(n.expr)
            return n, ('fut', t)
        if isinstance(n, AwaitExpr):
            n.expr, t = self.expr(n.expr)
            return n, t[1] if t and t[0] == 'fut' else None
        if isinstance(n, CallValueExpr):
            n.callee, ft = self.expr(n.callee)
            self.args(n.args, ft[1] if ft and ft[0] == 'fn' else None, None)
            return n, ft[2] if ft and ft[0] == 'fn' else None
        return n, None

    def join_all(self, nodes, types):
        if not types:
            return None
        t = types[0]
        for u in types[1:]:
            t = self.join(t, u)
        if t == NUM and nodes is not None:
            for i, u in enumerate(types):
                if u == INT:
                    nodes[i] = self.to_number(nodes[i])
        return None if t == NULL else t

    def which(self, name, want):
        """The member `name` means where a `want` goes, spelled in full if two
        enums have one.

        `enum Order { OPEN, CLOSED } enum Ticket { NEW, OPEN }`: the bare name
        was whichever enum came last, so `Order o = OPEN` stored Ticket's
        number. The place it is going to says which one was meant.
        """
        enums = self.homonyms.get(name, ())
        w = _strip(want)
        if len(enums) > 1 and w and w[0] == 'name' and w[1] in enums and not self.in_scope(name):
            return f"{w[1]}_{name}"
        return name

    def ident_type(self, n):
        if self.in_scope(n.name):
            t = self.lookup(n.name)
            if t and t[0] == 'opt' and n.name in self.nonnull:
                return t[1]
            return t
        if n.name in self.members:
            enum, m = self.members[n.name]
            if m.fields:
                return ('fn', tuple(self.norm(f) for f in m.fields), ('name', enum))
            return ('name', enum)
        if n.name in self.fns:
            ps, r = self.fns[n.name]
            return ('fn', tuple(ps), r)
        return None

    def check_index(self, t):
        if t == NUM:
            self.err("an array index must be an int, got a number", note=_TO_INT)
        elif _is(t, 'string', 'bool'):
            self.err(f"an array index must be an int, got a {self.show(t)}")

    def field_type(self, ot, field):
        base = _strip(ot)
        if base is None:
            return None
        if field == 'length' and (base[0] == 'arr' or base == STR):
            return INT
        if base[0] != 'name' or base[1] not in self.structs:
            return None
        fields = self.structs[base[1]]
        if field not in fields:
            self.err(f"struct '{self.show(base)}' has no field '{field}'",
                     needle=field, note=_dx.hint(field, list(fields)))
            return None
        return fields[field]

    def zero(self, t):
        """What a variable or a field of type `t` holds when the program gives
        it nothing: 0, "", false, [], {}, the first member of a plain enum, and
        null for everything else.

        It is what go and c++ already did. pyro read a null out of an `int`,
        node an `undefined` that was not even equal to null, python had no such
        key and c an uninitialised pointer — so it is written into the program
        here, and every backend starts from the same value."""
        if t is None:
            return None
        if t[0] == 'arr':
            return ArrayLiteral([])
        if t[0] == 'map':
            return MapLiteral([])
        if t[0] == 'name':
            v = {'int': ('int', 0), 'number': ('float', 0.0), 'string': ('string', ''),
                 'bool': ('bool', False)}.get(t[1])
            if v:
                return Literal(*v)
            if t[1] in self.enums and t[1] not in self.data_enums and self.enums[t[1]].members:
                return Identifier(f"{t[1]}_{self.enums[t[1]].members[0].name}")
        return Literal('null', None)

    def fill_struct(self, n):
        """Give every field of a struct literal a value: what is written, then
        `...base`, then the field's default, then the zero of its type."""
        decl = self.decls.get(n.struct_name)
        if not isinstance(decl, StructDecl) or decl.type_params:
            return None
        given = dict(n.fields)
        order = [f.name for f in decl.fields]
        if n.base is not None:
            base, t = self.expr(n.base)
            if t is not None and t != ('name', n.struct_name):
                self.fatal(f"'...' in a {self.pretty(n.struct_name)} literal needs a "
                           f"{self.pretty(n.struct_name)}, got {self.show(t)}",
                           getattr(n, 'line', 0))
            n.base = None
            if self.path(base) is None:
                # Not a plain name: evaluate it once, in a function's argument.
                return self.update_call(decl, base, n)
            n.fields = [(f, given[f] if f in given else
                         FieldAccess(copy.deepcopy(base), f)) for f in order] + [
                        (f, v) for f, v in n.fields if f not in order]
            return None
        for f in decl.fields:
            if f.name in given:
                continue
            v = copy.deepcopy(f.default) if f.default is not None else self.zero(
                self.norm(f.field_type))
            if v is not None:
                n.fields.append((f.name, v))
        return None

    def update_call(self, decl, base, n):
        known = [(f, v) for f, v in n.fields if any(f == d.name for d in decl.fields)]
        for f, _v in n.fields:
            if not any(f == k for k, _ in known):
                self.fatal(f"struct '{self.pretty(decl.name)}' has no field '{f}'",
                           getattr(n, 'line', 0))
        names = [f for f, _ in known]
        fn = f"__cryo_with_{decl.name}_{'_'.join(names)}"
        if fn not in self.fns:
            types = {f.name: f.field_type for f in decl.fields}
            body = StructInit(decl.name, [
                (f.name, Identifier('v_' + f.name) if f.name in names
                 else FieldAccess(Identifier('base'), f.name)) for f in decl.fields])
            self.make(FunctionDecl(
                fn, [(decl.name, 'base')] + [(types[f], 'v_' + f) for f in names],
                decl.name, [Return(body)], line=decl.line))
        return CallExpr(fn, [base] + [v for _, v in known], line=n.line)

    def make(self, fn: FunctionDecl):
        self.made[fn.name] = self.decls[fn.name] = fn
        self.fns[fn.name] = ([self.norm(pt) for pt, _ in fn.params],
                             self.norm(fn.return_type))

    def place_args(self, n, decl):
        """Named arguments into their positions, defaults into the gaps."""
        named = [a for a in n.args if isinstance(a, NamedArg)]
        params = [pn for _pt, pn in decl.params]
        if not named and (not decl.defaults or len(n.args) >= len(params)):
            return
        shown = self.pretty(n.callee)
        slots = dict(zip(params, [a for a in n.args if not isinstance(a, NamedArg)]))
        if len(n.args) - len(named) > len(params):
            return                                    # the arity check says it better
        for a in named:
            if a.name not in params:
                self.fatal(f"'{shown}' has no parameter '{a.name}'"
                           + ''.join(f" — {h}" for h in [_dx.hint(a.name, params)] if h), a.line)
            if a.name in slots:
                self.fatal(f"parameter '{a.name}' of '{shown}' is given twice", a.line)
            slots[a.name] = a.value
        out = []
        for i, p in enumerate(params):
            if p in slots:
                out.append(slots[p])
            elif i < len(decl.defaults) and decl.defaults[i] is not None:
                out.append(copy.deepcopy(decl.defaults[i]))
            elif named:
                self.fatal(f"'{shown}' is missing its argument '{p}'", n.line)
            else:
                return
        n.args = out

    # ── reflection: answered by the compiler, so it costs nothing ──

    def reflect(self, n):
        """fields_of(T), members_of(E), name_of(e), parse_enum(E, s)."""
        c = n.callee
        want = 2 if c == 'parse_enum' else 1
        if len(n.args) != want:
            self.fatal(f"'{c}' takes {want} argument{'s' * (want > 1)}, got {len(n.args)}",
                       n.line)
        first = n.args[0]
        if c == 'fields_of':
            name = first.name if isinstance(first, Identifier) else None
            if name not in self.structs:
                self.fatal("fields_of(T) needs the name of a struct", n.line)
            return ArrayLiteral([Literal('string', f) for f in self.structs[name]])
        if c == 'name_of':
            first, t = self.expr(first)
            t = _strip(t)
            enum = t[1] if t and t[0] == 'name' else None
            if enum not in self.enums:
                self.fatal(f"name_of(e) needs an enum value, got {self.show(t)}", n.line)
        else:
            enum = first.name if isinstance(first, Identifier) else None
            if enum not in self.enums:
                self.fatal(f"{c}(E{', s' if want == 2 else ''}) needs the name of an enum",
                           n.line)
            if enum in self.data_enums:
                self.fatal(f"{c}() works on enums whose members carry no data, and "
                           f"'{self.pretty(enum)}' has some that do", n.line)
        members = self.enums[enum].members

        def ref(m):
            return Identifier(f"{enum}_{m.name}", line=n.line)
        if c == 'members_of':
            return ArrayLiteral([ref(m) for m in members])
        fn = f"__cryo_{c}_{enum}"
        if fn not in self.fns:
            if c == 'parse_enum':
                body = [If(BinaryExpr('==', Identifier('s'), Literal('string', m.name)),
                           [Return(ref(m))], None) for m in members]
                decl = FunctionDecl(fn, [('string', 's')], enum + '?',
                                    body + [Return(Literal('null', None))], line=n.line)
            elif enum in self.data_enums:
                decl = FunctionDecl(fn, [(enum, 'e')], 'string', [MatchStatement(
                    Identifier('e'), [MatchCase(m.name, [f"v{i}" for i in range(len(m.fields))],
                                                [Return(Literal('string', m.name))], n.line)
                                      for m in members], line=n.line),
                    Return(Literal('string', ''))], line=n.line)
            else:
                body = [If(BinaryExpr('==', Identifier('e'), ref(m)),
                           [Return(Literal('string', m.name))], None) for m in members]
                decl = FunctionDecl(fn, [(enum, 'e')], 'string',
                                    body + [Return(Literal('string', ''))], line=n.line)
            self.make(decl)
        return CallExpr(fn, [first if c == 'name_of' else n.args[1]], line=n.line)

    def struct_init(self, n):
        if self.lower:
            call = self.fill_struct(n)
            if call is not None:
                return self.call(call)
        fields = self.structs.get(n.struct_name)
        shown = self.pretty(n.struct_name)
        if fields is None:
            for i, (f, v) in enumerate(n.fields):
                n.fields[i] = (f, self.expr(v)[0])
            if not self.open_world and '::' not in n.struct_name and not n.type_args \
                    and n.struct_name not in _KNOWN:
                self.err(f"unknown struct '{shown}'", needle=n.struct_name,
                         note=_dx.hint(n.struct_name, list(self.structs)))
            return n, None
        line = getattr(n, 'line', 0) or self.line
        seen = set()
        for i, (f, v) in enumerate(n.fields):
            if f in seen:
                self.err(f"field '{f}' given twice in '{shown}'", needle=f, line=line)
            seen.add(f)
            ft = fields.get(f)
            v, t = self.expr(v, ft)
            if f not in fields:
                self.err(f"struct '{shown}' has no field '{f}'", needle=f,
                         note=_dx.hint(f, list(fields)), line=getattr(v, 'line', 0) or line)
            else:
                v = self.fit(v, t, ft, f"set field '{f}' of '{shown}', which is {{1}}, to {{0}}", f)
            n.fields[i] = (f, v)
        return n, ('name', n.struct_name)

    def lambda_(self, n, want=None):
        if (self.lower and n.return_type is None and want and want[0] == 'fn'
                and want[2] and want[2] != VOID and None not in typesys.names(want[2])):
            # The place it is going to says what it returns; go and c++ need
            # that spelled out as soon as the body is more than one `return`.
            n.return_type = typesys.show(want[2])
        saved = self.ret, self.in_fn, self.nonnull
        self.ret, self.in_fn = (self.norm(n.return_type) if n.return_type else None), True
        params = {pn: self.norm(pt) for pt, pn in n.params}
        for pt, _ in n.params:
            self.check_type(pt)
        ret = self.ret
        self.block(n.body, names=params)
        if ret is None and len(n.body) == 1 and isinstance(n.body[0], Return) and n.body[0].value:
            self.scopes.append(params)
            quiet, self.report = self.report, False
            ret = self.inferred(self.expr(n.body[0].value)[1])
            self.report = quiet
            self.scopes.pop()
        self.ret, self.in_fn, self.nonnull = saved
        return ('fn', tuple(params[pn] for _, pn in n.params), ret)

    # ── taking a tested optional's value, for the typed backends ──

    @staticmethod
    def whole(n):
        """The optional itself, where unwrap_narrowed() had taken its value."""
        return n.operand if isinstance(n, UnwrapExpr) and n.proven else n

    def loose(self, n):
        """whole(n), when the variable may be null again by now.

        `int? x = 5; if (c) { x = null; } print(x);` prints null. What the
        checker believes there costs a missed error at most; unwrapping on the
        strength of it would stop a program that works."""
        if not (self.unwrap and isinstance(n, UnwrapExpr) and n.proven):
            return n
        inner = n.operand
        return inner if not isinstance(inner, Identifier) or inner.name in self.moved else n

    def opt_equal(self, n, a, b):
        """`x == 3` with an `int?` on either side.

        go, c and c++ hold one as a pointer: they refused the comparison or, for
        two of them, compared the addresses. A function of the program does it."""
        l, r = self.loose(n.left), self.loose(n.right)
        kinds = []
        for was, now, t in ((n.left, l, a), (n.right, r, b)):
            if now is not was:
                t = ('opt', t)
            base = _strip(t)
            if base is None or base[0] != 'name' or base[1] in self.structs \
                    or base[1] in self.data_enums:
                return n
            kinds.append(t)
        if not any(t[0] == 'opt' for t in kinds):
            return n
        names = [typesys.show(_strip(t)) for t in kinds]
        fn = '__opt_equal_' + '_'.join(names)
        if fn not in self.made:
            x, y = Identifier('a'), Identifier('b')
            null = lambda v: BinaryExpr('==', v, Literal('null', None))
            self.made[fn] = FunctionDecl(fn, [(t + '?', p) for t, p in zip(names, 'ab')], 'bool', [
                If(BinaryExpr('||', null(x), null(y)),
                   [Return(BinaryExpr('&&', null(x), null(y)))], None),
                Return(BinaryExpr('==', UnwrapExpr(x), UnwrapExpr(y)))])
        call = CallExpr(fn, [l, r], line=getattr(n, 'line', 0))
        return call if n.op == '==' else UnaryExpr('!', call)

    # ── operators ───────────────────────────────────────────

    def binary(self, n, want=None):
        if (n.op in ('==', '!=') and isinstance(n.left, Identifier)
                and len(self.homonyms.get(n.left.name, ())) > 1):
            want = self.expr(copy.deepcopy(n.right))[1]        # `OPEN == o`
            n.left.name = self.which(n.left.name, want)
        n.left, a = self.expr(n.left, want if n.op == '??' else None)
        saved = self.nonnull
        if n.op in ('&&', '||'):
            self.nonnull = saved | self.facts(n.left, n.op == '&&')
        n.right, b = self.expr(n.right, want if n.op == '??' else a if n.op in ('==', '!=') else None)
        self.nonnull = saved
        if self.unwrap:
            if n.op == '??':                # asks about the optional itself
                n.left = self.whole(n.left)
            elif n.op in ('==', '!='):
                if NULL in (a, b):
                    n.left, n.right = self.whole(n.left), self.whole(n.right)
                else:
                    return self.opt_equal(n, a, b), BOOL
            elif n.op == '+' and STR in (a, b):
                l, r = self.loose(n.left), self.loose(n.right)
                if l is n.left and a == STR or r is n.right and b == STR:
                    n.left, n.right = l, r  # null joins a string as "null"
        if n.op == '??':
            if a == NULL:
                return n, b
            if a is None:
                return n, None
            t = self.join(_strip(a), b)
            if t == NUM and b == INT:
                n.right = self.to_number(n.right)
            return n, t
        return n, self.binop(n.op, a, b, n)

    def binop(self, op, a, b, node=None):
        if op in ('&&', '||'):
            return BOOL
        if op in ('==', '!='):
            x, y = _strip(a), _strip(b)
            kinds = [{'string': 's', 'int': 'n', 'number': 'n', 'bool': 'b'}.get(t[1])
                     if t and t[0] == 'name' else None for t in (x, y)]
            if None not in kinds and kinds[0] != kinds[1]:
                self.err(f"comparing {self.show(a)} with {self.show(b)} is always "
                         f"{'false' if op == '==' else 'true'}", op)
            return BOOL
        if op in ('<', '>', '<=', '>='):
            return BOOL
        if op == '+' and (a == STR or b == STR):
            return STR
        if a is None or b is None:
            return None
        for t, other in ((a, node), (b, node)):
            if t == NULL or t[0] == 'opt':
                self.err(f"'{op}' on a {self.show(t)}, which may be null", op,
                         "handle the null first: `x ?? 0`, `x!`, "
                         "or `if (x != null) { … }`")
                return None
        ok = {'int', 'number'}
        plain = [t for t in (a, b)
                 if t[0] == 'name' and (t[1] in ok or (t[1] in self.enums
                                                       and t[1] not in self.data_enums))]
        if len(plain) < 2:
            self.err(f"'{op}' cannot be applied to {self.show(a)} and {self.show(b)}", op)
            return None
        if op in ('&', '|', '^', '<<', '>>'):
            if NUM in (a, b):
                self.err(f"'{op}' works on ints, got {self.show(a)} and {self.show(b)}", op)
            return INT
        return NUM if NUM in (a, b) else INT

    # ── calls ───────────────────────────────────────────────

    def args(self, args, params, callee):
        out = []
        for i, a in enumerate(args):
            pt = params[i] if params is not None and i < len(params) else None
            args[i], t = self.expr(a, pt)
            if pt is not None:
                who = f" of '{self.pretty(callee)}'" if callee else ''
                args[i] = self.fit(args[i], t, pt,
                                   f"pass {{}} as argument {i + 1}{who}, which is {{}}")
            elif params is not None or callee in ('print', 'to_string'):
                args[i] = self.loose(args[i])
            out.append(t)
        return out

    def type_comp(self, n, decl, want):
        """Give a comprehension's helper the types this call has.

        The parser writes `any` where the source text did not say (`[f(x) for x
        in xs]` as an argument or a returned value), and go, c and c++ cannot
        use an `any[]` as the `int[]` it is going into. Here the types are
        known, and the helper has this one caller."""
        quiet, self.report = self.report, False
        for i, a in enumerate(n.args):
            pt, pn = decl.params[i]
            t = self.expr(a)[1]
            # or `int?`, for one the code around it has just tested
            if t is not None and self.norm(pt) in (None, ('opt', t)):
                decl.params[i] = (typesys.show(t), pn)
        # result, then what the loop needs declared (a loop over two names, a
        # literal), the loop, and the return
        res, loop = decl.body[0], decl.body[-2]
        scope = {pn: self.norm(pt) for pt, pn in decl.params}
        self.scopes.append(scope)

        def declared(stmts):
            for d in stmts:
                if isinstance(d, VarDecl):
                    t = self.norm(d.var_type)
                    if t is None and d.value is not None:
                        t = self.expr(copy.deepcopy(d.value))[1]
                        if t and None not in _parts(t) and t != NULL:
                            d.var_type = typesys.show(t)
                    scope[d.name] = t
        declared(decl.body[1:-2])
        if isinstance(loop, ForEach):
            it = _strip(self.expr(loop.iterable)[1])
            elem = it[1] if it and it[0] in ('arr', 'map') else STR if it == STR else None
            if self.norm(loop.var_type) is None and elem is not None:
                loop.var_type = typesys.show(elem)
            scope[loop.var_name] = self.norm(loop.var_type)
        elif isinstance(loop, For) and isinstance(loop.init, VarDecl):
            scope[loop.init.name] = self.norm(loop.init.var_type)
        declared(loop.body[:-1])
        if self.norm(decl.return_type) is None or None in _parts(self.norm(decl.return_type)):
            t = want if want and want[0] in ('arr', 'map') else None
            step = loop.body[-1]
            step = step.then_body[-1] if isinstance(step, If) else step
            if t is None and isinstance(step, MethodCallExpr):
                t = ('arr', self.expr(copy.deepcopy(step.args[0]))[1])
            elif t is None and isinstance(step, IndexAssignment):
                t = ('map', self.expr(copy.deepcopy(step.index))[1],
                     self.expr(copy.deepcopy(step.value))[1])
            if t and None not in _parts(t) and NULL not in _parts(t):
                res.var_type = decl.return_type = typesys.show(t)
        self.scopes.pop()
        self.report = quiet
        self.fns[decl.name] = ([self.norm(pt) for pt, _ in decl.params],
                               self.norm(decl.return_type))

    def call(self, n, want=None):
        n.callee = self.which(n.callee, want)
        if self.lower and not self.in_scope(n.callee):
            if n.callee.startswith(('__list_comp_', '__map_comp_')) and n.callee in self.fns:
                self.type_comp(n, self.decls[n.callee], want)
            if n.callee in self.fns:
                self.place_args(n, self.decls[n.callee])
            elif n.callee in _REFLECT:
                return self.expr(self.reflect(n))
            if any(isinstance(a, NamedArg) for a in n.args):
                self.fatal(f"'{self.pretty(n.callee)}' takes its arguments by position; "
                           f"only a declared function's parameters have names", n.line)
        if self.in_scope(n.callee):                    # a function in a variable
            ft = self.lookup(n.callee)
            is_fn = ft is not None and ft[0] == 'fn'
            self.args(n.args, ft[1] if is_fn else None, n.callee)
            return n, ft[2] if is_fn else None
        if n.callee in self.fns:
            ps, r = self.fns[n.callee]
            self.args(n.args, ps, n.callee)
            return n, r
        if n.callee in self.members:
            enum, m = self.members[n.callee]
            self.args(n.args, [self.norm(f) for f in m.fields], n.callee)
            return n, ('name', enum)
        ts = self.args(n.args, None, n.callee)
        return n, self.builtin_type(n, ts)

    def builtin_type(self, n, ts):
        c = n.callee
        if c in _RET:
            return _RET[c]
        first = _strip(ts[0]) if ts else None
        if c in _FROM_ARG:
            js = [t for t in ts]
            t = js[0] if js else None
            for u in js[1:]:
                t = self.join(t, u)
            return t if _is(t, 'int', 'number') else None
        if c in ('sort', 'reverse', 'slice'):
            return first
        if c == 'concat' and len(ts) == 2:
            return self.join(first, _strip(ts[1]))
        if c == 'sum' and first and first[0] == 'arr':
            return first[1] if _is(first[1], 'int', 'number') else None
        if c == 'keys' and first and first[0] == 'map':
            return ('arr', first[1])
        return None

    def method(self, n):
        n.obj, ot = self.expr(n.obj)
        owners = {ty: fn for (ty, m), fn in self.methods.items() if m == n.method}
        base = _strip(ot)
        fn = None
        if owners:
            if base is not None:
                fn = owners.get(base[1]) if base[0] == 'name' else None
            elif len(owners) == 1:
                fn = next(iter(owners.values()))
            else:
                raise RuntimeError(
                    f"[Traits Error] Line {self.line}: cannot tell which '{n.method}' "
                    f"this calls: {', '.join(sorted(owners))} all have one, and the "
                    f"type of the value is not known here. Give it a declared type")
        if fn is not None:
            return self.call(CallExpr(fn, [n.obj] + n.args, line=getattr(n, 'line', 0)
                                      or self.line))
        want = None
        if n.method == 'push' and base and base[0] == 'arr':
            want = [base[1]]
        for i, a in enumerate(n.args):
            pt = want[i] if want and i < len(want) else None
            n.args[i], t = self.expr(a, pt)
            n.args[i] = self.fit(n.args[i], t, pt, "push {} onto an array of {}")
        return n, None


def _parts(t):
    """`t` and every type inside it."""
    yield t
    if t is not None:
        for x in t[1:]:
            if isinstance(x, tuple):
                yield from _parts(x)
            elif x is None:
                yield None


_REFLECT = {'fields_of', 'members_of', 'name_of', 'parse_enum'}


_TO_INT = 'say how to round it: to_int(…) truncates, round(…)/floor(…)/ceil(…) go to the nearest/lower/upper'


def _breaks(body) -> bool:
    """A `break` that leaves the loop or switch whose body this is."""
    for s in body or []:
        if isinstance(s, Break):
            return True
        if isinstance(s, If) and (_breaks(s.then_body) or _breaks(s.else_body)):
            return True
        if isinstance(s, (Block, SafetyBlock)) and _breaks(s.body):
            return True
        if isinstance(s, TryCatch) and (_breaks(s.try_body) or _breaks(s.catch_body)
                                        or _breaks(s.finally_body)):
            return True
        if isinstance(s, MatchStatement) and any(_breaks(c.body) for c in s.cases):
            return True
    return False


def _has_foreign(body) -> bool:
    """Foreign code can return on its own; its control flow is not ours to read."""
    for s in body or []:
        if isinstance(s, ForeignBlock):
            return True
        for v in vars(s).values():
            if isinstance(v, list) and v and isinstance(v[0], Node) and _has_foreign(v):
                return True
    return False


def resolve(program: Program, methods: Dict[Tuple[str, str], str]) -> Program:
    """Bind method calls to the receiver's type and give `var`/`let` one."""
    Checker(program, methods, lower=True).run()
    return program


def analyze(program: Program) -> List[tuple]:
    """(line, message, needle, note, file) for every type error."""
    return Checker(program, report=True).run()


def elaborate(program: Program) -> Program:
    """Insert the int -> number conversions the declared types imply."""
    Checker(program, coerce=True).run()
    return program


def unwrap_narrowed(program: Program) -> Program:
    """`if (x != null) { … x * 2 … }` -> `x! * 2`, for the typed backends.

    The test makes an `int?` an int for the rest of the block. A dynamic backend
    has nothing to do about it; in go, c, c++ and c# the variable is still a
    pointer, and the value has to be taken out of it where it is used."""
    c = Checker(program, unwrap=True)
    c.moved = {n.name for n in _nodes(program) if isinstance(n, Assignment)}
    c.run()
    return program


def _nodes(v):
    """Every node under `v`, itself included."""
    if isinstance(v, (list, tuple)):
        for x in v:
            yield from _nodes(x)
    elif isinstance(v, Node):
        yield v
        for x in vars(v).values():
            yield from _nodes(x)
