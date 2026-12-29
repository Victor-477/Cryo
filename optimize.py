"""
Cryo — AST optimizer (roadmap 11.21)

The optimizer that existed before this was a bytecode peephole in
`codegen_pyro`: it folded adjacent constants and pruned unreachable
instructions, one window at a time, and only for the pyro backend. It could not
reason across statements, so

    int base = 10;
    int total = base * 60;
    print(total);

reached every backend as three variables and two multiplications.

This pass works on the AST instead, which buys two things. It reasons across a
whole function rather than a three-instruction window, and — because it runs
before code generation — **every backend gets the result**, including go, node,
c, wasm and asm, none of which had any optimizer at all.

Four transformations, in the order they help each other:

    1. constant folding        2 + 3          -> 5
    2. constant propagation    x = 5; x + 1   -> 6      (feeds 1)
    3. copy propagation        a = b; f(a)    -> f(b)
    4. dead local elimination  unused, pure   -> gone
    5. inlining                small leaf fns -> their body

WHAT IS DELIBERATELY NOT FOLDED
-------------------------------
Safe mode traps on integer overflow and on division by zero, and those traps
are part of the language's behaviour rather than an accident of the runtime.
Folding `1 / 0` to a compile-time error, or `INT64_MAX + 1` to a wrapped
number, would quietly change what the program does. Both are left alone so the
runtime still raises them.

Everything here is conservative by construction: a name qualifies only if it is
declared exactly once in the function and never assigned afterwards, which
sidesteps shadowing, loop carriage and capture without needing to model any of
them.
"""
from typing import Any, Dict, List, Optional, Set, Tuple

from scopes import separate
from ast_nodes import (
    Program, Node, FunctionDecl, VarDecl, ConstDecl, Assignment,
    CompoundAssignment, IndexAssignment, FieldAssignment, Increment, Return, If, While, For,
    DoWhile, ForEach, Block, TryCatch, Switch, SwitchCase, MatchStatement,
    MatchCase, Continue, BinaryExpr, TernaryExpr, UnaryExpr, CallExpr, MethodCallExpr,
    CallValueExpr, FieldAccess, IndexAccess, ArrayLiteral, MapLiteral,
    StructInit, Lambda, Identifier, Literal, CastExpr, UnwrapExpr, TryExpr,
    SpawnExpr, AwaitExpr, Assert, SafetyBlock, ForeignBlock, carry_meta,
)

_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1

# Folding is limited to operators whose meaning does not depend on types the
# AST cannot see. `+` is included only for two numbers or two strings.
_ARITH = {'+', '-', '*', '/', '%'}
_CMP = {'==', '!=', '<', '>', '<=', '>='}
_BITS = {'&', '|', '^', '<<', '>>'}


# ── walking ──────────────────────────────────────────────────

def _children(node) -> List[Node]:
    out = []
    if isinstance(node, Node):
        for f in getattr(node, '__dataclass_fields__', {}):
            v = getattr(node, f)
            if isinstance(v, Node):
                out.append(v)
            elif isinstance(v, (list, tuple)):
                for it in v:
                    if isinstance(it, Node):
                        out.append(it)
                    elif isinstance(it, (list, tuple)):
                        out.extend(x for x in it if isinstance(x, Node))
    return out


def _walk(node):
    if isinstance(node, (list, tuple)):
        for n in node:
            yield from _walk(n)
        return
    if not isinstance(node, Node):
        return
    yield node
    for c in _children(node):
        yield from _walk(c)


# ── purity ───────────────────────────────────────────────────

def _is_pure(node) -> bool:
    """True if evaluating `node` cannot be observed.

    A call is assumed impure: it may print, write a file or mutate module
    state (11.1), and dropping it would change the program. `x!` stops the
    program when x is null: moved above the test for null, it always would.
    """
    for n in _walk(node):
        if isinstance(n, (CallExpr, MethodCallExpr, CallValueExpr, SpawnExpr,
                          AwaitExpr, ForeignBlock, TryExpr, UnwrapExpr)):
            return False
    return True


# ── 1. constant folding ──────────────────────────────────────

def _lit(kind, value) -> Literal:
    return Literal(kind, value)


def _num(lit: Literal):
    return lit.value if lit.kind in ('int', 'float') else None


def fold_expr(node):
    """Fold a literal-only expression, or return it unchanged."""
    if isinstance(node, UnaryExpr):
        inner = node.operand
        if isinstance(inner, Literal):
            if node.op == '-' and inner.kind in ('int', 'float'):
                v = -inner.value
                if inner.kind == 'int' and not (_I64_MIN <= v <= _I64_MAX):
                    return node
                return _lit(inner.kind, v)
            if node.op == '!' and inner.kind == 'bool':
                return _lit('bool', not inner.value)
            if node.op == '~' and inner.kind == 'int':
                return _lit('int', ~inner.value)
        return node

    if not isinstance(node, BinaryExpr):
        return node
    a, b = node.left, node.right
    if not (isinstance(a, Literal) and isinstance(b, Literal)):
        return node
    op = node.op

    # strings: only concatenation and comparison
    if a.kind == 'string' and b.kind == 'string':
        if op == '+':
            return _lit('string', a.value + b.value)
        if op in _CMP:
            return _lit('bool', _compare(op, a.value, b.value))
        return node
    if a.kind == 'bool' and b.kind == 'bool':
        if op == '&&':
            return _lit('bool', a.value and b.value)
        if op == '||':
            return _lit('bool', a.value or b.value)
        if op in ('==', '!='):
            return _lit('bool', (a.value == b.value) if op == '==' else (a.value != b.value))
        return node

    x, y = _num(a), _num(b)
    if x is None or y is None:
        return node
    both_int = a.kind == 'int' and b.kind == 'int'

    if op in _CMP:
        return _lit('bool', _compare(op, x, y))

    if op in _BITS:
        if not both_int:
            return node
        if op in ('<<', '>>') and (y < 0 or y > 63):
            return node                       # leave the runtime to define it
        r = {'&': x & y, '|': x | y, '^': x ^ y,
             '<<': x << y if op == '<<' else 0, '>>': x >> y if op == '>>' else 0}[op]
        return _lit('int', r) if _I64_MIN <= r <= _I64_MAX else node

    if op not in _ARITH:
        return node

    # Division and modulo by zero TRAP at runtime in safe mode. Folding them
    # here would move a runtime error to compile time, or worse, remove it.
    if op in ('/', '%') and y == 0:
        return node

    if both_int:
        if op == '+':
            r = x + y
        elif op == '-':
            r = x - y
        elif op == '*':
            r = x * y
        elif op == '/':
            r = int(x / y) if (x < 0) != (y < 0) and x % y else x // y
        else:
            r = x - y * (int(x / y) if (x < 0) != (y < 0) and x % y else x // y)
        # Safe mode traps on overflow; a folded wrap-around would silently
        # produce a number the running program would have refused.
        return _lit('int', r) if _I64_MIN <= r <= _I64_MAX else node

    fx, fy = float(x), float(y)
    try:
        if op == '+': r = fx + fy
        elif op == '-': r = fx - fy
        elif op == '*': r = fx * fy
        elif op == '/': r = fx / fy
        else: r = fx % fy

    except (ZeroDivisionError, ValueError, OverflowError):
        return node
    return _lit('float', r)


def _compare(op, x, y):
    return {'==': x == y, '!=': x != y, '<': x < y,
            '>': x > y, '<=': x <= y, '>=': x >= y}[op]


def _is_known_int(node: Node, int_vars: Set[str]) -> bool:
    """True only if `node` is statically guaranteed to evaluate to `int`."""
    if isinstance(node, Literal):
        return node.kind == 'int'
    if isinstance(node, Identifier):
        return node.name in int_vars
    if isinstance(node, UnaryExpr):
        return node.op in ('-', '~') and _is_known_int(node.operand, int_vars)
    if isinstance(node, BinaryExpr):
        return (node.op in ('+', '-', '*', '/', '%', '&', '|', '^', '<<', '>>')
                and _is_known_int(node.left, int_vars)
                and _is_known_int(node.right, int_vars))
    return False


# ── the rewriter ─────────────────────────────────────────────

class _Rewriter:
    """Rebuilds a tree, substituting names, folding constants, and applying
    safe algebraic / branch simplifications as it goes."""

    def __init__(self, subs: Dict[str, Node], report: Optional[List[Dict[str, Any]]] = None,
                 int_vars: Optional[Set[str]] = None,
                 enable_algebraic: bool = True,
                 enable_branch_prune: bool = True):
        self.subs = subs
        self.hits = 0
        self.report = report
        self._cur_line = 0
        self.int_vars = int_vars if int_vars is not None else set()
        self.enable_algebraic = enable_algebraic
        self.enable_branch_prune = enable_branch_prune

    def _log(self, kind: str, detail: str, line: int = 0):
        if self.report is not None:
            self.report.append({"pass": kind, "line": line or self._cur_line, "detail": detail})

    def expr(self, node):
        if node is None:
            return None
        if isinstance(node, Identifier):
            rep = self.subs.get(node.name)
            if rep is not None:
                self.hits += 1
                kind = "copy-prop" if isinstance(rep, Identifier) else "const-prop"
                tgt = rep.name if isinstance(rep, Identifier) else repr(rep.value)
                self._log(kind, f"{node.name} -> {tgt}")
                return _clone(rep)
            return node
        if isinstance(node, Literal):
            return node
        if isinstance(node, BinaryExpr):
            lhs = self.expr(node.left)
            rhs = self.expr(node.right)
            rebuilt = BinaryExpr(node.op, lhs, rhs)
            folded = fold_expr(rebuilt)
            if folded is not rebuilt and isinstance(folded, Literal):
                self.hits += 1
                self._log("const-fold", f"folded binary '{node.op}' -> {folded.value!r}")
                return folded
            if self.enable_algebraic:
                op = rebuilt.op
                # Safe short-circuit boolean simplifications
                if op == '&&' and isinstance(lhs, Literal) and lhs.kind == 'bool':
                    if lhs.value is True:
                        self.hits += 1
                        self._log("algebraic", "simplified `true && expr` -> expr")
                        return rhs
                    if lhs.value is False and _is_pure(rhs):
                        self.hits += 1
                        self._log("algebraic", "simplified `false && pure` -> false")
                        return _lit('bool', False)
                if op == '||' and isinstance(lhs, Literal) and lhs.kind == 'bool':
                    if lhs.value is False:
                        self.hits += 1
                        self._log("algebraic", "simplified `false || expr` -> expr")
                        return rhs
                    if lhs.value is True and _is_pure(rhs):
                        self.hits += 1
                        self._log("algebraic", "simplified `true || pure` -> true")
                        return _lit('bool', True)
                # Type-safe integer identities (never touches floats/strings)
                if op == '+' and isinstance(rhs, Literal) and rhs.kind == 'int' and rhs.value == 0 and _is_known_int(lhs, self.int_vars):
                    self.hits += 1
                    self._log("algebraic", "simplified `int + 0` -> int")
                    return lhs
                if op == '+' and isinstance(lhs, Literal) and lhs.kind == 'int' and lhs.value == 0 and _is_known_int(rhs, self.int_vars):
                    self.hits += 1
                    self._log("algebraic", "simplified `0 + int` -> int")
                    return rhs
                if op == '-' and isinstance(rhs, Literal) and rhs.kind == 'int' and rhs.value == 0 and _is_known_int(lhs, self.int_vars):
                    self.hits += 1
                    self._log("algebraic", "simplified `int - 0` -> int")
                    return lhs
                if op == '*' and isinstance(rhs, Literal) and rhs.kind == 'int' and rhs.value == 1 and _is_known_int(lhs, self.int_vars):
                    self.hits += 1
                    self._log("algebraic", "simplified `int * 1` -> int")
                    return lhs
                if op == '*' and isinstance(lhs, Literal) and lhs.kind == 'int' and lhs.value == 1 and _is_known_int(rhs, self.int_vars):
                    self.hits += 1
                    self._log("algebraic", "simplified `1 * int` -> int")
                    return rhs
                if op == '/' and isinstance(rhs, Literal) and rhs.kind == 'int' and rhs.value == 1 and _is_known_int(lhs, self.int_vars):
                    self.hits += 1
                    self._log("algebraic", "simplified `int / 1` -> int")
                    return lhs
            return rebuilt
        if isinstance(node, UnaryExpr):
            rebuilt = UnaryExpr(node.op, self.expr(node.operand))
            folded = fold_expr(rebuilt)
            if folded is not rebuilt and isinstance(folded, Literal):
                self.hits += 1
                self._log("const-fold", f"folded unary '{node.op}' -> {folded.value!r}")
                return folded
            return rebuilt
        if isinstance(node, TernaryExpr):
            cond = self.expr(node.condition)
            tval = self.expr(node.then_value)
            fval = self.expr(node.else_value)
            if self.enable_branch_prune and isinstance(cond, Literal) and cond.kind == 'bool':
                self.hits += 1
                self._log("branch-prune", f"folded constant ternary ({cond.value})")
                return tval if cond.value else fval
            return TernaryExpr(cond, tval, fval)
        if isinstance(node, CallExpr):
            new_args = [self.expr(a) for a in node.args]
            # Constant-fold pure string length queries on string literals (#30).
            if len(new_args) == 1 and isinstance(new_args[0], Literal) and new_args[0].kind == 'string':
                if node.callee == 'len':
                    n = len(new_args[0].value)
                    self.hits += 1
                    self._log("const-fold", f"len({new_args[0].value!r}) -> {n}", node.line)
                    return _lit('int', n)
                if node.callee == 'byte_len':
                    n = len(new_args[0].value.encode('utf-8'))
                    self.hits += 1
                    self._log("const-fold", f"byte_len({new_args[0].value!r}) -> {n}", node.line)
                    return _lit('int', n)
            return CallExpr(node.callee, new_args,
                            line=node.line, type_args=node.type_args)
        if isinstance(node, MethodCallExpr):
            return MethodCallExpr(self.expr(node.obj), node.method,
                                  [self.expr(a) for a in node.args])
        if isinstance(node, CallValueExpr):
            return CallValueExpr(self.expr(node.callee),
                                 [self.expr(a) for a in node.args])
        if isinstance(node, FieldAccess):
            return FieldAccess(self.expr(node.obj), node.field)
        if isinstance(node, IndexAccess):
            return IndexAccess(self.expr(node.obj), self.expr(node.index))
        if isinstance(node, ArrayLiteral):
            return ArrayLiteral([self.expr(e) for e in node.elements])
        if isinstance(node, MapLiteral):
            return MapLiteral([(self.expr(k), self.expr(v))
                               for k, v in node.pairs])
        if isinstance(node, StructInit):
            return StructInit(node.struct_name,
                              [(f, self.expr(v)) for f, v in node.fields],
                              type_args=node.type_args, line=node.line)
        if isinstance(node, CastExpr):
            return CastExpr(self.expr(node.expr), node.target_type)
        if isinstance(node, UnwrapExpr):
            return UnwrapExpr(self.expr(node.operand), node.proven)
        if isinstance(node, TryExpr):
            return TryExpr(self.expr(node.operand), node.line)
        if isinstance(node, SpawnExpr):
            return SpawnExpr(self.expr(node.expr))
        if isinstance(node, AwaitExpr):
            return AwaitExpr(self.expr(node.expr))
        if isinstance(node, Lambda):
            # A lambda's parameters shadow; substituting inside one is only
            # safe for names it does not rebind.
            inner = {k: v for k, v in self.subs.items()
                     if k not in {pn for _pt, pn in node.params}}
            sub = _Rewriter(inner, report=self.report)
            sub._cur_line = getattr(node, 'line', self._cur_line)
            body = [sub.stmt(s) for s in node.body]
            self.hits += sub.hits
            return Lambda(node.params, node.return_type, body, line=node.line)
        return node

    def stmt(self, node):
        """_stmt_raw, with the source position carried across.

        See ast_nodes.carry_meta. Substitution rebuilds every statement it
        touches and none of the constructors below pass `line=`, so an
        optimized build reached the code generator with the positions stripped
        and produced a .pyro whose debug section — the one stack traces and
        line breakpoints read — was nearly empty.
        """
        prev_line = self._cur_line
        ln = getattr(node, 'line', 0) if isinstance(node, Node) else 0
        if ln:
            self._cur_line = ln
        out = self._stmt_raw(node)
        self._cur_line = prev_line
        if out is not node and isinstance(node, Node) and isinstance(out, Node):
            carry_meta(node, out)
        return out

    def _stmt_raw(self, node):
        if node is None:
            return None
        if isinstance(node, VarDecl):
            return VarDecl(node.var_type, node.name, self.expr(node.value))
        if isinstance(node, ConstDecl):
            return ConstDecl(node.var_type, node.name, self.expr(node.value),
                             is_pub=node.is_pub)
        if isinstance(node, Assignment):
            return Assignment(node.name, self.expr(node.value))
        if isinstance(node, CompoundAssignment):
            return CompoundAssignment(node.op, node.name, self.expr(node.value))
        if isinstance(node, IndexAssignment):
            return IndexAssignment(self.expr(node.obj), self.expr(node.index),
                                   self.expr(node.value))
        if isinstance(node, FieldAssignment):
            return FieldAssignment(self.expr(node.obj), node.field,
                                   self.expr(node.value), line=node.line)
        if isinstance(node, Return):
            return Return(self.expr(node.value))
        if isinstance(node, If):
            return If(self.expr(node.condition),
                      [self.stmt(s) for s in node.then_body],
                      [self.stmt(s) for s in node.else_body]
                      if node.else_body else None)
        if isinstance(node, While):
            return While(self.expr(node.condition),
                         [self.stmt(s) for s in node.body])
        if isinstance(node, For):
            return For(self.stmt(node.init), self.expr(node.condition),
                       self.stmt(node.update), [self.stmt(s) for s in node.body])
        if isinstance(node, DoWhile):
            return DoWhile([self.stmt(s) for s in node.body],
                           self.expr(node.condition))
        if isinstance(node, ForEach):
            return ForEach(node.var_type, node.var_name,
                           self.expr(node.iterable),
                           [self.stmt(s) for s in node.body])
        if isinstance(node, Block):
            return Block([self.stmt(s) for s in node.body])
        if isinstance(node, TryCatch):
            return TryCatch([self.stmt(s) for s in node.try_body],
                            node.catch_type, node.catch_name,
                            [self.stmt(s) for s in node.catch_body]
                            if node.catch_body is not None else None,
                            [self.stmt(s) for s in node.finally_body]
                            if node.finally_body else None)
        if isinstance(node, Switch):
            return Switch(self.expr(node.subject),
                          [SwitchCase([self.expr(v) for v in c.values],
                                      [self.stmt(s) for s in c.body])
                           for c in node.cases],
                          [self.stmt(s) for s in node.default_body]
                          if node.default_body else None)
        if isinstance(node, MatchStatement):
            return MatchStatement(self.expr(node.subject),
                                  [MatchCase(c.pattern_name, c.pattern_vars,
                                             [self.stmt(s) for s in c.body],
                                             c.line, c.guard)
                                   for c in node.cases], node.line)
        if isinstance(node, Assert):
            return Assert(self.expr(node.condition),
                          self.expr(node.message) if node.message else None,
                          node.line)
        if isinstance(node, SafetyBlock):
            # `node.safe`, not `node.is_safe` — the field is `safe` (ast_nodes
            # 246). This read raised AttributeError, which the CLI reports as
            # "[Internal Error] 'SafetyBlock' object has no attribute
            # 'is_safe'", so ANY program containing a `safe { }` or
            # `unsafe { }` block crashed the compiler once the optimizer ran.
            # Cryo/examples/example_v4.cryo is checked in and does exactly
            # that.
            #
            # It hid behind a SILENT skip in test_c_vm.py: an example the pyro
            # backend refused was skipped with no message, so a compiler crash
            # and a documented backend gap looked identical from the summary
            # line. Making that skip print its reason is what surfaced it.
            #
            # The parser's local variable is called is_safe and it constructs
            # the node POSITIONALLY, which is why the two names never had to
            # agree and nothing caught the drift.
            return SafetyBlock(node.safe, [self.stmt(s) for s in node.body])
        # An expression used as a statement — `print(x);` is a bare CallExpr,
        # not a wrapper — still has an expression inside it to rewrite.
        return self.expr(node)


def _clone(node):
    """A fresh copy, so one substituted value is never shared between sites."""
    if isinstance(node, Literal):
        return Literal(node.kind, node.value)
    if isinstance(node, Identifier):
        return Identifier(node.name)
    return node


# ── analysis: which names are safe to substitute ─────────────

def _assigned_names(body) -> Set[str]:
    out = set()
    for n in _walk(body):
        if isinstance(n, (Assignment, CompoundAssignment)):
            out.add(n.name)
        elif isinstance(n, Increment):
            out.add(n.name)
        elif isinstance(n, ForEach):
            out.add(n.var_name)
        elif isinstance(n, MatchCase):
            out.update(n.pattern_vars)
        elif isinstance(n, TryCatch) and n.catch_name:
            out.add(n.catch_name)
        elif isinstance(n, Lambda):
            out.update(pn for _pt, pn in n.params)
    return out


def _declared_counts(body) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for n in _walk(body):
        if isinstance(n, (VarDecl, ConstDecl)):
            counts[n.name] = counts.get(n.name, 0) + 1
    return counts


def _bound_names(body) -> Set[str]:
    """Every name a body declares or binds: locals, loop and catch variables,
    lambda parameters. A call to one of them is a call to a VALUE, so it must
    not be mistaken for a call to a top-level function of the same name."""
    return set(_declared_counts(body)) | _assigned_names(body)


def _read_counts(body) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for n in _walk(body):
        if isinstance(n, Identifier):
            counts[n.name] = counts.get(n.name, 0) + 1
        elif isinstance(n, CallExpr):
            # `h(p)` where `h` is a local `fn(...)` value reads `h` — the
            # callee is a plain name, not an Identifier child, so without this
            # a function-typed local used only as a callee looked dead.
            counts[n.callee] = counts.get(n.callee, 0) + 1
    return counts


# A value may only be moved out of its declaration when it means the same
# thing without it. `int? y = 5` does not qualify: substituting the 5 turns
# `y == null` into `5 == null`, which the statically typed backends reject and
# which asks a different question everywhere else. Arrays, maps and structs
# carry their element types in the declaration too.
_SCALARS = {'int', 'number', 'string', 'bool'}


def _movable(var_type: Optional[str]) -> bool:
    return (var_type or '') in _SCALARS


def _expr_key(node):
    """Canonical structural key for a pure arithmetic/logic/string subexpression.

    Excludes `/` and `%` so division-by-zero traps are never moved or altered.
    """
    if isinstance(node, Literal):
        return ('L', node.kind, repr(node.value))
    if isinstance(node, Identifier):
        return ('I', node.name)
    if isinstance(node, UnaryExpr) and node.op in ('-', '!', '~'):
        sub = _expr_key(node.operand)
        return ('U', node.op, sub) if sub is not None else None
    if isinstance(node, BinaryExpr) and node.op in ('+', '-', '*', '&', '|', '^', '<<', '>>',
                                                    '==', '!=', '<', '>', '<=', '>='):
        lk = _expr_key(node.left)
        rk = _expr_key(node.right)
        if lk is not None and rk is not None:
            return ('B', node.op, lk, rk)
    return None


def _expr_vars(node) -> Set[str]:
    return {n.name for n in _walk(node) if isinstance(n, Identifier)}


def _cse_replace(node, avail: Dict[Any, Tuple[str, Set[str]]],
                 report: Optional[List[Dict[str, Any]]], line: int,
                 hits: Optional[List[int]] = None):
    """Replace matching pure subexpressions with an already-computed local."""
    if isinstance(node, (BinaryExpr, UnaryExpr)):
        key = _expr_key(node)
        if key is not None and key in avail:
            name, _deps = avail[key]
            if hits is not None:
                hits[0] += 1
            if report is not None:
                report.append({"pass": "cse", "line": line,
                               "detail": f"reused subexpression via `{name}`"})
            return Identifier(name)
        if isinstance(node, BinaryExpr):
            return BinaryExpr(node.op,
                              _cse_replace(node.left, avail, report, line, hits),
                              _cse_replace(node.right, avail, report, line, hits))
        return UnaryExpr(node.op, _cse_replace(node.operand, avail, report, line, hits))
    if isinstance(node, CallExpr):
        return CallExpr(node.callee, [_cse_replace(a, avail, report, line, hits) for a in node.args],
                        line=node.line, type_args=node.type_args)
    if isinstance(node, TernaryExpr):
        return TernaryExpr(_cse_replace(node.condition, avail, report, line, hits),
                           _cse_replace(node.then_value, avail, report, line, hits),
                           _cse_replace(node.else_value, avail, report, line, hits))
    return node


def _cse_block(body: List[Node], assigned: Set[str], module_names: Set[str],
               report: Optional[List[Dict[str, Any]]] = None,
               hits: Optional[List[int]] = None) -> List[Node]:
    """Local Common Subexpression Elimination within straight-line blocks."""
    avail: Dict[Any, Tuple[str, Set[str]]] = {}
    out: List[Node] = []
    for s in body:
        ln = getattr(s, 'line', 0)
        if isinstance(s, VarDecl) and s.value is not None:
            new_val = _cse_replace(s.value, avail, report, ln, hits)
            ns = VarDecl(s.var_type, s.name, new_val)
            carry_meta(s, ns)
            out.append(ns)
            # Invalidate anything depending on s.name
            avail = {k: v for k, v in avail.items() if s.name not in v[1] and v[0] != s.name}
            # Record pure non-trivial scalar VarDecl whose name and operands are immutable
            if (_movable(s.var_type) and s.name not in assigned and s.name not in module_names
                    and isinstance(new_val, (BinaryExpr, UnaryExpr)) and _is_pure(new_val)):
                key = _expr_key(new_val)
                deps = _expr_vars(new_val)
                if key is not None and deps and not (deps & assigned) and not (deps & module_names):
                    avail[key] = (s.name, deps)
            continue
        if isinstance(s, Return) and s.value is not None:
            ns = Return(_cse_replace(s.value, avail, report, ln, hits))
            carry_meta(s, ns)
            out.append(ns)
            continue
        if isinstance(s, Assignment):
            ns = Assignment(s.name, _cse_replace(s.value, avail, report, ln, hits))
            carry_meta(s, ns)
            out.append(ns)
            avail = {k: v for k, v in avail.items() if s.name not in v[1] and v[0] != s.name}
            continue
        if isinstance(s, CallExpr):
            ns = _cse_replace(s, avail, report, ln, hits)
            out.append(ns)
            continue
        if isinstance(s, If):
            ns = If(_cse_replace(s.condition, avail, report, ln, hits),
                    _cse_block(s.then_body, assigned, module_names, report, hits),
                    _cse_block(s.else_body, assigned, module_names, report, hits) if s.else_body else None)
            carry_meta(s, ns)
            out.append(ns)
            avail.clear()
            continue
        if isinstance(s, While):
            ns = While(s.condition, _cse_block(s.body, assigned, module_names, report, hits))
            carry_meta(s, ns)
            out.append(ns)
            avail.clear()
            continue
        if isinstance(s, For):
            ns = For(s.init, s.condition, s.update,
                     _cse_block(s.body, assigned, module_names, report, hits))
            carry_meta(s, ns)
            out.append(ns)
            avail.clear()
            continue
        if isinstance(s, Block):
            ns = Block(_cse_block(s.body, assigned, module_names, report, hits))
            carry_meta(s, ns)
            out.append(ns)
            avail.clear()
            continue
        out.append(s)
        avail.clear()
    return out


def _licm_block(body: List[Node], module_names: Set[str],
                report: Optional[List[Dict[str, Any]]] = None,
                hits: Optional[List[int]] = None) -> List[Node]:
    """Loop-Invariant Code Motion with guarded preheaders.

    Hoists pure non-trivial scalar VarDecls out of While/For loops when none of
    their operands are declared or modified inside the loop. Guarded by `if (cond)`
    so a 0-iteration loop never executes a hoisted expression (preserving safe-mode
    overflow semantics).
    """
    out: List[Node] = []
    for s in body:
        if isinstance(s, While) and _is_pure(s.condition):
            loop_body = _licm_block(s.body, module_names, report, hits)
            loop_written = _assigned_names(loop_body) | set(_declared_counts(loop_body)) | module_names
            hoisted = []
            kept = []
            hoisted_names: Set[str] = set()
            for st in loop_body:
                if (isinstance(st, VarDecl) and _movable(st.var_type)
                        and st.value is not None
                        and isinstance(st.value, (BinaryExpr, UnaryExpr))
                        and _is_pure(st.value)
                        and st.name not in _assigned_names(loop_body)
                        and st.name not in module_names):
                    deps = _expr_vars(st.value)
                    key = _expr_key(st.value)
                    # Operands must be defined outside loop (or already hoisted) and unmodified
                    bad_deps = (deps - hoisted_names) & loop_written
                    if key is not None and deps and not bad_deps:
                        hoisted.append(st)
                        hoisted_names.add(st.name)
                        if hits is not None:
                            hits[0] += 1
                        if report is not None:
                            report.append({"pass": "licm", "line": getattr(st, 'line', 0),
                                           "detail": f"hoisted invariant `{st.name}` out of while loop"})
                        continue
                kept.append(st)
            if hoisted:
                inner_while = While(s.condition, kept)
                carry_meta(s, inner_while)
                guarded = If(s.condition, hoisted + [inner_while], None)
                carry_meta(s, guarded)
                out.append(guarded)
            else:
                nw = While(s.condition, loop_body)
                carry_meta(s, nw)
                out.append(nw)
            continue
        if isinstance(s, For) and s.condition is not None and _is_pure(s.condition):
            loop_body = _licm_block(s.body, module_names, report, hits)
            loop_decls = set(_declared_counts(loop_body))
            init_names = {s.init.name} if isinstance(s.init, VarDecl) else set()
            upd_written = _assigned_names([s.update]) if s.update is not None else set()
            loop_written = _assigned_names(loop_body) | loop_decls | init_names | upd_written | module_names
            hoisted = []
            kept = []
            hoisted_names = set()
            for st in loop_body:
                if (isinstance(st, VarDecl) and _movable(st.var_type)
                        and st.value is not None
                        and isinstance(st.value, (BinaryExpr, UnaryExpr))
                        and _is_pure(st.value)
                        and st.name not in _assigned_names(loop_body)
                        and st.name not in module_names):
                    deps = _expr_vars(st.value)
                    key = _expr_key(st.value)
                    bad_deps = (deps - hoisted_names) & loop_written
                    if key is not None and deps and not bad_deps:
                        hoisted.append(st)
                        hoisted_names.add(st.name)
                        if hits is not None:
                            hits[0] += 1
                        if report is not None:
                            report.append({"pass": "licm", "line": getattr(st, 'line', 0),
                                           "detail": f"hoisted invariant `{st.name}` out of for loop"})
                        continue
                kept.append(st)
            if hoisted:
                inner_for = For(None, s.condition, s.update, kept)
                carry_meta(s, inner_for)
                guarded = If(s.condition, hoisted + [inner_for], None)
                carry_meta(s, guarded)
                blk = Block(([s.init] if s.init is not None else []) + [guarded])
                carry_meta(s, blk)
                out.append(blk)
            else:
                nf = For(s.init, s.condition, s.update, loop_body)
                carry_meta(s, nf)
                out.append(nf)
            continue
        if isinstance(s, If):
            ni = If(s.condition,
                    _licm_block(s.then_body, module_names, report, hits),
                    _licm_block(s.else_body, module_names, report, hits) if s.else_body else None)
            carry_meta(s, ni)
            out.append(ni)
            continue
        if isinstance(s, Block):
            nb = Block(_licm_block(s.body, module_names, report, hits))
            carry_meta(s, nb)
            out.append(nb)
            continue
        out.append(s)
    return out


def _prune_branches(body: List[Node], report: Optional[List[Dict[str, Any]]] = None,
                    hits: Optional[List[int]] = None) -> List[Node]:
    """Eliminate dead branches (`if (true)`, `if (false)`, `while (false)`)."""
    out: List[Node] = []
    for s in body:
        ln = getattr(s, 'line', 0)
        if isinstance(s, If) and isinstance(s.condition, Literal) and s.condition.kind == 'bool':
            kept = _prune_branches(s.then_body if s.condition.value else (s.else_body or []), report, hits)
            if hits is not None:
                hits[0] += 1
            if report is not None:
                report.append({"pass": "branch-prune", "line": ln,
                               "detail": f"pruned constant if ({s.condition.value})"})
            if kept:
                # What the branch declares ends with it. Among the statements
                # around it, `int x` would hide a parameter, or an x of an
                # outer block, from everything that comes after.
                if any(isinstance(st, (VarDecl, ConstDecl)) for st in kept):
                    blk = Block(kept)
                    carry_meta(s, blk)
                    out.append(blk)
                else:
                    out.extend(kept)
            continue
        if isinstance(s, While) and isinstance(s.condition, Literal) and s.condition.kind == 'bool' and s.condition.value is False:
            if hits is not None:
                hits[0] += 1
            if report is not None:
                report.append({"pass": "branch-prune", "line": ln,
                               "detail": "eliminated dead `while (false)` loop"})
            continue
        if isinstance(s, If):
            ns = If(s.condition,
                    _prune_branches(s.then_body, report, hits),
                    _prune_branches(s.else_body, report, hits) if s.else_body else None)
            carry_meta(s, ns)
            out.append(ns)
        elif isinstance(s, While):
            ns = While(s.condition, _prune_branches(s.body, report, hits))
            carry_meta(s, ns)
            out.append(ns)
        elif isinstance(s, For):
            ns = For(s.init, s.condition, s.update, _prune_branches(s.body, report, hits))
            carry_meta(s, ns)
            out.append(ns)
        elif isinstance(s, DoWhile):
            ns = DoWhile(_prune_branches(s.body, report, hits), s.condition)
            carry_meta(s, ns)
            out.append(ns)
        elif isinstance(s, ForEach):
            ns = ForEach(s.var_type, s.var_name, s.iterable, _prune_branches(s.body, report, hits))
            carry_meta(s, ns)
            out.append(ns)
        elif isinstance(s, Block):
            ns = Block(_prune_branches(s.body, report, hits))
            carry_meta(s, ns)
            out.append(ns)
        else:
            out.append(s)
    return out


def _optimize_body(body: List[Node], module_names: Set[str],
                   param_names: Optional[Set[str]] = None,
                   param_int_vars: Optional[Set[str]] = None,
                   report: Optional[List[Dict[str, Any]]] = None,
                   enable_copy_prop: bool = True,
                   enable_cse: bool = False,
                   enable_licm: bool = False,
                   enable_branch_prune: bool = True,
                   enable_algebraic: bool = True,
                   max_rounds: int = 4,
                   total_hits: Optional[List[int]] = None) -> List[Node]:
    """Propagate, fold, prune dead branches, CSE, LICM and dead-local prune."""
    params = param_names or set()
    base_int_vars = set(param_int_vars) if param_int_vars else set()
    for _ in range(max(1, max_rounds)):
        assigned = _assigned_names(body)
        decls = _declared_counts(body)

        subs: Dict[str, Node] = {}
        int_vars = set(base_int_vars)
        for n in _walk(body):
            if not isinstance(n, (VarDecl, ConstDecl)):
                continue
            name = n.name
            if n.var_type == 'int' and decls.get(name, 0) == 1 and name not in module_names:
                int_vars.add(name)
            if decls.get(name, 0) != 1 or name in assigned or name in module_names:
                continue
            if not _movable(n.var_type):
                continue
            v = n.value
            if isinstance(v, Literal):
                subs[name] = v
            elif (enable_copy_prop and isinstance(v, Identifier)
                  and v.name not in assigned
                  and v.name not in module_names
                  and (decls.get(v.name, 0) == 1 or v.name in params)):
                subs[name] = v

        rw = _Rewriter(subs, report=report, int_vars=int_vars,
                       enable_algebraic=enable_algebraic,
                       enable_branch_prune=enable_branch_prune)
        new_body = [rw.stmt(s) for s in body]
        round_hits = [rw.hits]

        if enable_branch_prune:
            new_body = _prune_branches(new_body, report=report, hits=round_hits)
        if enable_cse:
            new_body = _cse_block(new_body, assigned, module_names, report=report, hits=round_hits)
        if enable_licm:
            new_body = _licm_block(new_body, module_names, report=report, hits=round_hits)

        reads = _read_counts(new_body)
        # A local that is written and never read still needs its declaration:
        # `int i = 0; …; i = 0;` lost the first half and kept the second, and
        # the backend then met an assignment to nothing.
        for name in _assigned_names(new_body):
            reads[name] = reads.get(name, 0) + 1
        pruned = _prune_dead(new_body, reads, module_names, report=report, hits=round_hits)

        if total_hits is not None:
            total_hits[0] += round_hits[0]
        if round_hits[0] == 0:
            body = pruned
            break
        body = pruned
    return body


def _prune_dead(body, reads, module_names, report: Optional[List[Dict[str, Any]]] = None,
                hits: Optional[List[int]] = None):
    out = []
    for s in body:
        if (isinstance(s, VarDecl) and s.name not in module_names
                and reads.get(s.name, 0) == 0
                and (s.value is None or _is_pure(s.value))):
            if hits is not None:
                hits[0] += 1
            if report is not None:
                report.append({"pass": "dead-local", "line": getattr(s, 'line', 0),
                               "detail": f"removed dead local `{s.name}`"})
            continue
        out.append(_prune_inside(s, reads, module_names, report=report, hits=hits))
    return out


def _prune_inside(s, reads, module_names, report: Optional[List[Dict[str, Any]]] = None,
                  hits: Optional[List[int]] = None):
    """_prune_inside_raw, with the source position carried across.

    See ast_nodes.carry_meta — pruning a dead local out of a loop body must not
    also drop the loop's own line number.
    """
    out = _prune_inside_raw(s, reads, module_names, report=report, hits=hits)
    if out is not s and isinstance(s, Node) and isinstance(out, Node):
        carry_meta(s, out)
    return out


def _prune_inside_raw(s, reads, module_names, report: Optional[List[Dict[str, Any]]] = None,
                      hits: Optional[List[int]] = None):
    if isinstance(s, If):
        return If(s.condition, _prune_dead(s.then_body, reads, module_names, report=report, hits=hits),
                  _prune_dead(s.else_body, reads, module_names, report=report, hits=hits)
                  if s.else_body else None)
    if isinstance(s, While):
        return While(s.condition, _prune_dead(s.body, reads, module_names, report=report, hits=hits))
    if isinstance(s, For):
        return For(s.init, s.condition, s.update,
                   _prune_dead(s.body, reads, module_names, report=report, hits=hits))
    if isinstance(s, DoWhile):
        return DoWhile(_prune_dead(s.body, reads, module_names, report=report, hits=hits), s.condition)
    if isinstance(s, ForEach):
        return ForEach(s.var_type, s.var_name, s.iterable,
                       _prune_dead(s.body, reads, module_names, report=report, hits=hits))
    if isinstance(s, Block):
        return Block(_prune_dead(s.body, reads, module_names, report=report, hits=hits))
    return s


# ── 5. inlining small leaf functions ─────────────────────────

def _inlinable(fn: FunctionDecl) -> Optional[Node]:
    """The returned expression, if this function is worth inlining.

    Deliberately narrow: one `return <expr>`, no calls of its own (so it cannot
    recurse, directly or otherwise), and every parameter read at most once —
    which means substituting an argument can never duplicate work or reorder a
    side effect.
    """
    if getattr(fn, 'type_params', None) or getattr(fn, 'is_tool', False):
        return None
    # Only a scalar result. A function returning `int[]` carries that type in
    # its SIGNATURE; the expression `[1, 2, 3]` on its own does not, and the
    # statically typed backends infer `[]any` from it — so inlining
    # `fn mk() -> int[] = { return [1,2,3]; }` turned a working loop into a
    # type error. The AST has no types, so inlining is confined to the cases
    # where the expression means the same thing without the signature.
    if fn.return_type not in ('int', 'number', 'string', 'bool'):
        return None
    if len(fn.body) != 1 or not isinstance(fn.body[0], Return):
        return None
    expr = fn.body[0].value
    if expr is None or not _is_pure(expr):
        return None
    if any(not isinstance(n, (Literal, Identifier, BinaryExpr, UnaryExpr,
                              TernaryExpr))
           for n in _walk(expr)):
        return None
    if any(isinstance(n, Literal) and n.kind not in
           ('int', 'float', 'string', 'bool') for n in _walk(expr)):
        return None
    reads = _read_counts([expr])
    for _pt, pn in fn.params:
        if reads.get(pn, 0) > 1:
            return None
    if any(isinstance(n, Identifier) and n.name not in
           {pn for _pt, pn in fn.params}
           for n in _walk(expr) if isinstance(n, Identifier)):
        return None                    # reads something outside its parameters
    return expr


class _Inliner(_Rewriter):
    def __init__(self, table: Dict[str, Tuple[List[str], Node]],
                 report: Optional[List[Dict[str, Any]]] = None):
        super().__init__({}, report=report)
        self.table = table

    def expr(self, node):
        node = super().expr(node)
        if isinstance(node, CallExpr) and node.callee in self.table:
            params, body = self.table[node.callee]
            if len(params) != len(node.args):
                return node
            # Only literal or identifier arguments: anything else could carry
            # a side effect whose position would move.
            if not all(isinstance(a, (Literal, Identifier)) for a in node.args):
                return node
            sub = _Rewriter(dict(zip(params, node.args)))
            self.hits += 1
            self._log("inline", f"inlined `{node.callee}()`",
                      line=getattr(node, 'line', 0) or self._cur_line)
            return fold_expr(sub.expr(_deep_clone(body)))
        return node


def _deep_clone(node):
    if isinstance(node, Literal):
        return Literal(node.kind, node.value)
    if isinstance(node, Identifier):
        return Identifier(node.name)
    if isinstance(node, BinaryExpr):
        return BinaryExpr(node.op, _deep_clone(node.left),
                          _deep_clone(node.right))
    if isinstance(node, UnaryExpr):
        return UnaryExpr(node.op, _deep_clone(node.operand))
    if isinstance(node, TernaryExpr):
        return TernaryExpr(_deep_clone(node.condition),
                           _deep_clone(node.then_value),
                           _deep_clone(node.else_value))
    if isinstance(node, IndexAccess):
        return IndexAccess(_deep_clone(node.obj), _deep_clone(node.index))
    if isinstance(node, FieldAccess):
        return FieldAccess(_deep_clone(node.obj), node.field)
    return node


# ── 6. automatic self-tail-call optimization (TCO) ──────────

def _is_self_tail_expr(expr, fn_name: str, arity: int) -> bool:
    """True if `expr` is a direct self-call or a ternary with one in tail position."""
    if isinstance(expr, CallExpr) and expr.callee == fn_name and len(expr.args) == arity:
        return True
    if isinstance(expr, TernaryExpr):
        return (_is_self_tail_expr(expr.then_value, fn_name, arity)
                or _is_self_tail_expr(expr.else_value, fn_name, arity))
    return False


def _eliminate_tail_calls(fn: FunctionDecl,
                          report: Optional[List[Dict[str, Any]]] = None) -> List[Node]:
    """Rewrite direct self-tail-recursive calls into a `while (true)` loop.

    Runs on the AST before codegen so every backend (Pyro VM, Go, Node, Python,
    C, C++, C#, WASM) executes tail recursion in O(1) stack space.

    Safety guards:
    - Skips functions with `TryCatch`, `Lambda`, `SpawnExpr`, or `ForeignBlock`
      (tail position is not preserved across catch/finally or closure capture).
    - Never rewrites tail calls nested inside an inner loop or `switch`, where
      `continue` would target the inner construct rather than the TCO loop.
    - Simultaneous parameter updates use fresh temps whenever 2+ params change.
    """
    if getattr(fn, 'is_tool', False) or fn.name == 'main' or getattr(fn, 'type_params', None):
        return fn.body
    param_names = {pn for _pt, pn in fn.params}
    if fn.name in param_names or fn.name in _bound_names(fn.body):
        return fn.body
    for n in _walk(fn.body):
        if isinstance(n, (TryCatch, Lambda, SpawnExpr, ForeignBlock)):
            return fn.body

    arity = len(fn.params)
    is_void = fn.return_type is None
    site_counter = [0]

    def _emit_tail_jump(args: List[Node], line: int) -> List[Node]:
        site = site_counter[0]
        site_counter[0] += 1
        changes = []
        for idx, ((pt, pn), arg) in enumerate(zip(fn.params, args)):
            if isinstance(arg, Identifier) and arg.name == pn:
                continue
            changes.append((idx, pt, pn, arg))
        stmts: List[Node] = []
        if len(changes) == 1:
            _idx, _pt, pn, arg = changes[0]
            a = Assignment(pn, arg)
            a.line = line
            stmts.append(a)
        elif len(changes) > 1:
            temps = []
            for idx, pt, pn, arg in changes:
                tname = f"__tco_{site}_{idx}"
                vd = VarDecl(pt, tname, arg)
                vd.line = line
                stmts.append(vd)
                temps.append((pn, tname))
            for pn, tname in temps:
                a = Assignment(pn, Identifier(tname))
                a.line = line
                stmts.append(a)
        c = Continue()
        c.line = line
        stmts.append(c)
        return stmts

    def _rewrite_return_expr(expr: Node, line: int) -> List[Node]:
        if isinstance(expr, CallExpr) and expr.callee == fn.name and len(expr.args) == arity:
            return _emit_tail_jump(expr.args, line)
        if isinstance(expr, TernaryExpr) and _is_self_tail_expr(expr, fn.name, arity):
            node = If(expr.condition,
                      _rewrite_return_expr(expr.then_value, line),
                      _rewrite_return_expr(expr.else_value, line))
            node.line = line
            return [node]
        r = Return(expr)
        r.line = line
        return [r]

    def _rewrite_stmts(stmts: List[Node], at_tail_end: bool) -> List[Node]:
        out: List[Node] = []
        last_idx = len(stmts) - 1
        for i, s in enumerate(stmts):
            is_last = at_tail_end and (i == last_idx)
            ln = getattr(s, 'line', 0)
            if isinstance(s, Return) and s.value is not None and _is_self_tail_expr(s.value, fn.name, arity):
                out.extend(_rewrite_return_expr(s.value, ln))
            elif (is_void and is_last and isinstance(s, CallExpr)
                  and s.callee == fn.name and len(s.args) == arity):
                out.extend(_emit_tail_jump(s.args, ln))
            elif isinstance(s, If):
                ni = If(s.condition,
                        _rewrite_stmts(s.then_body, is_last),
                        _rewrite_stmts(s.else_body, is_last) if s.else_body else None)
                carry_meta(s, ni)
                out.append(ni)
            elif isinstance(s, Block):
                nb = Block(_rewrite_stmts(s.body, is_last))
                carry_meta(s, nb)
                out.append(nb)
            elif isinstance(s, MatchStatement):
                nm = MatchStatement(
                    s.subject,
                    [MatchCase(c.pattern_name, c.pattern_vars,
                               _rewrite_stmts(c.body, is_last), c.line, c.guard)
                     for c in s.cases],
                    s.line,
                )
                carry_meta(s, nm)
                out.append(nm)
            elif isinstance(s, SafetyBlock):
                ns = SafetyBlock(s.safe, _rewrite_stmts(s.body, is_last))
                carry_meta(s, ns)
                out.append(ns)
            else:
                out.append(s)
        return out

    new_body = _rewrite_stmts(fn.body, at_tail_end=True)
    if site_counter[0] == 0:
        return fn.body
    if is_void and (not new_body or not isinstance(new_body[-1], (Return, Continue))):
        ret_end = Return(None)
        ret_end.line = fn.line
        new_body.append(ret_end)
    loop = While(Literal('bool', True), new_body)
    loop.line = fn.line
    if report is not None:
        report.append({
            "pass": "tail-call",
            "line": fn.line,
            "detail": f"eliminated {site_counter[0]} self-tail-call(s) in `{fn.name}`",
        })
    return [loop]


# ── entry point ──────────────────────────────────────────────

def format_report(events: List[Dict[str, Any]]) -> str:
    """Format optimizer events into a human-readable --opt-report table."""
    if not events:
        return "[opt-report] 0 optimizations applied."
    counts: Dict[str, int] = {}
    lines = [f"[opt-report] {len(events)} optimization(s):"]
    for ev in events:
        p = ev["pass"]
        counts[p] = counts.get(p, 0) + 1
        ln = ev.get("line") or 0
        loc = f"line {ln}" if ln else "line ?"
        lines.append(f"  {loc:<10} [{p:<11}] {ev['detail']}")
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    lines.append(f"[opt-report] summary: {summary}")
    return "\n".join(lines)


def optimize(program: Program,
             report: Optional[List[Dict[str, Any]]] = None,
             enable_copy_prop: bool = True,
             enable_cse: bool = True,
             enable_licm: bool = True,
             enable_branch_prune: bool = True,
             enable_algebraic: bool = True,
             enable_tco: bool = True,
             enable_inline: bool = True,
             max_rounds: int = 4,
             schedule: Any = None) -> Program:
    """Fold, propagate, prune and inline, to a fixed point.

    Phase 25: eliminates full-AST `repr()` serialization between rounds by
    tracking exact pass mutation counters, and honors adaptive `PassSchedule`
    decisions from `Cryo/planner.py`.
    """
    if schedule is not None:
        if not getattr(schedule, 'enabled', True):
            return program
        enable_copy_prop = getattr(schedule, 'copy_prop', enable_copy_prop)
        enable_cse = getattr(schedule, 'cse', enable_cse)
        enable_licm = getattr(schedule, 'licm', enable_licm)
        enable_branch_prune = getattr(schedule, 'branch_prune', enable_branch_prune)
        enable_algebraic = getattr(schedule, 'algebraic', enable_algebraic)
        enable_tco = getattr(schedule, 'tco', enable_tco)
        enable_inline = getattr(schedule, 'inline', enable_inline)
        max_rounds = getattr(schedule, 'max_rounds', max_rounds)

    # Every pass below goes by NAME within a function: with two variables of one
    # name it carried the value of the inner to the uses of the outer.
    separate(program)

    for _ in range(max(1, max_rounds)):
        hits = [0]
        new = _optimize_once(program, report=report,
                             enable_copy_prop=enable_copy_prop,
                             enable_cse=enable_cse,
                             enable_licm=enable_licm,
                             enable_branch_prune=enable_branch_prune,
                             enable_algebraic=enable_algebraic,
                             enable_tco=enable_tco,
                             enable_inline=enable_inline,
                             max_rounds=max_rounds,
                             hits=hits)
        program = new
        if hits[0] == 0:
            return program
    return program


def _optimize_once(program: Program,
                   report: Optional[List[Dict[str, Any]]] = None,
                   enable_copy_prop: bool = True,
                   enable_cse: bool = True,
                   enable_licm: bool = True,
                   enable_branch_prune: bool = True,
                   enable_algebraic: bool = True,
                   enable_tco: bool = True,
                   enable_inline: bool = True,
                   max_rounds: int = 4,
                   hits: Optional[List[int]] = None) -> Program:
    if hits is None:
        hits = [0]
    module_names = {n.name for n in program.statements
                    if isinstance(n, (VarDecl, ConstDecl))}

    has_foreign = any(isinstance(n, ForeignBlock) for n in _walk(program.statements))

    global_subs: Dict[str, Node] = {}
    if not has_foreign:
        assigned_anywhere = _assigned_names(program.statements)
        decls = _declared_counts(program.statements)
        for n in program.statements:
            if (isinstance(n, (VarDecl, ConstDecl))
                    and isinstance(n.value, Literal)
                    and _movable(n.var_type)
                    and n.name not in assigned_anywhere
                    and decls.get(n.name, 0) == 1):
                global_subs[n.name] = n.value

    table: Dict[str, Tuple[List[str], Node]] = {}
    if enable_inline:
        for n in program.statements:
            if isinstance(n, FunctionDecl) and n.name != 'main':
                body = _inlinable(n)
                if body is not None:
                    table[n.name] = ([pn for _pt, pn in n.params], body)

    out: List[Node] = []
    for n in program.statements:
        if isinstance(n, FunctionDecl):
            if enable_tco:
                body = _eliminate_tail_calls(n, report=report)
                if body is not n.body:
                    hits[0] += 1
            else:
                body = n.body
            param_names = {pn for _pt, pn in n.params}
            param_int_vars = {pn for pt, pn in n.params if pt == 'int'}
            if table:
                bound = _bound_names(body) | param_names
                inl = _Inliner({k: v for k, v in table.items()
                                if k != n.name and k not in bound},
                               report=report)
                body = [inl.stmt(s) for s in body]
                hits[0] += inl.hits
            if global_subs:
                local = _declared_counts(body) | {pn: 1 for pn in param_names}
                gs = {k: v for k, v in global_subs.items() if k not in local}
                if gs:
                    grw = _Rewriter(gs, report=report,
                                    enable_algebraic=enable_algebraic,
                                    enable_branch_prune=enable_branch_prune)
                    body = [grw.stmt(s) for s in body]
                    hits[0] += grw.hits
            body = _optimize_body(body, module_names, param_names=param_names,
                                  param_int_vars=param_int_vars,
                                  report=report, enable_copy_prop=enable_copy_prop,
                                  enable_cse=enable_cse, enable_licm=enable_licm,
                                  enable_branch_prune=enable_branch_prune,
                                  enable_algebraic=enable_algebraic,
                                  max_rounds=max_rounds, total_hits=hits)
            out.append(FunctionDecl(n.name, n.params, n.return_type, body,
                                    is_tool=n.is_tool, line=n.line,
                                    type_params=n.type_params,
                                    type_bounds=n.type_bounds,
                                    is_pub=n.is_pub))
        else:
            out.append(n)

    idx = [i for i, s in enumerate(out) if not isinstance(s, FunctionDecl)]
    if idx:
        stmts = [out[i] for i in idx]
        if table:
            bound = _bound_names(stmts)
            inl = _Inliner({k: v for k, v in table.items() if k not in bound},
                           report=report)
            stmts = [inl.stmt(s) for s in stmts]
            hits[0] += inl.hits
        if global_subs:
            grw = _Rewriter(global_subs, report=report,
                            enable_algebraic=enable_algebraic,
                            enable_branch_prune=enable_branch_prune)
            stmts = [grw.stmt(s) for s in stmts]
            hits[0] += grw.hits
        stmts = _optimize_body(stmts, module_names, report=report,
                               enable_copy_prop=enable_copy_prop,
                               enable_cse=enable_cse, enable_licm=enable_licm,
                               enable_branch_prune=enable_branch_prune,
                               enable_algebraic=enable_algebraic,
                               max_rounds=max_rounds, total_hits=hits)
        live = _read_counts(stmts) if not has_foreign else {'': 1}
        for fn in out:
            if isinstance(fn, FunctionDecl):
                for k, c in _read_counts(fn.body).items():
                    live[k] = live.get(k, 0) + c
        kept_stmts = []
        for s in stmts:
            if (isinstance(s, (VarDecl, ConstDecl))
                    and s.name in global_subs
                    and live.get(s.name, 0) == 0):
                hits[0] += 1
                if report is not None:
                    report.append({"pass": "dead-global", "line": getattr(s, 'line', 0),
                                   "detail": f"removed dead global `{s.name}`"})
                continue
            kept_stmts.append(s)
        stmts = kept_stmts
        rebuilt: List[Node] = []
        pending = list(stmts)
        taken = set(idx)
        for i, s in enumerate(out):
            if i not in taken:
                rebuilt.append(s)
            elif pending:
                rebuilt.append(pending.pop(0))
        rebuilt.extend(pending)
        out = rebuilt

    return Program(out)
