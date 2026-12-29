# ============================================================
#  Cryo — one name per variable
# ============================================================
"""A variable of an inner block and the one it hides are two variables.

node, go, c, c++ and c# write blocks as blocks and get this from the language
they write. The pyro backend gives a FUNCTION one slot per name, and Python has
no block scope at all, so there

    int x = 1;
    if (true) { int x = 2; }
    print(x);

printed 2 instead of 1, and a function whose inner block declared a name of the
module's could no longer read the module's. The optimizer reasons by name too,
for every backend: `return x` after such a block returned the constant 2.

`separate()` gives the variable that hides another a name of its own. The
optimizer calls it, and so do those two backends, which may run without it.

What is NOT renamed, so that generated code still reads like its source: a name
that hides nothing. Two blocks side by side may share one.
"""
from dataclasses import fields

from ast_nodes import (
    Node, Program, VarDecl, ConstDecl, FunctionDecl, ForEach, For, TryCatch, Lambda,
    MatchCase, ImplDecl, Identifier, Assignment, CompoundAssignment, Increment,
    CallExpr, ForeignBlock,
)


def _walk(node):
    """Every node under `node`, itself included."""
    todo = [node]
    while todo:
        n = todo.pop()
        if isinstance(n, (list, tuple)):
            todo.extend(n)
        elif isinstance(n, Node):
            yield n
            todo.extend(getattr(n, f.name) for f in fields(n))


def _names(program):
    """Every name in the program, for a new one to differ from."""
    out = set()
    for n in _walk(program):
        for attr in ('name', 'var_name', 'catch_name', 'callee'):
            v = getattr(n, attr, None)
            if isinstance(v, str):
                out.add(v)
        for p in getattr(n, 'params', None) or []:
            out.add(p[1])
        if isinstance(n, MatchCase):
            out.update(n.pattern_vars)
    return out


class _Separator:
    def __init__(self, program):
        self.taken = _names(program)
        self.module = {s.name for s in program.statements if isinstance(s, (VarDecl, ConstDecl))}
        self.read = set()       # module names this function has used so far

    def fresh(self, name):
        k = 2
        while f'{name}__{k}' in self.taken:
            k += 1
        self.taken.add(f'{name}__{k}')
        return f'{name}__{k}'

    def declare(self, name, env, outer):
        """`name` is declared: what it is called from now on, in `env`.

        `outer`: straight in a function's body, where it hides the module's
        name to the end of the function — which is what both backends do by
        themselves, unless the module's was used first."""
        hides = name in env or (name in self.module and (not outer or name in self.read))
        env[name] = self.fresh(name) if hides else name
        return env[name]

    def body(self, stmts, env, outer=False):
        """A list of statements with a scope of its own."""
        env = dict(env)
        for s in stmts or []:
            self.visit(s, env, outer)

    def function(self, params, body, env):
        env = dict(env)
        for _t, pn in params:
            env[pn] = pn
        self.body(body, env, outer=True)

    def visit(self, n, env, outer=False):
        if isinstance(n, (list, tuple)):
            for x in n:
                self.visit(x, env)
            return
        if not isinstance(n, Node):
            return
        if isinstance(n, FunctionDecl):
            if any(isinstance(x, ForeignBlock) for x in _walk(n.body)):
                return              # code in another language, which uses these names
            read, self.read = self.read, set()
            self.function(n.params, n.body, {})
            self.read = read
        elif isinstance(n, ImplDecl):
            self.visit(n.methods, {})
        elif isinstance(n, (VarDecl, ConstDecl)):
            self.visit(n.value, env)            # which does not see it yet
            n.name = self.declare(n.name, env, outer)
        elif isinstance(n, Lambda):
            env = dict(env)
            n.params = [(t, self.declare(p, env, False)) for t, p in n.params]
            self.body(n.body, env)
        elif isinstance(n, For):
            env = dict(env)
            self.visit(n.init, env)
            self.visit(n.condition, env)
            self.visit(n.update, env)
            self.body(n.body, env)
        elif isinstance(n, ForEach):
            self.visit(n.iterable, env)
            env = dict(env)
            n.var_name = self.declare(n.var_name, env, False)
            self.body(n.body, env)
        elif isinstance(n, TryCatch):
            self.body(n.try_body, env)
            inner = dict(env)
            if n.catch_name:
                n.catch_name = self.declare(n.catch_name, inner, False)
            self.body(n.catch_body, inner)
            self.body(n.finally_body, env)
        elif isinstance(n, MatchCase):
            env = dict(env)
            n.pattern_vars = [v if v == '_' else self.declare(v, env, False) for v in n.pattern_vars]
            self.visit(n.guard, env)
            self.body(n.body, env)
        else:
            attr = ('name' if isinstance(n, (Identifier, Assignment, CompoundAssignment, Increment))
                    else 'callee' if isinstance(n, CallExpr) else None)
            if attr:
                name = getattr(n, attr)
                if name in env:
                    setattr(n, attr, env[name])
                elif name in self.module:
                    self.read.add(name)
            for f in fields(n):
                v = getattr(n, f.name)
                if isinstance(v, list) and f.name in ('body', 'then_body', 'else_body', 'default_body'):
                    self.body(v, env)
                else:
                    self.visit(v, env)


def separate(program: Program) -> Program:
    """Rename, in place, each variable that hides another."""
    s = _Separator(program)
    if any(isinstance(x, ForeignBlock) for st in program.statements
           if not isinstance(st, FunctionDecl) for x in _walk(st)):
        s.module = set()
        for st in program.statements:
            if isinstance(st, (FunctionDecl, ImplDecl)):
                s.visit(st, {})
        return program
    env = {}
    for st in program.statements:
        if isinstance(st, (VarDecl, ConstDecl)):
            s.visit(st.value, env)              # the module's own keep their names
        else:
            s.visit(st, env)
    return program
