# ============================================================
#  Cryo — Preliminary semantic analysis
#
#  Runs after parse + module resolution and BEFORE code generation,
#  catching errors early and with line, instead of letting them
#  leak late (and differently) in each backend.
#
#  Checks (backend independent):
#   - use of undeclared variable;
#   - call to unknown function (neither builtin nor declared);
#   - incompatible number of arguments in user function;
#   - `break`/`continue` outside of loop;
#   - duplicate top-level declaration (function/struct/enum).
#
#  Conservative by principle: only flags what is unequivocal, to
#  never reject a valid program.
# ============================================================
from typing import Dict, List, Set, Tuple

import typecheck
import diagnostics as _dx          # 11.24 — suggestions and carets
from ast_nodes import (
    Program, Node, FunctionDecl, StructDecl, ImplDecl, EnumMember, EnumDecl, ConstDecl, SkillDecl,
    VarDecl, Assignment, IndexAssignment, FieldAssignment, CompoundAssignment, Increment,
    PermissionsDecl, NamedArg, TypeAliasDecl,
    Return, If, While, For, DoWhile, ForEach, Switch, TryCatch, Break,
    Continue, Assert, SafetyBlock, Block, ForeignBlock, Import, ModuleImport, Library,
    BinaryExpr, TernaryExpr, CastExpr, UnwrapExpr, TryExpr, SpawnExpr, AwaitExpr,
    MapLiteral, UnaryExpr, CallExpr, CallValueExpr, MethodCallExpr, FieldAccess, IndexAccess,
    ArrayLiteral, StructInit, Identifier, Literal, Lambda, MatchCase, MatchStatement,
)


class SemanticError(Exception):
    pass


# known builtins (superset of all backends; rejection
# by specific backend still happens in codegen)
BUILTINS: Set[str] = {
    'print', 'input', 'input_int', 'input_num', 'len', 'assert',
    'to_string', 'to_int', 'to_number', 'throw',
    'sqrt', 'pow', 'abs', 'min', 'max', 'floor', 'ceil', 'round',
    'clamp', 'sign', 'gcd', 'hypot',
    'has', 'keys', 'remove', 'sort', 'reverse', 'slice', 'index_of',
    'concat', 'count', 'sum',
    'upper', 'lower', 'trim', 'contains', 'find', 'find_first', 'replace', 'substr',
    'split', 'join', 'starts_with', 'ends_with', 'repeat',
    'pad_start', 'pad_end',
    'now_ms', 'monotonic_ms', 'random', 'random_int', 'seed',
    'http_listen', 'http_accept', 'http_respond',
    'file_exists', 'is_dir', 'list_dir', 'make_dir', 'delete_file', 'file_size', 'write_file', 'env', 'exec',
    'write_file_atomic',
    'llm_stream', 'llm_next', 'llm_token', 'llm_close',   # 11.17 streaming
    'llm_call', 'llm_try',                                # 11.19 outcomes
    'agent_call', 'agent_try',                            # 11.20 agent
    'url_decode', 'url_encode',
    'asset', 'asset_names',
    'sha256', 'hmac_sha256', 'random_token', 'append_file',   # Phase 16 / B2-B3
    'typeof',                                                 # Phase 16 / B5
    'byte_len',                                               # ISSUES/30 (UTF-8 byte length)
    'read_bytes', 'self_exe', 'run_pyro',                     # Phase 17 (native self-hosted CLI)
    'pyro_run_capture', 'pyro_call', 'polyglot_exec',         # Phase 18 (AI .pyro & polyglot bridge)
    # Phase 19: true OS multi-threading, channels, mutexes & lock-free atomics
    'cpu_count', 'thread_spawn', 'thread_join',
    'chan_new', 'chan_send', 'chan_recv', 'chan_try_recv', 'chan_close',
    'mutex_new', 'mutex_lock', 'mutex_unlock',
    'atomic_new', 'atomic_load', 'atomic_store', 'atomic_add', 'atomic_cas',
    'sin', 'cos', 'tan', 'atan2', 'exp', 'log', 'monotonic_us',
    'fbuf_new', 'fbuf_get', 'fbuf_set', 'fbuf_len', 'fbuf_free',
    'surf_new', 'surf_clear', 'surf_set', 'surf_get', 'surf_rect',
    'surf_line', 'surf_circle', 'surf_tri', 'surf_blit', 'surf_save_bmp', 'surf_free',
    'sha512', 'pbkdf2_sha256', 'aes_gcm_encrypt', 'aes_gcm_decrypt',
    'base64url_encode', 'base64url_decode',
    'db_open', 'db_exec', 'db_query', 'db_close',             # SQLite
    'digest_b64', 'pfx_info', 'pfx_sign', 'http_request', 'http_start', 'http_poll',     # client certificates
    'json_encode', 'json_decode',
    'http_get', 'http_post', 'sleep', 'write_bytes', 'read_file', 'args', 'http_serve',
    'fields_of', 'members_of', 'name_of', 'parse_enum',       # compile-time reflection
    'schema_of', 'llm', 'tools', 'tools_json', 'tool_get', 'agent',
    'skills', 'skill_get', 'skill_has', 'skills_json',
    'pyro_exec', 'pyro_env', 'pyro_args', 'pyro_time', 'pyro_read',
    'pyro_write', 'pyro_write_file', 'pyro_open', 'pyro_exit',
}


class _Scope:
    def __init__(self):
        self.stack: List[Set[str]] = [set()]
        # 11.34 — the DECLARED type of each name, when it has one. Not a type
        # checker: just enough to answer "is this thing an enum" at the one
        # place that has to refuse. Kept parallel to `stack` so it pushes and
        # pops with it.
        self.types: List[Dict[str, str]] = [{}]

    def push(self):
        self.stack.append(set()); self.types.append({})

    def pop(self):
        self.stack.pop(); self.types.pop()

    def declare(self, name: str, var_type: str = None):
        self.stack[-1].add(name)
        if var_type:
            self.types[-1][name] = var_type

    def type_of(self, name: str):
        for layer in reversed(self.types):
            if name in layer:
                return layer[name]
        return None
    def has(self, name: str) -> bool:
        return any(name in s for s in self.stack)

    def visible(self) -> Set[str]:
        """Every name in scope — the candidate pool for a suggestion."""
        out: Set[str] = set()
        for layer in self.stack:
            out |= layer
        return out


# Roadmap 11.12 — which permission each gated builtin requires. Mirrors the
# runtime gates in pyro_runtime.c / main.go; a builtin missing from here would
# be checked at runtime but not at compile time, which is the wrong way round.
GATED_BUILTINS = {
    'read_file': 'read', 'read_bytes': 'read', 'run_pyro': 'read',
    'pyro_run_capture': 'read', 'pyro_call': 'read',
    'write_bytes': 'write', 'write_file': 'write',
    'append_file': 'write',
    'write_file_atomic': 'write', 'make_dir': 'write', 'delete_file': 'write',
    'surf_save_bmp': 'write',
    'http_get': 'net', 'http_post': 'net', 'http_request': 'net', 'http_start': 'net',
    'db_open': 'write', 'pfx_info': 'read', 'pfx_sign': 'read',
    'http_serve': 'net', 'http_listen': 'net',
    'exec': 'exec', 'polyglot_exec': 'exec',
    'env': 'env',
}


class _Checker:
    def __init__(self, program: Program, source: str = None, path: str = None):
        self.program = program
        # 11.24 — the source text, so an error can be shown against the line it
        # is about instead of merely numbered. Optional: the checker still
        # works when handed only an AST.
        self.source = source
        self.path = path
        self.errors: List[str] = []
        self.fn_arity: Dict[str, int] = {}
        self.enum_members: Set[str] = set()     # 'Nivel_ALTO'
        self.enum_defs: Dict[str, EnumDecl] = {}
        self.struct_defs: Dict[str, StructDecl] = {}
        self.member_to_enum: Dict[str, str] = {}
        self.global_consts: Set[str] = set()
        # Roadmap 11.1 — top-level `var` declarations are MODULE STATE:
        # visible (and assignable) inside every function, not locals of
        # main. A function-local of the same name still shadows them.
        self.global_vars: Set[str] = set()
        self.global_var_types: Dict[str, str] = {}
        self.fn_ret_types: Dict[str, str] = {}
        # 11.12 — None until a `permissions` block is seen; opt-in
        self.declared_perms = None
        self.type_names: Set[str] = set()        # struct/enum/schema (usable in schema_of etc.)
        self.loop_depth = 0
        # The module the declaration being checked came from; None = the entry.
        self.file: str = None

    def err(self, line: int, msg: str, needle: str = None, note: str = ''):
        # 11.24 — `needle` is the text to underline on that line, and `note`
        # the suggestion. Both are optional so the dozens of existing call
        # sites keep working unchanged.
        self.errors.append((int(line or 0), msg, needle, note, self.file))

    # ── top-level declaration collection ───────────────────────
    def collect(self):
        seen: Dict[str, str] = {}   # name -> declaration type
        for n in self.program.statements:
            name = kind = None
            if isinstance(n, FunctionDecl):
                name, kind = n.name, 'function'
                self.fn_arity[n.name] = len(n.params)
                if n.return_type:
                    self.fn_ret_types[n.name] = n.return_type
            elif isinstance(n, StructDecl):
                name, kind = n.name, 'struct'
                self.type_names.add(n.name)
                self.struct_defs[n.name] = n
            elif isinstance(n, EnumDecl):
                name, kind = n.name, 'enum'
                self.type_names.add(n.name)
                self.enum_defs[n.name] = n
                for m in n.members:
                    self.enum_members.add(f"{n.name}_{m.name}")
                    self.enum_members.add(m.name)
                    self.member_to_enum[m.name] = n.name
                    self.member_to_enum[f"{n.name}_{m.name}"] = n.name
                    if m.fields:
                        self.fn_arity[m.name] = len(m.fields)
                        self.fn_arity[f"{n.name}_{m.name}"] = len(m.fields)
            elif isinstance(n, TypeAliasDecl):
                name, kind = n.name, 'type alias'
                self.type_names.add(n.name)
            elif isinstance(n, ConstDecl):
                self.global_consts.add(n.name)
                if getattr(n, 'var_type', None):
                    self.global_var_types[n.name] = n.var_type
            elif isinstance(n, VarDecl):
                self.global_vars.add(n.name)
                if getattr(n, 'var_type', None):
                    self.global_var_types[n.name] = n.var_type
            elif isinstance(n, PermissionsDecl):
                if self.declared_perms is None:
                    self.declared_perms = {}
                for k, vals in n.grants.items():
                    self.declared_perms.setdefault(k, []).extend(vals)
            if name is not None:
                if name in seen:
                    self.err(getattr(n, 'line', 0),
                             f"[Semantic Error] duplicate declaration '{name}' "
                             f"({seen[name]} and {kind})")
                seen[name] = kind

    # ── scanning ───────────────────────────────────────────
    def analyze(self):
        """Traverses the program and fills self.errors with (line, msg)."""
        self.collect()
        scope = _Scope()
        for n in self.program.statements:
            self.file = getattr(n, 'src_file', None)
            if isinstance(n, FunctionDecl):
                self.check_function(n)
            elif isinstance(n, StructDecl):
                for f in n.fields:
                    self.check_expr(f.default, _Scope())
            elif isinstance(n, ImplDecl):
                for m in n.methods:
                    m_scope = _Scope()
                    m_scope.declare('this', n.target_type)
                    for pt, pn in m.params:
                        m_scope.declare(pn, pt)
                    self.check_block(m.body, m_scope)
            else:
                self.check_stmt(n, scope)
        # Types only once every name resolves: an undeclared name is one
        # mistake, not that plus everything its missing type would confuse.
        if not self.errors:
            self.errors.extend(typecheck.analyze(self.program))
        return self.errors

    def run(self):
        self.analyze()
        if not self.errors:
            return
        # Every problem the pass found, each shown against its own line.
        # Reporting one at a time costs a recompile per mistake.
        n = len(self.errors)
        head = f"semantic analysis found {n} problem{'s' if n != 1 else ''}:"
        raise SemanticError(
            head + "\n\n" + _dx.render_all(self.source, self.errors, self.path))

    def check_function(self, fn: FunctionDecl):
        scope = _Scope()
        for pt, pn in fn.params:
            scope.declare(pn, pt)
        self.check_block(fn.body, scope)

    def check_block(self, body: List[Node], scope: _Scope):
        scope.push()
        for s in body:
            self.check_stmt(s, scope)
        scope.pop()

    def check_stmt(self, n: Node, scope: _Scope):
        if isinstance(n, (VarDecl, ConstDecl)):
            if n.value is not None:
                self.check_expr(n.value, scope)
            scope.declare(n.name, getattr(n, 'var_type', None))
        elif isinstance(n, Assignment):
            if not self._known_var(n.name, scope):
                self.err(0, f"[Semantic Error] assignment to undeclared variable '{n.name}'")
            self.check_expr(n.value, scope)
        elif isinstance(n, CompoundAssignment):
            if not self._known_var(n.name, scope):
                self.err(0, f"[Semantic Error] assignment to undeclared variable '{n.name}'")
            self.check_expr(n.value, scope)
        elif isinstance(n, Increment):
            if not self._known_var(n.name, scope):
                self.err(0, f"'{n.op}' in undeclared variable '{n.name}'")
        elif isinstance(n, IndexAssignment):
            if self._is_string_expr(n.obj, scope):
                ln = getattr(n, 'line', 0) or getattr(n.obj, 'line', 0)
                self.err(ln, "[Semantic Error] strings are immutable; cannot assign through an index")
            self.check_expr(n.obj, scope)
            self.check_expr(n.index, scope)
            self.check_expr(n.value, scope)
        elif isinstance(n, FieldAssignment):
            self._check_field_assignment(n, scope)
        elif isinstance(n, Return):
            if n.value is not None:
                self.check_expr(n.value, scope)
        elif isinstance(n, If):
            self.check_expr(n.condition, scope)
            self.check_block(n.then_body, scope)
            if n.else_body:
                self.check_block(n.else_body, scope)
        elif isinstance(n, While):
            self.check_expr(n.condition, scope)
            self.loop_depth += 1
            self.check_block(n.body, scope)
            self.loop_depth -= 1
        elif isinstance(n, DoWhile):
            self.loop_depth += 1
            self.check_block(n.body, scope)
            self.loop_depth -= 1
            self.check_expr(n.condition, scope)
        elif isinstance(n, For):
            scope.push()
            if n.init is not None:
                self.check_stmt(n.init, scope)
            if n.condition is not None:
                self.check_expr(n.condition, scope)
            if n.update is not None:
                self.check_stmt(n.update, scope)
            self.loop_depth += 1
            self.check_block(n.body, scope)
            self.loop_depth -= 1
            scope.pop()
        elif isinstance(n, ForEach):
            self.check_expr(n.iterable, scope)
            scope.push()
            scope.declare(n.var_name, getattr(n, 'var_type', None))
            self.loop_depth += 1
            self.check_block(n.body, scope)
            self.loop_depth -= 1
            scope.pop()
        elif isinstance(n, Switch):
            self.check_expr(n.subject, scope)
            self.loop_depth += 1   # break inside switch is valid
            for case in n.cases:
                for v in case.values:
                    self.check_expr(v, scope)
                self.check_block(case.body, scope)
            if n.default_body:
                self.check_block(n.default_body, scope)
            self.loop_depth -= 1
        elif isinstance(n, MatchStatement):
            self.check_expr(n.subject, scope)
            
            # Find thand enum being matched (if any)
            enum_name = None
            for case in n.cases:
                if case.pattern_name != '_':
                    enum_name = self.member_to_enum.get(case.pattern_name)
                    if enum_name:
                        break
            
            matched_variants = set()
            has_wildcard = False
            
            for case in n.cases:
                if case.pattern_name == '_':
                    has_wildcard = True
                    scope.push()
                    self.check_block(case.body, scope)
                    scope.pop()
                    continue
                
                # Check if it's a valid enum member
                if case.pattern_name not in self.member_to_enum:
                    self.err(case.line, f"pattern '{case.pattern_name}' is not a known enum member")
                    continue
                
                matched_variants.add(case.pattern_name)
                
                # Retrieve thand enum member definition to check fields
                enum_def = self.enum_defs.get(self.member_to_enum[case.pattern_name])
                member_def = None
                if enum_def:
                    for m in enum_def.members:
                        if m.name == case.pattern_name or f"{enum_def.name}_{m.name}" == case.pattern_name:
                            member_def = m
                            break
                
                if member_def:
                    expected_len = len(member_def.fields)
                    actual_len = len(case.pattern_vars)
                    if expected_len != actual_len:
                        self.err(case.line, f"pattern '{case.pattern_name}' expects {expected_len} variables, got {actual_len}")
                    
                    scope.push()
                    for i, var_name in enumerate(case.pattern_vars):
                        if i < len(member_def.fields):
                            scope.declare(var_name)
                    self.check_block(case.body, scope)
                    scope.pop()
                else:
                    scope.push()
                    self.check_block(case.body, scope)
                    scope.pop()
            
            # Exhaustiveness check
            if enum_name and not has_wildcard:
                enum_def = self.enum_defs.get(enum_name)
                if enum_def:
                    all_variants = {m.name for m in enum_def.members}
                    matched_short_names = set()
                    prefix = enum_name + '_'
                    for v in matched_variants:
                        # `R_Ok` is `Ok`. Cutting at the last `_` instead made
                        # a variant named `Nao_Achou` impossible to match.
                        matched_short_names.add(
                            v[len(prefix):] if v not in all_variants and v.startswith(prefix) else v)
                    missing = all_variants - matched_short_names
                    if missing:
                        self.err(n.line, f"[Semantic Error] non-exhaustive match for enum '{enum_name}'. Missing variants: {', '.join(missing)}")
        elif isinstance(n, TryCatch):
            self.check_block(n.try_body, scope)
            scope.push()
            if n.catch_name:
                scope.declare(n.catch_name)
            if n.catch_body:
                self.check_block(n.catch_body, scope)
            scope.pop()
            if n.finally_body:
                self.check_block(n.finally_body, scope)
        elif isinstance(n, Break):
            if self.loop_depth == 0:
                self.err(0, "'break' outside loop/switch")
        elif isinstance(n, Continue):
            if self.loop_depth == 0:
                self.err(0, "'continue' outside loop")
        elif isinstance(n, Assert):
            self.check_expr(n.condition, scope)
            if n.message is not None:
                self.check_expr(n.message, scope)
        elif isinstance(n, SafetyBlock):
            self.check_block(n.body, scope)
        elif isinstance(n, Block):
            self.check_block(n.body, scope)
        elif isinstance(n, (CallExpr, MethodCallExpr)):
            self.check_expr(n, scope)
        # Import/Library/ForeignBlock/nested decls: no checking here

    def check_permission(self, callee: str, line: int):
        """11.12 — a gated builtin may only be called if its permission was
        declared. Only when the program HAS a permissions block: without one
        nothing changes, so this is opt-in rather than a breaking rule."""
        if self.declared_perms is None:
            return
        need = GATED_BUILTINS.get(callee)
        if need is None:
            return
        if need not in self.declared_perms:
            self.err(line,
                     f"[Semantic Error] '{callee}()' needs the '{need}' "
                     f"permission, which this program does not declare — add "
                     f"it to the permissions block, e.g. "
                     f"permissions {{ {need} = \"...\"; }}")

    def _var_candidates(self, scope: _Scope):
        """Exactly what _known_var accepts — so a suggestion always names
        something the reader can actually write here."""
        return (list(scope.visible()) + list(self.global_consts)
                + list(self.global_vars) + list(self.enum_members)
                + list(self.type_names) + list(self.fn_arity))

    def _known_var(self, name: str, scope: _Scope) -> bool:
        return (scope.has(name) or name in self.global_consts
                or name in self.global_vars
                or name in self.enum_members or name in self.type_names
                or name in self.fn_arity)   # function name = 1st class value

    def _expr_type_of(self, n: Node, scope: _Scope):
        if isinstance(n, Identifier):
            return scope.type_of(n.name) or self.global_var_types.get(n.name)
        if isinstance(n, FieldAccess):
            ot = self._expr_type_of(n.obj, scope)
            if ot:
                base = ot[:-1] if ot.endswith('?') else ot
                sd = self.struct_defs.get(base)
                if sd:
                    for f in sd.fields:
                        if f.name == n.field:
                            return f.field_type
        if isinstance(n, IndexAccess):
            ot = self._expr_type_of(n.obj, scope)
            if ot and ot.endswith('[]'):
                return ot[:-2]
        if isinstance(n, CallExpr):
            return self.fn_ret_types.get(n.callee)
        if isinstance(n, StructInit):
            return n.struct_name
        if isinstance(n, CastExpr):
            return n.target_type
        if isinstance(n, Literal):
            return 'number' if n.kind == 'float' else n.kind
        return None

    def _check_field_assignment(self, n: FieldAssignment, scope: _Scope):
        ln = getattr(n, 'line', 0) or getattr(n.obj, 'line', 0)
        self.check_expr(n.obj, scope)
        self.check_expr(n.value, scope)
        if not isinstance(n.obj, (Identifier, FieldAccess, IndexAccess)):
            self.err(ln,
                     f"[Semantic Error] cannot assign to field '{n.field}' of a temporary expression")
            return
        ot = self._expr_type_of(n.obj, scope)
        if ot is None:
            return
        base = ot[:-1] if ot.endswith('?') else ot
        if base == 'any':
            return
        sd = self.struct_defs.get(base)
        if sd is None:
            needle = n.obj.name if isinstance(n.obj, Identifier) else n.field
            self.err(ln,
                     f"[Semantic Error] cannot assign to field '{n.field}' on non-struct type '{ot}'",
                     needle=needle)
            return
        fnames = [f.name for f in sd.fields]
        if n.field not in fnames:
            self.err(ln,
                     f"[Semantic Error] struct '{base}' has no field '{n.field}'",
                     needle=n.field,
                     note=_dx.hint(n.field, fnames))

    def _is_string_expr(self, n: Node, scope: _Scope) -> bool:
        if isinstance(n, Identifier):
            t = scope.type_of(n.name) or self.global_var_types.get(n.name)
            return t == 'string'
        if isinstance(n, Literal):
            return n.kind == 'string'
        if isinstance(n, CallExpr):
            if n.callee in ('substr', 'trim', 'upper', 'lower', 'to_string', 'replace',
                            'reverse_str', 'capitalize', 'title_case', 'common_prefix',
                            'char_at', 'char_slice', 'pad_start', 'pad_end', 'repeat', 'input'):
                return True
            ret = self.fn_ret_types.get(n.callee)
            return ret == 'string'
        return False

    def _data_enum_of(self, n: Node, scope: _Scope):
        """The enum name, if `n` is a value of a data-carrying enum.

        Only two shapes are recognised, and deliberately so: a variable with a
        declared enum type, and a direct call to a variant constructor. This is
        not a type checker and must not pretend to be one — guessing wrong here
        would reject a correct program, which is far worse than missing a case.
        """
        if isinstance(n, Identifier):
            t = scope.type_of(n.name)
            # Data-carrying only. A payload-less enum compiles to an integer
            # constant on every backend, so `??` on one is merely pointless
            # rather than broken — and refusing it would reject code that
            # works today for no gain.
            if t and t in self.enum_defs and any(
                    m.fields for m in self.enum_defs[t].members):
                return t
            return None
        if isinstance(n, CallExpr):
            enum = self.member_to_enum.get(n.callee)
            if enum and any(m.fields for m in self.enum_defs[enum].members):
                return enum
        return None

    def _check_coalesce(self, n: BinaryExpr, scope: _Scope):
        """`a ?? b` where `a` is a data-carrying enum: refuse it (11.34).

        `??` answers "is this null". An `Err("no")` is not null, so the
        operator did the only thing it could and returned the value itself —
        which on pyro and node meant printing the tagged map,
        `{tag: Err, val0: no}`, leaking the representation into user output;
        on go it did not compile at all.

        It is tempting to make `r ?? 9` mean "the Ok payload, else 9". The
        compiler cannot: `Result`, `Ok` and `Err` are ordinary user
        declarations here — the language has no built-in Result and the parser
        deliberately avoids those names (see _llm_outcome_enum) — so nothing
        marks which variant is the successful one. Picking the first variant,
        or the one called `Ok`, would be inventing a convention the language
        does not otherwise have, and it would silently do the wrong thing for
        an enum that happens to list its failure case first.

        So this refuses, and names the construct that does work. `match` knows
        which variant it has because the program says so.
        """
        enum = self._data_enum_of(n.left, scope)
        if not enum:
            return
        line = getattr(n, 'line', 0) or getattr(n.left, 'line', 0)
        self.err(line,
                 f"[Semantic Error] '??' cannot be used on '{enum}', which is an "
                 f"enum with data. '??' asks whether a value is null, and an "
                 f"enum value never is — so it would just hand back the value "
                 f"itself. Use `match` to say what each variant means:\n"
                 f"    match (value) {{\n"
                 f"        Ok(v)  => …\n"
                 f"        Err(e) => …\n"
                 f"    }}")

    def check_expr(self, n: Node, scope: _Scope):
        if n is None:
            return
        if isinstance(n, Identifier):
            if not self._known_var(n.name, scope):
                # 11.24 — the pool is what is actually reachable here: names
                # in scope, module state, constants and enum members. A
                # suggestion drawn from anything wider would point at
                # something the reader still could not use.
                self.err(n.line,
                         f"[Semantic Error] undeclared variable '{n.name}'",
                         needle=n.name,
                         note=_dx.hint(n.name, self._var_candidates(scope)))
        elif isinstance(n, CallExpr):
            self.check_permission(n.callee, n.line)   # 11.12
            if n.callee in BUILTINS or scope.has(n.callee):
                pass   # builtin or indirect call via function type variable
            elif n.callee not in self.fn_arity:
                self.err(n.line,
                         f"[Semantic Error] unknown function '{n.callee}'",
                         needle=n.callee,
                         note=_dx.hint(n.callee,
                                       list(self.fn_arity) + sorted(BUILTINS)))
            elif (len(n.args) != self.fn_arity[n.callee]
                  # by name, a gap may be a default: typecheck.resolve decides
                  and not any(isinstance(a, NamedArg) for a in n.args)):
                self.err(n.line,
                         f"[Semantic Error] function '{n.callee}' expects "
                         f"{self.fn_arity[n.callee]} argument(s), "
                         f"got {len(n.args)}")
            for a in n.args:
                self.check_expr(a, scope)
        elif isinstance(n, Lambda):
            scope.push()
            for _pt, pn in n.params:
                scope.declare(pn)
            self.check_block(n.body, scope)
            scope.pop()
        elif isinstance(n, CallValueExpr):
            # `f(a)(b)`: the callee is an expression, so just walk both sides
            self.check_expr(n.callee, scope)
            for a in n.args:
                self.check_expr(a, scope)
        elif isinstance(n, MethodCallExpr):
            self.check_expr(n.obj, scope)
            for a in n.args:
                self.check_expr(a, scope)
        elif isinstance(n, BinaryExpr):
            if n.op == '??':
                self._check_coalesce(n, scope)
            self.check_expr(n.left, scope); self.check_expr(n.right, scope)
        elif isinstance(n, UnaryExpr):
            self.check_expr(n.operand, scope)
        elif isinstance(n, TernaryExpr):
            self.check_expr(n.condition, scope)
            self.check_expr(n.then_value, scope)
            self.check_expr(n.else_value, scope)
        elif isinstance(n, (CastExpr, UnwrapExpr, TryExpr, SpawnExpr, AwaitExpr)):
            self.check_expr(getattr(n, 'expr', None) or n.operand, scope)
        elif isinstance(n, FieldAccess):
            self.check_expr(n.obj, scope)   # we do not validate the field name
        elif isinstance(n, IndexAccess):
            self.check_expr(n.obj, scope); self.check_expr(n.index, scope)
        elif isinstance(n, ArrayLiteral):
            for e in n.elements:
                self.check_expr(e, scope)
        elif isinstance(n, MapLiteral):
            for k, v in n.pairs:
                self.check_expr(k, scope); self.check_expr(v, scope)
        elif isinstance(n, StructInit):
            self.check_expr(n.base, scope)
            for _f, v in n.fields:
                self.check_expr(v, scope)
        elif isinstance(n, NamedArg):
            self.check_expr(n.value, scope)
        # Literal and others: nothing to check


def check(program: Program, source: str = None, path: str = None) -> None:
    """Runs semantic analysis; raises SemanticError if there are problems.

    `source`/`path` are optional so every existing caller keeps working; when
    they are given, each error is rendered against the line it is about.
    """
    _Checker(program, source, path).run()
    typecheck.elaborate(program)


def detailed_findings(program: Program):
    """Structured (line, message, needle, note) findings without raising."""
    return _Checker(program).analyze()


def findings(program: Program):
    """(line, message) pairs without raising — used by the LSP.

    Errors carry an underline target and a hint since 11.24; this keeps the
    two-field shape the LSP expects, with the hint folded into the message so
    the suggestion still reaches the editor.
    """
    out = []
    for e in _Checker(program).analyze():
        line, msg = e[0], e[1]
        note = e[3] if len(e) > 3 else ''
        out.append((line, msg + (f" —{note}" if note else '')))
    return out
