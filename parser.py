# ============================================================
#  Cryo Compiler - Parser  (v0.2)
# ============================================================

import copy
import re
from typing import List, Optional, Tuple
from lexer import Token, TokenType, TYPE_TOKENS
from ast_nodes import (
    Node, Program,
    StructField, StructDecl, EnumMember, EnumDecl, SkillDecl,
    TraitMethodSig, TraitDecl, ImplDecl, TypeAliasDecl, NamedArg,
    FunctionDecl, VarDecl, ConstDecl, Assignment,
    CompoundAssignment, Increment,
    Return, If, While, For, DoWhile, ForEach, TryCatch, Block,
    Break, Continue, Switch, SwitchCase, Assert, SafetyBlock,
    Import, ModuleImport, Library, ForeignBlock,
    PermissionsDecl,
    Assignment, IndexAssignment, FieldAssignment,
    BinaryExpr, TernaryExpr, CastExpr, UnwrapExpr, TryExpr, UnaryExpr,
    SpawnExpr, AwaitExpr, CallExpr, CallValueExpr, MethodCallExpr,
    FieldAccess, IndexAccess, ArrayLiteral, MapLiteral, StructInit,
    Identifier, Literal, Lambda, MatchCase, MatchStatement,
)

COMPOUND_OPS = (
    TokenType.PLUS_ASSIGN, TokenType.MINUS_ASSIGN,
    TokenType.STAR_ASSIGN, TokenType.SLASH_ASSIGN,
    TokenType.PERCENT_ASSIGN, TokenType.AMP_ASSIGN,
    TokenType.PIPE_ASSIGN, TokenType.CARET_ASSIGN,
    TokenType.SHL_ASSIGN, TokenType.SHR_ASSIGN,
)

_BUILTIN_NAMES = {
    'print', 'len', 'has', 'keys', 'sort', 'reverse', 'slice', 'index_of',
    'map', 'filter', 'reduce', 'find', 'find_first', 'any', 'all',
    'clamp', 'sign', 'gcd', 'hypot', 'starts_with', 'ends_with', 'repeat',
    'pad_start', 'pad_end', 'concat', 'count', 'sum', 'enumerate', 'pairs',
    'now_ms', 'monotonic_ms', 'random', 'random_int', 'seed',
    'http_listen', 'http_accept', 'http_respond',
    'file_exists', 'is_dir', 'list_dir', 'make_dir', 'delete_file', 'file_size', 'write_file', 'env', 'exec',
    'write_file_atomic',
    'url_decode', 'url_encode',
    'asset', 'asset_names',
    'llm_stream', 'llm_next', 'llm_token', 'llm_close',   # 11.17 streaming
    'llm_call', 'llm_try',                                # 11.19 outcomes
    'or_else',                                            # 11.4 Result default
    'agent_call', 'agent_try',                            # 11.20 agent
    'input', 'json_encode', 'json_decode', 'http_get', 'http_post', 'sleep',
    'write_bytes', 'read_bytes', 'self_exe', 'run_pyro', 'pyro_run_capture', 'pyro_call', 'polyglot_exec',
    'cpu_count', 'thread_spawn', 'thread_join', 'chan_new', 'chan_send', 'chan_recv', 'chan_try_recv', 'chan_close',
    'mutex_new', 'mutex_lock', 'mutex_unlock', 'atomic_new', 'atomic_load', 'atomic_store', 'atomic_add', 'atomic_cas',
    'sin', 'cos', 'tan', 'atan2', 'exp', 'log', 'monotonic_us',
    'fbuf_new', 'fbuf_get', 'fbuf_set', 'fbuf_len', 'fbuf_free',
    'surf_new', 'surf_clear', 'surf_set', 'surf_get', 'surf_rect',
    'surf_line', 'surf_circle', 'surf_tri', 'surf_blit', 'surf_save_bmp', 'surf_free',
    'read_file', 'args', 'http_serve', 'to_string', 'to_int', 'to_number',
    'true', 'false', 'null'
}


def _extract_identifiers(node, found, calls=None):
    """The free names `node` reads, into `found`; the names it CALLS into `calls`.

    Used to work out what a comprehension captures. Written over the node's
    fields rather than class by class: the hand-written version knew nothing of
    a ternary, a cast or a lambda, so `[x > 0 ? a : b for x in xs]` reported
    `a` as undeclared, and it crashed on `x!`.
    """
    if isinstance(node, (list, tuple)):
        for x in node:
            _extract_identifiers(x, found, calls)
        return
    if not isinstance(node, Node):
        return
    if isinstance(node, Identifier):
        found.add(node.name)
        return
    if isinstance(node, CallExpr) and calls is not None:
        calls.add(node.callee)
    if isinstance(node, Lambda):
        inner, inner_calls = set(), set()
        _extract_identifiers(node.body, inner, inner_calls)
        bound = {pn for _pt, pn in node.params} | _declared_in(node.body)
        found |= inner - bound
        if calls is not None:
            calls |= inner_calls - bound
        return
    for f in node.__dataclass_fields__:
        _extract_identifiers(getattr(node, f), found, calls)


def _declared_in(node):
    """Names declared anywhere inside `node`."""
    if isinstance(node, (list, tuple)):
        return set().union(*map(_declared_in, node)) if node else set()
    if not isinstance(node, Node):
        return set()
    out = {node.name} if isinstance(node, (VarDecl, ConstDecl)) else set()
    if isinstance(node, ForEach):
        out.add(node.var_name)
    for f in node.__dataclass_fields__:
        out |= _declared_in(getattr(node, f))
    return out


class _DeferMarker(Node):
    """Internal parser-only marker lowered out before parse() returns."""
    def __init__(self, body, line=0):
        self.body = body
        self.line = line


class ParseError(Exception):
    pass


class ParseErrors(ParseError):
    """More than one syntax error from a single parse (roadmap 13.6).

    A ParseError so that every existing `except ParseError` keeps working — a
    caller that does not know about recovery still gets a syntax error, and the
    joined text is readable on its own. Callers that want them separately read
    `.errors`.
    """

    #: Appended when the cap fires. NOT one of `errors`: it is a notice about
    #: the list, not a mistake in the program, and counting it as one made a
    #: 12-mistake file report "found 11 problems" while listing 10 and a note.
    #: Callers render it from `truncated`.
    CAP_NOTICE = ("... stopping here; fix these and compile again to see "
                  "whether more remain")

    def __init__(self, errors, truncated=False):
        self.errors = list(errors)
        self.truncated = bool(truncated)
        n = len(self.errors)
        # "at least" when the cap cut the list off. The parser did find n, and
        # there may be more it never reached; a flat "found n" there would be
        # the same off-by-one in words rather than in arithmetic.
        head = ("the parser found at least %d problem%s:" % (n, '' if n == 1 else 's')
                if self.truncated
                else "the parser found %d problem%s:" % (n, '' if n == 1 else 's'))
        body = "\n  - ".join(e.replace('[Syntax Error] ', '')
                             for e in self.errors)
        super().__init__(head + "\n  - " + body
                         + ("\n  " + self.CAP_NOTICE if self.truncated else ""))


def _unesc_dollar(s: str) -> str:
    """Turn the 11.39 marker back into a plain '$'.

    Applied to LITERAL chunks only. An interpolated expression is re-lexed from
    its own source text, so it never sees the marker.
    """
    from lexer import ESC_DOLLAR
    return s.replace(ESC_DOLLAR, '$')


def _with_name(node, name, ref):
    """An expression where the variable `name` is written `ref`."""
    if isinstance(node, (list, tuple)):
        return type(node)(_with_name(x, name, ref) for x in node)
    if not isinstance(node, Node):
        return node
    if isinstance(node, Identifier) and node.name == name:
        return Identifier(ref.name, line=node.line)
    if isinstance(node, Lambda) and any(p[1] == name for p in node.params):
        return node
    out = copy.copy(node)
    for k, v in vars(node).items():
        setattr(out, k, _with_name(v, name, ref))
    if getattr(node, 'callee', None) == name:      # it holds a function
        out.callee = ref.name
    return out


# What the arms of `T x = match … { … }` fill. A message names the `x`.
_MATCH_VALUE = '__match_value_'

class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos    = 0
        self.synthetic_fns = []
        self.user_defined_fns = set()
        self._gen_id_count = 0
        # 13.6 — syntax errors collected during recovery, raised together at the
        # end of parse(). One list per Parser: a sub-parser (an interpolation
        # fragment, a synthetic helper) has its own and cannot leak into this
        # one. `_err_at` is the token position each was reported at, so a rule
        # that fails twice at the same place is recorded once.
        self._errors = []
        self._err_at = set()
        self._stopped = False
        self._truncated = False   # the cap fired; see ParseErrors.CAP_NOTICE
        # ISSUES/26 — the declared type of every name the parser has seen, used
        # ONLY to type a comprehension's lowering. This is not a type
        # environment and must not grow into one: it is flat, so a name
        # declared twice with two types is recorded as AMBIGUOUS and then
        # treated as unknown. Being flat is what makes it safe to be wrong
        # about scope — it never guesses, it declines.
        self._decl_types = {}
        self._ambiguous_decls = set()
        # fn_name -> (FunctionDecl, the VarDecl holding __res). A comprehension
        # helper is generated per use and called exactly once, so the
        # declaration it initialises can retype it afterwards.
        self._comp_helpers = {}
        # fn_name -> list[Optional[Node]] of default parameter values (Phase 17).
        self._fn_defaults = {}
        self._labels = []         # labels of the loops around the cursor
        self._angle_splits = []   # (pos, token) of each '>>' split in two

    def _gen_id(self):
        self._gen_id_count += 1
        return self._gen_id_count

    # ── ISSUES/26: just enough type knowledge to lower a comprehension ──
    #
    # A comprehension lowers to a synthetic function, and every part of that
    # function used to be typed `any`:
    #
    #   fn __list_comp_1(any xs) -> any[] { any[] __res = []; … }
    #
    # pyro and node are dynamically typed so `any` cost them nothing. The go
    # backend is not, and emitted Go that the Go compiler rejected — "cannot
    # use __list_comp_1(xs) (value of type []any) as []int64 value" and
    # "cannot range over xs (variable of interface type any)". The c and cpp
    # backends refused the construct outright because they have no `any` at
    # all. So a headline 10.3 feature worked on two backends out of six.
    #
    # THE FIX IS TO STOP SAYING `any` WHEN THE PROGRAM ALREADY SAID SOMETHING
    # BETTER. Three facts are available without inferring anything:
    #
    #   1. the loop variable's type, when the program declares it
    #      (`for int x in …`) or the iterable is a range (always int);
    #   2. the iterable's element type, when the iterable is a name with a
    #      declared array type or an array literal of one kind;
    #   3. the RESULT type, from the declaration being initialised —
    #      `int[] ys = [...]` states it outright.
    #
    # Everything else keeps `any`, exactly as today. That is the property that
    # makes this safe: where the knowledge runs out the lowering is unchanged,
    # so a backend that works today cannot start failing.
    def _note_decl(self, name, t):
        """Record a declared type, or mark the name ambiguous."""
        if not name or not t or t == 'any':
            return
        prev = self._decl_types.get(name)
        if prev is not None and prev != t:
            self._ambiguous_decls.add(name)
            return
        self._decl_types[name] = t

    def _declared_type(self, name):
        if name in self._ambiguous_decls:
            return None
        return self._decl_types.get(name)

    @staticmethod
    def _elem_of(t):
        """The element type of `T[]`, else None. Not for strings: a string
        index is a one-character string, which is a different question."""
        if t and t.endswith('[]'):
            base = t[:-2]
            return base or None
        return None

    def _static_type(self, node):
        """A type for `node` when it is readable off the syntax, else None.

        Deliberately shallow — a literal, a declared name, or a homogeneous
        literal container. No arithmetic, no calls, no fields. A wrong answer
        here would silently retype a lowering, so the rule is that anything
        less than certain returns None.
        """
        if isinstance(node, Identifier):
            return self._declared_type(node.name)
        if isinstance(node, Literal):
            return node.kind if node.kind in ('int', 'number', 'string',
                                              'bool') else None
        if isinstance(node, ArrayLiteral):
            kinds = {self._static_type(e) for e in node.elements}
            if len(kinds) == 1:
                only = kinds.pop()
                return f"{only}[]" if only else None
            return None
        return None

    def _register_comp_helper(self, fn_name, fn_decl, res_decl):
        self._comp_helpers[fn_name] = (fn_decl, res_decl)

    def _bind_iterable(self, iterable, is_range):
        """Bind a non-name iterable to a typed local, and iterate THAT.

        `[x * 2 for x in [1, 2, 3, 4]]` iterated the array literal in place,
        and three backends could not do it:

          go   emitted `range []any{1,2,3,4}`, so the loop variable was `any`
               whatever the AST said, and arithmetic on it did not compile;
          c    has no inline array literal as an expression at all — _expr
               returns the placeholder comment `/* inline-array */`, which
               reached gcc as `expected expression before ')'`;
          cpp  emitted `for (… : *(cryo::arr<…>(…)))`, dereferencing a
               temporary shared_ptr. C++ extends the lifetime of the
               temporary bound to the range, not of one further inside the
               expression, so the vector was freed before the first
               iteration — garbage in the output, not a build failure.

        Rebinding first is the same move `_desugar_for_vars` already makes for
        `enumerate`, and for the same stated reason: a value that is only an
        expression cannot carry a type the backends can use.

        Only when the type is READABLE. Without a type the temp would be
        `any`, which buys nothing and would turn today's clean refusal on
        c and cpp into the `any` they cannot represent.
        """
        if is_range or isinstance(iterable, Identifier):
            return [], iterable
        t = self._static_type(iterable)
        if not t:
            return [], iterable
        name = f"__it_{self._gen_id()}"
        return [VarDecl(t, name, iterable)], Identifier(name)

    def _typed_loop_vars(self, vars_list, iterable, is_range):
        """Fill in an undeclared single loop variable's type where it is known.

        Only the ONE-VARIABLE form. The two-variable forms are
        `enumerate(...)` and `pairs(...)`, and _desugar_for_vars already
        assigns their types from the collection it is handed; second-guessing
        it here would be a second opinion where one is already right.
        """
        if len(vars_list) != 1:
            return vars_list
        vtype, vname = vars_list[0]
        if vtype != 'any':
            return vars_list                 # the program said so
        if is_range:
            return [('int', vname)]          # a range is always int
        elem = self._elem_of(self._static_type(iterable))
        return [(elem, vname)] if elem else vars_list

    def _retype_comprehension(self, val, declared):
        """Give a just-lowered comprehension the type its declaration states.

        `int[] ys = [f(x) for x in xs]` says the result is `int[]`; nothing has
        to be inferred to know it. Only the RESULT is retyped here — the loop
        variable and the captured parameters are settled at lowering time,
        where the iterable is in hand.
        """
        if not (isinstance(val, CallExpr) and val.callee in self._comp_helpers):
            return
        if not declared or declared == 'any':
            return
        fn_decl, res_decl = self._comp_helpers[val.callee]
        # A list comprehension yields T[], a map comprehension map<K,V>. Only
        # adopt a declared type of the matching shape: `any x = [...]` or a
        # mismatch is the semantic analyser's to report, not this pass's to
        # paper over.
        if res_decl.var_type.endswith('[]') and not declared.endswith('[]'):
            return
        if res_decl.var_type.startswith('map<') and not declared.startswith('map<'):
            return
        fn_decl.return_type = declared
        res_decl.var_type = declared

    def _cur(self):
        return self.tokens[self.pos]

    def _peek(self, offset=1):
        idx = self.pos + offset
        return self.tokens[min(idx, len(self.tokens) - 1)]

    def _advance(self):
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def _expect(self, *types):
        tok = self._cur()
        if tok.type not in types:
            names = [t.name for t in types]
            raise ParseError(
                f"[Syntax Error] Line {tok.line}: Expected {names}, "
                f"got {tok.type.name} ({tok.value!r})"
            )
        return self._advance()

    def _match(self, *types):
        return self._cur().type in types

    def _opt_semi(self):
        if self._match(TokenType.SEMICOLON):
            self._advance()

    def _close_angle(self):
        """The '>' that ends a type's arguments. `map<string,Box<int>>` lexes
        its end as one '>>', so half of that token is taken and half left."""
        if self._match(TokenType.SHR):
            t = self._cur()
            self.tokens[self.pos] = Token(TokenType.GT, '>', t.line, t.col + 1)
            self._angle_splits.append((self.pos, t))
            return t
        return self._expect(TokenType.GT)

    def _undo_splits(self, mark):
        """Put back the '>>' tokens a lookahead split: read as an expression,
        `a < b >> c` is a shift."""
        while len(self._angle_splits) > mark:
            pos, tok = self._angle_splits.pop()
            self.tokens[pos] = tok

    def _parse_type(self):
        # map<K, V>
        if self._match(TokenType.MAP):
            self._advance()
            self._expect(TokenType.LT)
            k = self._parse_type()
            self._expect(TokenType.COMMA)
            v = self._parse_type()
            self._close_angle()
            base = f"map<{k},{v}>"
        # future<T>
        elif self._match(TokenType.FUTURE):
            self._advance()
            self._expect(TokenType.LT)
            t = self._parse_type()
            self._close_angle()
            base = f"future<{t}>"
        # function type: fn(T1, T2, ...) -> R   (R optional -> void)
        elif self._match(TokenType.FN):
            self._advance()
            self._expect(TokenType.LPAREN)
            ptypes = []
            while not self._match(TokenType.RPAREN):
                ptypes.append(self._parse_type())
                if self._match(TokenType.COMMA):
                    self._advance()
            self._expect(TokenType.RPAREN)
            ret = 'void'
            if self._match(TokenType.ARROW):
                self._advance()
                ret = self._parse_type()
            base = f"fn({','.join(ptypes)})->{ret}"
        # (T) parenthesized type
        elif self._match(TokenType.LPAREN):
            self._advance()
            inner = self._parse_type()
            self._expect(TokenType.RPAREN)
            base = f"({inner})"
        else:
            valid = set(TYPE_TOKENS) | {TokenType.IDENT}
            tok = self._cur()
            if tok.type not in valid:
                raise ParseError(
                    f"[Syntax Error] Line {tok.line}: Expected type, got {tok.type.name} ({tok.value!r})"
                )
            base = self._advance().value
            if base == 'decimal':
                base = 'int'  # Phase 16 / B4 (L-11): fixed-scale 10^4 over int64
            if self._match(TokenType.COLON_COLON):
                self._advance()
                member = self._expect(TokenType.IDENT).value
                base = f"{base}::{member}"
            if self._match(TokenType.LT):
                self._advance()
                targs = []
                while not self._match(TokenType.GT, TokenType.SHR, TokenType.EOF):
                    targs.append(self._parse_type())
                    if self._match(TokenType.COMMA):
                        self._advance()
                self._close_angle()
                base = f"{base}<{','.join(targs)}>"
        # array suffix [] (applies to any base: primitive, map, future)
        while self._match(TokenType.LBRACKET) and self._peek().type == TokenType.RBRACKET:
            self._advance()
            self._expect(TokenType.RBRACKET)
            base = base + '[]'
        # optional: T?
        if self._match(TokenType.QUESTION):
            self._advance()
            base = base + '?'
        return base

    # ── program ────────────────────────────────────────────

    # ── 13.6: report every syntax error, not just the first ──
    #
    # 11.24 made the semantic passes accumulate; the parser never got the same
    # treatment, so five typos took five compiles. It now recovers at a
    # statement boundary and keeps going.
    #
    # Recovery is only worth having if the EXTRA errors are real. A parser that
    # resumes in the wrong place invents cascades, and a list of ten problems
    # where nine are noise is worse than one true problem — you stop reading
    # them. Three things keep that in check: resynchronising to a boundary the
    # author would recognise (after a `;`, past a `}`, or at a token that can
    # only begin a statement), never reporting twice at the same token, and a
    # cap, because past a certain point the parse has lost the thread and the
    # honest advice is to fix these and recompile.
    #
    # A SINGLE error still raises exactly what it always did. That is not
    # laziness about the common case: every existing test, and every message in
    # the docs, is written against that shape, and changing it to a one-item
    # list would be a churn with no reader benefit.
    _MAX_ERRORS = 10

    # Tokens that can only START a statement, so seeing one means the previous
    # statement is over however badly it ended.
    def _sync_starts(self):
        names = ('FN', 'STRUCT', 'ENUM', 'TRAIT', 'IMPL', 'IF', 'WHILE', 'FOR',
                 'DO', 'RETURN', 'IMPORT', 'LIBRARY', 'SWITCH', 'TRY', 'MATCH',
                 'BREAK', 'CONTINUE', 'CONST', 'THROW', 'SKILL', 'TEST',
                 'PERMISSIONS')
        out = set()
        for n in names:
            t = getattr(TokenType, n, None)
            if t is not None:
                out.add(t)
        return out | set(TYPE_TOKENS)

    def _record(self, err, before) -> bool:
        """Collect one syntax error. False means stop parsing.

        Deduplicated by the token position the failing statement STARTED at, so
        a rule that unwinds through several frames reporting as it goes leaves
        one entry rather than one per frame.

        `_stopped` latches once the cap is hit. Without it the cap leaks: the
        block that gives up still has to unwind past its own `}`, every frame
        on the way out records again, and a 12-error file reported 13 problems
        with the "stopping here" line in the middle of them.
        """
        if self._stopped:
            return False
        if before not in self._err_at:
            self._err_at.add(before)
            self._errors.append(str(err))
        if len(self._errors) >= self._MAX_ERRORS:
            # Latched, and recorded as a FLAG rather than as another entry
            # in the list: the notice is about the report, not a mistake in
            # the program, and appending it made the count one too high.
            self._stopped = True
            self._truncated = True
            return False
        return True

    def _synchronize(self, before):
        # Progress is not optional: a rule that failed without consuming
        # anything would otherwise be retried forever.
        if self.pos == before:
            self._advance()
        sync = self._sync_starts()
        while not self._match(TokenType.EOF):
            if self.tokens[self.pos - 1].type == TokenType.SEMICOLON:
                return
            if self._match(TokenType.RBRACE):
                self._advance()      # a closed block is a boundary too
                return
            if self._cur().type in sync:
                return
            self._advance()

    def _sync_in_body(self, before, stops=()):
        """Resynchronise INSIDE a block, without leaving it.

        The difference from `_synchronize` is the whole point of this routine:
        it stops *before* the `}` that closes the current block instead of
        consuming it. Leaving the block here is what invents cascades — an
        error inside an `if` used to unwind the entire function and resume at
        top level on the `} else {`, reporting a perfectly good `else` as a
        second problem. Stopping at the brace lets `_body` return normally, so
        the enclosing `if` still gets to see its own `else`.

        Nested braces are counted, so a broken statement containing a complete
        inner block skips over it rather than mistaking the inner `}` for the
        end of this one.

        `stops` are extra tokens that end a statement list in the caller's
        grammar — `case`/`default` in a switch — so recovery there stops at the
        next arm rather than running through it.
        """
        if self.pos == before:
            self._advance()          # progress, as above
        sync = set(self._sync_starts()) | set(stops)
        depth = 0
        while not self._match(TokenType.EOF):
            if depth == 0 and self.tokens[self.pos - 1].type == TokenType.SEMICOLON:
                return
            t = self._cur().type
            if t == TokenType.LBRACE:
                depth += 1
            elif t == TokenType.RBRACE:
                if depth == 0:
                    return           # this block's own `}` — leave it in place
                depth -= 1
            elif depth == 0 and t in sync:
                return
            self._advance()

    def parse(self):
        stmts = []
        while not self._match(TokenType.EOF):
            # After a failed statement we can be left facing the `}` of the
            # block it was in. At the top level that token can never begin a
            # statement, so parsing it just reports the abandoned block a
            # second time — the cascade recovery exists to avoid. Only while
            # recovering: an unbalanced `}` in an otherwise clean file is still
            # a real error and is still reported.
            if self._errors and self._match(TokenType.RBRACE):
                self._advance()
                continue
            before = self.pos
            try:
                st = self._stmt()
                if isinstance(st, list):
                    stmts.extend(st)
                else:
                    stmts.append(st)
            except ParseError as e:
                if not self._record(e, before):
                    break
                self._synchronize(before)
        if self._errors:
            # A lone error keeps the exact one-error shape it has always
            # had — unless the cap fired, where the notice has to survive.
            if len(self._errors) == 1 and not self._truncated:
                raise ParseError(self._errors[0])
            raise ParseErrors(self._errors, self._truncated)
        if self.synthetic_fns:
            stmts.extend(self.synthetic_fns)
        stmts = self._lower_defers(stmts, ret_type=None)
        if self._fn_defaults:
            self._expand_default_args(stmts)
        return Program(stmts)

    def _lower_defers(self, stmts, ret_type=None, inherited=None, loop_defers=None):
        """Lower lexical `defer` statements into LIFO cleanup at block exit,
        early `return`, and loop `break`/`continue` across all backends."""
        import copy
        inherited = list(inherited or [])
        in_loop = loop_defers is not None
        loop_defers = list(loop_defers) if in_loop else []
        local_defers = []
        out = []

        def _all_defers():
            return list(reversed(local_defers)) + list(reversed(inherited))

        def _active_loop_defers():
            return list(reversed(local_defers)) + list(reversed(loop_defers))

        def _emit_cleanup(blocks):
            res = []
            for blk in blocks:
                res.extend(copy.deepcopy(blk))
            return res

        for s in stmts:
            if isinstance(s, _DeferMarker):
                local_defers.append(s.body)
                continue
            active = inherited + local_defers
            cur_loop = (loop_defers + local_defers) if in_loop else None
            if isinstance(s, Return):
                if active:
                    if s.value is not None:
                        rt = ret_type if ret_type and ret_type != 'void' else 'any'
                        tmp = f"__defer_ret_{self._gen_id()}"
                        out.append(VarDecl(rt, tmp, s.value))
                        out.extend(_emit_cleanup(_all_defers()))
                        out.append(Return(Identifier(tmp)))
                    else:
                        out.extend(_emit_cleanup(_all_defers()))
                        out.append(s)
                else:
                    out.append(s)
                continue
            if isinstance(s, (Break, Continue)) and in_loop:
                ld = _active_loop_defers()
                if ld:
                    out.extend(_emit_cleanup(ld))
                out.append(s)
                continue
            if isinstance(s, If):
                then_b = self._lower_defers(s.then_body, ret_type, active, cur_loop)
                else_b = (self._lower_defers(s.else_body, ret_type, active, cur_loop)
                          if s.else_body is not None else None)
                ni = If(s.condition, then_b, else_b)
                ni.line = getattr(s, 'line', 0)
                out.append(ni)
                continue
            if isinstance(s, Block):
                nb = Block(self._lower_defers(s.body, ret_type, active, cur_loop))
                nb.line = getattr(s, 'line', 0)
                out.append(nb)
                continue
            if isinstance(s, While):
                nw = While(s.condition, self._lower_defers(s.body, ret_type, active, []))
                nw.line = getattr(s, 'line', 0)
                out.append(nw)
                continue
            if isinstance(s, For):
                nf = For(s.init, s.condition, s.update,
                         self._lower_defers(s.body, ret_type, active, []))
                nf.line = getattr(s, 'line', 0)
                out.append(nf)
                continue
            if isinstance(s, DoWhile):
                nd = DoWhile(self._lower_defers(s.body, ret_type, active, []), s.condition)
                nd.line = getattr(s, 'line', 0)
                out.append(nd)
                continue
            if isinstance(s, ForEach):
                nfe = ForEach(s.var_type, s.var_name, s.iterable,
                              self._lower_defers(s.body, ret_type, active, []))
                nfe.line = getattr(s, 'line', 0)
                out.append(nfe)
                continue
            if isinstance(s, MatchStatement):
                nm = MatchStatement(
                    s.subject,
                    [MatchCase(c.pattern_name, c.pattern_vars,
                               self._lower_defers(c.body, ret_type, active, cur_loop),
                               c.line, c.guard)
                     for c in s.cases],
                    s.line,
                )
                out.append(nm)
                continue
            if isinstance(s, Switch):
                ns = Switch(
                    s.subject,
                    [SwitchCase(c.values, self._lower_defers(c.body, ret_type, active, cur_loop))
                     for c in s.cases],
                    (self._lower_defers(s.default_body, ret_type, active, cur_loop)
                     if s.default_body is not None else None),
                )
                ns.line = getattr(s, 'line', 0)
                out.append(ns)
                continue
            if isinstance(s, SafetyBlock):
                nsb = SafetyBlock(s.safe, self._lower_defers(s.body, ret_type, active, cur_loop))
                nsb.line = getattr(s, 'line', 0)
                out.append(nsb)
                continue
            if isinstance(s, TryCatch):
                nt = TryCatch(
                    self._lower_defers(s.try_body, ret_type, active, cur_loop),
                    s.catch_type, s.catch_name,
                    (self._lower_defers(s.catch_body, ret_type, active, cur_loop)
                     if s.catch_body is not None else None),
                    (self._lower_defers(s.finally_body, ret_type, active, cur_loop)
                     if s.finally_body is not None else None),
                )
                nt.line = getattr(s, 'line', 0)
                out.append(nt)
                continue
            out.append(s)

        if local_defers and (not out or not isinstance(out[-1], (Return, Break, Continue))):
            out.extend(_emit_cleanup(list(reversed(local_defers))))
        return out

    def _expand_default_args(self, node, _depth=0):
        """Fill in omitted trailing arguments for functions declared with default values."""
        if node is None or _depth > 32:
            return
        if isinstance(node, list):
            for item in node:
                self._expand_default_args(item, _depth)
            return
        if isinstance(node, tuple):
            for item in node:
                self._expand_default_args(item, _depth)
            return
        if not isinstance(node, Node):
            return
        if (isinstance(node, CallExpr) and node.callee in self._fn_defaults
                and not any(isinstance(a, NamedArg) for a in node.args)):
            defs = self._fn_defaults[node.callee]
            n_total = len(defs)
            n_req = sum(1 for d in defs if d is None)
            if n_req <= len(node.args) < n_total:
                import copy
                for i in range(len(node.args), n_total):
                    node.args.append(copy.deepcopy(defs[i]))
        for f in getattr(node, '__dataclass_fields__', {}):
            self._expand_default_args(getattr(node, f), _depth + 1)

    # ── statements ──────────────────────────────────────────

    def _stmt(self):
        tok = self._cur()
        _line = tok.line
        node = self._stmt_inner(tok)
        if tok.type == TokenType.PUB and isinstance(node, VarDecl):
            node.is_pub = True      # `pub int total = 0;` in a module
        # annotate source line in the node (for debugging table)
        try:
            items = node if isinstance(node, list) else [node]
            for it in items:
                if getattr(it, 'line', 0) in (0, None):
                    it.line = _line
        except Exception:
            pass
        return node

    def _stmt_inner(self, tok):
        is_pub = False
        if tok.type == TokenType.PUB:
            self._advance()
            is_pub = True
            tok = self._cur()

        if tok.type == TokenType.FN:
            # `fn name(...)` = declaration; `fn(...)->R var` = function type var
            if self._peek().type == TokenType.LPAREN:
                return self._var_decl()
            return self._fn(is_pub=is_pub)
        if tok.type == TokenType.TOOL:    return self._tool(is_pub=is_pub)
        # 12.1 — `test fn …`. Contextual: only special right before `fn`.
        if (tok.type == TokenType.IDENT and tok.value == 'test'
                and self._peek(1).type == TokenType.FN):
            return self._test_fn(is_pub=is_pub)
        if tok.type == TokenType.STRUCT:  return self._struct(is_pub=is_pub)
        if tok.type == TokenType.SCHEMA:  return self._struct(is_pub=is_pub)   # schema = struct
        if tok.type == TokenType.ENUM:    return self._enum(is_pub=is_pub)
        if tok.type == TokenType.TRAIT:   return self._trait(is_pub=is_pub)
        if tok.type == TokenType.IMPL:    return self._impl()
        if tok.type == TokenType.SKILL:   return self._skill()
        if tok.type == TokenType.CONST:   return self._const(is_pub=is_pub)
        if tok.type == TokenType.IMPORT:  return self._import()
        if tok.type == TokenType.LIBRARY: return self._library()
        if tok.type == TokenType.RETURN:  return self._return()
        if tok.type == TokenType.IF:      return self._if()
        if tok.type == TokenType.WHILE:   return self._while()
        if tok.type == TokenType.DO:      return self._do_while()
        if tok.type == TokenType.FOR:     return self._for()
        if tok.type == TokenType.TRY:     return self._try()
        if tok.type == TokenType.DEFER:   return self._defer()
        if tok.type == TokenType.SWITCH:  return self._switch()
        if tok.type == TokenType.MATCH:   return self._match_stmt()
        if tok.type == TokenType.LBRACKET: return self._destructure_array()
        if tok.type == TokenType.LBRACE and self._is_struct_destructure_ahead():
            return self._destructure_struct()
        if tok.type == TokenType.ASSERT:  return self._assert()
        if tok.type in (TokenType.SAFE, TokenType.UNSAFE): return self._safety()
        if tok.type == TokenType.BREAK:
            return self._jump(Break)
        if tok.type == TokenType.CONTINUE:
            return self._jump(Continue)
        if tok.type == TokenType.PERMISSIONS: return self._permissions()
        if tok.type == TokenType.LANG_BLOCK: return self._foreign()

        # primitive type, map, future or (type) -> var decl
        if tok.type in TYPE_TOKENS or tok.type in (TokenType.MAP, TokenType.FUTURE, TokenType.LPAREN):
            return self._var_decl()

        # identifier -> multiple possibilities
        if tok.type == TokenType.IDENT:
            # Both contextual: `type` and a label are ordinary names elsewhere.
            if (tok.value == 'type' and self._peek().type == TokenType.IDENT
                    and self._peek(2).type == TokenType.ASSIGN):
                return self._type_alias(is_pub=is_pub)
            if (self._peek().type == TokenType.COLON and self._peek(2).type
                    in (TokenType.FOR, TokenType.WHILE, TokenType.DO)):
                return self._labelled_loop()
            if self._is_generic_var_decl_ahead():
                return self._var_decl()
            nt = self._peek()
            if nt.type == TokenType.COLON_COLON:
                p3 = self._peek(3)
                if p3.type in (TokenType.IDENT, TokenType.LBRACKET, TokenType.QUESTION):
                    return self._var_decl()
            # CustomType varName  or  CustomType[] varName  or  CustomType? varName
            if nt.type == TokenType.IDENT:
                return self._var_decl()
            if nt.type == TokenType.LBRACKET and self._peek(2).type == TokenType.RBRACKET:
                return self._var_decl()
            if nt.type == TokenType.QUESTION and self._peek(2).type == TokenType.IDENT:
                return self._var_decl()
            if nt.type == TokenType.ASSIGN:
                return self._assign()
            if nt.type == TokenType.NULL_COAL_ASSIGN:
                name = self._advance().value
                self._advance()
                val = self._expr()
                self._opt_semi()
                node = If(BinaryExpr('==', Identifier(name), Literal('null', None)),
                          [Assignment(name, val)], None)
                node.line = tok.line
                return node
            if nt.type in COMPOUND_OPS:
                return self._compound()
            if nt.type in (TokenType.PLUS_PLUS, TokenType.MINUS_MINUS):
                return self._increment()
            # expression (possible target of indexed or field assignment: m[k] = v, s.f = v)
            expr = self._postfix()
            if isinstance(expr, IndexAccess):
                if self._match(TokenType.ASSIGN):
                    self._advance()
                    val = self._expr()
                    self._opt_semi()
                    return IndexAssignment(expr.obj, expr.index, val, line=tok.line)
                if self._match(TokenType.NULL_COAL_ASSIGN):
                    self._advance()
                    val = self._expr()
                    self._opt_semi()
                    node = If(BinaryExpr('==', expr, Literal('null', None)),
                              [IndexAssignment(expr.obj, expr.index, val, line=tok.line)], None)
                    node.line = tok.line
                    return node
            if isinstance(expr, FieldAccess):
                if self._match(TokenType.ASSIGN):
                    self._advance()
                    val = self._expr()
                    self._opt_semi()
                    return FieldAssignment(expr.obj, expr.field, val, line=tok.line)
                if self._match(TokenType.NULL_COAL_ASSIGN):
                    self._advance()
                    val = self._expr()
                    self._opt_semi()
                    node = If(BinaryExpr('==', expr, Literal('null', None)),
                              [FieldAssignment(expr.obj, expr.field, val, line=tok.line)], None)
                    node.line = tok.line
                    return node
                if self._match(*COMPOUND_OPS):
                    op_tok = self._advance()
                    bin_op = op_tok.value[:-1]
                    val = BinaryExpr(bin_op, expr, self._expr())
                    self._opt_semi()
                    return FieldAssignment(expr.obj, expr.field, val, line=tok.line)
                if self._match(TokenType.PLUS_PLUS, TokenType.MINUS_MINUS):
                    op_tok = self._advance()
                    bin_op = '+' if op_tok.type == TokenType.PLUS_PLUS else '-'
                    val = BinaryExpr(bin_op, expr, Literal('int', 1))
                    self._opt_semi()
                    return FieldAssignment(expr.obj, expr.field, val, line=tok.line)
            self._opt_semi()
            return expr

        raise ParseError(
            f"[Syntax Error] Line {tok.line}: Unexpected token {tok.type.name} ({tok.value!r})"
        )

    # ── struct ──────────────────────────────────────────────

    def _type_alias(self, is_pub=False):
        """`type Preco = number;` — another spelling of a type, not a new one."""
        line = self._advance().line
        name = self._expect(TokenType.IDENT).value
        self._expect(TokenType.ASSIGN)
        target = self._parse_type()
        self._opt_semi()
        return TypeAliasDecl(name, target, line=line, is_pub=is_pub)

    # ── labelled loops ──────────────────────────────────────
    #
    #   fora: for (Op o in ops) { for (Item i in o.itens) {
    #       if (i.falta) { continue fora; }  } }
    #
    # Lowered here to a flag and plain jumps, so no code generator learns
    # anything: `break fora` sets the flag and breaks the loop it is in, and
    # each enclosing loop checks the flag right after the inner one ends.
    # A `switch` counts as a level, because `break` leaves a switch too.

    def _jump(self, node_cls):
        tok = self._advance()
        nxt = self._cur()
        label = None
        # Semicolons are optional, so a name on the NEXT line is the next
        # statement, not a label.
        if nxt.type == TokenType.IDENT and nxt.line == tok.line:
            label = self._advance().value
            if label not in self._labels:
                raise ParseError(
                    f"[Syntax Error] Line {tok.line}: no enclosing loop is labelled "
                    f"'{label}'")
        self._opt_semi()
        return node_cls(label)

    def _labelled_loop(self):
        label = self._advance().value
        line = self._advance().line
        if label in self._labels:
            raise ParseError(
                f"[Syntax Error] Line {line}: label '{label}' is already used by an "
                f"enclosing loop")
        self._labels.append(label)
        try:
            node = self._stmt()
        finally:
            self._labels.pop()
        items = node if isinstance(node, list) else [node]
        n = self._gen_id()
        brk, cnt = f"__brk_{label}_{n}", f"__cnt_{label}_{n}"

        def flagged(name, jump):
            return If(Identifier(name), [jump], None)

        def walk(stmts, depth):
            """(statements, breaks to `label` inside?, continues to it?)"""
            out, ub, uc = [], False, False

            def sub(owner, field, d):
                nonlocal ub, uc
                body = getattr(owner, field)
                if body:
                    new, b, c = walk(body, d)
                    setattr(owner, field, new)
                    if d == depth:            # not a level of its own
                        ub, uc = ub or b, uc or c
                    return b, c
                return False, False

            for s in stmts:
                if isinstance(s, (Break, Continue)) and s.label == label:
                    is_brk = isinstance(s, Break)
                    if depth:
                        out.append(Assignment(brk if is_brk else cnt, Literal('bool', True)))
                        ub, uc = ub or is_brk, uc or not is_brk
                    out.append(type(s)() if depth == 0 else Break())
                    continue
                out.append(s)
                hits = []
                if isinstance(s, (For, While, DoWhile, ForEach)):
                    hits = [sub(s, 'body', depth + 1)]
                elif isinstance(s, Switch):
                    hits = [sub(c, 'body', depth + 1) for c in s.cases]
                    hits.append(sub(s, 'default_body', depth + 1))
                elif isinstance(s, If):
                    sub(s, 'then_body', depth)
                    sub(s, 'else_body', depth)
                elif isinstance(s, (Block, SafetyBlock)):
                    sub(s, 'body', depth)
                elif isinstance(s, TryCatch):
                    for f in ('try_body', 'catch_body', 'finally_body'):
                        sub(s, f, depth)
                elif isinstance(s, MatchStatement):
                    for c in s.cases:
                        sub(c, 'body', depth)
                if any(b for b, _c in hits):
                    out.append(flagged(brk, Break()))
                    ub = True
                if any(c for _b, c in hits):
                    out.append(flagged(cnt, Continue() if depth == 0 else Break()))
                    uc = True
            return out, ub, uc

        def find(stmts):
            """(list holding the loop, its index): a `for` over pairs or a
            stream is lowered to a block with the loop inside."""
            for i in reversed(range(len(stmts))):
                if isinstance(stmts[i], (For, While, DoWhile, ForEach)):
                    return stmts, i
                if isinstance(stmts[i], Block):
                    hit = find(stmts[i].body)
                    if hit:
                        return hit
            return None

        owner, i = find(items)
        loop = owner[i]
        loop.body, ub, uc = walk(loop.body, 0)
        if uc:
            loop.body.insert(0, VarDecl('bool', cnt, Literal('bool', False)))
        if ub:
            owner.insert(i, VarDecl('bool', brk, Literal('bool', False)))
        return items if len(items) > 1 else items[0]

    def _struct(self, is_pub=False):
        sline = self._cur().line
        self._expect(TokenType.STRUCT, TokenType.SCHEMA)   # 'schema' = struct
        name = self._expect(TokenType.IDENT).value
        type_params = []
        type_bounds = {}
        if self._match(TokenType.LT):
            self._advance()
            while not self._match(TokenType.GT, TokenType.EOF):
                tp = self._expect(TokenType.IDENT).value
                type_params.append(tp)
                if self._match(TokenType.COLON):
                    self._advance()
                    bound = self._expect(TokenType.IDENT).value
                    type_bounds[tp] = bound
                if self._match(TokenType.COMMA):
                    self._advance()
            self._expect(TokenType.GT)
        self._expect(TokenType.LBRACE)
        fields = []
        while not self._match(TokenType.RBRACE, TokenType.EOF):
            ftype = self._parse_type()
            fname = self._expect(TokenType.IDENT)
            default = None
            if self._match(TokenType.ASSIGN):
                self._advance()
                default = self._expr()
            self._opt_semi()
            fields.append(StructField(ftype, fname.value, default, fname.line))
        self._expect(TokenType.RBRACE)
        return StructDecl(name, fields, line=sline, type_params=type_params, type_bounds=type_bounds, is_pub=is_pub)

    # ── trait / impl ────────────────────────────────────────

    def _trait(self, is_pub=False):
        tline = self._cur().line
        self._expect(TokenType.TRAIT)
        name = self._expect(TokenType.IDENT).value
        self._expect(TokenType.LBRACE)
        methods = []
        while not self._match(TokenType.RBRACE, TokenType.EOF):
            self._expect(TokenType.FN)
            mname = self._expect(TokenType.IDENT).value
            self._expect(TokenType.LPAREN)
            params = []
            while not self._match(TokenType.RPAREN):
                ptype = self._parse_type()
                pname = self._expect(TokenType.IDENT).value
                params.append((ptype, pname))
                if self._match(TokenType.COMMA):
                    self._advance()
            self._expect(TokenType.RPAREN)
            ret = None
            if self._match(TokenType.ARROW):
                self._advance()
                ret = self._parse_type()
            self._opt_semi()
            methods.append(TraitMethodSig(mname, params, ret))
        self._expect(TokenType.RBRACE)
        return TraitDecl(name, methods, line=tline, is_pub=is_pub)

    def _impl(self):
        iline = self._cur().line
        self._expect(TokenType.IMPL)
        first_ident = self._expect(TokenType.IDENT).value
        if self._match(TokenType.COLON_COLON):          # `impl geo::Shape for …`
            self._advance()
            first_ident += '::' + self._expect(TokenType.IDENT).value
        if self._match(TokenType.FOR):
            self._advance()
            trait_name = first_ident
            target_type = self._parse_type()
        else:
            trait_name = None
            target_type = first_ident
        self._expect(TokenType.LBRACE)
        methods = []
        while not self._match(TokenType.RBRACE, TokenType.EOF):
            if self._match(TokenType.FN):
                methods.append(self._fn(is_method=True))
            else:
                self._advance()
        self._expect(TokenType.RBRACE)
        return ImplDecl(trait_name, target_type, methods, line=iline)

    # ── skill (LLM nativa) ──────────────────────────────────

    def _skill(self):
        self._expect(TokenType.SKILL)
        name = self._expect(TokenType.IDENT).value
        self._expect(TokenType.LBRACE)
        fields = []
        while not self._match(TokenType.RBRACE, TokenType.EOF):
            key = self._expect(TokenType.IDENT).value
            self._expect(TokenType.COLON)
            val = self._expr()
            fields.append((key, val))
            # optional separator
            if self._match(TokenType.SEMICOLON, TokenType.COMMA):
                self._advance()
        self._expect(TokenType.RBRACE)
        return SkillDecl(name, fields)

    # ── enum ────────────────────────────────────────────────

    def _enum(self, is_pub=False):
        self._expect(TokenType.ENUM)
        name = self._expect(TokenType.IDENT).value
        self._expect(TokenType.LBRACE)
        members = []
        while not self._match(TokenType.RBRACE, TokenType.EOF):
            mname_tok = self._expect(TokenType.IDENT)
            mname = mname_tok.value
            mline = mname_tok.line
            fields = []
            if self._match(TokenType.LPAREN):
                self._advance()
                while not self._match(TokenType.RPAREN, TokenType.EOF):
                    fields.append(self._parse_type())
                    if self._match(TokenType.COMMA):
                        self._advance()
                self._expect(TokenType.RPAREN)
            members.append(EnumMember(mname, fields, mline))
            if self._match(TokenType.COMMA):
                self._advance()
        self._expect(TokenType.RBRACE)
        return EnumDecl(name, members, is_pub=is_pub)

    # ── function ────────────────────────────────────────────

    def _tool(self, is_pub=False):
        self._expect(TokenType.TOOL)      # 'tool fn ...' — exposed to LLMs
        return self._fn(is_tool=True, is_pub=is_pub)

    def _test_fn(self, is_pub=False):
        """`test fn name() ={ … }` — a test, collected by `cryoc test` (12.1).

        `test` is a CONTEXTUAL keyword: it is only special immediately before
        `fn`, and stays an ordinary identifier everywhere else. Making it a real
        keyword would break `int test = 0;` in any program that already has
        one, and a test framework that invalidates existing code to introduce
        itself has started badly.
        """
        self._advance()                   # the identifier 'test'
        return self._fn(is_test=True, is_pub=is_pub)

    def _fn(self, is_tool=False, is_pub=False, is_test=False, is_method=False):
        fn_line = self._cur().line
        self._expect(TokenType.FN)
        name = self._expect(TokenType.IDENT).value
        type_params = []
        type_bounds = {}
        if self._match(TokenType.LT):
            self._advance()
            while not self._match(TokenType.GT, TokenType.EOF):
                tp = self._expect(TokenType.IDENT).value
                type_params.append(tp)
                if self._match(TokenType.COLON):
                    self._advance()
                    bound = self._expect(TokenType.IDENT).value
                    type_bounds[tp] = bound
                if self._match(TokenType.COMMA):
                    self._advance()
            self._expect(TokenType.GT)
        self.user_defined_fns.add(name)
        self._expect(TokenType.LPAREN)
        params = []
        defaults = []
        seen_default = False
        while not self._match(TokenType.RPAREN):
            ptype = self._parse_type()
            pname_tok = self._expect(TokenType.IDENT)
            pname = pname_tok.value
            default_val = None
            if self._match(TokenType.ASSIGN):
                self._advance()
                default_val = self._expr()
                seen_default = True
            elif seen_default:
                raise ParseError(
                    f"[Syntax Error] Line {pname_tok.line}: required parameter '{pname}' "
                    f"cannot follow a parameter with a default value")
            params.append((ptype, pname))
            defaults.append(default_val)
            self._note_decl(pname, ptype)               # ISSUES/26
            if self._match(TokenType.COMMA):
                self._advance()
        self._expect(TokenType.RPAREN)
        if not is_method and any(d is not None for d in defaults):
            self._fn_defaults[name] = defaults
        ret = None
        if self._match(TokenType.ARROW):
            self._advance()
            ret = self._parse_type()
        if self._match(TokenType.BODY_ASSIGN):
            self._advance()
        else:
            self._expect(TokenType.ASSIGN)
            self._expect(TokenType.LBRACE)
        labels, self._labels = self._labels, []
        body = self._lower_defers(self._body(), ret_type=ret)
        self._labels = labels
        return FunctionDecl(name, params, ret, body, is_tool=is_tool, is_test=is_test, line=fn_line, type_params=type_params, type_bounds=type_bounds, is_pub=is_pub,
                            defaults=defaults if seen_default else [])

    def _body(self):
        # 13.6 — a bad statement is contained HERE, at the boundary the author
        # would recognise, rather than unwinding the whole declaration. Without
        # this the first error in a function body threw the parser back to the
        # top level mid-body, where it resumed on tokens that cannot begin a
        # top-level statement and reported them as further problems.
        #
        # The errors go on `self` instead of propagating, because the block is
        # not the place that decides how to report: parse() raises once, with
        # all of them, having seen the rest of the file too.
        stmts = []
        while not self._match(TokenType.RBRACE, TokenType.EOF):
            before = self.pos
            try:
                st = self._stmt()
                if isinstance(st, list):
                    stmts.extend(st)
                else:
                    stmts.append(st)
            except ParseError as e:
                if not self._record(e, before):
                    break
                self._sync_in_body(before)
        self._expect(TokenType.RBRACE)
        return stmts

    def _block(self):
        self._expect(TokenType.LBRACE)
        return self._body()

    # ── const ───────────────────────────────────────────────

    def _const(self, is_pub=False):
        cline = self._expect(TokenType.CONST).line
        vtype = self._parse_type()
        name  = self._expect(TokenType.IDENT).value
        self._expect(TokenType.ASSIGN)
        val   = self._expr()
        self._retype_comprehension(val, vtype)          # ISSUES/26
        self._opt_semi()
        self._note_decl(name, vtype)
        return ConstDecl(vtype, name, val, is_pub=is_pub, line=cline)

    # ── import / library / foreign ──────────────────────────

    def _import(self):
        self._expect(TokenType.IMPORT)
        tok = self._cur()
        # import "file.cryo"  -> Cryo module (resolved by the compiler)
        if tok.type == TokenType.STR_LIT:
            self._advance()
            alias = None
            if self._match(TokenType.AS):
                self._advance()
                alias = self._expect(TokenType.IDENT).value
            self._opt_semi()
            return ModuleImport(tok.value, alias=alias)
        # import >Lang<          -> enables foreign language
        tag = self._expect(TokenType.LANG_TAG)
        self._opt_semi()
        return Import(tag.value)

    def _library(self):
        self._expect(TokenType.LIBRARY)
        tag = self._expect(TokenType.LANG_TAG)
        self._opt_semi()
        # The library can be qualified by the foreign language:
        #   library >c math<   |   library >go:fmt<   |   library >math<
        raw = tag.value.strip()
        if ':' in raw:
            lang, _, name = raw.partition(':')
        elif raw.split()[1:]:                 # has space -> "lang name"
            parts = raw.split()
            lang, name = parts[0], ' '.join(parts[1:])
        else:
            lang, name = '', raw
        return Library(name=name.strip(), lang=lang.strip())

    _PERMISSION_KEYS = ('read', 'write', 'net', 'exec', 'env')

    def _permissions(self):
        """Roadmap 11.12 — `permissions { read = "./data"; net = "host"; }`."""
        tok = self._expect(TokenType.PERMISSIONS)
        self._expect(TokenType.LBRACE)
        grants = {}
        while not self._match(TokenType.RBRACE, TokenType.EOF):
            key_tok = self._cur()
            key = str(key_tok.value)
            self._advance()
            if key not in self._PERMISSION_KEYS:
                raise ParseError(
                    f"[Syntax Error] Line {key_tok.line}: unknown permission "
                    f"'{key}' — expected one of "
                    f"{', '.join(self._PERMISSION_KEYS)}")
            self._expect(TokenType.ASSIGN)
            values = []
            while True:
                v = self._expect(TokenType.STR_LIT)
                values.append(str(v.value))
                if self._match(TokenType.COMMA):
                    self._advance()
                    continue
                break
            self._opt_semi()
            grants.setdefault(key, []).extend(values)
        self._expect(TokenType.RBRACE)
        return PermissionsDecl(grants, line=tok.line)

    def _foreign(self):
        tok = self._expect(TokenType.LANG_BLOCK)
        lang, _, code = tok.value.partition(':')
        return ForeignBlock(lang, code, params=self._struct_params())

    def _struct_params(self):
        """Roadmap 10.12 — the optional `<k = v, ...>` tail of a foreign block.

        The lexer has already consumed the block's `( ... )`, so the tail
        arrives as ordinary tokens. `<` is ALSO the less-than operator, so this
        only commits when the lookahead is unambiguous: `<>` (empty list) or
        `<IDENT =`. Anything else leaves the `<` alone for the expression
        parser, because `>C( ... )` followed by a comparison is still valid.
        """
        if not self._match(TokenType.LT):
            return []
        nxt, after = self._peek(1), self._peek(2)
        empty = nxt.type == TokenType.GT
        pair  = nxt.type == TokenType.IDENT and after.type == TokenType.ASSIGN
        if not (empty or pair):
            return []

        self._advance()                     # '<'
        params = []
        seen = set()
        while not self._match(TokenType.GT, TokenType.EOF):
            key = self._expect(TokenType.IDENT)
            self._expect(TokenType.ASSIGN)
            val = self._expect(TokenType.IDENT).value
            if key.value in seen:
                raise ParseError(
                    f"[Syntax Error] Line {key.line}: structure parameter "
                    f"'{key.value}' given twice in the same block"
                )
            seen.add(key.value)
            params.append((key.value, val))
            if self._match(TokenType.COMMA):
                self._advance()
            elif not self._match(TokenType.GT):
                t = self._cur()
                raise ParseError(
                    f"[Syntax Error] Line {t.line}: expected ',' or '>' in the "
                    f"structure parameter list, got {t.type.name} ({t.value!r})"
                )
        self._expect(TokenType.GT)
        return params

    # ── string interpolation: "total: ${x}" ──────────────

    @staticmethod
    def _find_interp(s: str, start: int) -> int:
        """Index of the next LIVE `${` at or after `start`, or -1.

        An escaped one carries the 11.39 marker in place of its `$`, so it does
        not match here at all — no backslash counting, and no way to confuse
        `\\\\${x}` (an escaped backslash followed by a REAL interpolation) with
        `\\${x}` (a literal). A backslash marker got that wrong: both unescape
        to a backslash followed by `${`, so the two became indistinguishable
        and one of them silently took the other's meaning.
        """
        return s.find('${', start)

    def _string_literal(self, s: str, line: int):
        """String literal; with `${expr}` becomes concatenation with to_string(expr).

        `${expr:spec}` (11.3) applies a format spec — see _split_fmt_spec.
        """
        # 11.39 — `\$` reaches here still escaped (see lexer._read_string), and
        # is the one thing that is NOT an interpolation. Both jobs happen here:
        # `_find_interp` skips an escaped `${`, and `_unesc_dollar` turns the
        # marker back into a plain '$' in every literal chunk — including the
        # whole-string case below, which is the common one.
        if not self._find_interp(s, 0) >= 0:
            return Literal('string', _unesc_dollar(s))
        from lexer import Lexer as _Lexer   # local import (no cycle)
        parts = []
        i = 0
        while True:
            j = self._find_interp(s, i)
            if j < 0:
                if i < len(s):
                    parts.append(Literal('string', _unesc_dollar(s[i:])))
                break
            if j > i:
                parts.append(Literal('string', _unesc_dollar(s[i:j])))
            # finds the matching '}' respecting nested braces
            depth, k = 1, j + 2
            while k < len(s) and depth:
                if s[k] == '{':
                    depth += 1
                elif s[k] == '}':
                    depth -= 1
                k += 1
            if depth:
                raise ParseError(
                    f"[Syntax Error] Line {line}: interpolation '${{' without closing '}}'")
            frag = s[j + 2:k - 1].strip()
            if not frag:
                raise ParseError(
                    f"[Syntax Error] Line {line}: empty interpolation '${{}}'")
            frag, spec = self._split_fmt_spec(frag, line)
            lexer = _Lexer(frag)
            lexer.line = line       # an error in here is on the string's line
            sub = Parser(lexer.tokenize())
            expr = sub._expr()
            # _expr() stops at the first thing it cannot use and does not care
            # what follows, so "${x y}" used to compile as plain `x` with the
            # rest of the fragment dropped. Leftover tokens mean the fragment
            # was not the expression the author wrote.
            if not sub._match(TokenType.EOF):
                bad = sub._cur()
                raise ParseError(
                    f"[Syntax Error] Line {line}: interpolation "
                    f"'${{{frag}}}' has leftover input starting at "
                    f"{bad.type.name} ({bad.value!r})")
            # A nested interpolation may itself desugar to a helper (a range,
            # a lambda). Those land on the SUB-parser, which is thrown away
            # here — so adopt them, or codegen emits a call to a function that
            # was never declared.
            for fn in sub.synthetic_fns:
                if fn.name not in self.user_defined_fns:
                    self.user_defined_fns.add(fn.name)
                    self.synthetic_fns.append(fn)
            parts.append(self._fmt_apply(expr, spec, line) if spec
                         else CallExpr('to_string', [expr]))
            i = k
        if not parts:
            return Literal('string', '')
        node = parts[0]
        if not isinstance(node, Literal):
            # ensures string context from the 1st term ("" + to_string(x))
            node = BinaryExpr('+', Literal('string', ''), node)
        for p in parts[1:]:
            node = BinaryExpr('+', node, p)
        return node

    # ── format specs: "${value:>10,.2f}"  (roadmap 11.3) ─────
    #
    # A deliberate subset of the Python/Rust format mini-language, because a
    # convention people already know beats a locally invented one:
    #
    #     [[fill]align] [0] [width] [,] [.precision] [type]
    #     align : '<' left   '^' center   '>' right
    #     type  : 'f' fixed-point   'd' integer   's' string   '%' percent
    #
    # Everything is desugared here into ordinary Cryo built from existing
    # builtins — architecture rule 2. No new native, so pyro/go/node, both VMs
    # and the AOT get this with no engine changes and no parity risk.
    #
    # Padding and alignment need repeat()/pad_start()/starts_with(), which the
    # C backend does not implement (for any program, not just this feature), so
    # a spec with a WIDTH is go/node/pyro only and C reports its usual "use
    # --backend go, node or pyro". Precision and grouping avoid those three on
    # purpose, so `${x:.2f}` and `${x:,.2f}` — the common cases — do work on C.
    #
    # Hex/binary/exponent types are NOT covered — radix conversion belongs on
    # to_string, not in a format spec, and guessing at it here would be the
    # wrong place to put it.

    _FMT_SPEC = re.compile(
        r'^(?:(?P<fill>[^{}])?(?P<align>[<^>]))?'
        r'(?P<zero>0)?(?P<width>[1-9][0-9]*)?(?P<comma>,)?'
        r'(?:\.(?P<prec>[0-9]+))?(?P<type>[fds%])?$')

    def _split_fmt_spec(self, frag: str, line: int = 0):
        """Split `expr:spec` into (expr, spec); (frag, None) if there is no spec.

        The colon is ambiguous — it is also the ternary separator, `::` in a
        namespaced name, and a separator inside a map literal or a string. So a
        candidate is accepted only if BOTH halves check out: the tail matches
        the spec grammar, and the head parses as a complete expression on its
        own. `${flag ? 1 : 2}` fails the second test ("flag ? 1" does not
        parse) and is left alone, which is the case that would otherwise break
        silently — a ternary quietly reinterpreted as a width of 2.
        """
        depth = 0
        quote = None
        skip = False
        for i, ch in enumerate(frag):
            if skip:
                skip = False
                continue
            if quote:
                if ch == '\\':
                    skip = True          # the escaped char, not just the '\'
                elif ch == quote:
                    quote = None
                continue
            if ch in '"\'':
                quote = ch
            elif ch in '([{':
                depth += 1
            elif ch in ')]}':
                depth -= 1
            elif ch == ':' and depth == 0:
                if frag[i + 1:i + 2] == ':' or frag[i - 1:i] == ':':
                    continue                      # ns::name
                head, tail = frag[:i].strip(), frag[i + 1:].strip()
                if not head or not tail:
                    continue
                if not self._parses_alone(head):
                    continue    # not a spec — a ternary, most likely
                if not self._FMT_SPEC.match(tail):
                    # The head IS a complete expression, so this colon was
                    # meant as a spec separator and the spec is simply wrong.
                    # Saying so beats falling through: `${x:>4q}` used to
                    # compile silently and print x with the spec discarded.
                    raise ParseError(
                        f"[Syntax Error] Line {line}: "
                        f"unsupported format spec '{tail}' in '${{{frag}}}'. "
                        f"Expected [[fill]align][0][width][,][.prec][type] — "
                        f"align is one of < ^ >, type is one of f, d, s, %")
                return head, tail
        return frag, None

    def _parses_alone(self, text: str) -> bool:
        """True if `text` is a complete expression with nothing left over."""
        from lexer import Lexer as _Lexer
        try:
            p = Parser(_Lexer(text).tokenize())
            p._expr()
            return p._match(TokenType.EOF)
        except Exception:
            return False

    def _fmt_apply(self, expr, spec: str, line: int):
        """Wrap `expr` in the calls that `spec` describes."""
        m = self._FMT_SPEC.match(spec)
        if not m:   # unreachable via _split_fmt_spec; guards direct callers
            raise ParseError(
                f"[Syntax Error] Line {line}: unsupported format spec "
                f"'{spec}'. Expected [[fill]align][0][width][,][.prec][type], "
                f"where align is < ^ > and type is f, d, s or %")
        fill = m.group('fill')
        align = m.group('align')
        zero = m.group('zero')
        width = int(m.group('width')) if m.group('width') else 0
        comma = bool(m.group('comma'))
        prec = int(m.group('prec')) if m.group('prec') is not None else None
        kind = m.group('type') or ''

        if kind == 's' and comma:
            raise ParseError(
                f"[Syntax Error] Line {line}: format spec '{spec}': ',' groups "
                f"digits, so it does not apply to a string ('s')")
        if kind == 'd' and prec is not None:
            raise ParseError(
                f"[Syntax Error] Line {line}: format spec '{spec}': '.{prec}' "
                f"is a decimal count, so it does not apply to an integer "
                f"('d') — use 'f' for a fixed-point number")
        if prec is not None and not kind:
            # The parser has no types, so '.2' alone cannot be resolved: on a
            # number it means two decimals, on a string it means truncate to
            # two characters. Refusing beats guessing — guessing wrong turns
            # `${pi:.2}` into "3." with nothing to indicate it went wrong.
            raise ParseError(
                f"[Syntax Error] Line {line}: format spec '{spec}': '.{prec}' "
                f"needs a type — '.{prec}f' for {prec} decimals, or "
                f"'.{prec}s' to cut a string to {prec} characters")

        numeric = kind in ('f', 'd', '%') or comma
        if numeric:
            # 'f' and '%' default to 6 decimals, as in C, Python and Rust;
            # 'd' and a bare ',' are whole numbers.
            p = prec if prec is not None else (6 if kind in ('f', '%') else 0)
            val = expr
            if kind == '%':
                val = BinaryExpr('*', expr, Literal('float', 100.0))
            # to_number, not the bare value: the helper's parameter is `number`,
            # and go/c/asm are statically typed — an int argument to a float64
            # parameter does not compile in Go. This is the conversion the
            # dynamic backends would have done implicitly anyway.
            node = CallExpr(self._fmt_num_helper(),
                            [CallExpr('to_number', [val]), Literal('int', p),
                             Literal('int', 1 if comma else 0)], line=line)
            if kind == '%':
                node = BinaryExpr('+', node, Literal('string', '%'))
        else:
            node = CallExpr('to_string', [expr])
            if prec is not None:
                # '.prec' on a string truncates — the counterpart of padding
                node = CallExpr('substr', [node, Literal('int', 0),
                                           Literal('int', prec)])

        if not width:
            return node
        if zero and not align:
            # Zero padding goes AFTER the sign: -0012.50, never 00-12.50.
            # It does not regroup the inserted zeros; ',' groups the value.
            return CallExpr(self._fmt_zero_helper(),
                            [node, Literal('int', width)], line=line)
        # Default alignment follows the convention — numbers right, text left —
        # but the parser has no types, so "numeric" here means the SPEC said so
        # (a type of f/d/% or a ','). `${n:5}` on an integer therefore left-
        # aligns; write `${n:5d}` or `${n:>5}` to get the other one.
        a = align or ('>' if numeric else '<')
        return CallExpr(self._fmt_pad_helper(),
                        [node, Literal('int', width),
                         Literal('string', fill or ('0' if zero else ' ')),
                         Literal('int', {'<': 0, '^': 1, '>': 2}[a])],
                        line=line)

    def _fmt_num_helper(self) -> str:
        """number -> string with a fixed number of decimals, optionally grouped.

        Deliberately integer arithmetic after the one round(): scaling to an
        int and splitting it means the digits come from to_string(int), which
        every backend agrees on, rather than from float formatting, which they
        do not. The cost is that a magnitude beyond int64 once scaled by
        10^prec overflows — formatting is not the tool for those.
        """
        name = '__cryo_fmt_num'
        if name in self.user_defined_fns:
            return name
        self.user_defined_fns.add(name)
        v, sign, a, scale, i, n, ip, fp, out = (
            'v', '__f_sign', '__f_a', '__f_scale', '__f_i',
            '__f_n', '__f_ip', '__f_fp', '__f_out')
        body = [
            VarDecl('string', sign, Literal('string', '')),
            VarDecl('number', a, Identifier(v)),
            If(BinaryExpr('<', Identifier(a), Literal('float', 0.0)),
               [Assignment(sign, Literal('string', '-')),
                Assignment(a, BinaryExpr('-', Literal('float', 0.0),
                                         Identifier(a)))],
               None),
            VarDecl('int', scale, Literal('int', 1)),
            For(VarDecl('int', i, Literal('int', 0)),
                BinaryExpr('<', Identifier(i), Identifier('prec')),
                Increment('++', i),
                [Assignment(scale, BinaryExpr('*', Identifier(scale),
                                              Literal('int', 10)))]),
            VarDecl('int', n, CallExpr('to_int', [CallExpr('round', [
                BinaryExpr('*', Identifier(a),
                           CallExpr('to_number', [Identifier(scale)]))])])),
            VarDecl('int', ip, BinaryExpr('/', Identifier(n), Identifier(scale))),
            VarDecl('int', fp, BinaryExpr('%', Identifier(n), Identifier(scale))),
            VarDecl('string', out, CallExpr('to_string', [Identifier(ip)])),
            If(BinaryExpr('==', Identifier('group'), Literal('int', 1)),
               [Assignment(out, CallExpr(self._fmt_group_helper(),
                                         [Identifier(out)]))],
               None),
            # The fraction needs leading zeros (0.5 at prec 2 is ".50", not
            # ".5"), and the obvious pad_start() is one of the builtins the C
            # backend refuses. scale + fp always has exactly prec+1 digits —
            # fp < scale and scale is 10^prec — so dropping the leading '1'
            # leaves the zero-padded fraction, using only arithmetic and
            # substr. That keeps `${x:.2f}` and `${x:,.2f}` working on C too.
            If(BinaryExpr('>', Identifier('prec'), Literal('int', 0)),
               [Assignment(out, BinaryExpr('+', BinaryExpr('+',
                   Identifier(out), Literal('string', '.')),
                   CallExpr('substr', [
                       CallExpr('to_string', [BinaryExpr('+', Identifier(scale),
                                                         Identifier(fp))]),
                       Literal('int', 1), Identifier('prec')])))],
               None),
            Return(BinaryExpr('+', Identifier(sign), Identifier(out))),
        ]
        self.synthetic_fns.append(
            FunctionDecl(name, [('number', v), ('int', 'prec'), ('int', 'group')],
                         'string', body))
        return name

    def _fmt_group_helper(self) -> str:
        """Insert ',' every three digits. Takes a bare digit run — no sign and
        no decimal point — because index_of() is arrays-only, so a helper that
        had to *find* the parts could not be written from the builtins."""
        name = '__cryo_fmt_group'
        if name in self.user_defined_fns:
            return name
        self.user_defined_fns.add(name)
        s, out, c, i = 's', '__g_out', '__g_c', '__g_i'
        body = [
            VarDecl('string', out, Literal('string', '')),
            VarDecl('int', c, Literal('int', 0)),
            For(VarDecl('int', i, BinaryExpr('-', CallExpr('len', [Identifier(s)]),
                                             Literal('int', 1))),
                BinaryExpr('>=', Identifier(i), Literal('int', 0)),
                Increment('--', i),
                [Assignment(out, BinaryExpr('+',
                    CallExpr('substr', [Identifier(s), Identifier(i),
                                        Literal('int', 1)]),
                    Identifier(out))),
                 Assignment(c, BinaryExpr('+', Identifier(c), Literal('int', 1))),
                 If(BinaryExpr('&&',
                        BinaryExpr('==', BinaryExpr('%', Identifier(c),
                                                    Literal('int', 3)),
                                   Literal('int', 0)),
                        BinaryExpr('>', Identifier(i), Literal('int', 0))),
                    [Assignment(out, BinaryExpr('+', Literal('string', ','),
                                                Identifier(out)))],
                    None)]),
            Return(Identifier(out)),
        ]
        self.synthetic_fns.append(
            FunctionDecl(name, [('string', s)], 'string', body))
        return name

    def _fmt_pad_helper(self) -> str:
        """Pad to `width` with `fill`; align 0=left, 1=center, 2=right.

        Not pad_start/pad_end: those cannot centre, and centring needs the
        extra character to land on the same side on every backend (the right,
        as in Python)."""
        name = '__cryo_fmt_pad'
        if name in self.user_defined_fns:
            return name
        self.user_defined_fns.add(name)
        s, n, l = 's', '__p_n', '__p_l'
        body = [
            VarDecl('int', n, BinaryExpr('-', Identifier('width'),
                                         CallExpr('len', [Identifier(s)]))),
            If(BinaryExpr('<=', Identifier(n), Literal('int', 0)),
               [Return(Identifier(s))], None),
            If(BinaryExpr('==', Identifier('align'), Literal('int', 0)),
               [Return(BinaryExpr('+', Identifier(s),
                                  CallExpr('repeat', [Identifier('fill'),
                                                      Identifier(n)])))], None),
            If(BinaryExpr('==', Identifier('align'), Literal('int', 2)),
               [Return(BinaryExpr('+',
                                  CallExpr('repeat', [Identifier('fill'),
                                                      Identifier(n)]),
                                  Identifier(s)))], None),
            VarDecl('int', l, BinaryExpr('/', Identifier(n), Literal('int', 2))),
            Return(BinaryExpr('+', BinaryExpr('+',
                CallExpr('repeat', [Identifier('fill'), Identifier(l)]),
                Identifier(s)),
                CallExpr('repeat', [Identifier('fill'),
                                    BinaryExpr('-', Identifier(n),
                                               Identifier(l))]))),
        ]
        self.synthetic_fns.append(
            FunctionDecl(name, [('string', s), ('int', 'width'),
                                ('string', 'fill'), ('int', 'align')],
                         'string', body))
        return name

    def _fmt_zero_helper(self) -> str:
        """Left-pad with zeros, keeping a leading '-' in front of them."""
        name = '__cryo_fmt_zero'
        if name in self.user_defined_fns:
            return name
        self.user_defined_fns.add(name)
        s, sign, body_v = 's', '__z_sign', '__z_body'
        body = [
            If(BinaryExpr('>=', CallExpr('len', [Identifier(s)]),
                          Identifier('width')),
               [Return(Identifier(s))], None),
            VarDecl('string', sign, Literal('string', '')),
            VarDecl('string', body_v, Identifier(s)),
            If(CallExpr('starts_with', [Identifier(s), Literal('string', '-')]),
               [Assignment(sign, Literal('string', '-')),
                Assignment(body_v, CallExpr('substr', [
                    Identifier(s), Literal('int', 1),
                    BinaryExpr('-', CallExpr('len', [Identifier(s)]),
                               Literal('int', 1))]))],
               None),
            Return(BinaryExpr('+', Identifier(sign),
                              CallExpr('pad_start', [
                                  Identifier(body_v),
                                  BinaryExpr('-', Identifier('width'),
                                             CallExpr('len', [Identifier(sign)])),
                                  Literal('string', '0')]))),
        ]
        self.synthetic_fns.append(
            FunctionDecl(name, [('string', s), ('int', 'width')],
                         'string', body))
        return name

    # ── return ──────────────────────────────────────────────

    def _return(self):
        self._expect(TokenType.RETURN)
        if self._match(TokenType.SEMICOLON, TokenType.RBRACE):
            self._opt_semi()
            return Return(None)
        if self._match(TokenType.MATCH):
            node = self._match_expr(Return)
            self._opt_semi()
            return node
        val = self._expr()
        self._opt_semi()
        return Return(val)

    # ── if ──────────────────────────────────────────────────

    def _if(self):
        self._expect(TokenType.IF)
        self._expect(TokenType.LPAREN)
        cond = self._expr()
        self._expect(TokenType.RPAREN)
        then = self._block()
        else_ = None
        if self._match(TokenType.ELSE):
            self._advance()
            else_ = [self._if()] if self._match(TokenType.IF) else self._block()
        return If(cond, then, else_)

    # ── while ───────────────────────────────────────────────

    def _while(self):
        self._expect(TokenType.WHILE)
        self._expect(TokenType.LPAREN)
        cond = self._expr()
        self._expect(TokenType.RPAREN)
        return While(cond, self._block())

    # ── do / while ──────────────────────────────────────────

    def _do_while(self):
        self._expect(TokenType.DO)
        body = self._block()
        self._expect(TokenType.WHILE)
        self._expect(TokenType.LPAREN)
        cond = self._expr()
        self._expect(TokenType.RPAREN)
        self._opt_semi()
        return DoWhile(body, cond)

    # ── for  (classic or for-each) ─────────────────────────

    def _is_foreach(self) -> bool:
        """Returns True if the current for(...) loop header is a for-each / iterator loop (contains 'in' before ';' or header-closing ')')."""
        save = self.pos
        depth = 0
        res = False
        while self.pos < len(self.tokens):
            t = self.tokens[self.pos].type
            if t == TokenType.LPAREN:
                depth += 1
            elif t == TokenType.RPAREN:
                depth -= 1
                if depth < 0:
                    break
            elif t == TokenType.SEMICOLON:
                if depth == 0:
                    break
            elif t == TokenType.IN:
                if depth <= 1:
                    res = True
                    break
            elif t == TokenType.EOF:
                break
            self.pos += 1
        self.pos = save
        return res

    def _parse_for_vars(self):
        """Parses loop variables before 'in':
        (int i) or (int i, string v) or (i, v) or ((i, v)) etc."""
        has_outer_paren = False
        if self._match(TokenType.LPAREN):
            self._advance()
            has_outer_paren = True

        vars_list = []
        while True:
            vtype = 'any'
            save = self.pos
            try:
                parsed_t = self._parse_type()
                if self._match(TokenType.IDENT):
                    vtype = parsed_t
                    vname = self._advance().value
                else:
                    self.pos = save
                    vname = self._expect(TokenType.IDENT).value
            except ParseError:
                self.pos = save
                vname = self._expect(TokenType.IDENT).value

            vars_list.append((vtype, vname))
            if self._match(TokenType.COMMA):
                self._advance()
            else:
                break

        if has_outer_paren and self._match(TokenType.RPAREN):
            self._advance()
        return vars_list

    def _desugar_pairs_loop(self, map_expr, t1, n1, t2, n2, body):
        """`for (k, v in m)` -> index the key list, look each key up.

        A temp for the map is only introduced when the expression could be
        re-evaluated; an identifier is bound directly. That is not just an
        optimisation: the temp used to be declared `any`, and an `any` value
        cannot be indexed or passed to keys() on the go backend, so binding one
        made the whole loop fail to compile there — which is why
        `for (k, v in pairs(m))` had never worked on go. Using the variable
        keeps its real type. The key list is typed from the key variable for
        the same reason.

        A map expression that is NOT an identifier (a call, an index) still
        needs the temp, and still hits that limitation on go until 11.31 lands.
        """
        k_type = t1 if t1 != 'any' else 'string'
        pre = []
        if isinstance(map_expr, Identifier):
            map_ref = map_expr
        else:
            map_var = f"__map_{self._gen_id()}"
            pre.append(VarDecl('any', map_var, map_expr))
            map_ref = Identifier(map_var)

        keys_var = f"__keys_{self._gen_id()}"
        idx_var  = f"__i_{self._gen_id()}"
        init_stmt = VarDecl('int', idx_var, Literal('int', 0))
        cond_expr = BinaryExpr('<', Identifier(idx_var),
                               CallExpr('len', [Identifier(keys_var)]))
        upd_stmt  = Assignment(idx_var, BinaryExpr('+', Identifier(idx_var),
                                                   Literal('int', 1)))
        v1_decl = VarDecl(k_type, n1,
                          IndexAccess(Identifier(keys_var), Identifier(idx_var)))
        v2_decl = VarDecl(t2, n2, IndexAccess(map_ref, Identifier(n1)))
        for_loop = For(init_stmt, cond_expr, upd_stmt, [v1_decl, v2_decl] + body)
        return Block(pre + [
            VarDecl(f"{k_type}[]", keys_var, CallExpr('keys', [map_ref])),
            for_loop,
        ])

    def _desugar_stream_loop(self, vtype, vname, call, body):
        """`for (string t in llm_stream(...))` -> a lazy while loop (11.17).

        Streaming deliberately does NOT use 11.5's `iter()` protocol: that
        returns a materialised collection, and waiting for every token before
        the loop body runs once is precisely what streaming exists to avoid.
        So the loop is driven by advance/read instead —

            int h = llm_stream(model, prompt, opts);
            while (llm_next(h)) { string t = llm_token(h); ... }

        The handle is an `int` on purpose: an `any` cannot cross a typed
        parameter on the go backend (11.31), and go is the only backend the
        LLM layer targets.
        """
        h = f"__stream_{self._gen_id()}"
        return Block([
            VarDecl('int', h, call),
            While(CallExpr('llm_next', [Identifier(h)], line=call.line),
                  [VarDecl(vtype if vtype != 'any' else 'string', vname,
                           CallExpr('llm_token', [Identifier(h)], line=call.line))]
                  + body),
        ])

    def _desugar_for_vars(self, vars_list, iterable, body):
        if len(vars_list) == 1:
            vtype, vname = vars_list[0]
            # 11.17 — a stream is consumed lazily, not as a collection
            if (isinstance(iterable, CallExpr)
                    and iterable.callee == 'llm_stream'
                    and 'llm_stream' not in self.user_defined_fns):
                return self._desugar_stream_loop(vtype, vname, iterable, body)
            # A LITERAL collection is bound to a typed local first, for the
            # three reasons in _bind_iterable. Reached by the plain statement
            # too, not just comprehensions: `for (int x in [1, 2, 3])` was
            # refused by the c backend ("expected expression before ')'" —
            # it has no inline array literal) and printed GARBAGE on cpp,
            # which dereferenced a temporary shared_ptr whose vector was
            # already freed. pyro, node and go were fine, so the two engines
            # that disagreed were the two nobody could test without a C
            # compiler.
            pre, iterable = self._bind_iterable(iterable, False)
            loop = ForEach(vtype, vname, iterable, body)
            return Block(pre + [loop]) if pre else loop

        t1, n1 = vars_list[0]
        t2, n2 = vars_list[1]

        # enumerate(coll)
        if isinstance(iterable, CallExpr) and iterable.callee == 'enumerate' and len(iterable.args) == 1:
            coll = iterable.args[0]
            # An identifier is used directly instead of being rebound: the temp
            # was declared `any`, and an `any` value can be neither indexed nor
            # passed to len() on the go backend, so `for (i, x in enumerate(xs))`
            # did not compile there. Same defect as the map form below.
            pre_coll = []
            if isinstance(coll, Identifier):
                coll_ref = coll
            else:
                coll_var = f"__coll_{self._gen_id()}"
                pre_coll = [VarDecl('any', coll_var, coll)]
                coll_ref = Identifier(coll_var)
            idx_var  = f"__i_{self._gen_id()}"
            init_stmt = VarDecl('int', idx_var, Literal('int', 0))
            cond_expr = BinaryExpr('<', Identifier(idx_var), CallExpr('len', [coll_ref]))
            upd_stmt  = Assignment(idx_var, BinaryExpr('+', Identifier(idx_var), Literal('int', 1)))
            v1_decl = VarDecl(t1 if t1 != 'any' else 'int', n1, Identifier(idx_var))
            v2_decl = VarDecl(t2, n2, IndexAccess(coll_ref, Identifier(idx_var)))
            loop_body = [v1_decl, v2_decl] + body
            for_loop  = For(init_stmt, cond_expr, upd_stmt, loop_body)
            return Block(pre_coll + [for_loop])

        # pairs(m)  — and, since 11.5, a bare map: `for (k, v in m)`.
        # Two loop variables mean key/value. The parser has no types, so it
        # cannot tell a map from an array here; `enumerate(xs)` above stays the
        # form for an array, and a map is what the two-variable form means.
        # Handing an array to it fails in keys(), which says so.
        if isinstance(iterable, CallExpr) and iterable.callee == 'pairs' and len(iterable.args) == 1:
            return self._desugar_pairs_loop(iterable.args[0], t1, n1, t2, n2, body)
        if len(vars_list) == 2:
            return self._desugar_pairs_loop(iterable, t1, n1, t2, n2, body)

        # generic tuple iteration (3+ variables): item[0], item[1], item[2]…
        coll_var = f"__coll_{self._gen_id()}"
        item_var = f"__item_{self._gen_id()}"
        decls = []
        for idx, (vt, vn) in enumerate(vars_list):
            decls.append(VarDecl(vt, vn, IndexAccess(Identifier(item_var), Literal('int', idx))))
        loop_body = decls + body
        foreach_loop = ForEach('any', item_var, Identifier(coll_var), loop_body)
        return Block([VarDecl('any', coll_var, iterable), foreach_loop])

    def _for(self):
        self._expect(TokenType.FOR)
        self._expect(TokenType.LPAREN)

        if self._is_foreach():
            vars_list = self._parse_for_vars()
            self._expect(TokenType.IN)
            iterable = self._no_range()
            # range form:  for (int i in start .. end)  /  .. = (inclusive)
            if self._match(TokenType.RANGE, TokenType.RANGE_INCL):
                if len(vars_list) != 1:
                    raise ParseError(f"[Syntax Error] Line {self._cur().line}: range loop requires a single variable")
                vtype, vname = vars_list[0]
                inclusive = self._advance().type == TokenType.RANGE_INCL
                end = self._no_range()
                self._expect(TokenType.RPAREN)
                body = self._block()
                return self._desugar_range(vtype, vname, iterable, end, inclusive, body)
            self._expect(TokenType.RPAREN)
            body = self._block()
            return self._desugar_for_vars(vars_list, iterable, body)

        init = None
        if not self._match(TokenType.SEMICOLON):
            if self._match(*TYPE_TOKENS) or (self._match(TokenType.IDENT)
                                             and self._peek().type == TokenType.IDENT):
                init = self._var_decl(semi=False)
            elif self._match(TokenType.IDENT) and self._peek().type in COMPOUND_OPS:
                init = self._compound(semi=False)
            elif self._match(TokenType.IDENT) and self._peek().type == TokenType.ASSIGN:
                init = self._assign(semi=False)
            else:
                init_line = self._cur().line
                init = self._expr()
                if isinstance(init, FieldAccess):
                    if self._match(TokenType.ASSIGN):
                        self._advance()
                        init = FieldAssignment(init.obj, init.field, self._expr(), line=init_line)
                    elif self._match(*COMPOUND_OPS):
                        op_tok = self._advance()
                        init = FieldAssignment(init.obj, init.field, BinaryExpr(op_tok.value[:-1], init, self._expr()), line=init_line)
                    elif self._match(TokenType.PLUS_PLUS, TokenType.MINUS_MINUS):
                        op_tok = self._advance()
                        bin_op = '+' if op_tok.type == TokenType.PLUS_PLUS else '-'
                        init = FieldAssignment(init.obj, init.field, BinaryExpr(bin_op, init, Literal('int', 1)), line=init_line)
        self._expect(TokenType.SEMICOLON)

        cond = None
        if not self._match(TokenType.SEMICOLON):
            cond = self._expr()
        self._expect(TokenType.SEMICOLON)

        update = None
        if not self._match(TokenType.RPAREN):
            if self._match(TokenType.IDENT) and self._peek().type in COMPOUND_OPS:
                update = self._compound(semi=False)
            elif self._match(TokenType.IDENT) and self._peek().type in (TokenType.PLUS_PLUS, TokenType.MINUS_MINUS):
                update = self._increment()
            elif self._match(TokenType.IDENT) and self._peek().type == TokenType.ASSIGN:
                update = self._assign(semi=False)
            else:
                upd_line = self._cur().line
                update = self._expr()
                if isinstance(update, FieldAccess):
                    if self._match(TokenType.ASSIGN):
                        self._advance()
                        update = FieldAssignment(update.obj, update.field, self._expr(), line=upd_line)
                    elif self._match(*COMPOUND_OPS):
                        op_tok = self._advance()
                        update = FieldAssignment(update.obj, update.field, BinaryExpr(op_tok.value[:-1], update, self._expr()), line=upd_line)
                    elif self._match(TokenType.PLUS_PLUS, TokenType.MINUS_MINUS):
                        op_tok = self._advance()
                        bin_op = '+' if op_tok.type == TokenType.PLUS_PLUS else '-'
                        update = FieldAssignment(update.obj, update.field, BinaryExpr(bin_op, update, Literal('int', 1)), line=upd_line)

        self._expect(TokenType.RPAREN)
        return For(init, cond, update, self._block())

    def _desugar_range(self, vtype, vname, start, end, inclusive, body):
        """Lower `for (int i in a .. b)` to the equivalent counted loop.

        Exclusive `..` uses `i < b`; inclusive `..=` uses `i <= b`. The bound is
        part of the loop condition (re-evaluated each iteration), exactly as if
        the programmer had written the classic `for (int i = a; i < b; ...)`.
        Range loops require an integer loop variable."""
        if vtype != 'int':
            raise ParseError(
                f"[Syntax Error] Line {self._cur().line}: range loop variable must be "
                f"'int', got '{vtype}'")
        op = '<=' if inclusive else '<'
        init   = VarDecl('int', vname, start)
        cond   = BinaryExpr(op, Identifier(vname), end)
        update = Assignment(vname, BinaryExpr('+', Identifier(vname), Literal('int', 1)))
        return For(init, cond, update, body)

    # ── try ─────────────────────────────────────────────────

    def _try(self):
        self._expect(TokenType.TRY)
        try_body = self._block()
        catch_type = catch_name = catch_body = finally_body = None
        if self._match(TokenType.CATCH):
            self._advance()
            self._expect(TokenType.LPAREN)
            catch_type = self._parse_type()
            catch_name = self._expect(TokenType.IDENT).value
            self._expect(TokenType.RPAREN)
            catch_body = self._block()
        if self._match(TokenType.FINALLY):
            self._advance()
            finally_body = self._block()
        if catch_body is None:
            # Without a catch, what is thrown goes on after the finally. Said
            # here once: the backends disagreed — pyro, C and C++ swallowed it,
            # and node wrote a program that did not parse.
            catch_type, catch_name = 'any', '__exc'
            catch_body = [CallExpr('throw', [Identifier('__exc')])]
        return TryCatch(try_body, catch_type, catch_name, catch_body, finally_body)

    # ── switch ──────────────────────────────────────────────

    def _switch(self):
        self._expect(TokenType.SWITCH)
        self._expect(TokenType.LPAREN)
        subject = self._expr()
        self._expect(TokenType.RPAREN)
        self._expect(TokenType.LBRACE)
        cases = []
        default_body = None
        while not self._match(TokenType.RBRACE, TokenType.EOF):
            if self._match(TokenType.CASE):
                values = []
                while self._match(TokenType.CASE):
                    self._advance()
                    values.append(self._expr())
                    self._expect(TokenType.COLON)
                body = self._case_body()
                cases.append(SwitchCase(values, body))
            elif self._match(TokenType.DEFAULT):
                self._advance()
                self._expect(TokenType.COLON)
                default_body = self._case_body()
            else:
                tok = self._cur()
                raise ParseError(
                    f"[Syntax Error] Line {tok.line}: Expected 'case' or 'default' in switch, "
                    f"got {tok.type.name} ({tok.value!r})"
                )
        self._expect(TokenType.RBRACE)
        return Switch(subject, cases, default_body)

    def _case_body(self):
        # 13.6 — same containment as _body, but a switch arm ends at the next
        # `case`/`default` as well as at the `}`, so recovery must stop there
        # too or a broken statement swallows the following arm.
        ends = (TokenType.CASE, TokenType.DEFAULT)
        stmts = []
        while not self._match(*ends, TokenType.RBRACE, TokenType.EOF):
            before = self.pos
            try:
                st = self._stmt()
                if isinstance(st, list):
                    stmts.extend(st)
                else:
                    stmts.append(st)
            except ParseError as e:
                if not self._record(e, before):
                    break
                self._sync_in_body(before, stops=ends)
        return stmts

    # ── match ───────────────────────────────────────────────

    def _defer(self):
        """Parse `defer { ... }` or `defer stmt;` — lowered at scope/function exit (LIFO)."""
        dtok = self._expect(TokenType.DEFER)
        if self._match(TokenType.LBRACE):
            stmts = self._block()
        else:
            st = self._stmt()
            stmts = st if isinstance(st, list) else [st]
        return _DeferMarker(stmts, line=dtok.line)

    def _destructure_array(self):
        """Parse `[T a, T b, ...T[] rest] = expr;` — desugared to typed VarDecls."""
        ltok = self._expect(TokenType.LBRACKET)
        bindings = []  # list of (kind: 'elem'|'skip'|'rest', vtype, vname)
        seen_rest = False
        while not self._match(TokenType.RBRACKET, TokenType.EOF):
            if seen_rest:
                raise ParseError(
                    f"[Syntax Error] Line {self._cur().line}: rest binding `...` "
                    f"must be the last item in array destructuring")
            if self._match(TokenType.RANGE) and self._peek().type == TokenType.DOT:
                self._advance()
                self._advance()
                rtype = self._parse_type()
                rname = self._expect(TokenType.IDENT).value
                bindings.append(('rest', rtype, rname))
                seen_rest = True
            elif self._match(TokenType.IDENT) and self._cur().value == '_' and self._peek().type in (TokenType.COMMA, TokenType.RBRACKET):
                self._advance()
                bindings.append(('skip', None, '_'))
            else:
                vtype = self._parse_type()
                vname = self._expect(TokenType.IDENT).value
                bindings.append(('elem', vtype, vname))
            if self._match(TokenType.COMMA):
                self._advance()
            elif not self._match(TokenType.RBRACKET):
                t = self._cur()
                raise ParseError(
                    f"[Syntax Error] Line {t.line}: expected ',' or ']' in array "
                    f"destructuring, got {t.type.name} ({t.value!r})")
        self._expect(TokenType.RBRACKET)
        self._expect(TokenType.ASSIGN)
        rhs = self._expr()
        self._opt_semi()
        elem_types = {bt for kind, bt, _ in bindings if kind == 'elem' and bt}
        for kind, bt, _ in bindings:
            if kind == 'rest' and bt and bt.endswith('[]'):
                elem_types.add(bt[:-2])
        if len(elem_types) == 1:
            arr_type = next(iter(elem_types)) + '[]'
        else:
            arr_type = self._static_type(rhs) or 'any'
        tmp = f"__dst_{self._gen_id()}"
        out = [VarDecl(arr_type, tmp, rhs)]
        out[0].line = ltok.line
        idx = 0
        for kind, bt, bn in bindings:
            if kind == 'skip':
                idx += 1
            elif kind == 'elem':
                vd = VarDecl(bt, bn, IndexAccess(Identifier(tmp), Literal('int', idx)))
                vd.line = ltok.line
                out.append(vd)
                self._note_decl(bn, bt)
                idx += 1
            elif kind == 'rest':
                vd = VarDecl(bt, bn, CallExpr('slice', [
                    Identifier(tmp), Literal('int', idx), CallExpr('len', [Identifier(tmp)])
                ], line=ltok.line))
                vd.line = ltok.line
                out.append(vd)
                self._note_decl(bn, bt)
        return out

    def _is_struct_destructure_ahead(self) -> bool:
        """True if `{ ... }` is immediately followed by `=` (struct/map destructuring)."""
        i = self.pos
        n = len(self.tokens)
        depth = 0
        while i < n:
            t = self.tokens[i].type
            if t == TokenType.LBRACE:
                depth += 1
            elif t == TokenType.RBRACE:
                depth -= 1
                if depth == 0:
                    return (i + 1 < n and self.tokens[i + 1].type == TokenType.ASSIGN)
            elif t == TokenType.EOF:
                return False
            i += 1
        return False

    def _destructure_struct(self):
        """Parse `{T field, T other: alias} = expr;` -> typed VarDecls reading fields."""
        ltok = self._expect(TokenType.LBRACE)
        bindings = []  # (vtype, field_name, local_name)
        while not self._match(TokenType.RBRACE, TokenType.EOF):
            vtype = self._parse_type()
            fname = self._expect(TokenType.IDENT).value
            lname = fname
            if self._match(TokenType.COLON):
                self._advance()
                lname = self._expect(TokenType.IDENT).value
            bindings.append((vtype, fname, lname))
            if self._match(TokenType.COMMA):
                self._advance()
            elif not self._match(TokenType.RBRACE):
                t = self._cur()
                raise ParseError(
                    f"[Syntax Error] Line {t.line}: expected ',' or '}}' in struct "
                    f"destructuring, got {t.type.name} ({t.value!r})")
        self._expect(TokenType.RBRACE)
        self._expect(TokenType.ASSIGN)
        rhs = self._expr()
        self._opt_semi()
        out = []
        if isinstance(rhs, Identifier):
            recv = rhs
        else:
            t = self._static_type(rhs) or 'any'
            tmp = f"__sdst_{self._gen_id()}"
            vd0 = VarDecl(t, tmp, rhs)
            vd0.line = ltok.line
            out.append(vd0)
            recv = Identifier(tmp)
        for vt, fname, lname in bindings:
            vd = VarDecl(vt, lname, FieldAccess(recv, fname))
            vd.line = ltok.line
            out.append(vd)
            self._note_decl(lname, vt)
        return out

    def _parse_match_atom_lit(self):
        """Parse a literal (optionally signed numeric) inside a value/range match pattern."""
        t = self._cur()
        if t.type == TokenType.MINUS and self._peek().type in (TokenType.INT_LIT, TokenType.FLOAT_LIT):
            self._advance()
            nt = self._advance()
            if nt.type == TokenType.INT_LIT:
                return Literal('int', -int(nt.value))
            return Literal('float', -float(nt.value))
        if t.type == TokenType.INT_LIT:
            self._advance()
            return Literal('int', int(t.value))
        if t.type == TokenType.FLOAT_LIT:
            self._advance()
            return Literal('float', float(t.value))
        if t.type == TokenType.STR_LIT:
            self._advance()
            return self._string_literal(t.value, t.line)
        if t.type == TokenType.BOOL_LIT:
            self._advance()
            return Literal('bool', t.value == 'true')
        if t.type == TokenType.NULL:
            self._advance()
            return Literal('null', None)
        return None

    def _parse_match_core(self, wrap_fn=None):
        """Unified match parser for both tagged-enum `match` AND scalar/range/OR
        value `match` (statement or expression)."""
        m_tok = self._expect(TokenType.MATCH)
        subject = self._expr()
        self._expect(TokenType.LBRACE)
        arms = []
        while not self._match(TokenType.RBRACE, TokenType.EOF):
            arm_line = self._cur().line
            pats = []
            while True:
                lit = self._parse_match_atom_lit()
                if lit is not None:
                    if self._match(TokenType.RANGE, TokenType.RANGE_INCL):
                        inc = self._advance().type == TokenType.RANGE_INCL
                        hi = self._parse_match_atom_lit()
                        if hi is None:
                            raise ParseError(
                                f"[Syntax Error] Line {self._cur().line}: expected upper bound literal in match range pattern")
                        pats.append(('range', lit, hi, inc))
                    else:
                        pats.append(('lit', lit))
                else:
                    pat_tok = self._expect(TokenType.IDENT)
                    pname = pat_tok.value
                    if self._match(TokenType.COLON_COLON):      # `geo::Ok(v) =>`
                        self._advance()
                        pname += '::' + self._expect(TokenType.IDENT).value
                    if pname == '_':
                        pats.append(('wild',))
                    elif self._match(TokenType.LPAREN):
                        self._advance()
                        pvars = []
                        while not self._match(TokenType.RPAREN, TokenType.EOF):
                            pvars.append(self._expect(TokenType.IDENT).value)
                            if self._match(TokenType.COMMA):
                                self._advance()
                        self._expect(TokenType.RPAREN)
                        pats.append(('enum', pname, pvars))
                    else:
                        pats.append(('ident', pname))
                if self._match(TokenType.PIPE):
                    self._advance()
                    continue
                break
            guard = self._match_guard() if self._match(TokenType.IF) else None
            self._expect(TokenType.FAT_ARROW)
            if wrap_fn is not None:
                if self._match(TokenType.LBRACE):
                    body = self._arm_block(wrap_fn)
                elif self._match(TokenType.MATCH):
                    body = [self._parse_match_core(wrap_fn)]
                else:
                    line = self._cur().line
                    body = [wrap_fn(self._expr())]
                    body[0].line = line
                if self._match(TokenType.COMMA, TokenType.SEMICOLON):
                    self._advance()
            else:
                if self._match(TokenType.LBRACE):
                    body = self._block()
                else:
                    st = self._stmt()
                    body = st if isinstance(st, list) else [st]
                if self._match(TokenType.COMMA):
                    self._advance()
            arms.append((pats, guard, body, arm_line))
        self._expect(TokenType.RBRACE)

        is_value_match = any(p[0] in ('lit', 'range') for pats, _g, _b, _l in arms for p in pats)
        for pats, _g, _b, arm_line in arms:
            if is_value_match and len(pats) > 1 and any(p[0] in ('enum', 'ident') for p in pats):
                raise ParseError(
                    f"[Syntax Error] Line {arm_line}: a name cannot be one of the "
                    f"alternatives of an arm in a match on values")
        if not is_value_match:
            # `VERDE | AZUL => …` on constructors: one case for each, as if the
            # arm had been written twice. `_` among them is the whole arm.
            import copy
            arms = [([p], copy.deepcopy(g), copy.deepcopy(b), ln)
                    for pats, g, b, ln in arms
                    for p in ([('wild',)] if ('wild',) in pats else pats)] \
                if any(len(pats) > 1 for pats, _g, _b, _l in arms) else arms
        if not is_value_match:
            cases = []
            for pats, guard, body, arm_line in arms:
                p = pats[0]
                if p[0] == 'wild':
                    cases.append(MatchCase('_', [], body, arm_line, guard))
                elif p[0] == 'enum':
                    cases.append(MatchCase(p[1], p[2], body, arm_line, guard))
                else:
                    cases.append(MatchCase(p[1], [], body, arm_line, guard))
            return self._lower_match_guards(subject, cases, m_tok.line)

        # Value / range / OR pattern match -> clean if/else-if chain across all backends
        subj_type = self._static_type(subject)
        if not subj_type:
            for pats, _g, _b, _l in arms:
                for p in pats:
                    if p[0] == 'range':
                        subj_type = 'int' if p[1].kind == 'int' else 'number'
                        break
                    if p[0] == 'lit' and isinstance(p[1], Literal) and p[1].kind != 'null':
                        subj_type = 'number' if p[1].kind == 'float' else p[1].kind
                        break
                if subj_type:
                    break
        subj_type = subj_type or 'any'
        pre = []
        if isinstance(subject, Identifier):
            subj_ref = subject
        else:
            tname = f"__match_{self._gen_id()}"
            vd = VarDecl(subj_type, tname, subject)
            vd.line = m_tok.line
            pre.append(vd)
            subj_ref = Identifier(tname)

        def _pat_cond(p):
            if p[0] == 'lit':
                return BinaryExpr('==', subj_ref, p[1])
            if p[0] == 'range':
                lo, hi, inc = p[1], p[2], p[3]
                hi_op = '<=' if inc else '<'
                return BinaryExpr('&&', BinaryExpr('>=', subj_ref, lo), BinaryExpr(hi_op, subj_ref, hi))
            return Literal('bool', True)          # `1 | _`

        def _build_chain(idx):
            if idx >= len(arms):
                return []
            pats, guard, body, arm_line = arms[idx]
            rest = _build_chain(idx + 1)
            # Wildcard or scalar variable binding arm
            if len(pats) == 1 and pats[0][0] in ('wild', 'ident'):
                # `n if n < 0 => …`: the name is of this arm alone. Declared
                # around the test it hid, in the arms after it, whatever had
                # that name before — the subject itself in `match n { n if … }`.
                name = pats[0][1] if pats[0][0] == 'ident' else subj_ref.name
                if name != subj_ref.name:
                    bvd = VarDecl('var', name, subj_ref)
                    bvd.line = arm_line
                    own = any(isinstance(b, VarDecl) and b.name == name for b in body)
                    body = [bvd] + ([Block(body)] if own else body)
                    guard = _with_name(guard, name, subj_ref)
                if guard is not None:
                    node = If(guard, body, rest if rest else None)
                    node.line = arm_line
                    return [node]
                return body
            conds = [_pat_cond(p) for p in pats]
            cond = conds[0]
            for c in conds[1:]:
                cond = BinaryExpr('||', cond, c)
            if guard is not None:
                cond = BinaryExpr('&&', cond, guard)
            node = If(cond, body, rest if rest else None)
            node.line = arm_line
            return [node]

        chain = _build_chain(0)
        if pre:
            blk = Block(pre + chain)
            blk.line = m_tok.line
            return blk
        if len(chain) == 1:
            return chain[0]
        blk = Block(chain)
        blk.line = m_tok.line
        return blk

    def _match_expr(self, wrap_fn):
        """Lower `match subject { ... }` expression into statement form via `wrap_fn`."""
        def put(value):
            # `Err(e) => throw(e)` gives nothing: it leaves. Nor does a `print`,
            # and what the variable holds then is what it began with.
            if isinstance(value, CallExpr) and value.callee not in self.user_defined_fns:
                if value.callee == 'print' and wrap_fn is Return:
                    return Block([value, Return(None)])
                if value.callee in ('throw', 'pyro_exit', 'print'):
                    return value
            return wrap_fn(value)
        return self._parse_match_core(put)

    def _arm_block(self, wrap_fn):
        """`{ stmts; value }`: an arm written as a block gives its last expression.

        A statement cannot begin with `"a"` or `k * 2`, so what comes last is
        tried as an expression first, and it is one if the block ends there.
        """
        self._expect(TokenType.LBRACE)
        stmts = []
        while not self._match(TokenType.RBRACE, TokenType.EOF):
            line = self._cur().line
            if self._cur().type not in (TokenType.LBRACE, TokenType.IF, TokenType.MATCH):
                pos, made = self.pos, len(self.synthetic_fns)
                known = set(self.user_defined_fns)
                try:
                    value = self._expr()
                    if self._match(TokenType.SEMICOLON):
                        self._advance()
                    if self._match(TokenType.RBRACE):
                        last = wrap_fn(value)
                        last.line = line
                        stmts.append(last)
                        break
                except ParseError:
                    pass
                self.pos = pos
                del self.synthetic_fns[made:]
                self.user_defined_fns = known
            st = self._stmt()
            stmts.extend(st if isinstance(st, list) else [st])
        self._expect(TokenType.RBRACE)
        return stmts

    def _match_stmt(self):
        return self._parse_match_core(None)

    # ── match guards: `Ok(v) if v > 0 => ...`  (roadmap 11.4) ──

    def _match_guard(self):
        """Parse `if <expr>` sitting between a pattern and its `=>`.

        The guard's tokens are sliced out and parsed by a sub-parser rather than
        read inline, because a lambda is detected by "balanced parens followed
        by `=>`" — so `Ok(v) if (n > 0) => ...` read inline would be taken for a
        lambda parameter list. Cutting the stream at the terminating `=>` means
        the lookahead never sees it, and a real lambda inside a guard still
        works. Tightening the lambda heuristic instead would have had to tell
        `(int x)` from `(n)`, which it cannot do reliably.
        """
        from lexer import Lexer as _Lexer   # noqa: F401  (parity with above)
        if_tok = self._advance()                      # 'if'
        start = self.pos
        depth = 0
        while True:
            t = self._cur()
            if t.type == TokenType.EOF:
                raise ParseError(
                    f"[Syntax Error] Line {if_tok.line}: match guard without "
                    f"a following '=>'")
            if t.type in (TokenType.LPAREN, TokenType.LBRACKET, TokenType.LBRACE):
                depth += 1
            elif t.type in (TokenType.RPAREN, TokenType.RBRACKET, TokenType.RBRACE):
                depth -= 1
            elif t.type == TokenType.FAT_ARROW and depth == 0:
                break
            self._advance()
        toks = self.tokens[start:self.pos]
        if not toks:
            raise ParseError(
                f"[Syntax Error] Line {if_tok.line}: empty match guard — "
                f"'if' must be followed by a condition")
        toks = list(toks) + [Token(TokenType.EOF, '', if_tok.line, 0)]
        sub = Parser(toks)
        guard = sub._expr()
        if not sub._match(TokenType.EOF):
            bad = sub._cur()
            raise ParseError(
                f"[Syntax Error] Line {if_tok.line}: match guard has leftover "
                f"input starting at {bad.type.name} ({bad.value!r})")
        for fn in sub.synthetic_fns:      # a guard may contain a lambda/range
            if fn.name not in self.user_defined_fns:
                self.user_defined_fns.add(fn.name)
                self.synthetic_fns.append(fn)
        return guard

    def _lower_match_guards(self, subject, cases, line: int):
        """Rewrite guards into `if` chains, so no backend has to know about them.

        A guard needs "test, and if it fails try the next case", which `match`
        cannot express — it dispatches on the constructor. But every case with
        the SAME constructor binds the same payload, so they can be collapsed
        into one case whose body is an if/else chain over the guards. The
        subject is still evaluated exactly once.

        Falling off the end of a group lands in the `_` case's body, which is
        therefore copied into the chain's final else.
        """
        if not any(c.guard is not None for c in cases):
            return MatchStatement(subject, cases, line)   # untouched

        import copy
        order, groups = [], {}
        for c in cases:
            if c.pattern_name not in groups:
                groups[c.pattern_name] = []
                order.append(c.pattern_name)
            groups[c.pattern_name].append(c)

        wildcard = groups.get('_', [])
        wild_fallthrough = None
        for c in wildcard:
            if c.guard is None:
                wild_fallthrough = c.body

        out = []
        for name in order:
            if name == '_':
                continue                       # emitted last, below
            grp = groups[name]
            if len(grp) == 1 and grp[0].guard is None:
                out.append(grp[0])
                continue
            out.append(self._merge_guarded(name, grp, wild_fallthrough, copy))
        if wildcard:
            out.append(self._merge_guarded('_', wildcard, None, copy)
                       if len(wildcard) > 1 or wildcard[0].guard is not None
                       else wildcard[0])
        return MatchStatement(subject, out, line)

    def _merge_guarded(self, name, grp, fallthrough, copy):
        """One case per constructor, body = if/else chain over that group."""
        vars0 = grp[0].pattern_vars
        for c in grp[1:]:
            if c.pattern_vars != vars0:
                # Renaming the body would work, but silently rewriting user
                # identifiers is the kind of thing that goes wrong quietly.
                # Asking for one name costs the author nothing.
                raise ParseError(
                    f"[Syntax Error] Line {c.line}: guarded '{name}' cases in "
                    f"one match must bind the same name(s); this one binds "
                    f"{c.pattern_vars or ['nothing']} but the first binds "
                    f"{vars0 or ['nothing']}")
        for i, c in enumerate(grp[:-1]):
            if c.guard is None:
                raise ParseError(
                    f"[Syntax Error] Line {grp[i + 1].line}: this '{name}' case "
                    f"is unreachable — the unguarded '{name}' case on line "
                    f"{c.line} already matches everything. Put the guarded "
                    f"cases first")
        if grp[-1].guard is None:
            tail = grp[-1].body                       # the group's own default
            chain = grp[:-1]
        else:
            # every case guarded: fall through to the wildcard, if any
            tail = copy.deepcopy(fallthrough) if fallthrough else None
            chain = grp
        node = tail
        for c in reversed(chain):
            node = [If(c.guard, c.body, node)]
        return MatchCase(name, vars0, node or [], grp[0].line)

    # ── assert ──────────────────────────────────────────────

    def _assert(self):
        tok = self._expect(TokenType.ASSERT)
        self._expect(TokenType.LPAREN)
        cond = self._expr()
        msg = None
        if self._match(TokenType.COMMA):
            self._advance()
            msg = self._expr()
        self._expect(TokenType.RPAREN)
        self._opt_semi()
        return Assert(cond, msg, tok.line)

    # ── safe / unsafe ───────────────────────────────────────

    def _safety(self):
        is_safe = self._cur().type == TokenType.SAFE
        self._advance()
        body = self._block()
        return SafetyBlock(is_safe, body)

    # ── var decl / assign / compound / increment ────────────

    def _var_decl(self, semi=True):
        vtype = self._parse_type()
        name  = self._expect(TokenType.IDENT).value
        val   = None
        if self._match(TokenType.ASSIGN):
            self._advance()
            if semi and self._match(TokenType.MATCH):
                if vtype in ('var', 'let'):
                    raise ParseError(
                        f"[Syntax Error] Line {self._cur().line}: '{vtype} {name}' "
                        f"cannot take its type from a `match`: write the type")
                # The arms fill a variable of their own, and this one starts
                # from it: `int x = match x { … }` reads the x outside, and a
                # lambda may capture it, for nothing assigns it afterwards.
                made = f"{_MATCH_VALUE}{self._gen_id()}_{name}"
                m_stmt = self._match_expr(lambda e: Assignment(made, e))
                self._opt_semi()
                self._note_decl(name, vtype)
                return [VarDecl(vtype, made, None), m_stmt,
                        VarDecl(vtype, name, Identifier(made))]
            val = self._expr()
            # ISSUES/26 — `int[] ys = [f(x) for x in xs]` states the result
            # type, so the lowering does not have to guess it.
            self._retype_comprehension(val, vtype)
        if semi:
            self._opt_semi()
        self._note_decl(name, vtype)
        return VarDecl(vtype, name, val)

    def _assign(self, semi=True):
        name = self._expect(TokenType.IDENT).value
        self._expect(TokenType.ASSIGN)
        if semi and self._match(TokenType.MATCH):
            m_stmt = self._match_expr(lambda e: Assignment(name, e))
            self._opt_semi()
            return m_stmt
        val  = self._expr()
        if semi:
            self._opt_semi()
        return Assignment(name, val)

    def _compound(self, semi=True):
        name = self._expect(TokenType.IDENT).value
        op   = self._advance().value
        val  = self._expr()
        if semi:
            self._opt_semi()
        return CompoundAssignment(op, name, val)

    def _increment(self):
        name = self._expect(TokenType.IDENT).value
        op   = self._advance().value
        self._opt_semi()
        return Increment(op, name)

    # ── expressoes (precedencia crescente) ──────────────────

    def _expr(self):  return self._pipe()

    def _pipe(self):
        """Pipe operator: `x |> f` -> `f(x)`, `x |> f(a, b)` -> `f(x, a, b)`.

        Desugared entirely in the parser so all backends support pipelines
        uniformly with zero runtime overhead.
        """
        left = self._range()
        while self._match(TokenType.PIPE_GT):
            tok = self._advance()
            # `left |> f(a)` is read as the call `f(left, a)`: a builtin that
            # is checked or expanded as it is read has to see all its arguments
            if self._piped_call_ahead():
                name = self._advance().value
                self._advance()
                left = self._maybe_desugar_call(name, [left] + self._call_args(), tok.line)
                continue
            rhs = self._range()
            if isinstance(rhs, Identifier):
                # by the same door as a written call: `s |> parse_int` is a
                # builtin that only exists once something asks for it
                left = self._maybe_desugar_call(rhs.name, [left], tok.line)
            elif isinstance(rhs, CallExpr):
                left = CallExpr(rhs.callee, [left] + list(rhs.args),
                                line=rhs.line or tok.line, type_args=rhs.type_args)
            elif isinstance(rhs, MethodCallExpr):
                left = MethodCallExpr(rhs.obj, rhs.method, [left] + list(rhs.args))
            elif isinstance(rhs, CallValueExpr):
                left = CallValueExpr(rhs.callee, [left] + list(rhs.args), line=tok.line)
            else:
                left = CallValueExpr(rhs, [left], line=tok.line)
        return left

    def _piped_call_ahead(self) -> bool:
        """Is the right side of a `|>` a plain `f(…)`, and nothing after it?"""
        if not self._match(TokenType.IDENT, TokenType.MAP) or self._peek().type != TokenType.LPAREN:
            return False
        depth, i = 0, self.pos + 1
        while i < len(self.tokens):
            t = self.tokens[i].type
            if t in (TokenType.LPAREN, TokenType.LBRACKET, TokenType.LBRACE):
                depth += 1
            elif t in (TokenType.RPAREN, TokenType.RBRACKET, TokenType.RBRACE):
                depth -= 1
                if depth == 0:
                    break
            i += 1
        after = self.tokens[i + 1].type if i + 1 < len(self.tokens) else TokenType.EOF
        return after in (TokenType.PIPE_GT, TokenType.SEMICOLON, TokenType.COMMA, TokenType.COLON,
                         TokenType.RPAREN, TokenType.RBRACKET, TokenType.RBRACE, TokenType.EOF)

    def _no_range(self):
        """An expression that stops before `..`.

        Four constructs consume the range tokens THEMSELVES — the range `for`
        (10.1), which lowers to a counted loop rather than building an array,
        and slice syntax (10.9). They must parse their operands with this, or
        `_range` below would swallow the `..` first and `for (int i in 0..n)`
        would silently start allocating an array per loop.
        """
        return self._ternary()

    def _range(self):
        """Roadmap 10.9 — `a..b` as a value: the array [a, a+1, ..., b-1].

        Binds looser than everything else, so `0..n+1` reads as `0..(n+1)`.
        Lowered to a synthetic function rather than a new native, so all six
        backends get it with no VM change (architecture rule 2), matching how
        10.1 and the comprehensions are done.
        """
        left = self._ternary()
        if not self._match(TokenType.RANGE, TokenType.RANGE_INCL):
            return left
        tok = self._advance()
        right = self._ternary()
        if tok.type == TokenType.RANGE_INCL:
            right = BinaryExpr('+', right, Literal('int', 1))
        return CallExpr(self._range_helper(), [left, right], line=tok.line)

    def _range_helper(self) -> str:
        """Declare (once) the function a range value expands to."""
        name = '__cryo_range'
        if name not in self.user_defined_fns:
            self.user_defined_fns.add(name)
            i = '__r_i'
            body = [
                VarDecl('int[]', '__r_out', ArrayLiteral([])),
                For(VarDecl('int', i, Identifier('lo')),
                    BinaryExpr('<', Identifier(i), Identifier('hi')),
                    Increment('++', i),
                    [MethodCallExpr(Identifier('__r_out'), 'push',
                                    [Identifier(i)])]),
                Return(Identifier('__r_out')),
            ]
            self.synthetic_fns.append(
                FunctionDecl(name, [('int', 'lo'), ('int', 'hi')],
                             'int[]', body))
        return name

    def _ternary(self):
        cond = self._cast()
        if self._match(TokenType.QUESTION):
            self._advance()
            then_v = self._ternary()
            self._expect(TokenType.COLON)
            else_v = self._ternary()
            return TernaryExpr(cond, then_v, else_v)
        return cond

    # Phase 27: Precedence-climbing table replacing 11 recursive descent methods
    # (_or.._mul) — cuts parser stack frames per expression by >2x and speeds up
    # parsing while preserving exact precedence and left-associativity.
    _BIN_PREC = {
        TokenType.OR: 1,
        TokenType.AND: 2,
        TokenType.NULL_COAL: 3,
        TokenType.PIPE: 4,
        TokenType.CARET: 5,
        TokenType.AMP: 6,
        TokenType.EQ: 7, TokenType.NEQ: 7,
        TokenType.LT: 8, TokenType.GT: 8, TokenType.LEQ: 8, TokenType.GEQ: 8,
        TokenType.SHL: 9, TokenType.SHR: 9,
        TokenType.PLUS: 10, TokenType.MINUS: 10,
        TokenType.STAR: 11, TokenType.SLASH: 11, TokenType.PERCENT: 11,
    }

    def _cast(self):
        expr = self._binop(1)
        while self._match(TokenType.AS):
            self._advance()
            expr = CastExpr(expr, self._parse_type())
        return expr

    def _binop(self, min_prec: int):
        left = self._unary()
        prec_map = self._BIN_PREC
        while True:
            tok = self._cur()
            p = prec_map.get(tok.type)
            if p is None or p < min_prec:
                break
            op = self._advance().value
            right = self._binop(p + 1)
            left = BinaryExpr(op, left, right)
        return left

    def _or(self):
        return self._binop(1)

    def _unary(self):
        if self._match(TokenType.MINUS, TokenType.NOT, TokenType.TILDE):
            return UnaryExpr(self._advance().value, self._unary())
        if self._match(TokenType.SPAWN):
            self._advance(); return SpawnExpr(self._unary())
        if self._match(TokenType.AWAIT):
            self._advance(); return AwaitExpr(self._unary())
        return self._postfix()

    def _call_args(self):
        """Parse `expr, expr, ...)` after an already-consumed '(' — the ')' is
        consumed too. Arguments MUST be separated by commas: a missing comma
        used to be accepted silently, so `f(a)(b)` parsed as `f(a, b)` and
        `f(1 2)` as `f(1, 2)` — wrong code with no diagnostic."""
        args = []
        while not self._match(TokenType.RPAREN):
            if self._match(TokenType.IDENT) and self._peek().type == TokenType.COLON:
                nm = self._advance()
                self._advance()
                args.append(NamedArg(nm.value, self._expr(), nm.line))
            elif args and isinstance(args[-1], NamedArg):
                raise ParseError(
                    f"[Syntax Error] Line {self._cur().line}: a positional argument cannot "
                    f"follow a named one")
            else:
                args.append(self._expr())
            if self._match(TokenType.COMMA):
                self._advance()
            elif not self._match(TokenType.RPAREN):
                tok = self._cur()
                raise ParseError(
                    f"[Syntax Error] Line {tok.line}: expected ',' or ')' between call "
                    f"arguments, got {tok.type.name} ({tok.value!r})")
        self._expect(TokenType.RPAREN)
        return args

    def _slice_expr(self, obj, start, lb):
        """Roadmap 10.9 — `xs[a..b]`, `xs[a..=b]`, `xs[a..]`, `xs[..b]`.

        Lowered here in the front end so all six backends get slicing for free
        (architecture rule 2). The result is always `slice(obj, start, end)`;
        the `slice` native is polymorphic over array|string because the parser
        cannot know which one `obj` is.
        """
        tok = self._advance()                       # RANGE or RANGE_INCL
        inclusive = tok.type == TokenType.RANGE_INCL

        if self._match(TokenType.RBRACKET):
            # Open end: `xs[a..]` means "through the last element", which needs
            # len(obj) — so obj is evaluated TWICE. Only safe for a plain name;
            # anything else could have side effects or be expensive.
            if not isinstance(obj, Identifier):
                raise ParseError(
                    f"[Syntax Error] Line {lb.line}: an open-ended slice `[a..]` "
                    "requires a simple variable on the left, because the value is "
                    "needed twice (once to slice, once for its length); assign it "
                    "to a variable first")
            if inclusive:
                raise ParseError(
                    f"[Syntax Error] Line {tok.line}: `..=` needs an end index; "
                    "write `[a..]` for an open-ended slice")
            end = CallExpr('len', [Identifier(obj.name)], line=lb.line)
        else:
            end = self._no_range()
            if inclusive:
                # `a..=b` includes b, and slice()'s end is exclusive.
                end = BinaryExpr('+', end, Literal('int', 1))
        self._expect(TokenType.RBRACKET)
        return CallExpr('slice', [obj, start, end], line=lb.line)

    def _apply_opt_chain(self, expr, apply_fn):
        """Lower optional chaining `a?.b?.c` without losing static receiver types."""
        if (isinstance(expr, TernaryExpr)
                and isinstance(expr.then_value, Literal)
                and expr.then_value.kind == 'null'):
            return TernaryExpr(
                expr.condition,
                Literal('null', None),
                self._apply_opt_chain(expr.else_value, apply_fn),
            )
        return TernaryExpr(
            BinaryExpr('==', expr, Literal('null', None)),
            Literal('null', None),
            apply_fn(expr),
        )

    def _postfix(self):
        expr = self._primary()
        while True:
            if self._match(TokenType.QUESTION_DOT):
                self._advance()
                if self._match(TokenType.LBRACKET):
                    self._advance()
                    idx = self._expr()
                    self._expect(TokenType.RBRACKET)
                    expr = self._apply_opt_chain(expr, lambda recv, _i=idx: IndexAccess(recv, _i))
                else:
                    member = self._expect(TokenType.IDENT).value
                    if self._match(TokenType.LPAREN):
                        self._advance()
                        cargs = self._call_args()
                        expr = self._apply_opt_chain(expr, lambda recv, _m=member, _a=cargs: MethodCallExpr(recv, _m, _a))
                    else:
                        expr = self._apply_opt_chain(expr, lambda recv, _m=member: FieldAccess(recv, _m))
            elif self._match(TokenType.LBRACKET):
                lb = self._advance()
                # `x[..b]` — open start. Checked before parsing an index so the
                # leading `..` is not mistaken for a malformed expression.
                if self._match(TokenType.RANGE, TokenType.RANGE_INCL):
                    expr = self._slice_expr(expr, Literal('int', 0), lb)
                    continue
                idx = self._no_range()
                if self._match(TokenType.RANGE, TokenType.RANGE_INCL):
                    expr = self._slice_expr(expr, idx, lb)
                    continue
                self._expect(TokenType.RBRACKET)
                expr = IndexAccess(expr, idx)
            elif self._match(TokenType.LPAREN):
                # calling the RESULT of an expression: `f(a)(b)`, `pick(x)(y)`.
                # `name(args)` is handled in _primary; this is the chained form.
                lp = self._advance()
                expr = CallValueExpr(expr, self._call_args(), line=lp.line)
            elif self._match(TokenType.DOT):
                self._advance()
                member = self._expect(TokenType.IDENT).value
                if self._match(TokenType.LPAREN):
                    self._advance()
                    expr = MethodCallExpr(expr, member, self._call_args())
                else:
                    expr = FieldAccess(expr, member)
            elif self._match(TokenType.NOT):
                # optional unwrapping: x!
                self._advance()
                expr = UnwrapExpr(expr)
            elif self._match(TokenType.QUESTION) and not self._starts_expr(self._peek(1)):
                # error propagation: expr?  (only when '?' DOES NOT open a
                # ternary — i.e., the next token does not start an expression)
                q = self._advance()
                expr = TryExpr(expr, q.line)
            else:
                break
        return expr

    # tokens that can start an expression ('then' branch of a ternary).
    # If the token after '?' is here, the '?' is ternary, not propagation.
    _EXPR_START = frozenset({
        TokenType.INT_LIT, TokenType.FLOAT_LIT, TokenType.STR_LIT,
        TokenType.BOOL_LIT, TokenType.NULL, TokenType.IDENT,
        TokenType.LPAREN, TokenType.LBRACKET, TokenType.LBRACE,
        TokenType.NEW, TokenType.MINUS, TokenType.NOT, TokenType.TILDE,
        TokenType.SPAWN, TokenType.AWAIT,
    })

    def _starts_expr(self, tok) -> bool:
        return tok.type in self._EXPR_START

    def _is_generic_var_decl_ahead(self):
        saved, mark = self.pos, len(self._angle_splits)
        try:
            if self._cur().type != TokenType.IDENT:
                return False
            self._advance()
            if self._match(TokenType.COLON_COLON) and self._peek().type == TokenType.IDENT:
                self._advance()                         # `g::Box<int> b = …;`
                self._advance()
            if not self._match(TokenType.LT):
                return False
            self._advance()
            while not self._match(TokenType.GT, TokenType.SHR, TokenType.EOF):
                self._parse_type()
                if self._match(TokenType.COMMA):
                    self._advance()
            self._close_angle()
            while self._match(TokenType.LBRACKET) and self._peek().type == TokenType.RBRACKET:
                self._advance()
                self._advance()
            if self._match(TokenType.QUESTION):
                self._advance()
            return self._match(TokenType.IDENT)
        except Exception:
            return False
        finally:
            self.pos = saved
            self._undo_splits(mark)

    def _type_args_ahead(self):
        saved, mark = self.pos, len(self._angle_splits)
        try:
            if not self._match(TokenType.LT):
                return False
            self._advance()
            while not self._match(TokenType.GT, TokenType.SHR, TokenType.EOF):
                self._parse_type()
                if self._match(TokenType.COMMA):
                    self._advance()
            self._close_angle()
            return self._match(TokenType.LPAREN) or self._match(TokenType.LBRACE)
        except Exception:
            return False
        finally:
            self.pos = saved
            self._undo_splits(mark)

    def _type_args(self):
        """`<int, string>` after a generic's name, or [] when there is none."""
        out = []
        if self._match(TokenType.LT):
            self._advance()
            while not self._match(TokenType.GT, TokenType.SHR, TokenType.EOF):
                out.append(self._parse_type())
                if self._match(TokenType.COMMA):
                    self._advance()
            self._close_angle()
        return out

    def _struct_lit_ahead(self) -> bool:
        """At a '{' after a name: does it open `T { }`, `T { f: … }` or
        `T { ...base }`, rather than a block?"""
        a, b = self._peek(1).type, self._peek(2).type
        return (a == TokenType.RBRACE
                or (a == TokenType.IDENT and b == TokenType.COLON)
                or (a == TokenType.RANGE and b == TokenType.DOT))

    def _struct_lit(self, name, type_args, line):
        """`{ f: v, … }`, optionally starting from another value of the same
        struct: `{ ...base, f: v }` is `base` with `f` replaced."""
        self._expect(TokenType.LBRACE)
        fields, base = [], None
        while not self._match(TokenType.RBRACE):
            if self._match(TokenType.RANGE) and self._peek().type == TokenType.DOT:
                dots = self._advance()
                self._advance()
                if base is not None or fields:
                    raise ParseError(
                        f"[Syntax Error] Line {dots.line}: '...' comes first in a struct "
                        f"literal, and once: {name} {{ ...base, field: value }}")
                base = self._expr()
            else:
                fname = self._expect(TokenType.IDENT).value
                self._expect(TokenType.COLON)
                fields.append((fname, self._expr()))
            if self._match(TokenType.COMMA):
                self._advance()
        self._expect(TokenType.RBRACE)
        return StructInit(name, fields, type_args=type_args, base=base, line=line)

    def _if_expr(self):
        """`if (c) { a } else { b }` where a value is expected — a ternary by
        another spelling, so every backend already has it. One expression per
        branch: a branch that has to DO something belongs in a statement."""
        tok = self._expect(TokenType.IF)
        self._expect(TokenType.LPAREN)
        cond = self._expr()
        self._expect(TokenType.RPAREN)
        then = self._if_expr_branch()
        if not self._match(TokenType.ELSE):
            raise ParseError(
                f"[Syntax Error] Line {tok.line}: an `if` used as a value needs an "
                f"`else`, or it has no value when the condition is false")
        self._advance()
        other = self._if_expr() if self._match(TokenType.IF) else self._if_expr_branch()
        return TernaryExpr(cond, then, other)

    def _if_expr_branch(self):
        self._expect(TokenType.LBRACE)
        value = self._expr()
        self._opt_semi()
        if not self._match(TokenType.RBRACE):
            tok = self._cur()
            raise ParseError(
                f"[Syntax Error] Line {tok.line}: a branch of an `if` used as a value is "
                f"a single expression, got {tok.type.name} ({tok.value!r})")
        self._advance()
        return value

    def _primary(self):
        tok = self._cur()

        if tok.type == TokenType.INT_LIT:
            self._advance(); return Literal('int', int(tok.value))
        if tok.type == TokenType.FLOAT_LIT:
            self._advance(); return Literal('float', float(tok.value))
        if tok.type == TokenType.STR_LIT:
            self._advance(); return self._string_literal(tok.value, tok.line)
        if tok.type == TokenType.BOOL_LIT:
            self._advance(); return Literal('bool', tok.value == 'true')
        if tok.type == TokenType.NULL:
            self._advance(); return Literal('null', None)

        # array literal or list comprehension
        if tok.type == TokenType.LBRACKET:
            self._advance()
            if self._match(TokenType.RBRACKET):
                self._advance()
                return ArrayLiteral([])
            # Check for leading spread `...expr` or normal element / comprehension
            if self._match(TokenType.RANGE) and self._peek().type == TokenType.DOT:
                self._advance(); self._advance()
                items = [('spread', self._expr())]
            else:
                first = self._expr()
                if self._match(TokenType.FOR):
                    return self._parse_list_comprehension(first)
                items = [('elem', first)]
            if self._match(TokenType.COMMA):
                self._advance()
            while not self._match(TokenType.RBRACKET):
                if self._match(TokenType.RANGE) and self._peek().type == TokenType.DOT:
                    self._advance(); self._advance()
                    items.append(('spread', self._expr()))
                else:
                    items.append(('elem', self._expr()))
                if self._match(TokenType.COMMA):
                    self._advance()
            self._expect(TokenType.RBRACKET)
            if not any(k == 'spread' for k, _ in items):
                return ArrayLiteral([v for _k, v in items])
            chunks = []
            buf = []
            for kind, val in items:
                if kind == 'spread':
                    if buf:
                        chunks.append(ArrayLiteral(buf))
                        buf = []
                    chunks.append(val)
                else:
                    buf.append(val)
            if buf:
                chunks.append(ArrayLiteral(buf))
            acc = chunks[0]
            if len(chunks) == 1:
                # `[...xs]` is a new array: without this it was xs itself, and
                # a push to the copy showed in the original
                chunks.append(ArrayLiteral([]))
            for ch in chunks[1:]:
                acc = CallExpr('concat', [acc, ch], line=tok.line)
            return acc

        # map literal, map spread `{...base, "k": v}`, or map comprehension
        if tok.type == TokenType.LBRACE:
            self._advance()
            if self._match(TokenType.RBRACE):
                self._advance()
                return MapLiteral([])
            if self._match(TokenType.RANGE) and self._peek().type == TokenType.DOT:
                self._advance(); self._advance()
                mitems = [('spread', self._expr())]
            else:
                first_k = self._expr()
                self._expect(TokenType.COLON)
                first_v = self._expr()
                if self._match(TokenType.FOR):
                    return self._parse_map_comprehension(first_k, first_v)
                mitems = [('pair', (first_k, first_v))]
            if self._match(TokenType.COMMA):
                self._advance()
            while not self._match(TokenType.RBRACE):
                if self._match(TokenType.RANGE) and self._peek().type == TokenType.DOT:
                    self._advance(); self._advance()
                    mitems.append(('spread', self._expr()))
                else:
                    k = self._expr()
                    self._expect(TokenType.COLON)
                    v = self._expr()
                    mitems.append(('pair', (k, v)))
                if self._match(TokenType.COMMA):
                    self._advance()
            self._expect(TokenType.RBRACE)
            if not any(k == 'spread' for k, _ in mitems):
                return MapLiteral([v for _k, v in mitems])
            mchunks = []
            pbuf = []
            for kind, val in mitems:
                if kind == 'spread':
                    if pbuf:
                        mchunks.append(MapLiteral(pbuf))
                        pbuf = []
                    mchunks.append(val)
                else:
                    pbuf.append(val)
            if pbuf:
                mchunks.append(MapLiteral(pbuf))
            acc = mchunks[0]
            if len(mchunks) == 1:
                mchunks.append(MapLiteral([]))       # `{...m}` is a new map
            for mc in mchunks[1:]:
                acc = self._desugar_str_builtin('map_merge', [acc, mc], tok.line)
            return acc

        # new StructName { campo: val, ... }
        if tok.type == TokenType.NEW:
            self._advance()
            sname = self._expect(TokenType.IDENT).value
            if self._match(TokenType.COLON_COLON):      # `new geo::Point { … }`
                self._advance()
                sname += '::' + self._expect(TokenType.IDENT).value
            return self._struct_lit(sname, self._type_args(), tok.line)

        # `if (c) { a } else { b }` as a value
        if tok.type == TokenType.IF:
            return self._if_expr()

        # identifier or function call or map builtin
        if tok.type in (TokenType.IDENT, TokenType.MAP):
            id_line = tok.line
            name = self._advance().value
            if self._match(TokenType.COLON_COLON):
                self._advance()
                member = self._expect(TokenType.IDENT).value
                name = f"{name}::{member}"
            type_args = []
            if self._type_args_ahead():
                type_args = self._type_args()
                if self._match(TokenType.LBRACE):
                    return self._struct_lit(name, type_args, id_line)
            if self._match(TokenType.LBRACE) and self._struct_lit_ahead():
                return self._struct_lit(name, [], id_line)
            if self._match(TokenType.LPAREN):
                self._advance()
                args = self._call_args()
                res = self._maybe_desugar_call(name, args, id_line)
                if type_args and isinstance(res, CallExpr):
                    res.type_args = type_args
                return res
            return Identifier(name, line=id_line)

        if tok.type == TokenType.LPAREN:
            # lambda: ( params ) => body   (otherwise, grouping)
            if self._lambda_ahead():
                return self._lambda()
            self._advance()
            expr = self._expr()
            self._expect(TokenType.RPAREN)
            return expr

        if tok.type == TokenType.MATCH:
            raise ParseError(
                f"[Syntax Error] Line {tok.line}: 'match' gives a value only after "
                f"`return`, or after the `=` of a variable")
        raise ParseError(
            f"[Syntax Error] Line {tok.line}: Unexpected token in expression: "
            f"{tok.type.name} ({tok.value!r})"
        )

    def _parse_list_comprehension(self, elem_expr):
        self._expect(TokenType.FOR)
        has_paren = False
        if self._match(TokenType.LPAREN):
            self._advance()
            has_paren = True

        vars_list = self._parse_for_vars()
        self._expect(TokenType.IN)
        iterable = self._no_range()

        is_range = False
        inclusive = False
        range_end = None
        if self._match(TokenType.RANGE, TokenType.RANGE_INCL):
            is_range = True
            inclusive = self._advance().type == TokenType.RANGE_INCL
            range_end = self._no_range()

        if has_paren:
            self._expect(TokenType.RPAREN)

        cond = None
        if self._match(TokenType.IF):
            self._advance()
            cond = self._expr()

        self._expect(TokenType.RBRACKET)

        push_stmt = MethodCallExpr(Identifier("__res"), "push", [elem_expr])
        body = [push_stmt]
        if cond:
            body = [If(cond, body, None)]

        # ISSUES/26 — type the loop variable before lowering. A range is
        # always int, and _desugar_range REFUSES anything else, so
        # `[x * 2 for x in 1..=3]` used to be a syntax error ("range loop
        # variable must be 'int', got 'any'") unless the program wrote the
        # type out. Over an array, the element type of the iterable is the
        # loop variable's type.
        vars_list = self._typed_loop_vars(vars_list, iterable, is_range)
        # The ORIGINAL is what the capture scan reads: the temp below is a
        # local of the helper, not something to pass in, while the expression
        # it binds may itself mention names that do have to be captured —
        # `[x for x in [a, b]]` needs a and b.
        src_iterable = iterable
        pre, iterable = self._bind_iterable(iterable, is_range)

        if is_range:
            vtype, vname = vars_list[0]
            for_loop = self._desugar_range(vtype, vname, iterable, range_end, inclusive, body)
        else:
            for_loop = self._desugar_for_vars(vars_list, iterable, body)

        found, calls = set(), set()
        _extract_identifiers(elem_expr, found, calls)
        _extract_identifiers(src_iterable, found, calls)
        if range_end:
            _extract_identifiers(range_end, found, calls)
        if cond:
            _extract_identifiers(cond, found, calls)

        loop_vars = {vn for _vt, vn in vars_list}
        locals_ = {d.name for d in pre}
        # A function held in a variable is a capture too, and only a declared
        # `fn(…)` type tells it apart from a call to a named function.
        found |= {c for c in calls if (self._declared_type(c) or '').startswith('fn(')}
        captured = sorted(found - loop_vars - locals_ - _BUILTIN_NAMES)

        fn_name = f"__list_comp_{self._gen_id()}"
        # The captured names keep their declared types. `xs` passed as `any`
        # is what produced "cannot range over xs (variable of interface type
        # any)" on go: the parameter the loop ranges over is usually the
        # iterable itself.
        params = [(self._declared_type(name) or "any", name)
                  for name in captured]
        # The result element type, when it can be had without inferring:
        # `[x for x in xs]` yields the loop variable, so the iterable's
        # element type is the answer. Anything else stays `any[]` until the
        # declaration retypes it in _retype_comprehension.
        res_t = 'any[]'
        if isinstance(elem_expr, Identifier):
            for _vt, _vn in vars_list:
                if _vn == elem_expr.name and _vt != 'any':
                    res_t = f"{_vt}[]"
                    break
        init_res = VarDecl(res_t, '__res', ArrayLiteral([]))
        return_stmt = Return(Identifier("__res"))
        if isinstance(for_loop, Block):
            fn_body = [init_res] + pre + for_loop.body + [return_stmt]
        else:
            fn_body = [init_res] + pre + [for_loop, return_stmt]

        fn_decl = FunctionDecl(fn_name, params, res_t, fn_body)
        self.synthetic_fns.append(fn_decl)
        self._register_comp_helper(fn_name, fn_decl, init_res)

        return CallExpr(fn_name, [Identifier(name) for name in captured])

    def _parse_map_comprehension(self, k_expr, v_expr):
        self._expect(TokenType.FOR)
        has_paren = False
        if self._match(TokenType.LPAREN):
            self._advance()
            has_paren = True

        vars_list = self._parse_for_vars()
        self._expect(TokenType.IN)
        iterable = self._no_range()

        is_range = False
        inclusive = False
        range_end = None
        if self._match(TokenType.RANGE, TokenType.RANGE_INCL):
            is_range = True
            inclusive = self._advance().type == TokenType.RANGE_INCL
            range_end = self._no_range()

        if has_paren:
            self._expect(TokenType.RPAREN)

        cond = None
        if self._match(TokenType.IF):
            self._advance()
            cond = self._expr()

        self._expect(TokenType.RBRACE)

        set_stmt = IndexAssignment(Identifier("__res"), k_expr, v_expr)
        body = [set_stmt]
        if cond:
            body = [If(cond, body, None)]

        vars_list = self._typed_loop_vars(vars_list, iterable, is_range)  # 26
        src_iterable = iterable
        pre, iterable = self._bind_iterable(iterable, is_range)

        if is_range:
            vtype, vname = vars_list[0]
            for_loop = self._desugar_range(vtype, vname, iterable, range_end, inclusive, body)
        else:
            for_loop = self._desugar_for_vars(vars_list, iterable, body)

        found, calls = set(), set()
        _extract_identifiers(k_expr, found, calls)
        _extract_identifiers(v_expr, found, calls)
        _extract_identifiers(src_iterable, found, calls)
        if range_end:
            _extract_identifiers(range_end, found, calls)
        if cond:
            _extract_identifiers(cond, found, calls)

        loop_vars = {vn for _vt, vn in vars_list}
        locals_ = {d.name for d in pre}
        # A function held in a variable is a capture too, and only a declared
        # `fn(…)` type tells it apart from a call to a named function.
        found |= {c for c in calls if (self._declared_type(c) or '').startswith('fn(')}
        captured = sorted(found - loop_vars - locals_ - _BUILTIN_NAMES)

        fn_name = f"__map_comp_{self._gen_id()}"
        params = [(self._declared_type(name) or "any", name)   # ISSUES/26
                  for name in captured]
        # map<any,any> until the declaration says otherwise. There is no
        # equivalent of the list case's "the element IS the loop variable"
        # shortcut here: a map comprehension has two expressions and the key
        # and value types are independent, so guessing one from the loop
        # variable would be right about half the time — which is worse than
        # declining, because half-right types are how backends come to
        # disagree.
        init_res = VarDecl('map<any,any>', '__res', MapLiteral([]))
        return_stmt = Return(Identifier("__res"))
        if isinstance(for_loop, Block):
            fn_body = [init_res] + pre + for_loop.body + [return_stmt]
        else:
            fn_body = [init_res] + pre + [for_loop, return_stmt]

        fn_decl = FunctionDecl(fn_name, params, "map<any,any>", fn_body)
        self.synthetic_fns.append(fn_decl)
        self._register_comp_helper(fn_name, fn_decl, init_res)

        return CallExpr(fn_name, [Identifier(name) for name in captured])

    def _lambda_ahead(self) -> bool:
        """True if the current '(' opens a lambda parameter list —
        i.e. the corresponding ')' is followed by '=>'."""
        depth = 0
        i = self.pos
        n = len(self.tokens)
        while i < n:
            t = self.tokens[i].type
            if t == TokenType.LPAREN:
                depth += 1
            elif t == TokenType.RPAREN:
                depth -= 1
                if depth == 0:
                    nxt = self.tokens[i + 1].type if i + 1 < n else TokenType.EOF
                    return nxt == TokenType.FAT_ARROW
            elif t == TokenType.EOF:
                break
            i += 1
        return False

    def _lambda(self):
        line = self._cur().line
        self._expect(TokenType.LPAREN)
        params = []
        while not self._match(TokenType.RPAREN):
            ptype = self._parse_type()
            pname = self._expect(TokenType.IDENT).value
            params.append((ptype, pname))
            self._note_decl(pname, ptype)               # ISSUES/26
            if self._match(TokenType.COMMA):
                self._advance()
        self._expect(TokenType.RPAREN)
        self._expect(TokenType.FAT_ARROW)
        labels, self._labels = self._labels, []
        # body: `=> { stmts }` (block) or `=> expr` (implicit return)
        if self._match(TokenType.LBRACE):
            body = self._block()
        else:
            body = [Return(self._expr())]
        self._labels = labels
        body = self._lower_defers(body, ret_type=None)
        return Lambda(params, None, body, line=line)

    def _maybe_desugar_call(self, name, args, id_line):
        if any(isinstance(a, NamedArg) for a in args):
            return CallExpr(name, args, line=id_line)    # typecheck.resolve orders them
        if name not in self.user_defined_fns:
            # A bare `throw()` gets an explicit null argument here, in the ONE
            # place all six backends read from, rather than each inventing a
            # default. They had invented three: pyro threw null, node threw the
            # string "erro", and the go backend indexed args[0] and crashed the
            # compiler with "[Internal Error] list index out of range" — an
            # internal error on input the analyser accepts. The VM's answer is
            # canonical, so null it is.
            if name == 'throw' and not args:
                return CallExpr(name, [Literal('null', None)], line=id_line)
            if name == 'map' and len(args) == 2:
                return self._desugar_map(args[0], args[1])
            if name == 'filter' and len(args) == 2:
                return self._desugar_filter(args[0], args[1])
            if name == 'reduce' and len(args) == 3:
                return self._desugar_reduce(args[0], args[1], args[2])
            if name == 'find_first' and len(args) == 2:
                return self._desugar_find_first(args[0], args[1])
            if name == 'any' and len(args) == 2:
                return self._desugar_any(args[0], args[1])
            if name == 'all' and len(args) == 2:
                return self._desugar_all(args[0], args[1])
            if name in self._STR_HELPERS:                        # 13.5
                return self._desugar_str_builtin(name, args, id_line)
        if name == 'llm' and len(args) == 3:
            self._check_llm_options(args[2], id_line)   # 11.16
        if name in ('llm_call', 'llm_stream') and len(args) == 3:
            self._check_llm_options(args[2], id_line)
        if name == 'llm_try' and 'llm_try' not in self.user_defined_fns:
            return self._llm_try(args, id_line, 'llm_call')      # 11.19
        if name == 'agent_try' and 'agent_try' not in self.user_defined_fns:
            return self._llm_try(args, id_line, 'agent_call')    # 11.20
        if name == 'or_else' and 'or_else' not in self.user_defined_fns:
            return self._or_else(args, id_line)                  # 11.4
        return CallExpr(name, args, line=id_line)

    # ── or_else: a Result's value, or a default (11.4) ──────
    #
    #   int port = or_else(parse_port(s), 8080);
    #
    # Lowered to one shared helper holding a `match`, so no code generator
    # learns anything new — the same route 11.4's guards took.
    #
    # IT HARD-CODES `Ok`, AND THAT IS A LANGUAGE DECISION, NOT AN OVERSIGHT.
    # `Result`, `Ok` and `Err` are ordinary user declarations here; nothing
    # marks which variant means success. The precedent is `?` propagation,
    # which has tested `tag == "Ok"` since Phase 8.3 — so the convention
    # already exists, and `or_else` joins it rather than inventing a second
    # one. 11.34 refused `??` on the same enums for the opposite reason, and
    # the two are consistent on INTENT: `?` and `or_else` are Result tools and
    # writing one declares the shape, whereas `??` is the null operator, used
    # on ordinary optionals everywhere, where silently adopting Result
    # semantics would change what an existing operator means.
    #
    # The wildcard arm rather than `Err(e)`: an enum may have more than two
    # variants, and every non-Ok one should take the default rather than fall
    # through a non-exhaustive match.
    def _or_else(self, args, line: int):
        if len(args) != 2:
            raise ParseError(
                f"[Syntax Error] Line {line}: or_else takes 2 arguments "
                f"(the Result, and the value to use when it is not Ok)")
        return CallExpr(self._or_else_helper(), args, line=line)

    def _or_else_helper(self) -> str:
        name = '__cryo_or_else'
        if name in self.user_defined_fns:
            return name
        self.user_defined_fns.add(name)
        r, d, v = '__oe_r', '__oe_d', '__oe_v'
        body = [
            MatchStatement(Identifier(r), [
                MatchCase('Ok', [v], [Return(Identifier(v))]),
                MatchCase('_', [], [Return(Identifier(d))]),
            ]),
            # Unreachable — the wildcard covers everything — but every backend
            # wants a terminating return on a non-void function, and relying on
            # each one's flow analysis to prove the match total is a worse bet
            # than one extra instruction.
            Return(Identifier(d)),
        ]
        self.synthetic_fns.append(
            FunctionDecl(name, [('any', r), ('any', d)], 'any', body))
        return name

    # ── llm_try: the outcome as something you can match on (11.19) ──
    #
    #   match llm_try("model", "prompt", { "retries": 3 }) {
    #       LlmOk(text)           => print(text);
    #       LlmFailed(kind, why) if kind == "rate_limited" => backOff();
    #       LlmFailed(kind, why)  => print("failed: ${kind}");
    #   }
    #
    # Built entirely in the front end. `llm_call` is the one primitive the
    # backend adds — it returns [kind, text|detail] — and everything above it
    # is a synthetic enum plus one wrapper function per call site. The options
    # are baked into the wrapper because 11.16 already requires them to be a
    # map literal.
    #
    # The variants are NOT called Ok/Err: enum members land in the same
    # namespace as the program's own, and a project with `enum Result { Ok…`
    # is entirely likely. A silent clash is worse than a longer name.

    def _llm_try(self, args, line: int, primitive: str = 'llm_call'):
        if len(args) not in (2, 3):
            raise ParseError(
                f"[Syntax Error] Line {line}: this takes 2 arguments "
                f"(model, prompt), or 3 with the options map")
        if len(args) == 3:
            self._check_llm_options(args[2], line)
        self._llm_outcome_enum()
        opts = args[2] if len(args) == 3 else MapLiteral([])
        name = f"__cryo_llm_try_{self._gen_id()}"
        self.user_defined_fns.add(name)
        r = '__lt_r'
        body = [
            VarDecl('string[]', r,
                    CallExpr(primitive, [Identifier('m'), Identifier('p'), opts],
                             line=line)),
            If(BinaryExpr('==', IndexAccess(Identifier(r), Literal('int', 0)),
                          Literal('string', '')),
               [Return(CallExpr('LlmOk',
                                [IndexAccess(Identifier(r), Literal('int', 1))],
                                line=line))],
               None),
            Return(CallExpr('LlmFailed',
                            [IndexAccess(Identifier(r), Literal('int', 0)),
                             IndexAccess(Identifier(r), Literal('int', 1))],
                            line=line)),
        ]
        self.synthetic_fns.append(
            FunctionDecl(name, [('string', 'm'), ('string', 'p')],
                         'LlmOutcome', body))
        return CallExpr(name, [args[0], args[1]], line=line)

    def _llm_outcome_enum(self):
        """Declare `enum LlmOutcome { LlmOk(string), LlmFailed(string, string) }`
        once, the first time llm_try is used."""
        if getattr(self, '_llm_enum_done', False):
            return
        self._llm_enum_done = True
        self.synthetic_fns.append(EnumDecl('LlmOutcome', [
            EnumMember('LlmOk', ['string']),
            EnumMember('LlmFailed', ['string', 'string']),
        ]))

    # ── LLM generation controls (roadmap 11.16) ──────────────
    #
    #   llm("model", prompt, { temperature: 0.2, max_tokens: 400, seed: 7 })
    #
    # Checked here, at the call site, rather than passed through to the
    # provider. An unrecognised option that reaches an HTTP API is either
    # ignored or rejected far from the line that wrote it — and a `temprature`
    # typo that silently produces default-temperature output is exactly the
    # kind of failure a program cannot notice.
    _LLM_OPTIONS = {
        'temperature': 'a number (0.0-2.0)',
        'top_p':       'a number (0.0-1.0)',
        'max_tokens':  'an int',
        'stop':        'a string, or an array of strings',
        'seed':        'an int',
        'timeout':     'an int (milliseconds)',
        'repair':      'an int (how many times to re-ask on a bad reply)',
        'retries':     'an int (transport retries, with backoff)',
        'steps':       'an int (agent_try: how many tool rounds)',
        'max_context': 'an int (agent_try: message budget, in bytes)',
        'tools':       'an array of tool names (agent_try)',
    }

    def _check_llm_options(self, node, line: int):
        """The third argument of llm() must be a literal map of known options."""
        if not isinstance(node, MapLiteral):
            raise ParseError(
                f"[Syntax Error] Line {line}: the third argument of llm() is "
                f"the generation options and must be written as a map literal, "
                f"e.g. llm(model, prompt, {{ temperature: 0.2 }})")
        seen = set()
        for k, v in node.pairs:
            if isinstance(k, Literal) and k.kind == 'string':
                key = k.value
            elif isinstance(k, Identifier):
                # A bare key is not map syntax in Cryo — it parses as a
                # variable reference, so it would surface much later as
                # "undeclared variable 'temperature'", which says nothing
                # about the real mistake.
                raise ParseError(
                    f"[Syntax Error] Line {line}: llm() option names are map "
                    f"keys and must be quoted — write "
                    f"{{ \"{k.name}\": … }}, not {{ {k.name}: … }}")
            else:
                raise ParseError(
                    f"[Syntax Error] Line {line}: llm() option names must be "
                    f"written literally, so they can be checked here")
            if key not in self._LLM_OPTIONS:
                near = ', '.join(sorted(self._LLM_OPTIONS))
                raise ParseError(
                    f"[Syntax Error] Line {line}: unknown llm() option "
                    f"'{key}'. Supported: {near}")
            if key in seen:
                raise ParseError(
                    f"[Syntax Error] Line {line}: llm() option '{key}' is "
                    f"set twice")
            seen.add(key)
            self._check_llm_option_value(key, v, line)

    def _check_llm_option_value(self, key, v, line: int):
        """Reject a literal of the wrong kind; let expressions through.

        Only literals can be judged here — `seed: n` is legitimate and its type
        is not knowable at parse time — so this catches the mistakes it can
        prove and leaves the rest to the provider.
        """
        want = self._LLM_OPTIONS[key]
        if key == 'tools':
            if not isinstance(v, ArrayLiteral):
                raise ParseError(
                    f"[Syntax Error] Line {line}: llm() option 'tools' takes "
                    f"{want}, e.g. [\"search\", \"fetch\"]")
            return
        if key == 'stop':
            if isinstance(v, Literal) and v.kind != 'string':
                raise ParseError(
                    f"[Syntax Error] Line {line}: llm() option 'stop' takes "
                    f"{want}")
            return
        if not isinstance(v, Literal):
            return                       # an expression: cannot judge it here
        if key in ('max_tokens', 'seed', 'timeout', 'repair', 'retries',
                   'steps', 'max_context'):
            if v.kind != 'int':
                raise ParseError(
                    f"[Syntax Error] Line {line}: llm() option '{key}' takes "
                    f"{want}, got {v.kind}")
        elif key in ('temperature', 'top_p'):
            if v.kind not in ('int', 'float'):
                raise ParseError(
                    f"[Syntax Error] Line {line}: llm() option '{key}' takes "
                    f"{want}, got {v.kind}")

    def _extract_fn_info(self, f, len_params=1):
        if isinstance(f, Lambda) and len(f.params) == len_params:
            if len_params == 1:
                elem_type = f.params[0][0] or 'any'
                return elem_type, f"{elem_type}[]"
            elif len_params == 2:
                acc_type = f.params[0][0] or 'any'
                elem_type = f.params[1][0] or 'any'
                return acc_type, elem_type, f"{elem_type}[]"
        if len_params == 1:
            return 'any', 'any[]'
        else:
            return 'any', 'any', 'any[]'

    # ── 13.5: string builtins with no new native ────────────
    #
    # Architecture rule 2, taken literally. A new native has to be added in SIX
    # places that cannot disagree (codegen_pyro.NATIVES, main.go, pyro_runtime.c,
    # selfhost/codegen.cryo's nativeId, semantic.py's BUILTINS and — since 13.2 —
    # selfhost/semantic.cryo's isBuiltin), and a half-applied id allocation does
    # not fail loudly: it makes the backends silently disagree about what
    # `NATIVE <id>` means. A front-end lowering costs none of that and reaches
    # all six backends at once.
    #
    # These lower to a synthetic function written as ordinary Cryo, parsed by a
    # sub-parser. Writing them as SOURCE rather than as hand-built AST is the
    # point: what the helper does is readable here, and it is checked by the
    # same parser everything else goes through.
    #
    # ROADMAP CORRECTION — 13.5 lists `trim_start`/`trim_end` under "needing an
    # id", on the grounds that no composition of the existing natives strips one
    # end. That is true of COMPOSITION and not of lowering: a helper that walks
    # the string with len/substr needs no native at all, and it is here. What
    # genuinely still needs an id is anything the language cannot express over
    # its own primitives — a regex engine, and a clock for date formatting.
    #
    # NOT DONE, deliberately: `format(...)`. 11.3 already put a format
    # mini-language in string interpolation (`"${v:>10,.2f}"`), so a `format`
    # builtin would be a second spelling of it, and Cryo has no varargs to give
    # it the signature people would expect. `join` over a map is left out for
    # the same reason it was never specified: whether it joins keys, values or
    # "k=v" pairs is a decision, not a detail, and guessing it here would be
    # harder to change later than leaving it unwritten.
    # Helpers taking more than the string itself; anything absent takes 1.
    _STR_HELPER_ARITY = {
        'fb_new': 3, 'fb_set': 5, 'fb_get': 4, 'fb_fill': 2,
        'fb_rect': 7, 'fb_line': 7, 'fb_ppm': 3,
        'rgb': 3, 'rgba': 4, 'lerp': 3, 'smoothstep': 3, 'dist': 4,
        'char_at': 2, 'char_slice': 3,
        'checked_add': 2, 'checked_sub': 2, 'checked_mul': 2,
        'replace_first': 3, 'replace_last': 3,
        'count_of': 2, 'last_index_of': 2,
        'strip_prefix': 2, 'strip_suffix': 2,
        'equals_ignore_case': 2, 'common_prefix': 2,
        'date_from_ms': 2, 'ms_from_date': 7, 'format_datetime': 3,
        'parse_datetime': 1, 'day_of_week': 2, 'days_between': 3,
        'constant_time_eq': 2,
        'dec': 1, 'dec_parse': 1, 'dec_from_int': 1,
        'dec_add': 2, 'dec_sub': 2, 'dec_mul': 2, 'dec_div': 2,
        'dec_round': 2, 'dec_round_even': 2, 'dec_to_string': 2,
        'popcount': 1, 'rotl32': 2, 'rotr32': 2,
        'in_range': 3, 'lerp': 3, 'implies': 2, 'xor_bool': 2,
        'thread_join_all': 1, 'with_lock': 2,
        'map_merge': 2, 'take': 2, 'drop': 2, 'chunk': 2,
        'unique': 1, 'flatten': 1, 'zip_arr': 2, 'retry': 2,
    }

    _STR_HELPERS = {
        # ── graphics: a software framebuffer ──
        #
        # A pixel buffer is a plain `int[]` of w*h packed ARGB values plus an
        # explicit width. No struct, because a synthetic helper can only
        # carry a FunctionDecl — a StructDecl in the injected source is
        # dropped — so a struct-based API would oblige every program to
        # declare the type itself.
        #
        # PRE-SIZED AT CREATION AND ONLY EVER MUTATED BY INDEX. That is not
        # style, it is ISSUES/36: `arr.push()` inside a function is invisible
        # to the caller on the go backend, where a slice is a value type and
        # `append` rewrites a local header. Index assignment through a call
        # is fine on every engine — measured — so a framebuffer that is
        # allocated once and written by index behaves the same everywhere.
        # fb_new and fb_ppm build their own arrays and RETURN them, which
        # also works on go.
        #
        # Testable with no window: render, write the bytes, read them back.
        # That is what fb_ppm is for, and it is why a renderer written on
        # this can have a regression suite at all.
        'fb_new': ('__cryo_fb_new', 'int[]', r"""
fn __cryo_fb_new(int w, int h, int color) -> int[] ={
    int[] px = [];
    int n = w * h;
    if (n < 0) { return px; }
    int i = 0;
    while (i < n) {
        px.push(color);
        i = i + 1;
    }
    return px;
}
"""),
        # CLIPS rather than aborting. A rasteriser plots off the edge
        # constantly — a line to a point outside the viewport, a sprite half
        # off-screen — and making that fatal would mean every caller writing
        # the same bounds check. Out of range is a no-op, which is what every
        # plotting API in the world does.
        #
        # Note the guard is on x and y SEPARATELY, before the index is
        # formed. A single `i < len(px)` test would let x == w wrap onto the
        # next row, which is the classic framebuffer bug: a vertical line
        # that bleeds one pixel into the opposite edge.
        'fb_set': ('__cryo_fb_set', 'void', r"""
fn __cryo_fb_set(int[] px, int w, int x, int y, int color) ={
    if (x < 0 || y < 0 || x >= w) { return; }
    int i = y * w + x;
    if (i >= len(px)) { return; }
    px[i] = color;
}
"""),
        # Returns 0 outside, which is a readable transparent black rather
        # than an abort. A sampler reading past the edge is as normal as a
        # plotter writing past it.
        'fb_get': ('__cryo_fb_get', 'int', r"""
fn __cryo_fb_get(int[] px, int w, int x, int y) -> int ={
    if (x < 0 || y < 0 || x >= w) { return 0; }
    int i = y * w + x;
    if (i >= len(px)) { return 0; }
    return px[i];
}
"""),
        'fb_fill': ('__cryo_fb_fill', 'void', r"""
fn __cryo_fb_fill(int[] px, int color) ={
    int i = 0;
    int n = len(px);
    while (i < n) {
        px[i] = color;
        i = i + 1;
    }
}
"""),
        # Clipped by construction: the loops are bounded to the rectangle and
        # fb_set drops anything still outside, so a negative origin or an
        # oversized extent costs nothing and corrupts nothing.
        'fb_rect': ('__cryo_fb_rect', 'void', r"""
fn __cryo_fb_rect(int[] px, int w, int x, int y, int rw, int rh, int color) ={
    int j = 0;
    while (j < rh) {
        int i = 0;
        while (i < rw) {
            fb_set(px, w, x + i, y + j, color);
            i = i + 1;
        }
        j = j + 1;
    }
}
"""),
        # Bresenham, integer only. No floating point anywhere, so the same
        # pixels are lit on every backend — a line drawn with a float slope
        # would differ in the last bit between engines and make an image
        # comparison useless as a test.
        'fb_line': ('__cryo_fb_line', 'void', r"""
fn __cryo_fb_line(int[] px, int w, int x0, int y0, int x1, int y1, int color) ={
    int x = x0;
    int y = y0;
    int dx = abs(x1 - x0);
    int dy = abs(y1 - y0);
    int sx = 1;
    if (x0 > x1) { sx = -1; }
    int sy = 1;
    if (y0 > y1) { sy = -1; }
    int err = dx - dy;
    bool going = true;
    while (going) {
        fb_set(px, w, x, y, color);
        if (x == x1 && y == y1) {
            going = false;
        } else {
            int e2 = err * 2;
            if (e2 > 0 - dy) {
                err = err - dy;
                x = x + sx;
            }
            if (e2 < dx) {
                err = err + dx;
                y = y + sy;
            }
        }
    }
}
"""),
        # PPM, and the ASCII flavour "P3" rather than the binary "P6".
        #
        # NOT A CHOICE ABOUT FILE SIZE. P6 needs the BYTE VALUE of each
        # channel written raw, and Cryo has no ord()/chr() — there is no way
        # to turn a number into a byte in the language today, which is the
        # same wall base64 and PNG hit. P3 is decimal text, so write_file
        # handles it and no native is needed. Every image tool reads it, and
        # a test can diff it as text.
        #
        # PNG was never on the table: it needs zlib, so a native, so the six
        # mirrored tables again.
        #
        # THE ALPHA CHANNEL IS DROPPED, because PPM has nowhere to put it.
        # Stated here rather than discovered downstream: a renderer
        # compositing into this buffer must flatten onto a background first,
        # or the transparency it carefully computed silently becomes opaque.
        #
        # COST: string building is quadratic (ERP requirement D3 — 40k
        # concatenations measured at 157 ms), so this is for screenshots,
        # golden-image tests and asset export. It is not a video encoder,
        # and a renderer that calls it every frame will notice.
        #
        # Returns the text rather than writing it, so the caller owns the
        # path and a test can assert on the result without touching a disk.
        'fb_ppm': ('__cryo_fb_ppm', 'string', r"""
fn __cryo_fb_ppm(int[] px, int w, int h) -> string ={
    string out = "P3\n" + to_string(w) + " " + to_string(h) + "\n255\n";
    int y = 0;
    while (y < h) {
        string row = "";
        int x = 0;
        while (x < w) {
            int c = fb_get(px, w, x, y);
            if (x > 0) { row = row + " "; }
            row = row + to_string(color_r(c)) + " "
                      + to_string(color_g(c)) + " "
                      + to_string(color_b(c));
            x = x + 1;
        }
        out = out + row + "\n";
        y = y + 1;
    }
    return out;
}
"""),
        # ── graphics: colour and the arithmetic a renderer needs ──
        #
        # Groundwork for a game engine built on Cryo, and deliberately NOT a
        # window. A window needs a native, and a native costs six mirrored
        # tables with append-only ids against a 256-id ceiling — so the
        # language should provide what it can provide for free, and let the
        # engine bring its own surface through FFI or a host.
        #
        # Everything here is arithmetic over existing builtins, so it reaches
        # all six backends with no VM change. The parts that genuinely need
        # an operating system — a window, a GPU, input events, audio — are
        # not here and should not be faked.
        #
        # COLOUR IS PACKED ARGB: (a << 24) | (r << 16) | (g << 8) | b. One
        # order, written down once, because two halves of an engine
        # disagreeing about channel order is a bug that looks like an art
        # problem. Components are CLAMPED to 0..255 rather than masked: a
        # computed channel that overshoots is the normal case in lighting
        # code, and `min(255, x)` is what the author meant, where masking
        # would wrap a bright red to black.
        'rgb': ('__cryo_rgb', 'int', r"""
fn __cryo_rgb(int r, int g, int b) -> int ={
    int rr = clamp(r, 0, 255);
    int gg = clamp(g, 0, 255);
    int bb = clamp(b, 0, 255);
    return 4278190080 + rr * 65536 + gg * 256 + bb;
}
"""),
        # Shift-free on purpose: `<<` on a negative or oversized operand is
        # one of the places backends differ, and this is reached from every
        # pixel of every frame. Multiplication by 65536/256 is the same
        # value with no such question, and 4278190080 is 0xFF000000.
        'rgba': ('__cryo_rgba', 'int', r"""
fn __cryo_rgba(int r, int g, int b, int a) -> int ={
    int rr = clamp(r, 0, 255);
    int gg = clamp(g, 0, 255);
    int bb = clamp(b, 0, 255);
    int aa = clamp(a, 0, 255);
    return aa * 16777216 + rr * 65536 + gg * 256 + bb;
}
"""),
        'color_a': ('__cryo_color_a', 'int', r"""
fn __cryo_color_a(int c) -> int ={
    return (c / 16777216) % 256;
}
"""),
        'color_r': ('__cryo_color_r', 'int', r"""
fn __cryo_color_r(int c) -> int ={
    return (c / 65536) % 256;
}
"""),
        'color_g': ('__cryo_color_g', 'int', r"""
fn __cryo_color_g(int c) -> int ={
    return (c / 256) % 256;
}
"""),
        'color_b': ('__cryo_color_b', 'int', r"""
fn __cryo_color_b(int c) -> int ={
    return c % 256;
}
"""),
        # ── the arithmetic ──
        #
        # lerp is NOT clamped: extrapolation past the ends is useful (easing
        # that overshoots, a velocity projected forward), and a caller who
        # wants it bounded has clamp01 to hand. Clamping here would make the
        # overshoot impossible to express.
        'lerp': ('__cryo_lerp', 'number', r"""
fn __cryo_lerp(number a, number b, number t) -> number ={
    return a + (b - a) * t;
}
"""),
        'clamp01': ('__cryo_clamp01', 'number', r"""
fn __cryo_clamp01(number x) -> number ={
    if (x < 0.0) { return 0.0; }
    if (x > 1.0) { return 1.0; }
    return x;
}
"""),
        # The Hermite smoothstep, with the DEGENERATE EDGE CASE handled: when
        # e0 == e1 the division is by zero, which aborts on every engine
        # rather than returning a nonsense gradient. Returning 0 below the
        # edge and 1 at or above it is the limit of the function as the
        # interval closes, so it is the answer rather than a fudge.
        'smoothstep': ('__cryo_smoothstep', 'number', r"""
fn __cryo_smoothstep(number e0, number e1, number x) -> number ={
    if (e1 == e0) {
        if (x < e0) { return 0.0; }
        return 1.0;
    }
    number t = (x - e0) / (e1 - e0);
    if (t < 0.0) { t = 0.0; }
    if (t > 1.0) { t = 1.0; }
    return t * t * (3.0 - 2.0 * t);
}
"""),
        'to_radians': ('__cryo_to_radians', 'number', r"""
fn __cryo_to_radians(number d) -> number ={
    return d * 0.017453292519943295;
}
"""),
        'to_degrees': ('__cryo_to_degrees', 'number', r"""
fn __cryo_to_degrees(number r) -> number ={
    return r * 57.29577951308232;
}
"""),
        # hypot() over the differences, so the overflow and precision
        # behaviour is the C library's rather than a hand-rolled sqrt of
        # squares that loses large coordinates.
        'dist': ('__cryo_dist', 'number', r"""
fn __cryo_dist(number x1, number y1, number x2, number y2) -> number ={
    return hypot(x2 - x1, y2 - y1);
}
"""),
        # ── D1 (part): counting and slicing by CHARACTER ──
        #
        # `len` counts bytes, `substr` and `s[i]` index bytes, and that is
        # ISSUES/30 — changing them is a breaking change in every engine.
        # These are the additive half, which costs nothing and can be had
        # today: split(s, "") is already character-aware, so the whole thing
        # is a desugaring.
        #
        #     len("Ação Ônibus")        == 14   (bytes)
        #     char_len("Ação Ônibus")   == 11   (characters)
        #
        # The ERP needs this specifically: NF-e field limits are stated in
        # CHARACTERS, so validating `xProd` with len() rejects a legitimate
        # accented product name early, and truncating with substr() can cut
        # a character in half and produce XML that is not well-formed.
        #
        # NAMED char_* RATHER THAN CHANGING len(). The obvious call stays the
        # byte one, which is the same trap to_int/parse_int has, and that is
        # a real cost — but silently redefining len() would change the
        # meaning of every existing program that pairs it with substr
        # offsets. ISSUES/30 holds the decision; this does not pre-empt it.
        'char_len': ('__cryo_char_len', 'int', r"""
fn __cryo_char_len(string s) -> int ={
    return len(s);
}
"""),
        # ABORTS out of range, exactly as s[i] does — "[Cryo Security]
        # IndexError". Returning "" instead would be the fail-open answer to
        # a read past the end. char_slice below is the clamping one.
        'char_at': ('__cryo_char_at', 'string', r"""
fn __cryo_char_at(string s, int i) -> string ={
    return s[i];
}
"""),
        # CLAMPS, like substr: a start past the end gives "", and a length
        # past the end stops at the end. Negative n returns "".
        'char_slice': ('__cryo_char_slice', 'string', r"""
fn __cryo_char_slice(string s, int start, int n) -> string ={
    if (n <= 0) { return ""; }
    return substr(s, start, n);
}
"""),
        # ── C1: arithmetic that reports overflow instead of guessing ──
        #
        # `a + b` means two different things today: the compiled backends
        # abort with "[Cryo Security] Overflow: integer addition", the VM
        # wraps silently and returns a negative number. That divergence is
        # ISSUES/29 and is not fixed here — it needs a safe-mode bit in the
        # bytecode, which the format does not have.
        #
        # These are the other half of requirement C1, and they are useful
        # whichever way 29 is settled: a program that needs to KNOW about
        # overflow gets the same answer on all six backends, today.
        #
        #     int? total = checked_mul(qty, unit_price);
        #     if (total == null) { ... }
        #
        # EVERY COMPARISON IS CHOSEN SO THAT IT CANNOT ITSELF OVERFLOW,
        # which is the whole difficulty: a guard written as `a + b > MAX` has
        # already done the thing it was meant to prevent. So each bound is
        # rearranged into a subtraction or division that is provably in
        # range — `a > MAX - b` only when b > 0, `a > MAX / b` only when both
        # are positive, and so on. By the time the operation runs it has been
        # proved not to overflow, so it is also safe on the backends that
        # abort.
        #
        # MIN is spelled `-MAX - 1` rather than written out: the literal
        # -9223372036854775808 is unary minus applied to 9223372036854775808,
        # which does not fit in an int64 and is not a thing the lexer can
        # hand back.
        'checked_add': ('__cryo_checked_add', 'int?', r"""
fn __cryo_checked_add(int a, int b) -> int? ={
    int mx = 9223372036854775807;
    int mn = -9223372036854775807 - 1;
    if (b > 0 && a > mx - b) { return null; }
    if (b < 0 && a < mn - b) { return null; }
    return a + b;
}
"""),
        'checked_sub': ('__cryo_checked_sub', 'int?', r"""
fn __cryo_checked_sub(int a, int b) -> int? ={
    int mx = 9223372036854775807;
    int mn = -9223372036854775807 - 1;
    if (b < 0 && a > mx + b) { return null; }
    if (b > 0 && a < mn + b) { return null; }
    return a - b;
}
"""),
        # The sign cases are written out rather than folded into absolute
        # values, because abs(MIN) is itself the overflow this is for.
        # MIN * -1 and -1 * MIN are handled before the division guards, so no
        # guard ever evaluates MIN / -1 — the one division that traps.
        'checked_mul': ('__cryo_checked_mul', 'int?', r"""
fn __cryo_checked_mul(int a, int b) -> int? ={
    int mx = 9223372036854775807;
    int mn = -9223372036854775807 - 1;
    if (a == 0 || b == 0) { return 0; }
    if (a == -1 && b == mn) { return null; }
    if (b == -1 && a == mn) { return null; }
    if (a > 0) {
        if (b > 0) {
            if (a > mx / b) { return null; }
        } else {
            if (b < mn / a) { return null; }
        }
    } else {
        if (b > 0) {
            if (a < mn / b) { return null; }
        } else {
            if (a < mx / b) { return null; }
        }
    }
    return a * b;
}
"""),
        # ── C4: parsing that returns, instead of killing the process ──
        #
        # `to_int("abc")` and `to_number("abc")` ABORT, and the abort is not
        # catchable — `try { to_int(s) } catch` does not run, the process
        # ends. For a server that parses user input that is not a rough
        # edge, it is a denial of service: one bad form field ends the
        # request loop for every tenant.
        #
        # These return an optional instead. `parse_int(s) ?? 0` is then the
        # whole idiom, and nothing aborts.
        #
        # THE VALIDATOR MUST BE A SUBSET OF THE NATIVE'S ACCEPT SET, never a
        # superset. It decides, in Cryo, whether the native will succeed; if
        # it were ever more permissive than the native, the call it guards
        # would abort and we would be back where we started, only with the
        # failure harder to find. Narrower is safe — a value the native would
        # have taken comes back null, which the caller already handles.
        # Measured against the native rather than assumed (to_int trims,
        # takes a leading + or -, takes leading zeros, and REJECTS "4.2",
        # "0x10", "" and anything past int64).
        #
        # The overflow check is the part that is easy to leave out and the
        # reason this cannot just be "scan the digits": to_int aborts on
        # 99999999999999999999 exactly as it does on "abc", so a validator
        # that only checked the characters would still take the process down
        # on a number that is merely too big. Nineteen digits is where int64
        # ends, and at that length the comparison is digit by digit against
        # the limit — 9223372036854775807, or ...808 for a negative, which
        # has one more magnitude than its positive counterpart.
        'parse_int': ('__cryo_parse_int', 'int?', r"""
fn __cryo_parse_int(string s) -> int? ={
    string t = trim(s);
    int n = len(t);
    if (n == 0) { return null; }
    int i = 0;
    bool neg = false;
    if (t[0] == "-") { neg = true; i = 1; }
    if (t[0] == "+") { i = 1; }
    if (i >= n) { return null; }
    int j = i;
    while (j < n) {
        if (!contains("0123456789", t[j])) { return null; }
        j = j + 1;
    }
    while (i < n - 1 && t[i] == "0") { i = i + 1; }
    string d = substr(t, i, n - i);
    int dn = len(d);
    if (dn > 19) { return null; }
    if (dn == 19) {
        string lim = "9223372036854775807";
        if (neg) { lim = "9223372036854775808"; }
        int k = 0;
        bool over = false;
        while (k < 19) {
            int av = find("0123456789", d[k]);
            int bv = find("0123456789", lim[k]);
            if (av > bv) { over = true; break; }
            if (av < bv) { break; }
            k = k + 1;
        }
        if (over) { return null; }
    }
    return to_int(t);
}
"""),
        # Plain decimal only: a sign, digits, at most one dot, and a digit
        # somewhere. DELIBERATELY NARROWER than to_number, which also takes
        # "1e3", "NaN" and "Inf" — and rejects "1e999" for being out of
        # range, which a validator written here would have to know the
        # double range to reproduce. Narrower is the safe direction, and the
        # input this exists for is a quantity or a price typed into a form,
        # not scientific notation. to_number is still there for the rest.
        # json_valid(s): true when `json_decode(s)` cannot abort. json_decode
        # ABORTS on invalid JSON and the abort is not catchable, so a server
        # decoding a request body died on the first malformed one (EMP ESCOPO
        # L-05). Same shape as parse_int: a front-end desugaring, so every
        # backend has it, and a SUBSET of the strictest engine's accept set
        # (the Go VM's encoding/json), measured, not assumed:
        #   - the standard grammar: no leading zeros, no `1.`, no `.5`, no
        #     trailing commas, one top-level value, whitespace " \t\n\r";
        #   - control characters must be escaped inside strings ("\x01" is
        #     refused by Go); \uXXXX needs 4 hex digits (lone surrogates are
        #     accepted by Go, so they pass here too);
        #   - numbers: Go refuses a number that overflows float64 (1.8e308
        #     and up) and accepts any underflow. Refused here when the
        #     integer digits plus the exponent exceed 308 — which also refuses
        #     1e308 itself: narrower than Go, the safe direction;
        #   - nesting deeper than 1000 levels is refused (Go's limit is 10000;
        #     this keeps the validator's own stack string small).
        'json_valid': ('__cryo_json_valid', 'bool', r"""
fn __cryo_json_valid(string s) -> bool ={
    int n = len(s);
    int i = 0;
    string stack = "";
    int state = 0;
    bool can_close = false;
    while (true) {
        while (i < n && contains(" \t\n\r", s[i])) { i = i + 1; }
        if (i >= n) { break; }
        string c = s[i];
        int top_i = len(stack) - 1;
        string top = "";
        if (top_i >= 0) { top = stack[top_i]; }
        if (state == 1) {
            if (c == "," && top == "[") { state = 0; can_close = false; i = i + 1; continue; }
            if (c == "," && top == "{") { state = 2; can_close = false; i = i + 1; continue; }
            if ((c == "]" && top == "[") || (c == "}" && top == "{")) {
                stack = substr(stack, 0, top_i);
                i = i + 1;
                continue;
            }
            return false;
        }
        if (state == 3) {
            if (c != ":") { return false; }
            state = 0;
            can_close = false;
            i = i + 1;
            continue;
        }
        if (state == 2) {
            if (c == "}" && can_close) {
                stack = substr(stack, 0, top_i);
                state = 1;
                i = i + 1;
                continue;
            }
            if (c != "\"") { return false; }
        }
        if (state == 0) {
            if (c == "]" && can_close && top == "[") {
                stack = substr(stack, 0, top_i);
                state = 1;
                i = i + 1;
                continue;
            }
            if (c == "[" || c == "{") {
                if (len(stack) >= 1000) { return false; }
                stack = stack + c;
                can_close = true;
                if (c == "{") { state = 2; }
                i = i + 1;
                continue;
            }
            if (c == "t" || c == "f" || c == "n") {
                string w = "null";
                if (c == "t") { w = "true"; }
                if (c == "f") { w = "false"; }
                if (i + len(w) > n) { return false; }
                if (substr(s, i, len(w)) != w) { return false; }
                i = i + len(w);
                state = 1;
                continue;
            }
            if (c == "-" || contains("0123456789", c)) {
                if (c == "-") { i = i + 1; }
                if (i >= n) { return false; }
                if (!contains("0123456789", s[i])) { return false; }
                int intdigits = 0;
                if (s[i] == "0") {
                    i = i + 1;
                } else {
                    while (i < n && contains("0123456789", s[i])) { i = i + 1; intdigits = intdigits + 1; }
                }
                if (i < n && s[i] == ".") {
                    i = i + 1;
                    if (i >= n) { return false; }
                    if (!contains("0123456789", s[i])) { return false; }
                    while (i < n && contains("0123456789", s[i])) { i = i + 1; }
                }
                int expo = 0;
                if (i < n && (s[i] == "e" || s[i] == "E")) {
                    i = i + 1;
                    bool eneg = false;
                    if (i < n && (s[i] == "+" || s[i] == "-")) {
                        if (s[i] == "-") { eneg = true; }
                        i = i + 1;
                    }
                    int e0 = i;
                    while (i < n && contains("0123456789", s[i])) { i = i + 1; }
                    if (i == e0) { return false; }
                    while (e0 < i - 1 && s[e0] == "0") { e0 = e0 + 1; }
                    if (i - e0 > 4) {
                        if (!eneg) { return false; }
                        expo = 0 - 99999;
                    } else {
                        expo = to_int(substr(s, e0, i - e0));
                        if (eneg) { expo = 0 - expo; }
                    }
                }
                if (intdigits + expo > 308) { return false; }
                state = 1;
                continue;
            }
            if (c != "\"") { return false; }
        }
        i = i + 1;
        bool closed = false;
        while (i < n) {
            string d = s[i];
            if (d == "\"") { closed = true; i = i + 1; break; }
            if (d < " ") { return false; }
            if (d == "\\") {
                if (i + 1 >= n) { return false; }
                string e = s[i + 1];
                if (contains("\"\\/bfnrt", e)) { i = i + 2; continue; }
                if (e != "u") { return false; }
                if (i + 5 >= n) { return false; }
                int h = i + 2;
                while (h < i + 6) {
                    if (!contains("0123456789abcdefABCDEF", s[h])) { return false; }
                    h = h + 1;
                }
                i = i + 6;
                continue;
            }
            i = i + 1;
        }
        if (!closed) { return false; }
        if (state == 2) { state = 3; } else { state = 1; }
    }
    return state == 1 && len(stack) == 0;
}
"""),
        'parse_number': ('__cryo_parse_number', 'number?', r"""
fn __cryo_parse_number(string s) -> number? ={
    string t = trim(s);
    int n = len(t);
    if (n == 0) { return null; }
    int i = 0;
    if (t[0] == "-" || t[0] == "+") { i = 1; }
    if (i >= n) { return null; }
    int dots = 0;
    int digits = 0;
    int j = i;
    while (j < n) {
        string c = t[j];
        if (c == ".") { dots = dots + 1; }
        else {
            if (!contains("0123456789", c)) { return null; }
            digits = digits + 1;
        }
        j = j + 1;
    }
    if (dots > 1) { return null; }
    if (digits == 0) { return null; }
    return to_number(t);
}
"""),
        # ── prefix/suffix and blankness ──
        #
        # is_blank("") is TRUE, and that is a deliberate asymmetry with the
        # is_* classifiers above, which are false on "". They answer different
        # questions: a classifier asks "does every character qualify", where
        # the empty answer is vacuous and useless; is_blank asks "is there
        # nothing of substance here", where "" is the purest yes. Writing
        # is_blank over trim() rather than over its own whitespace loop is the
        # other half of that: the two cannot disagree about what whitespace is.
        'is_blank': ('__cryo_is_blank', 'bool', r"""
fn __cryo_is_blank(string s) -> bool ={
    return len(trim(s)) == 0;
}
"""),
        # Empty affix returns the string unchanged, matching replace_first's
        # empty-needle rule (11.26 is the standing reminder that the empty
        # needle is exactly where backends have diverged before). Returning s
        # on a miss rather than an optional keeps these usable inline; a caller
        # who needs to know whether it matched already has starts_with.
        'strip_prefix': ('__cryo_strip_prefix', 'string', r"""
fn __cryo_strip_prefix(string s, string p) -> string ={
    int pn = len(p);
    if (pn == 0) { return s; }
    if (!starts_with(s, p)) { return s; }
    return substr(s, pn, len(s) - pn);
}
"""),
        'strip_suffix': ('__cryo_strip_suffix', 'string', r"""
fn __cryo_strip_suffix(string s, string p) -> string ={
    int pn = len(p);
    if (pn == 0) { return s; }
    if (!ends_with(s, p)) { return s; }
    return substr(s, 0, len(s) - pn);
}
"""),
        # ── case ──
        #
        # capitalize LOWERCASES the tail, like Python's str.capitalize, so
        # capitalize("mcDONALD") is "Mcdonald". Leaving the tail alone is a
        # different function, not a better default for this one: title_case
        # already lowercases the non-initial characters of each word, and a
        # capitalize that disagreed with it on the same input would be the
        # surprise.
        # UTF-8: THIS WALKS CHARACTERS, NOT BYTES.
        #
        # It used to index the string with s[i], which is a BYTE, and the
        # results were not merely wrong, they were invalid UTF-8:
        # reverse_str("Ação") came out as "o£Ã§ÃA", capitalize("ótimo") as
        # mojibake, and common_prefix("ação", "açúcar") as the bytes
        # 61 C3 A7 C3 — a dangling lead byte, because ã and ú share one and
        # the byte loop stopped between the two halves of a character.
        #
        # split(s, "") IS character-aware (it yields [A, ç, ã, o] for
        # "Ação"), so the fix needs no native and no engine change: walk
        # that instead. `len()` is still bytes, which is ISSUES/30 — these
        # helpers no longer depend on it.
        'capitalize': ('__cryo_capitalize', 'string', r"""
fn __cryo_capitalize(string s) -> string ={
    string[] cs = split(s, "");
    if (len(cs) == 0) { return s; }
    string head = cs[0];
    int hb = len(head);
    return upper(head) + lower(substr(s, hb, len(s) - hb));
}
"""),
        # Case-insensitive equality via lower() on both sides rather than a
        # character walk: whatever lower() does to a character is then what
        # this agrees with, which is the property that matters.
        'equals_ignore_case': ('__cryo_equals_ignore_case', 'bool', r"""
fn __cryo_equals_ignore_case(string a, string b) -> bool ={
    return lower(a) == lower(b);
}
"""),
        # ── last-match replace, the mirror of replace_first ──
        #
        # Scans backwards from the last position a match could start at, so
        # the FIRST hit found is the last one in the string. Same empty-needle
        # rule, same unchanged-on-miss rule.
        'replace_last': ('__cryo_replace_last', 'string', r"""
fn __cryo_replace_last(string s, string old, string neu) -> string ={
    int oldn = len(old);
    if (oldn == 0) { return s; }
    int i = len(s) - oldn;
    while (i >= 0) {
        if (substr(s, i, oldn) == old) {
            return substr(s, 0, i) + neu + substr(s, i + oldn, len(s) - i - oldn);
        }
        i = i - 1;
    }
    return s;
}
"""),
        # ── words and shared prefixes ──
        #
        # word_count counts RUNS of non-whitespace, so repeated separators do
        # not invent empty words — len(split(s, " ")) does, which is why this
        # is not that. Same whitespace set as trim/is_space/title_case.
        'word_count': ('__cryo_word_count', 'int', r"""
fn __cryo_word_count(string s) -> int ={
    int total = 0;
    int i = 0;
    int n = len(s);
    bool in_word = false;
    while (i < n) {
        string c = s[i];
        if (c == " " || c == "\t" || c == "\n" || c == "\r") {
            in_word = false;
        } else {
            if (!in_word) { total = total + 1; }
            in_word = true;
        }
        i = i + 1;
    }
    return total;
}
"""),
        # Character-wise, not word- or path-wise: a path-aware version would
        # have to pick a separator, and that is a decision this does not need
        # to make. substr(a, 0, i) rather than building the string up means
        # the result is a slice of the first argument, so the two orders of
        # the same pair give the same answer.
        # UTF-8: THIS WALKS CHARACTERS, NOT BYTES.
        #
        # It used to index the string with s[i], which is a BYTE, and the
        # results were not merely wrong, they were invalid UTF-8:
        # reverse_str("Ação") came out as "o£Ã§ÃA", capitalize("ótimo") as
        # mojibake, and common_prefix("ação", "açúcar") as the bytes
        # 61 C3 A7 C3 — a dangling lead byte, because ã and ú share one and
        # the byte loop stopped between the two halves of a character.
        #
        # split(s, "") IS character-aware (it yields [A, ç, ã, o] for
        # "Ação"), so the fix needs no native and no engine change: walk
        # that instead. `len()` is still bytes, which is ISSUES/30 — these
        # helpers no longer depend on it.
        'common_prefix': ('__cryo_common_prefix', 'string', r"""
fn __cryo_common_prefix(string a, string b) -> string ={
    string[] ca = split(a, "");
    string[] cb = split(b, "");
    int n = len(ca);
    if (len(cb) < n) { n = len(cb); }
    string out = "";
    int i = 0;
    while (i < n) {
        if (ca[i] != cb[i]) { break; }
        out = out + ca[i];
        i = i + 1;
    }
    return out;
}
"""),
        # ── character classes (whole-string, like Python's str.isdigit) ──
        #
        # True when EVERY character qualifies and the string is non-empty.
        # Per-character was the other candidate — it is what the self-hosted
        # lexer hand-rolls, four times over — but a one-char rule surprises
        # anyone who writes is_digit(field), and the whole-string rule still
        # answers the one-char question correctly.
        #
        # Empty is FALSE for all four: "every character qualifies" is
        # vacuously true of "", and true is not the answer a validator wants.
        'is_digit': ('__cryo_is_digit', 'bool', r"""
fn __cryo_is_digit(string s) -> bool ={
    int n = len(s);
    if (n == 0) { return false; }
    int i = 0;
    while (i < n) {
        if (!contains("0123456789", s[i])) { return false; }
        i = i + 1;
    }
    return true;
}
"""),
        'is_alpha': ('__cryo_is_alpha', 'bool', r"""
fn __cryo_is_alpha(string s) -> bool ={
    int n = len(s);
    if (n == 0) { return false; }
    int i = 0;
    while (i < n) {
        if (!contains("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", s[i])) { return false; }
        i = i + 1;
    }
    return true;
}
"""),
        'is_alnum': ('__cryo_is_alnum', 'bool', r"""
fn __cryo_is_alnum(string s) -> bool ={
    int n = len(s);
    if (n == 0) { return false; }
    int i = 0;
    while (i < n) {
        string c = s[i];
        bool ok = contains("0123456789", c);
        if (!ok) { ok = contains("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ", c); }
        if (!ok) { return false; }
        i = i + 1;
    }
    return true;
}
"""),
        # The characters trim() strips, so the two agree about whitespace.
        'is_space': ('__cryo_is_space', 'bool', r"""
fn __cryo_is_space(string s) -> bool ={
    int n = len(s);
    if (n == 0) { return false; }
    int i = 0;
    while (i < n) {
        string c = s[i];
        bool ok = c == " ";
        if (!ok) { ok = c == "\t"; }
        if (!ok) { ok = c == "\n"; }
        if (!ok) { ok = c == "\r"; }
        if (!ok) { return false; }
        i = i + 1;
    }
    return true;
}
"""),
        # UTF-8: THIS WALKS CHARACTERS, NOT BYTES.
        #
        # It used to index the string with s[i], which is a BYTE, and the
        # results were not merely wrong, they were invalid UTF-8:
        # reverse_str("Ação") came out as "o£Ã§ÃA", capitalize("ótimo") as
        # mojibake, and common_prefix("ação", "açúcar") as the bytes
        # 61 C3 A7 C3 — a dangling lead byte, because ã and ú share one and
        # the byte loop stopped between the two halves of a character.
        #
        # split(s, "") IS character-aware (it yields [A, ç, ã, o] for
        # "Ação"), so the fix needs no native and no engine change: walk
        # that instead. `len()` is still bytes, which is ISSUES/30 — these
        # helpers no longer depend on it.
        'reverse_str': ('__cryo_reverse_str', 'string', r"""
fn __cryo_reverse_str(string s) -> string ={
    string[] cs = split(s, "");
    string out = "";
    int i = len(cs) - 1;
    while (i >= 0) {
        out = out + cs[i];
        i = i - 1;
    }
    return out;
}
"""),
        # replace() replaces every occurrence; this replaces the first only.
        # An empty needle returns the string unchanged rather than looping —
        # 11.26 is the standing reminder that the empty needle is exactly where
        # the backends have disagreed before.
        'replace_first': ('__cryo_replace_first', 'string', r"""
fn __cryo_replace_first(string s, string old, string neu) -> string ={
    int oldn = len(old);
    if (oldn == 0) { return s; }
    int i = find(s, old);
    if (i < 0) { return s; }
    return substr(s, 0, i) + neu + substr(s, i + oldn, len(s) - i - oldn);
}
"""),
        # Non-overlapping, which is what "how many times does it occur" means
        # to most readers: count_of("aaaa", "aa") is 2, not 3.
        'count_of': ('__cryo_count_of', 'int', r"""
fn __cryo_count_of(string s, string sub) -> int ={
    int bn = len(sub);
    if (bn == 0) { return 0; }
    int total = 0;
    int i = 0;
    int n = len(s);
    while (i + bn <= n) {
        if (substr(s, i, bn) == sub) {
            total = total + 1;
            i = i + bn;
        } else {
            i = i + 1;
        }
    }
    return total;
}
"""),
        # find() gives the first occurrence; this gives the last, which is
        # what splitting a path or a file extension actually needs.
        'last_index_of': ('__cryo_last_index_of', 'int', r"""
fn __cryo_last_index_of(string s, string sub) -> int ={
    int bn = len(sub);
    if (bn == 0) { return 0 - 1; }
    int i = len(s) - bn;
    while (i >= 0) {
        if (substr(s, i, bn) == sub) { return i; }
        i = i - 1;
    }
    return 0 - 1;
}
"""),
        # lines: split on "\n", tolerate CRLF, and do NOT hand back a phantom
        # empty last line for text that ends with a newline — which is how
        # every file read from disk ends.
        'lines': ('__cryo_lines', 'string[]', r'''
fn __cryo_lines(string s) -> string[] ={
    string[] out = [];
    string[] raw = split(s, "\n");
    int n = len(raw);
    if (n > 0) { if (raw[n - 1] == "") { n = n - 1; } }
    int i = 0;
    while (i < n) {
        string ln = raw[i];
        int m = len(ln);
        if (m > 0) { if (ln[m - 1] == "\r") { ln = substr(ln, 0, m - 1); } }
        out.push(ln);
        i = i + 1;
    }
    return out;
}
'''),
        'chars': ('__cryo_chars', 'string[]', r'''
fn __cryo_chars(string s) -> string[] ={
    return split(s, "");
}
'''),
        # title_case follows Python's str.title(): the first letter of each word
        # is upper, the REST of the word is lower, so "hELLO" becomes "Hello"
        # rather than "HELLO". A word boundary is any whitespace, not only a
        # space — otherwise a tab-separated line would title only its first cell.
        # UTF-8: THIS WALKS CHARACTERS, NOT BYTES.
        #
        # It used to index the string with s[i], which is a BYTE, and the
        # results were not merely wrong, they were invalid UTF-8:
        # reverse_str("Ação") came out as "o£Ã§ÃA", capitalize("ótimo") as
        # mojibake, and common_prefix("ação", "açúcar") as the bytes
        # 61 C3 A7 C3 — a dangling lead byte, because ã and ú share one and
        # the byte loop stopped between the two halves of a character.
        #
        # split(s, "") IS character-aware (it yields [A, ç, ã, o] for
        # "Ação"), so the fix needs no native and no engine change: walk
        # that instead. `len()` is still bytes, which is ISSUES/30 — these
        # helpers no longer depend on it.
        'title_case': ('__cryo_title_case', 'string', r"""
fn __cryo_title_case(string s) -> string ={
    string[] cs = split(s, "");
    string out = "";
    int n = len(cs);
    int i = 0;
    bool at_start = true;
    while (i < n) {
        string c = cs[i];
        if (c == " " || c == "\t" || c == "\n" || c == "\r") {
            out = out + c;
            at_start = true;
        } else {
            if (at_start) { out = out + upper(c); } else { out = out + lower(c); }
            at_start = false;
        }
        i = i + 1;
    }
    return out;
}
"""),
        # The same character set trim() strips, so trim(s) and
        # trim_start(trim_end(s)) agree — a difference there would be the worst
        # kind, since nothing would ever report it.
        'trim_start': ('__cryo_trim_start', 'string', r'''
fn __cryo_trim_start(string s) -> string ={
    int n = len(s);
    int i = 0;
    while (i < n) {
        string c = s[i];
        if (c != " " && c != "\t" && c != "\n" && c != "\r") { break; }
        i = i + 1;
    }
    return substr(s, i, n - i);
}
'''),
        'trim_end': ('__cryo_trim_end', 'string', r'''
fn __cryo_trim_end(string s) -> string ={
    int n = len(s);
    while (n > 0) {
        string c = s[n - 1];
        if (c != " " && c != "\t" && c != "\n" && c != "\r") { break; }
        n = n - 1;
    }
    return substr(s, 0, n);
}
'''),
        # ── Phase 16 / B1 (L-12): calendar date/time desugarings (0 natives) ──
        'date_from_ms': ('__cryo_date_from_ms', 'int[]', r'''
fn __cryo_date_from_ms(int ms, int tz_min) -> int[] ={
    int adj = ms + tz_min * 60000;
    int day_ms = 86400000;
    int days = adj / day_ms;
    int rem = adj - days * day_ms;
    if (rem < 0) {
        rem = rem + day_ms;
        days = days - 1;
    }
    int z = days + 719468;
    int era = (z >= 0 ? z : z - 146096) / 146097;
    int doe = z - era * 146097;
    int yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    int y = yoe + era * 400;
    int doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    int mp = (5 * doy + 2) / 153;
    int d = doy - (153 * mp + 2) / 5 + 1;
    int m = mp + (mp < 10 ? 3 : -9);
    if (m <= 2) { y = y + 1; }
    int hour = rem / 3600000;
    rem = rem - hour * 3600000;
    int minute = rem / 60000;
    rem = rem - minute * 60000;
    int sec = rem / 1000;
    int ms_part = rem - sec * 1000;
    int[] res = [y, m, d, hour, minute, sec, ms_part];
    return res;
}
'''),
        'ms_from_date': ('__cryo_ms_from_date', 'int', r'''
fn __cryo_ms_from_date(int year, int month, int day, int hour, int minute, int second, int tz_min) -> int ={
    int y = year;
    if (month <= 2) { y = y - 1; }
    int era = (y >= 0 ? y : y - 399) / 400;
    int yoe = y - era * 400;
    int mp = month + (month > 2 ? -3 : 9);
    int doy = (153 * mp + 2) / 5 + day - 1;
    int doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    int days = era * 146097 + doe - 719468;
    int utc_ms = days * 86400000 + hour * 3600000 + minute * 60000 + second * 1000;
    return utc_ms - tz_min * 60000;
}
'''),
        'format_datetime': ('__cryo_format_datetime', 'string', r'''
fn __cryo_format_datetime(int ms, int tz_min, string fmt) -> string ={
    int[] dt = date_from_ms(ms, tz_min);
    string ys = to_string(dt[0]);
    while (len(ys) < 4) { ys = "0" + ys; }
    string ms_s = (dt[1] < 10 ? "0" : "") + to_string(dt[1]);
    string ds = (dt[2] < 10 ? "0" : "") + to_string(dt[2]);
    string hs = (dt[3] < 10 ? "0" : "") + to_string(dt[3]);
    string mins = (dt[4] < 10 ? "0" : "") + to_string(dt[4]);
    string ss = (dt[5] < 10 ? "0" : "") + to_string(dt[5]);
    string zs = "Z";
    if (tz_min != 0) {
        string sgn = tz_min > 0 ? "+" : "-";
        int atz = tz_min > 0 ? tz_min : -tz_min;
        int tzh = atz / 60;
        int tzm = atz - tzh * 60;
        zs = sgn + (tzh < 10 ? "0" : "") + to_string(tzh) + ":" + (tzm < 10 ? "0" : "") + to_string(tzm);
    }
    string out = replace(fmt, "%Y", ys);
    out = replace(out, "%m", ms_s);
    out = replace(out, "%d", ds);
    out = replace(out, "%H", hs);
    out = replace(out, "%M", mins);
    out = replace(out, "%S", ss);
    out = replace(out, "%z", zs);
    return out;
}
'''),
        'parse_datetime': ('__cryo_parse_datetime', 'int?', r'''
fn __cryo_parse_datetime(string iso) -> int? ={
    string s = trim(iso);
    int n = len(s);
    if (n < 10) { return null; }
    if (s[4] != "-" || s[7] != "-") { return null; }
    int? y_opt = parse_int(substr(s, 0, 4));
    int? m_opt = parse_int(substr(s, 5, 2));
    int? d_opt = parse_int(substr(s, 8, 2));
    if (y_opt == null || m_opt == null || d_opt == null) { return null; }
    int y = y_opt!;
    int m = m_opt!;
    int d = d_opt!;
    if (m < 1 || m > 12 || d < 1 || d > 31) { return null; }
    int hour = 0;
    int minute = 0;
    int sec = 0;
    int tz_min = 0;
    if (n > 10) {
        if (n < 19) { return null; }
        string sep = s[10];
        if (sep != "T" && sep != "t" && sep != " ") { return null; }
        if (s[13] != ":" || s[16] != ":") { return null; }
        int? h_opt = parse_int(substr(s, 11, 2));
        int? mn_opt = parse_int(substr(s, 14, 2));
        int? sc_opt = parse_int(substr(s, 17, 2));
        if (h_opt == null || mn_opt == null || sc_opt == null) { return null; }
        hour = h_opt!;
        minute = mn_opt!;
        sec = sc_opt!;
        if (hour < 0 || hour > 23 || minute < 0 || minute > 59 || sec < 0 || sec > 59) { return null; }
        if (n > 19) {
            string tz = substr(s, 19, n - 19);
            if (tz == "Z" || tz == "z") {
                tz_min = 0;
            } else if (len(tz) == 6 && (tz[0] == "+" || tz[0] == "-") && tz[3] == ":") {
                int? th = parse_int(substr(tz, 1, 2));
                int? tm = parse_int(substr(tz, 4, 2));
                if (th == null || tm == null) { return null; }
                int tzh = th!;
                int tzm = tm!;
                if (tzh < 0 || tzh > 23 || tzm < 0 || tzm > 59) { return null; }
                tz_min = tzh * 60 + tzm;
                if (tz[0] == "-") { tz_min = -tz_min; }
            } else {
                return null;
            }
        }
    }
    int ms = ms_from_date(y, m, d, hour, minute, sec, tz_min);
    int[] chk = date_from_ms(ms, tz_min);
    if (chk[0] != y || chk[1] != m || chk[2] != d) { return null; }
    return ms;
}
'''),
        'day_of_week': ('__cryo_day_of_week', 'int', r'''
fn __cryo_day_of_week(int ms, int tz_min) -> int ={
    int adj = ms + tz_min * 60000;
    int day_ms = 86400000;
    int days = adj / day_ms;
    int rem = adj - days * day_ms;
    if (rem < 0) { days = days - 1; }
    int dow = (days + 4) % 7;
    if (dow < 0) { dow = dow + 7; }
    return dow;
}
'''),
        'days_between': ('__cryo_days_between', 'int', r'''
fn __cryo_days_between(int ms1, int ms2, int tz_min) -> int ={
    int day_ms = 86400000;
    int a1 = ms1 + tz_min * 60000;
    int d1 = a1 / day_ms;
    if (a1 - d1 * day_ms < 0) { d1 = d1 - 1; }
    int a2 = ms2 + tz_min * 60000;
    int d2 = a2 / day_ms;
    if (a2 - d2 * day_ms < 0) { d2 = d2 - 1; }
    return d2 - d1;
}
'''),
        # ── Phase 16 / B2 (L-04): constant-time string comparison (0 natives) ──
        'constant_time_eq': ('__cryo_constant_time_eq', 'bool', r'''
fn __cryo_constant_time_eq(string a, string b) -> bool ={
    int na = len(a);
    int nb = len(b);
    int diff = na ^ nb;
    int n = na > nb ? na : nb;
    int i = 0;
    while (i < n) {
        string ca = "";
        if (i < na) { ca = a[i]; }
        string cb = "";
        if (i < nb) { cb = b[i]; }
        if (ca != cb) { diff = diff | 1; }
        i = i + 1;
    }
    return diff == 0;
}
'''),
        # ── Phase 16 / B4 (L-11): fixed-scale (10^4) decimal over int64 ──
        'dec_parse': ('__cryo_dec_parse', 'int?', r'''
fn __cryo_dec_parse(string raw) -> int? ={
    string s = trim(raw);
    int n = len(s);
    if (n == 0) { return null; }
    int pos = 0;
    bool neg = false;
    if (s[0] == "-") { neg = true; pos = 1; }
    else if (s[0] == "+") { pos = 1; }
    if (pos >= n) { return null; }
    string whole_s = "";
    string frac_s = "";
    bool seen_dot = false;
    bool seen_digit = false;
    while (pos < n) {
        string ch = s[pos];
        if (ch == ".") {
            if (seen_dot) { return null; }
            seen_dot = true;
        } else if (ch >= "0" && ch <= "9") {
            seen_digit = true;
            if (!seen_dot) { whole_s = whole_s + ch; }
            else { frac_s = frac_s + ch; }
        } else {
            return null;
        }
        pos = pos + 1;
    }
    if (!seen_digit) { return null; }
    int whole = 0;
    if (len(whole_s) > 0) {
        int? w_opt = parse_int(whole_s);
        if (w_opt == null) { return null; }
        whole = w_opt!;
    }
    int frac = 0;
    int round_up = 0;
    int flen = len(frac_s);
    if (flen > 0) {
        string f4 = frac_s;
        if (flen > 4) {
            if (frac_s[4] >= "5") { round_up = 1; }
            f4 = substr(frac_s, 0, 4);
        } else {
            while (len(f4) < 4) { f4 = f4 + "0"; }
        }
        int? f_opt = parse_int(f4);
        if (f_opt == null) { return null; }
        frac = f_opt! + round_up;
    }
    if (whole > 922337203685477 || (whole == 922337203685477 && frac > 5807)) {
        return null;
    }
    int mag = whole * 10000 + frac;
    return neg ? -mag : mag;
}
'''),
        'dec': ('__cryo_dec', 'int', r'''
fn __cryo_dec(string raw) -> int ={
    int? r = dec_parse(raw);
    if (r == null) {
        throw("[Cryo Decimal] invalid decimal literal: " + raw);
    }
    return r!;
}
'''),
        'dec_from_int': ('__cryo_dec_from_int', 'int', r'''
fn __cryo_dec_from_int(int n) -> int ={
    return n * 10000;
}
'''),
        'dec_add': ('__cryo_dec_add', 'int', r'''
fn __cryo_dec_add(int a, int b) -> int ={
    return a + b;
}
'''),
        'dec_sub': ('__cryo_dec_sub', 'int', r'''
fn __cryo_dec_sub(int a, int b) -> int ={
    return a - b;
}
'''),
        'dec_mul': ('__cryo_dec_mul', 'int', r'''
fn __cryo_dec_mul(int a, int b) -> int ={
    bool neg = (a < 0) != (b < 0);
    int ua = a < 0 ? -a : a;
    int ub = b < 0 ? -b : b;
    int ah = ua / 10000;
    int al = ua - ah * 10000;
    int bh = ub / 10000;
    int bl = ub - bh * 10000;
    int prod_hi = (ah * bh) * 10000 + ah * bl + al * bh;
    int prod_lo = al * bl;
    int q = prod_lo / 10000;
    int rem = prod_lo - q * 10000;
    if (rem >= 5000) { q = q + 1; }
    int res = prod_hi + q;
    return neg ? -res : res;
}
'''),
        'dec_div': ('__cryo_dec_div', 'int', r'''
fn __cryo_dec_div(int a, int b) -> int ={
    if (b == 0) {
        int boom = 1 / b;
        return boom;
    }
    bool neg = (a < 0) != (b < 0);
    int ua = a < 0 ? -a : a;
    int ub = b < 0 ? -b : b;
    int q_whole = ua / ub;
    int r = ua - q_whole * ub;
    int q_frac = 0;
    int i = 0;
    while (i < 4) {
        r = r * 10;
        int d = r / ub;
        r = r - d * ub;
        q_frac = q_frac * 10 + d;
        i = i + 1;
    }
    if (r * 2 >= ub) { q_frac = q_frac + 1; }
    int res = q_whole * 10000 + q_frac;
    return neg ? -res : res;
}
'''),
        'dec_round': ('__cryo_dec_round', 'int', r'''
fn __cryo_dec_round(int d, int places) -> int ={
    int p = places;
    if (p < 0) { p = 0; }
    if (p >= 4) { return d; }
    int step = 1;
    int k = 4 - p;
    while (k > 0) { step = step * 10; k = k - 1; }
    bool neg = d < 0;
    int u = neg ? -d : d;
    int q = u / step;
    int rem = u - q * step;
    if (rem * 2 >= step) { q = q + 1; }
    int res = q * step;
    return neg ? -res : res;
}
'''),
        'dec_round_even': ('__cryo_dec_round_even', 'int', r'''
fn __cryo_dec_round_even(int d, int places) -> int ={
    int p = places;
    if (p < 0) { p = 0; }
    if (p >= 4) { return d; }
    int step = 1;
    int k = 4 - p;
    while (k > 0) { step = step * 10; k = k - 1; }
    bool neg = d < 0;
    int u = neg ? -d : d;
    int q = u / step;
    int rem = u - q * step;
    if (rem * 2 > step || (rem * 2 == step && (q % 2) != 0)) { q = q + 1; }
    int res = q * step;
    return neg ? -res : res;
}
'''),
        'dec_to_string': ('__cryo_dec_to_string', 'string', r'''
fn __cryo_dec_to_string(int d, int places) -> string ={
    int p = places;
    if (p < 0) { p = 0; }
    if (p > 4) { p = 4; }
    int r = dec_round(d, p);
    bool neg = r < 0;
    int u = neg ? -r : r;
    int whole = u / 10000;
    int frac = u - whole * 10000;
    string sign = (neg && u != 0) ? "-" : "";
    if (p == 0) {
        return sign + to_string(whole);
    }
    string fs = to_string(frac);
    while (len(fs) < 4) { fs = "0" + fs; }
    return sign + to_string(whole) + "." + substr(fs, 0, p);
}
'''),
        # ── Phase 18: advanced bit-level & logic helpers (0 natives) ──
        'popcount': ('__cryo_popcount', 'int', r'''
fn __cryo_popcount(int x) -> int ={
    int c = 0;
    int v = x;
    if (v < 0) {
        c = c + (v & 1);
        v = (v >> 1) & 9223372036854775807;
    }
    while (v > 0) {
        c = c + (v & 1);
        v = v >> 1;
    }
    return c;
}
'''),
        'rotl32': ('__cryo_rotl32', 'int', r'''
fn __cryo_rotl32(int x, int n) -> int ={
    int u = x & 4294967295;
    int k = n & 31;
    if (k == 0) { return u; }
    return ((u << k) | (u >> (32 - k))) & 4294967295;
}
'''),
        'rotr32': ('__cryo_rotr32', 'int', r'''
fn __cryo_rotr32(int x, int n) -> int ={
    int u = x & 4294967295;
    int k = n & 31;
    if (k == 0) { return u; }
    return ((u >> k) | (u << (32 - k))) & 4294967295;
}
'''),
        'in_range': ('__cryo_in_range', 'bool', r'''
fn __cryo_in_range(int x, int lo, int hi) -> bool ={
    return x >= lo && x <= hi;
}
'''),
        'lerp': ('__cryo_lerp', 'number', r'''
fn __cryo_lerp(number a, number b, number t) -> number ={
    return a + (b - a) * t;
}
'''),
        'implies': ('__cryo_implies', 'bool', r'''
fn __cryo_implies(bool a, bool b) -> bool ={
    return !a || b;
}
'''),
        'xor_bool': ('__cryo_xor_bool', 'bool', r'''
fn __cryo_xor_bool(bool a, bool b) -> bool ={
    return a != b;
}
'''),
        # ── Phase 19: structured multi-threading helpers (0 extra natives) ──
        'thread_join_all': ('__cryo_thread_join_all', 'any[]', r'''
fn __cryo_thread_join_all(int[] handles) -> any[] ={
    any[] out = [];
    int i = 0;
    while (i < len(handles)) {
        out.push(thread_join(handles[i]));
        i = i + 1;
    }
    return out;
}
'''),
        'with_lock': ('__cryo_with_lock', 'any', r'''
fn __cryo_with_lock(int m, fn() -> any work) -> any ={
    mutex_lock(m);
    defer mutex_unlock(m);
    return work();
}
'''),
        # ── Phase 20: spread merge, functional collection & reliability helpers (0 natives) ──
        'map_merge': ('__cryo_map_merge', 'map<string,any>', r'''
fn __cryo_map_merge(map<string, any> a, map<string, any> b) -> map<string, any> ={
    map<string, any> out = {};
    string[] ka = keys(a);
    int i = 0;
    while (i < len(ka)) {
        string k = ka[i];
        out[k] = a[k];
        i = i + 1;
    }
    string[] kb = keys(b);
    int j = 0;
    while (j < len(kb)) {
        string k = kb[j];
        out[k] = b[k];
        j = j + 1;
    }
    return out;
}
'''),
        'take': ('__cryo_take', 'any[]', r'''
fn __cryo_take(any[] xs, int n) -> any[] ={
    if (n <= 0) { return []; }
    int end = n > len(xs) ? len(xs) : n;
    return slice(xs, 0, end);
}
'''),
        'drop': ('__cryo_drop', 'any[]', r'''
fn __cryo_drop(any[] xs, int n) -> any[] ={
    if (n <= 0) { return slice(xs, 0, len(xs)); }
    if (n >= len(xs)) { return []; }
    return slice(xs, n, len(xs));
}
'''),
        'chunk': ('__cryo_chunk', 'any[]', r'''
fn __cryo_chunk(any[] xs, int size) -> any[] ={
    if (size <= 0) { return []; }
    any[] out = [];
    int n = len(xs);
    int i = 0;
    while (i < n) {
        int end = i + size;
        if (end > n) { end = n; }
        out.push(slice(xs, i, end));
        i = i + size;
    }
    return out;
}
'''),
        'unique': ('__cryo_unique', 'any[]', r'''
fn __cryo_unique(any[] xs) -> any[] ={
    any[] out = [];
    int i = 0;
    while (i < len(xs)) {
        if (index_of(out, xs[i]) < 0) {
            out.push(xs[i]);
        }
        i = i + 1;
    }
    return out;
}
'''),
        'flatten': ('__cryo_flatten', 'any[]', r'''
fn __cryo_flatten(any[] xs) -> any[] ={
    any[] out = [];
    int i = 0;
    while (i < len(xs)) {
        any[] sub = xs[i];
        int j = 0;
        while (j < len(sub)) {
            out.push(sub[j]);
            j = j + 1;
        }
        i = i + 1;
    }
    return out;
}
'''),
        'zip_arr': ('__cryo_zip_arr', 'any[]', r'''
fn __cryo_zip_arr(any[] a, any[] b) -> any[] ={
    int n = len(a) < len(b) ? len(a) : len(b);
    any[] out = [];
    int i = 0;
    while (i < n) {
        out.push([a[i], b[i]]);
        i = i + 1;
    }
    return out;
}
'''),
        'retry': ('__cryo_retry', 'any', r'''
fn __cryo_retry(int attempts, fn() -> any work) -> any ={
    int max_try = attempts < 1 ? 1 : attempts;
    int i = 0;
    string last_err = "";
    while (i < max_try) {
        bool failed = false;
        any res = null;
        try {
            res = work();
        } catch (string e) {
            failed = true;
            last_err = e;
        }
        if (!failed) { return res; }
        i = i + 1;
    }
    throw(last_err);
    return null;
}
'''),
    }

    def _desugar_str_builtin(self, name, args, line):
        helper, _ret, source = self._STR_HELPERS[name]
        # Most take just the string; the few that take more declare it in
        # _STR_HELPER_ARITY, kept as an exceptions table so the entries above
        # keep the shape they had.
        want = self._STR_HELPER_ARITY.get(name, 1)
        if len(args) != want:
            noun = "argument" if want == 1 else "arguments"
            raise ParseError(
                f"[Syntax Error] Line {line}: {name} takes {want} {noun}, "
                f"not {len(args)}")
        if helper not in self.user_defined_fns:
            self.user_defined_fns.add(helper)
            from lexer import Lexer as _Lexer      # local import (no cycle)
            sub = Parser(_Lexer(source).tokenize())
            prog = sub.parse()
            # The helper's own body may desugar further (the `while` does not,
            # today — but adopting the sub-parser's synthetics is what keeps
            # that from becoming a silent missing-function later).
            for fn in sub.synthetic_fns:
                if fn.name not in self.user_defined_fns:
                    self.user_defined_fns.add(fn.name)
                    self.synthetic_fns.append(fn)
            # BOTH loops can see the same function, and until a helper called
            # another helper neither did. parse() ends by extending its
            # statements with its own synthetic_fns (see the end of parse),
            # so when fb_rect's body calls fb_set, the sub-parser hands back
            # __cryo_fb_set TWICE: once in sub.synthetic_fns, adopted just
            # above, and again inside prog.statements. Appending both gave
            #
            #   [Semantic Error] duplicate declaration '__cryo_fb_set'
            #
            # which is a hard error, so the whole feature was unusable.
            #
            # Guarding on the names already in synthetic_fns rather than on
            # user_defined_fns: `helper` itself was registered there at the
            # top of this function, so a user_defined_fns test would skip the
            # very declaration this loop exists to add.
            have = {f.name for f in self.synthetic_fns}
            for st in prog.statements:
                if isinstance(st, FunctionDecl) and st.name not in have:
                    have.add(st.name)
                    self.synthetic_fns.append(st)
        return CallExpr(helper, args, line=line)

    def _desugar_map(self, arr, f):
        elem_t, arr_t = self._extract_fn_info(f, 1)
        fn_name = f"__map_{self._gen_id()}"
        init_res = VarDecl(arr_t, '__res', ArrayLiteral([]))
        loop_var = f"__x_{self._gen_id()}"
        push_stmt = MethodCallExpr(Identifier("__res"), "push", [CallValueExpr(Identifier("f"), [Identifier(loop_var)])])
        for_loop = ForEach(elem_t, loop_var, Identifier("arr"), [push_stmt])
        return_stmt = Return(Identifier("__res"))
        fn_decl = FunctionDecl(fn_name, [(arr_t, "arr"), (f"fn({elem_t})->{elem_t}", "f")], arr_t, [init_res, for_loop, return_stmt])
        self.synthetic_fns.append(fn_decl)
        return CallExpr(fn_name, [arr, f])

    def _desugar_filter(self, arr, f):
        elem_t, arr_t = self._extract_fn_info(f, 1)
        fn_name = f"__filter_{self._gen_id()}"
        init_res = VarDecl(arr_t, '__res', ArrayLiteral([]))
        loop_var = f"__x_{self._gen_id()}"
        cond_call = CallValueExpr(Identifier("f"), [Identifier(loop_var)])
        if_stmt = If(cond_call, [MethodCallExpr(Identifier("__res"), "push", [Identifier(loop_var)])], None)
        for_loop = ForEach(elem_t, loop_var, Identifier("arr"), [if_stmt])
        return_stmt = Return(Identifier("__res"))
        fn_decl = FunctionDecl(fn_name, [(arr_t, "arr"), (f"fn({elem_t})->bool", "f")], arr_t, [init_res, for_loop, return_stmt])
        self.synthetic_fns.append(fn_decl)
        return CallExpr(fn_name, [arr, f])

    def _desugar_reduce(self, arr, f, init):
        acc_t, elem_t, arr_t = self._extract_fn_info(f, 2)
        fn_name = f"__reduce_{self._gen_id()}"
        init_acc = VarDecl(acc_t, '__acc', Identifier("init"))
        loop_var = f"__x_{self._gen_id()}"
        call_f = CallValueExpr(Identifier("f"), [Identifier("__acc"), Identifier(loop_var)])
        assign_acc = Assignment("__acc", call_f)
        for_loop = ForEach(elem_t, loop_var, Identifier("arr"), [assign_acc])
        return_stmt = Return(Identifier("__acc"))
        fn_decl = FunctionDecl(fn_name, [(arr_t, "arr"), (f"fn({acc_t},{elem_t})->{acc_t}", "f"), (acc_t, "init")], acc_t, [init_acc, for_loop, return_stmt])
        self.synthetic_fns.append(fn_decl)
        return CallExpr(fn_name, [arr, f, init])

    def _desugar_find_first(self, arr, f):
        elem_t, arr_t = self._extract_fn_info(f, 1)
        fn_name = f"__find_first_{self._gen_id()}"
        loop_var = f"__x_{self._gen_id()}"
        cond_call = CallValueExpr(Identifier("f"), [Identifier(loop_var)])
        if_stmt = If(cond_call, [Return(Identifier(loop_var))], None)
        for_loop = ForEach(elem_t, loop_var, Identifier("arr"), [if_stmt])
        return_stmt = Return(Literal('null', None))
        fn_decl = FunctionDecl(fn_name, [(arr_t, "arr"), (f"fn({elem_t})->bool", "f")], "any", [for_loop, return_stmt])
        self.synthetic_fns.append(fn_decl)
        return CallExpr(fn_name, [arr, f])

    def _desugar_any(self, arr, f):
        elem_t, arr_t = self._extract_fn_info(f, 1)
        fn_name = f"__any_{self._gen_id()}"
        loop_var = f"__x_{self._gen_id()}"
        cond_call = CallValueExpr(Identifier("f"), [Identifier(loop_var)])
        if_stmt = If(cond_call, [Return(Literal('bool', True))], None)
        for_loop = ForEach(elem_t, loop_var, Identifier("arr"), [if_stmt])
        return_stmt = Return(Literal('bool', False))
        fn_decl = FunctionDecl(fn_name, [(arr_t, "arr"), (f"fn({elem_t})->bool", "f")], "bool", [for_loop, return_stmt])
        self.synthetic_fns.append(fn_decl)
        return CallExpr(fn_name, [arr, f])

    def _desugar_all(self, arr, f):
        elem_t, arr_t = self._extract_fn_info(f, 1)
        fn_name = f"__all_{self._gen_id()}"
        loop_var = f"__x_{self._gen_id()}"
        cond_call = CallValueExpr(Identifier("f"), [Identifier(loop_var)])
        not_cond = UnaryExpr("!", cond_call)
        if_stmt = If(not_cond, [Return(Literal('bool', False))], None)
        for_loop = ForEach(elem_t, loop_var, Identifier("arr"), [if_stmt])
        return_stmt = Return(Literal('bool', True))
        fn_decl = FunctionDecl(fn_name, [(arr_t, "arr"), (f"fn({elem_t})->bool", "f")], "bool", [for_loop, return_stmt])
        self.synthetic_fns.append(fn_decl)
        return CallExpr(fn_name, [arr, f])
