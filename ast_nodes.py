# ============================================================
#  Cryo Compiler - AST Nodes  (v0.2)
# ============================================================
import copy
from dataclasses import dataclass, field, fields
from typing import Optional, List, Any, Tuple, Dict


@dataclass
class Node:
    pass


def carry_meta(src, dst):
    """Copy a node's source position onto a node rebuilt from it.

    Several passes rewrite the tree by CONSTRUCTING replacement nodes rather
    than mutating them — module resolution rewrites `ns::name`, monomorphize
    substitutes type parameters. Each such constructor has to pass `line=`
    explicitly, and they only did for a handful of node classes, because `line`
    is a declared field on 16 of the 56 classes here and a plain attribute the
    parser attaches on the other 40.

    The result was silent and easy to miss: the program still compiled and ran
    correctly, but arrived at the code generator with no line on anything
    inside a function body, so the .pyro debug section held 3 entries for a
    20-line program. That section is what stack traces and line breakpoints
    read — a stack trace pointing at the wrong line is worse than none.

    Call this after rebuilding a node, rather than adding `line=` to each
    constructor call, so a node type added later cannot reintroduce it.
    """
    names = {f.name for f in fields(src)}
    for k, v in vars(src).items():
        if k not in names:
            setattr(dst, k, v)
    # And when the class DOES declare `line` but the rebuild forgot to pass it:
    # the field default is 0, which must not be left standing over a real line.
    ln = getattr(src, 'line', 0)
    if ln and not getattr(dst, 'line', 0):
        setattr(dst, 'line', ln)

def map_children(node, fn):
    """`node` with `fn` applied to every child node, wherever it is held.

    Children live in plain fields, in lists, and in lists of tuples (a map
    literal's pairs, a struct literal's fields). A pass that spells those out
    class by class silently skips whatever class it forgot — generic code
    inside a `match` or a `try` was never monomorphized for exactly that
    reason — so a pass handles the classes it has something to say about and
    hands the rest to this.

    Returns `node` itself when nothing changed; otherwise a copy, carrying the
    source position and any other attribute along.
    """
    def go(v):
        if isinstance(v, (Node, EnumMember)):
            return fn(v) if isinstance(v, Node) else v
        if isinstance(v, (list, tuple)):
            new = [go(x) for x in v]
            if all(a is b for a, b in zip(new, v)):
                return v
            return type(v)(new)
        return v

    out = node
    for f in fields(node):
        old = getattr(node, f.name)
        new = go(old)
        if new is not old:
            if out is node:
                out = copy.copy(node)
            setattr(out, f.name, new)
    return out


@dataclass
class Program(Node):
    statements: List[Node]

# -- declared types ------------------------------------

@dataclass
class StructField(Node):
    field_type: str
    name:       str
    default:    Optional[Node] = None   # `int qtd = 1;` — filled in by typecheck.resolve
    line:       int = 0

@dataclass
class TypeAliasDecl(Node):
    """`type Id = int;` — expanded away before generics (generics.expand_aliases)."""
    name:        str
    target_type: str
    line:        int = 0
    is_pub:      bool = False

@dataclass
class StructDecl(Node):
    name:        str
    fields:      List[StructField]
    line:        int = 0
    type_params: List[str] = field(default_factory=list)
    type_bounds: Dict[str, str] = field(default_factory=dict)
    is_pub:      bool = False

@dataclass
class TraitMethodSig(Node):
    name:        str
    params:      List[Tuple[str, str]]
    return_type: Optional[str]

@dataclass
class TraitDecl(Node):
    name:    str
    methods: List[TraitMethodSig]
    line:    int = 0
    is_pub:  bool = False

@dataclass
class ImplDecl(Node):
    trait_name:  Optional[str]
    target_type: str
    methods:     List['FunctionDecl']
    line:        int = 0

@dataclass
class EnumMember:
    name:   str
    fields: List[str]  # List of associated types, e.g: ["int"], or empty
    line:   int = 0

@dataclass
class EnumDecl(Node):
    name:    str
    members: List[EnumMember]
    line:    int = 0
    is_pub:  bool = False

@dataclass
class MatchCase(Node):
    pattern_name: str         # ex: "Ok", "Err", "_"
    pattern_vars: List[str]   # ex: ["v"]
    body:         List[Node]  # Block instructions
    line:         int = 0
    # Roadmap 11.4 — `Ok(v) if v > 0 => ...`. The parser lowers guards away
    # (same-constructor cases collapse into one case holding an if/else chain),
    # so this only ever holds a value between _match_stmt parsing a case and
    # _lower_match_guards rewriting it. No code generator sees it set, which is
    # why guards needed no backend changes.
    guard:        Optional[Node] = None

@dataclass
class MatchStatement(Node):
    subject: Node
    cases:   List[MatchCase]
    line:    int = 0

@dataclass
class SkillDecl(Node):
    """Native LLM skill: name + configuration (compiled in the binary).
    Replaces SKILL.md files with native and compact data."""
    name:   str
    fields: List[Tuple[str, 'Node']]   # key -> value (desc, model, tools, ...)

# -- variables / constants ------------------------------

@dataclass
class VarDecl(Node):
    var_type: str
    name:     str
    value:    Optional[Node]

@dataclass
class ConstDecl(Node):
    var_type: str
    name:     str
    value:    Node
    is_pub:   bool = False
    line:     int = 0

@dataclass
class Assignment(Node):
    name:  str
    value: Node

@dataclass
class IndexAssignment(Node):
    obj:   Node
    index: Node
    value: Node
    line:  int = 0

@dataclass
class FieldAssignment(Node):
    obj:   Node
    field: str
    value: Node
    line:  int = 0

@dataclass
class CompoundAssignment(Node):
    op:    str
    name:  str
    value: Node

@dataclass
class Increment(Node):
    op:   str
    name: str

# -- functions ---------------------------------------------

@dataclass
class FunctionDecl(Node):
    name:        str
    params:      List[Tuple[str, str]]
    return_type: Optional[str]
    body:        List[Node]
    is_tool:     bool = False   # 'tool fn' — exposed to LLMs (Phase 3)
    is_test:     bool = False   # 'test fn' — collected by `cryoc test` (12.1)
    line:        int = 0
    type_params: List[str] = field(default_factory=list)
    type_bounds: Dict[str, str] = field(default_factory=dict)
    is_pub:      bool = False
    # Default value of each parameter (None = required); [] when there are none.
    # Carried on the node, not in a parser table, so a caller in ANOTHER module
    # gets them too.
    defaults:    List[Optional[Node]] = field(default_factory=list)

@dataclass
class Block(Node):
    body: List[Node]

@dataclass
class Return(Node):
    value: Optional[Node]

@dataclass
class If(Node):
    condition: Node
    then_body: List[Node]
    else_body: Optional[List[Node]]

@dataclass
class While(Node):
    condition: Node
    body:      List[Node]

@dataclass
class For(Node):
    init:      Optional[Node]
    condition: Optional[Node]
    update:    Optional[Node]
    body:      List[Node]

@dataclass
class DoWhile(Node):
    body:      List[Node]
    condition: Node

@dataclass
class ForEach(Node):
    var_type: str
    var_name: str
    iterable: Node
    body:     List[Node]

@dataclass
class TryCatch(Node):
    try_body:     List[Node]
    catch_type:   Optional[str]
    catch_name:   Optional[str]
    catch_body:   Optional[List[Node]]
    finally_body: Optional[List[Node]]

@dataclass
class Break(Node):
    label: Optional[str] = None   # `break outer;` — lowered by the parser

@dataclass
class Continue(Node):
    label: Optional[str] = None

@dataclass
class SwitchCase(Node):
    values: List[Node]      # case values (>=1); empty = default
    body:   List[Node]

@dataclass
class Switch(Node):
    subject:      Node
    cases:        List[SwitchCase]
    default_body: Optional[List[Node]]

# -- security -------------------------------------------

@dataclass
class Assert(Node):
    condition: Node
    message:   Optional[Node]
    line:      int = 0

@dataclass
class SafetyBlock(Node):
    """'safe { }' or 'unsafe { }' block that controls instrumentation."""
    safe: bool
    body: List[Node]

# -- imports ---------------------------------------------

@dataclass
class Import(Node):
    lang: str

@dataclass
class ModuleImport(Node):
    """Import of another Cryo file: import "utils.cryo" as utils (resolved by compiler)."""
    path:  str
    alias: Optional[str] = None

@dataclass
class QualifiedIdentifier(Node):
    namespace: str
    name:      str
    line:      int = 0

@dataclass
class Library(Node):
    name: str
    lang: str = ""   # foreign language to which the library belongs (e.g.: "c", "go")

@dataclass
class PermissionsDecl(Node):
    """Roadmap 11.12 — what the program declares it needs.

    `grants` maps a capability name (read/write/net/exec/env) to the values
    granted for it. The compiler refuses an undeclared capability, and the
    same list is embedded in the artifact so the runtime enforces it.
    """
    grants: Dict[str, List[str]]
    line:   int = 0


@dataclass
class ForeignBlock(Node):
    lang: str
    code: str
    # Roadmap 10.12 — structure parameters: `>Lang( ... )<k = v, ...>`.
    # Each entry wires this block to something outside it: another foreign
    # block (named by the Cryo function wrapping it), a Cryo function, or a
    # Cryo variable. Empty list = the plain `>Lang( ... )` form; `<>` is also
    # legal and means "declares a parameter list, currently empty".
    params: List[Tuple[str, str]] = field(default_factory=list)
    name:   str = ""     # set by the frontend pass to the enclosing fn, if any

# -- expressions ------------------------------------------

@dataclass
class BinaryExpr(Node):
    op:    str
    left:  Node
    right: Node

@dataclass
class TernaryExpr(Node):
    condition:   Node
    then_value:  Node
    else_value:  Node

@dataclass
class CastExpr(Node):
    """Type conversion/assertion: 'expr as Type' (e.g.: json_decode(s) as T)."""
    expr:        Node
    target_type: str

@dataclass
class UnwrapExpr(Node):
    """Unwraps an optional: 'x!' (aborts if null)."""
    operand: Node
    proven: bool = False     # put there by typecheck.unwrap_narrowed, after a test

@dataclass
class TryExpr(Node):
    """Error propagation: 'expr?'. If expr is Ok(v)/non-null, it evaluates to v;
    if it is Err(e)/null, the function returns early with this error/null (Phase 8.3)."""
    operand: Node
    line:    int = 0

@dataclass
class SpawnExpr(Node):
    """Starts a concurrent task and returns a Future<T>: 'spawn expr'."""
    expr: Node

@dataclass
class AwaitExpr(Node):
    """Awaits the result of a Future<T>: 'await f'."""
    expr: Node

@dataclass
class MapLiteral(Node):
    pairs: List[Tuple[Node, Node]]

@dataclass
class UnaryExpr(Node):
    op:      str
    operand: Node

@dataclass
class CallExpr(Node):
    callee:    str
    args:      List[Node]
    line:      int = 0
    type_args: List[str] = field(default_factory=list)

@dataclass
class CallValueExpr(Node):
    """Call whose callee is an arbitrary expression, e.g. `f(a)(b)` or
    `pick(true)(10)`. CallExpr covers the common `name(args)` case; this covers
    calling the *result* of an expression (a function value)."""
    callee: Node
    args:   List[Node]
    line:   int = 0

@dataclass
class MethodCallExpr(Node):
    obj:    Node
    method: str
    args:   List[Node]

@dataclass
class FieldAccess(Node):
    obj:   Node
    field: str

@dataclass
class IndexAccess(Node):
    obj:   Node
    index: Node

@dataclass
class ArrayLiteral(Node):
    elements: List[Node]

@dataclass
class StructInit(Node):
    struct_name: str
    fields:      List[Tuple[str, Node]]
    type_args:   List[str] = field(default_factory=list)
    base:        Optional[Node] = None   # `T { ...base, f: v }`
    line:        int = 0

@dataclass
class NamedArg(Node):
    """`f(qtd: 3)` — put in its parameter's position by typecheck.resolve."""
    name:  str
    value: Node
    line:  int = 0

@dataclass
class Lambda(Node):
    params:      List[Tuple[str, str]]   # [(type, name), ...]
    return_type: Optional[str]           # None -> inferred by backend
    body:        List[Node]              # `=> expr` becomes [Return(expr)]
    line:        int = 0

@dataclass
class Identifier(Node):
    name: str
    line: int = 0

@dataclass
class Literal(Node):
    kind:  str
    value: Any


def variant_tag(spelled: str, enum: Optional[str]) -> str:
    """The variant a pattern names: `Ok` and `Result_Ok` are both `Ok`.

    Only the enum's own name comes off. The code generators used to keep what
    followed the LAST underscore, so a variant called `Not_Found` was compared
    with `Found` and its arm never ran.
    """
    prefix = f"{enum}_" if enum else None
    return spelled[len(prefix):] if prefix and spelled.startswith(prefix) else spelled
