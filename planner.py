# ============================================================
#  Cryo / Burnout — Deterministic Compilation Decision Engine (Phase 25)
#
#  A compiler is NOT a stochastic AI: its routing and optimization
#  decisions must be 100% deterministic, fast, explainable, and grounded
#  in static AST structure, capability constraints, host toolchain
#  availability, and explicit cost profiles.
#
#  Profiles:
#    balanced  — default (honors Decision A2: Burnout/Pyro internal engine
#                first; escalates to Go/Node/Python only when required)
#    speed     — prioritizes native compiled execution (Go/C) for
#                compute-intensive nested-loop/recursive workloads when
#                the host toolchain is present
#    size      — minimizes artifact size & bytecode footprint (Pyro VM,
#                conservative inlining, aggressive DCE + jump-threading)
#    portable  — prioritizes zero-toolchain portable `.pyro` artifacts
#    strict    — restricts routing to sandbox-enforced backends (`pyro`,
#                `go`, `node`, `python`) with Pyro VM capability priority
# ============================================================
from dataclasses import dataclass, field, fields
import os
import shutil
from typing import Any, Dict, List, Optional, Set, Tuple

from ast_nodes import (
    Node, Program, FunctionDecl, VarDecl, ConstDecl, Assignment,
    CompoundAssignment, Increment, For, While, DoWhile, ForEach, If,
    MatchStatement, Switch, TryCatch, ForeignBlock, SkillDecl, StructDecl,
    PermissionsDecl, Lambda, CallExpr, Identifier, SpawnExpr, AwaitExpr,
)
import backends as _be


PROFILES = ('balanced', 'speed', 'size', 'portable', 'strict')
_SANDBOX_BACKENDS = {'pyro', 'go', 'node', 'python'}
# Pyro VM can execute bridged >Python/>Node/>Shell blocks via polyglot_exec
_PYRO_BRIDGED_LANGS = {'python', 'py', 'node', 'js', 'javascript', 'shell', 'sh', 'bash'}

_TOOLCHAIN_CACHE: Optional[Dict[str, bool]] = None


def detect_host_toolchains(force_refresh: bool = False) -> Dict[str, bool]:
    """Fast, process-cached probe of host compilers/runtimes."""
    global _TOOLCHAIN_CACHE
    if _TOOLCHAIN_CACHE is not None and not force_refresh:
        return dict(_TOOLCHAIN_CACHE)
    tc = {
        'pyro': True,  # internal Burnout/Pyro VM (always available or self-hosted)
        'frontend': True,
        'st': True,
        'wasm': True,
        'pyroa': True,
        'go': shutil.which('go') is not None,
        'node': shutil.which('node') is not None,
        'python': True,  # current Python interpreter
        'c': (shutil.which('gcc') is not None or shutil.which('clang') is not None),
        'cpp': (shutil.which('g++') is not None or shutil.which('clang++') is not None),
        'csharp': shutil.which('dotnet') is not None,
        'asm': (shutil.which('gcc') is not None),
    }
    _TOOLCHAIN_CACHE = tc
    return dict(tc)


@dataclass
class WorkloadProfile:
    ast_nodes: int = 0
    func_count: int = 0
    loop_count: int = 0
    max_loop_depth: int = 0
    branch_count: int = 0
    recursive_fns: List[str] = field(default_factory=list)
    has_closures: bool = False
    has_reassigned_capture: bool = False
    has_threads: bool = False
    has_gfx: bool = False
    has_llm: bool = False
    has_pyroa_ai: bool = False
    has_perms: bool = False
    has_foreign: bool = False
    required_tags: List[str] = field(default_factory=list)
    foreign_langs: List[str] = field(default_factory=list)
    workload_class: str = 'script'

    def to_dict(self) -> Dict[str, Any]:
        return {
            'ast_nodes': self.ast_nodes,
            'func_count': self.func_count,
            'loop_count': self.loop_count,
            'max_loop_depth': self.max_loop_depth,
            'branch_count': self.branch_count,
            'recursive_fns': list(self.recursive_fns),
            'has_closures': self.has_closures,
            'has_reassigned_capture': self.has_reassigned_capture,
            'has_threads': self.has_threads,
            'has_gfx': self.has_gfx,
            'has_llm': self.has_llm,
            'has_pyroa_ai': self.has_pyroa_ai,
            'has_perms': self.has_perms,
            'has_foreign': self.has_foreign,
            'required_tags': list(self.required_tags),
            'foreign_langs': list(self.foreign_langs),
            'workload_class': self.workload_class,
        }


@dataclass
class PassSchedule:
    enabled: bool = True
    max_rounds: int = 4
    const_fold: bool = True
    const_prop: bool = True
    copy_prop: bool = True
    cse: bool = True
    licm: bool = True
    branch_prune: bool = True
    algebraic: bool = True
    tco: bool = True
    inline: bool = True
    inline_max_exprs: int = 12
    peephole: bool = True
    jump_thread: bool = True
    reason: str = ''

    def to_dict(self) -> Dict[str, Any]:
        return {
            'enabled': self.enabled,
            'max_rounds': self.max_rounds,
            'const_fold': self.const_fold,
            'const_prop': self.const_prop,
            'copy_prop': self.copy_prop,
            'cse': self.cse,
            'licm': self.licm,
            'branch_prune': self.branch_prune,
            'algebraic': self.algebraic,
            'tco': self.tco,
            'inline': self.inline,
            'inline_max_exprs': self.inline_max_exprs,
            'peephole': self.peephole,
            'jump_thread': self.jump_thread,
            'reason': self.reason,
        }


@dataclass
class CandidateScore:
    backend: str
    feasible: bool
    score: int
    reason: str
    toolchain_ready: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            'backend': self.backend,
            'feasible': self.feasible,
            'score': self.score,
            'toolchain_ready': self.toolchain_ready,
            'reason': self.reason,
        }


@dataclass
class CompilationPlan:
    chosen_backend: str
    profile: str
    reason: str
    workload: WorkloadProfile
    pass_schedule: PassSchedule
    candidates: List[CandidateScore]
    dual_pyroa: bool = False
    dual_pyroa_reason: str = ''
    recommendations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'chosen_backend': self.chosen_backend,
            'profile': self.profile,
            'reason': self.reason,
            'workload': self.workload.to_dict(),
            'pass_schedule': self.pass_schedule.to_dict(),
            'candidates': [c.to_dict() for c in self.candidates],
            'dual_pyroa': self.dual_pyroa,
            'dual_pyroa_reason': self.dual_pyroa_reason,
            'recommendations': list(self.recommendations),
        }


def _fn_has_reassigned_capture(fn: FunctionDecl) -> bool:
    """Detect if any lambda inside `fn` captures a variable that `fn` reassigns."""
    assigned: Set[str] = set()
    lambdas: List[Lambda] = []

    def scan(node):
        if isinstance(node, Node):
            if isinstance(node, (Assignment, CompoundAssignment, Increment)):
                assigned.add(node.name)
            elif isinstance(node, Lambda):
                lambdas.append(node)
                return  # inner lambdas scanned separately
            for f in fields(node):
                v = getattr(node, f.name)
                if isinstance(v, Node):
                    scan(v)
                elif isinstance(v, (list, tuple)):
                    for it in v:
                        scan(it)
        elif isinstance(node, (list, tuple)):
            for it in node:
                scan(it)

    scan(fn.body)
    if not lambdas or not assigned:
        return False

    for lam in lambdas:
        lam_params = {pn for _pt, pn in lam.params}
        # Collect identifiers referenced in lambda body
        refs: Set[str] = set()

        def scan_refs(node):
            if isinstance(node, Identifier):
                refs.add(node.name)
            elif isinstance(node, Node):
                for f in fields(node):
                    v = getattr(node, f.name)
                    if isinstance(v, Node):
                        scan_refs(v)
                    elif isinstance(v, (list, tuple)):
                        for it in v:
                            scan_refs(it)
            elif isinstance(node, (list, tuple)):
                for it in node:
                    scan_refs(it)

        scan_refs(lam.body)
        if (refs - lam_params) & assigned:
            return True
    return False


def profile_workload(program: Program, source: Optional[str] = None) -> WorkloadProfile:
    """Single-pass static workload profiler over the AST."""
    tags, foreign = _be.analyze(program)
    wp = WorkloadProfile(
        required_tags=sorted(tags),
        foreign_langs=sorted(foreign),
        has_foreign=bool(foreign),
        has_threads='threads' in tags,
        has_gfx='gfx' in tags,
        has_llm='llm' in tags,
    )

    recursive: Set[str] = set()
    current_fn: List[str] = []

    def walk(node: Any, loop_depth: int):
        if isinstance(node, (list, tuple)):
            for item in node:
                walk(item, loop_depth)
            return
        if not isinstance(node, Node):
            return
        wp.ast_nodes += 1

        if isinstance(node, FunctionDecl):
            wp.func_count += 1
            if node.is_tool:
                wp.has_pyroa_ai = True
            if _fn_has_reassigned_capture(node):
                wp.has_reassigned_capture = True
            current_fn.append(node.name)
            walk(node.body, 0)
            current_fn.pop()
            return

        if isinstance(node, (For, While, DoWhile, ForEach)):
            wp.loop_count += 1
            nd = loop_depth + 1
            if nd > wp.max_loop_depth:
                wp.max_loop_depth = nd
            for f in fields(node):
                walk(getattr(node, f.name), nd)
            return

        if isinstance(node, (If, MatchStatement, Switch)):
            wp.branch_count += 1
        elif isinstance(node, Lambda):
            wp.has_closures = True
        elif isinstance(node, (SkillDecl,)):
            wp.has_pyroa_ai = True
        elif isinstance(node, PermissionsDecl):
            wp.has_perms = True
        elif isinstance(node, CallExpr):
            if current_fn and node.callee == current_fn[-1]:
                recursive.add(current_fn[-1])
            if node.callee in ('llm', 'llm_try', 'agent', 'agent_call'):
                wp.has_pyroa_ai = True

        for f in fields(node):
            walk(getattr(node, f.name), loop_depth)

    walk(program, 0)
    wp.recursive_fns = sorted(recursive)

    # Also detect `/// @role|@goal|@rule|@deny|@flow|@ctx` or `schema ` from raw source
    if source and not wp.has_pyroa_ai:
        for ln in source.splitlines():
            s = ln.strip()
            if s.startswith(('/// @', '// @', 'schema ', 'pub schema ', 'tool fn ', 'pub tool fn ')):
                wp.has_pyroa_ai = True
                break

    # Deterministic workload classification (ordered from most specific to general)
    if foreign & _be._PAGE_LANGS:
        wp.workload_class = 'frontend-page'
    elif wp.has_foreign:
        wp.workload_class = 'polyglot'
    elif wp.has_llm or wp.has_pyroa_ai:
        wp.workload_class = 'ai-agent'
    elif wp.has_threads or wp.has_gfx:
        wp.workload_class = 'concurrent-gfx'
    elif wp.max_loop_depth >= 2 or len(wp.recursive_fns) >= 1 or (wp.loop_count >= 3 and wp.ast_nodes >= 80):
        wp.workload_class = 'compute-intensive'
    elif wp.ast_nodes <= 25 and wp.loop_count == 0 and wp.func_count == 0:
        wp.workload_class = 'trivial'
    else:
        wp.workload_class = 'script'

    return wp


def build_pass_schedule(wp: WorkloadProfile,
                        profile: str = 'balanced',
                        optimize: bool = True) -> PassSchedule:
    """Deterministically select optimization passes based on AST workload & profile."""
    if not optimize:
        return PassSchedule(
            enabled=False, max_rounds=0, const_fold=False, const_prop=False,
            copy_prop=False, cse=False, licm=False, branch_prune=False,
            algebraic=False, tco=False, inline=False, inline_max_exprs=0,
            peephole=False, jump_thread=False,
            reason="optimization disabled (--no-opt)",
        )

    if wp.workload_class == 'trivial':
        # Fast path: skip loop/function/CSE scans on tiny linear scripts
        return PassSchedule(
            enabled=True, max_rounds=1,
            const_fold=True, const_prop=True, copy_prop=False,
            cse=False, licm=False, branch_prune=True, algebraic=True,
            tco=False, inline=False, inline_max_exprs=0,
            peephole=True, jump_thread=False,
            reason=f"trivial AST ({wp.ast_nodes} nodes, 0 loops/fns) — fast single-round fold+prune",
        )

    has_loops = wp.loop_count > 0
    has_fns = wp.func_count > 0
    has_rec = len(wp.recursive_fns) > 0

    if profile == 'size':
        return PassSchedule(
            enabled=True, max_rounds=4,
            const_fold=True, const_prop=True, copy_prop=True,
            cse=True, licm=False, branch_prune=True, algebraic=True,
            tco=has_rec, inline=False, inline_max_exprs=0,
            peephole=True, jump_thread=True,
            reason="size profile — disables inlining/LICM code growth; maximizes DCE, fold & jump-threading",
        )

    if profile == 'speed':
        return PassSchedule(
            enabled=True, max_rounds=5,
            const_fold=True, const_prop=True, copy_prop=True,
            cse=True, licm=has_loops, branch_prune=True, algebraic=True,
            tco=has_rec, inline=has_fns, inline_max_exprs=20,
            peephole=True, jump_thread=True,
            reason=f"speed profile — full fixed-point pipeline (loops={wp.loop_count}, rec={len(wp.recursive_fns)})",
        )

    # balanced / portable / strict: activate expensive passes ONLY when relevant AST structures exist
    return PassSchedule(
        enabled=True, max_rounds=4,
        const_fold=True, const_prop=True, copy_prop=True,
        cse=(wp.ast_nodes >= 35),
        licm=has_loops,
        branch_prune=True,
        algebraic=True,
        tco=has_rec,
        inline=has_fns,
        inline_max_exprs=12,
        peephole=True,
        jump_thread=(wp.branch_count > 0 or has_loops),
        reason=(f"adaptive {profile} schedule — "
                f"licm={'on' if has_loops else 'skip'}, "
                f"tco={'on' if has_rec else 'skip'}, "
                f"inline={'on' if has_fns else 'skip'}, "
                f"cse={'on' if wp.ast_nodes >= 35 else 'skip'}"),
    )


def plan_compilation(program: Program,
                     source: Optional[str] = None,
                     profile: str = 'balanced',
                     sandbox: bool = False,
                     emit_only: bool = False,
                     optimize: bool = True,
                     check_toolchains: bool = True,
                     explicit_backend: Optional[str] = None,
                     toolchains: Optional[Dict[str, bool]] = None) -> CompilationPlan:
    """Deterministic multi-criteria compiler decision engine.

    Computes workload profile, feasibility of every candidate backend,
    weighted score according to `profile`, adaptive optimization pass
    schedule, dual `.pyroa` decision, and concrete recommendations.
    """
    if profile not in PROFILES:
        profile = 'balanced'
    wp = profile_workload(program, source=source)
    schedule = build_pass_schedule(wp, profile=profile, optimize=optimize)
    tc = dict(toolchains) if toolchains is not None else detect_host_toolchains()

    tags = set(wp.required_tags)
    foreign = set(wp.foreign_langs)
    candidates: List[CandidateScore] = []

    # Page detection short-circuit (only `frontend` renders >html/>CSS)
    page = foreign & _be._PAGE_LANGS
    if page:
        langs = '/'.join(sorted(page))
        chosen = explicit_backend or 'frontend'
        candidates.append(CandidateScore('frontend', True, 1000, f"renders {langs} page blocks", True))
        return CompilationPlan(
            chosen_backend=chosen, profile=profile,
            reason=f"{langs} block(s) — only the front-end backend renders a page",
            workload=wp, pass_schedule=schedule, candidates=candidates,
            dual_pyroa=False, dual_pyroa_reason="front-end HTML/CSS page target",
            recommendations=[],
        )

    # Candidate evaluation order (deterministic)
    eval_order = ['pyro', 'go', 'node', 'python', 'c', 'cpp', 'csharp']
    for b in eval_order:
        sup = set(_be._SUPPORTS.get(b, set()))
        # Pyro VM natively supports closures/function values UNLESS a closure captures
        # a reassigned variable (capture-by-value vs capture-by-ref safety rule).
        if b == 'pyro' and not wp.has_reassigned_capture:
            sup.add('firstclassfn')

        miss_tags = sorted(tags - sup)
        langs_ok = _be._LANG_OF.get(b, set())
        # Pyro can bridge >Python/>Node/>Shell when needed (e.g., mixed polyglot or vm_nest)
        bridged = False
        miss_foreign = sorted(foreign - langs_ok)
        if b == 'pyro' and miss_foreign and foreign <= _PYRO_BRIDGED_LANGS:
            miss_foreign = []
            bridged = True

        tc_ready = tc.get(b, False)

        # Hard feasibility gates
        if miss_tags:
            candidates.append(CandidateScore(
                b, False, -1, f"missing capability: {', '.join(miss_tags)}", tc_ready))
            continue
        if miss_foreign:
            candidates.append(CandidateScore(
                b, False, -1, f"cannot emit foreign block(s): {', '.join(miss_foreign)}", tc_ready))
            continue
        if (sandbox or profile == 'strict') and b not in _SANDBOX_BACKENDS:
            candidates.append(CandidateScore(
                b, False, -1, "no runtime --sandbox enforcement", tc_ready))
            continue
        if check_toolchains and not emit_only and not tc_ready:
            candidates.append(CandidateScore(
                b, False, -1, f"host toolchain for '{b}' is not installed", False))
            continue

        # Deterministic cost/benefit score (higher = better)
        score = 50
        reasons: List[str] = []

        if b == 'pyro':
            score += 40  # Internal Burnout/Pyro production engine (Decision A2)
            reasons.append("internal Pyro VM (zero external toolchain)")
            if bridged:
                score -= 35  # Prefer native python/node backend for single-lang foreign block
                reasons.append("subprocess-bridged foreign block")
            if wp.has_closures and profile == 'balanced' and not wp.has_threads and 'vm_nest' not in tags:
                # Slight safety margin if closures are simple; still strongly feasible
                reasons.append("value-capture closures verified")
        elif b == 'go':
            score += 25
            reasons.append("native compiled Go binary")
        elif b == 'node':
            score += 18
            reasons.append("Node.js V8 JIT")
        elif b == 'python':
            score += 12
            reasons.append("Python 3 runtime")
        elif b in ('c', 'cpp'):
            score += 15
            reasons.append("native C/C++ compiler")
        elif b == 'csharp':
            score += 10
            reasons.append(".NET JIT")

        # Native foreign block bonus (exact language match beats bridging)
        if foreign and foreign <= langs_ok:
            score += 45
            reasons.append(f"native foreign block ({'/'.join(sorted(foreign))})")

        # Profile-specific deterministic weighting
        if profile == 'speed':
            if wp.workload_class in ('compute-intensive', 'concurrent-gfx'):
                if b == 'go':
                    score += 35
                    reasons.append("speed profile: native machine code for hot loops/compute")
                elif b in ('c', 'cpp'):
                    score += 30
                elif b == 'pyro':
                    score -= 10
        elif profile in ('size', 'portable'):
            if b == 'pyro':
                score += 35
                reasons.append(f"{profile} profile: compact portable .pyro bytecode")
            elif b == 'go':
                score -= 15
        elif profile == 'strict':
            if b == 'pyro':
                score += 30
                reasons.append("strict profile: VM-level capability + watchdog sandbox")

        if wp.has_pyroa_ai and not wp.has_llm and b == 'pyro':
            score += 20
            reasons.append("emits dual .pyro + .pyroa agent companion")

        candidates.append(CandidateScore(b, True, score, "; ".join(reasons), tc_ready))

    feasible = [c for c in candidates if c.feasible]
    if explicit_backend and explicit_backend != 'auto':
        chosen = explicit_backend
        chosen_reason = f"explicit --backend {explicit_backend} (profile={profile}, workload={wp.workload_class})"
    elif feasible:
        # Stable deterministic tie-break: highest score, then eval_order index
        order_idx = {b: i for i, b in enumerate(eval_order)}
        best = sorted(feasible, key=lambda c: (-c.score, order_idx.get(c.backend, 99)))[0]
        chosen = best.backend
        chosen_reason = best.reason
    else:
        # Last-resort deterministic fallback
        chosen = 'go' if tc.get('go') else 'pyro'
        chosen_reason = "no single backend met all constraints; conservative fallback"

    # Dual .pyroa emission decision
    dual_pyroa = (chosen == 'pyro' and wp.has_pyroa_ai)
    dual_reason = (
        "AI directives/tools/schemas detected -> will emit companion .pyroa alongside .pyro"
        if dual_pyroa else
        ("AI constructs detected (use --emit-pyroa or --backend pyro for dual .pyro+.pyroa)"
         if wp.has_pyroa_ai else "standard program (single artifact)")
    )

    # Actionable engineering recommendations (deterministic rules, zero AI guesswork)
    recs: List[str] = []
    if wp.workload_class == 'compute-intensive' and chosen == 'pyro' and tc.get('go') and profile == 'balanced':
        recs.append("Nested loops or recursion detected; pass `--profile speed` or `--backend go` for native machine code.")
    if wp.has_reassigned_capture:
        recs.append("Closure captures a reassigned variable; Pyro requires effectively-final captures, so routing prefers Go/Node.")
    if wp.has_threads and chosen not in ('pyro', 'go'):
        recs.append("OS multi-threading (`thread_spawn`/`chan_*`) requires `--backend pyro` or `--backend go`.")
    if wp.has_foreign and 'c' in foreign and not tc.get('c'):
        recs.append("Program uses `>C(...)` but no C compiler (`gcc`/`clang`) was detected on PATH.")
    if wp.has_pyroa_ai and chosen == 'pyro':
        recs.append("Dual output active: `<stem>.pyro` (VM bytecode) + `<stem>.pyroa` (AI-native instructions).")

    return CompilationPlan(
        chosen_backend=chosen,
        profile=profile,
        reason=chosen_reason,
        workload=wp,
        pass_schedule=schedule,
        candidates=candidates,
        dual_pyroa=dual_pyroa,
        dual_pyroa_reason=dual_reason,
        recommendations=recs,
    )


def format_plan(plan: CompilationPlan, path: str = '') -> str:
    """Format a CompilationPlan as a clear, deterministic engineering report."""
    wp = plan.workload
    ps = plan.pass_schedule
    hdr = f"=== Burnout Deterministic Compilation Plan{f' ({path})' if path else ''} ==="
    lines = [
        hdr,
        f"  decision     : backend={plan.chosen_backend}  profile={plan.profile}  workload={wp.workload_class}",
        f"  reason       : {plan.reason}",
        f"  metrics      : ast_nodes={wp.ast_nodes}  funcs={wp.func_count}  loops={wp.loop_count} "
        f"(max_depth={wp.max_loop_depth})  branches={wp.branch_count}  rec={len(wp.recursive_fns)}",
        f"  capabilities : {', '.join(wp.required_tags) if wp.required_tags else 'core-only'}"
        + (f"  foreign={','.join(wp.foreign_langs)}" if wp.foreign_langs else ""),
        f"  optimizer    : {ps.reason}  (max_rounds={ps.max_rounds}, jump_thread={ps.jump_thread})",
        f"  dual .pyroa  : {'YES' if plan.dual_pyroa else 'no'} ({plan.dual_pyroa_reason})",
        "  candidates   :",
    ]
    for c in plan.candidates:
        mark = '✓' if c.feasible else '✗'
        sc = f"{c.score:>3}" if c.feasible else "  -"
        lines.append(f"    {mark} {c.backend:<8} score={sc}  {c.reason}")
    if plan.recommendations:
        lines.append("  advice       :")
        for r in plan.recommendations:
            lines.append(f"    -> {r}")
    return "\n".join(lines)
