# ============================================================
#  Cryo — Automatic backend selection (--backend auto)
#
#  Analyzes the AST, deduces which features the program depends on and
#  chooses the most suitable backend — optimizing processing:
#  pure core programs go to Pyro bytecode (lightweight, no
#  external toolchain); advanced features scale to Go; foreign blocks
#  force the backend that emits them (Go/C/Node).
#
#  The choice is conservative: it only recommends a backend that knows
#  how to compile all used features. When in doubt, falls back to 'go'
#  (superset). The compiler still has a safety net
#  that recompiles in 'go' if the chosen backend fails.
# ============================================================
from dataclasses import fields
from typing import Any, Tuple, Set

from ast_nodes import (
    Node, FunctionDecl, StructDecl, EnumDecl, SkillDecl, VarDecl, ConstDecl,
    ForEach, TryCatch, ForeignBlock, MapLiteral, CastExpr, UnwrapExpr,
    SpawnExpr, AwaitExpr, ArrayLiteral, StructInit, Literal, CallExpr, Lambda,
)


# builtin -> required capability tag
_CALL_TAG = {
    'to_string': 'convfn', 'to_int': 'convfn', 'to_number': 'convfn',
    'input': 'input',
    'sqrt': 'mathfn', 'pow': 'mathfn', 'abs': 'mathfn', 'min': 'mathfn',
    'max': 'mathfn', 'floor': 'mathfn', 'ceil': 'mathfn', 'round': 'mathfn',
    'sin': 'mathfn', 'cos': 'mathfn', 'tan': 'mathfn', 'atan2': 'mathfn',
    'exp': 'mathfn', 'log': 'mathfn', 'clamp': 'mathfn', 'sign': 'mathfn',
    'gcd': 'mathfn', 'hypot': 'mathfn',
    'json_encode': 'json', 'json_decode': 'json',
    'upper': 'strfn', 'lower': 'strfn', 'trim': 'strfn', 'contains': 'strfn',
    'find': 'strfn', 'replace': 'strfn', 'substr': 'strfn', 'split': 'strfn',
    'join': 'strfn', 'starts_with': 'strfn', 'ends_with': 'strfn',
    'repeat': 'strfn', 'pad_start': 'strfn', 'pad_end': 'strfn',
    'byte_len': 'strfn', 'url_encode': 'strfn', 'url_decode': 'strfn',
    'http_get': 'http', 'http_post': 'http', 'sleep': 'http',
    'http_serve': 'http_server', 'http_listen': 'http_server',
    'http_accept': 'http_server', 'http_respond': 'http_server',
    'llm': 'llm', 'llm_try': 'llm', 'agent': 'llm', 'tools': 'llm',
    'tools_json': 'llm', 'tool_get': 'llm', 'schema_of': 'llm',
    'skills': 'llm', 'skill_get': 'llm', 'skill_has': 'llm', 'skills_json': 'llm',
    'remove': 'mapremove',
    'pyro_exec': 'machine', 'pyro_env': 'machine', 'pyro_args': 'machine',
    'pyro_time': 'machine', 'pyro_read': 'machine', 'pyro_write': 'machine',
    'pyro_write_file': 'machine', 'pyro_open': 'machine', 'pyro_exit': 'machine',
    # Phase 16 & 26 — crypto & fs
    'sha256': 'crypto', 'hmac_sha256': 'crypto', 'random_token': 'crypto',
    'sha512': 'crypto', 'pbkdf2_sha256': 'crypto',
    'aes_gcm_encrypt': 'crypto', 'aes_gcm_decrypt': 'crypto',
    'base64url_encode': 'crypto', 'base64url_decode': 'crypto',
    # SQLite, PKCS#12 and mutual TLS: only the Go VM carries them
    'db_open': 'db', 'db_exec': 'db', 'db_query': 'db', 'db_close': 'db',
    'digest_b64': 'cert', 'pfx_info': 'cert', 'pfx_sign': 'cert', 'http_request': 'cert',
    'http_start': 'cert', 'http_poll': 'cert',
    'append_file': 'fs', 'read_file': 'fs', 'write_file': 'fs',
    'write_file_atomic': 'fs', 'read_bytes': 'fs', 'write_bytes': 'fs',
    'file_exists': 'fs', 'is_dir': 'fs', 'list_dir': 'fs', 'make_dir': 'fs',
    'delete_file': 'fs', 'file_size': 'fs', 'self_exe': 'fs',
    # Phase 17/18 — nested Pyro VM & polyglot
    'run_pyro': 'vm_nest', 'pyro_run_capture': 'vm_nest', 'pyro_call': 'vm_nest',
    'polyglot_exec': 'polyglot',
    # Phase 19 — real OS multi-threading
    'thread_spawn': 'threads', 'thread_join': 'threads', 'thread_join_all': 'threads',
    'chan_new': 'threads', 'chan_send': 'threads', 'chan_recv': 'threads',
    'chan_try_recv': 'threads', 'chan_close': 'threads',
    'mutex_new': 'threads', 'mutex_lock': 'threads', 'mutex_unlock': 'threads',
    'with_lock': 'threads',
    'atomic_new': 'threads', 'atomic_load': 'threads', 'atomic_store': 'threads',
    'atomic_add': 'threads', 'atomic_cas': 'threads',
    # Phase 21 — zero-copy buffers & native surfaces
    'fbuf_new': 'gfx', 'fbuf_get': 'gfx', 'fbuf_set': 'gfx', 'fbuf_len': 'gfx', 'fbuf_free': 'gfx',
    'surf_new': 'gfx', 'surf_clear': 'gfx', 'surf_set': 'gfx', 'surf_get': 'gfx',
    'surf_rect': 'gfx', 'surf_line': 'gfx', 'surf_circle': 'gfx', 'surf_tri': 'gfx',
    'surf_blit': 'gfx', 'surf_save_bmp': 'gfx', 'surf_free': 'gfx',
    'monotonic_us': 'mathfn', 'monotonic_ms': 'mathfn', 'now_ms': 'mathfn',
}

# backend -> set of supported capability tags
_SUPPORTS = {
    'asm':  set(),
    'wasm': set(),
    'st':   {'float', 'struct', 'enum'},
    'pyro': {'float', 'string', 'array', 'map', 'struct', 'enum',
             'convfn', 'mathfn', 'mapremove', 'strfn', 'trycatch',
             'optional', 'cast', 'input', 'json', 'http', 'http_server',
             'concurrency', 'crypto', 'fs', 'vm_nest', 'polyglot',
             'threads', 'gfx', 'db', 'cert'},
    'c':    {'float', 'string', 'array', 'struct', 'enum', 'trycatch', 'mathfn'},
    'node': {'float', 'string', 'array', 'map', 'struct', 'enum', 'optional',
             'json', 'cast', 'trycatch', 'convfn', 'mathfn', 'mapremove', 'strfn',
             'firstclassfn', 'crypto', 'fs', 'polyglot', 'gfx'},
    'python': {'float', 'string', 'array', 'map', 'struct', 'enum', 'optional',
               'json', 'cast', 'trycatch', 'convfn', 'mathfn', 'mapremove', 'strfn',
               'input', 'http', 'firstclassfn', 'crypto', 'fs', 'polyglot', 'gfx'},
    'go':   {'float', 'string', 'array', 'map', 'struct', 'enum', 'optional',
             'json', 'cast', 'trycatch', 'convfn', 'mathfn', 'mapremove', 'strfn',
             'concurrency', 'llm', 'http', 'http_server', 'machine', 'input',
             'firstclassfn', 'crypto', 'fs', 'polyglot', 'threads', 'gfx'},
    'llm':  {'float', 'string', 'array', 'map', 'struct', 'enum', 'optional',
             'json', 'cast', 'trycatch', 'convfn', 'mathfn', 'mapremove', 'strfn',
             'concurrency', 'llm', 'http', 'http_server', 'machine', 'input',
             'firstclassfn', 'crypto', 'fs', 'polyglot', 'threads', 'gfx'},
    # .NET brings containers, optionals and exceptions with it, so the C#
    # backend starts where the C one needed a hand-written runtime to get. What
    # it does NOT have is the Pyro layer (llm/http/machine) or first-class
    # functions, and those refuse with a message naming a backend that does.
    'csharp': {'float', 'string', 'array', 'map', 'struct', 'enum', 'optional',
               'trycatch', 'convfn', 'mathfn', 'mapremove', 'strfn', 'input'},
    # Same reasoning as csharp: the standard library carries containers,
    # optionals and exceptions. No `input` — the C++ backend has no stdin
    # builtin yet, and claiming one would route a program here that then fails.
    'cpp':    {'float', 'string', 'array', 'map', 'struct', 'enum', 'optional',
               'trycatch', 'convfn', 'mathfn', 'mapremove', 'strfn'},
}

# foreign languages that each backend can emit
_LANG_OF = {
    'go': {'go'}, 'node': {'node', 'js', 'javascript'}, 'python': {'python', 'py'}, 'c': {'c'},
    'pyro': set(), 'asm': set(), 'csharp': {'c#', 'cs', 'csharp', 'dotnet'},
    'cpp': {'c++', 'cpp', 'cxx'},
    # The front-end backend is the only one that emits a page. It was missing
    # from these tables entirely, so `--backend auto` could never choose it and
    # a program built out of >html(/>CSS( blocks was handed to go — which drops
    # them, leaving the page's functions empty with only a comment behind.
    'frontend': {'html', 'css', 'javascript', 'js'},
}

# Blocks that only become anything on the front-end backend. Their presence is
# what makes a program a *page* rather than a program that happens to embed
# some markup.
_PAGE_LANGS = {'html', 'css'}

# preference order: more lightweight/native first
_PREF = ['pyro', 'go', 'node', 'python', 'c', 'csharp', 'cpp', 'asm']


def _walk(node: Any):
    if isinstance(node, Node):
        yield node
        for f in fields(node):
            yield from _walk(getattr(node, f.name))
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk(item)


def _type_tags(t: str) -> Set[str]:
    tags: Set[str] = set()
    if not t:
        return tags
    if '?' in t:
        tags.add('optional')
    if 'map<' in t:
        tags.add('map')
    if 'future<' in t:
        tags.add('concurrency')
    if '[]' in t:
        tags.add('array')
    if 'number' in t:
        tags.add('float')
    if 'string' in t:
        tags.add('string')
    if 'fn(' in t:
        tags.add('firstclassfn')
    return tags


def analyze(program) -> Tuple[Set[str], Set[str]]:
    """Returns (required capability tags, foreign block languages)."""
    tags: Set[str] = set()
    foreign: Set[str] = set()

    for n in _walk(program):
        if isinstance(n, EnumDecl):
            tags.add('enum')
        elif isinstance(n, SkillDecl):
            tags.add('llm')
        elif isinstance(n, TryCatch):
            tags.add('trycatch')
        elif isinstance(n, MapLiteral):
            tags.add('map')
        elif isinstance(n, CastExpr):
            tags.add('cast')
        elif isinstance(n, UnwrapExpr):
            tags.add('optional')
        elif isinstance(n, (SpawnExpr, AwaitExpr)):
            tags.add('concurrency')
        elif isinstance(n, Lambda):
            tags.add('firstclassfn')
        elif isinstance(n, ForeignBlock):
            foreign.add(n.lang.strip().lower())
        elif isinstance(n, FunctionDecl):
            # Note: `tool fn` compiles cleanly on `pyro` (emitting dual .pyro+.pyroa)
            # as well as `go`; only actual LLM runtime calls (`llm`, `agent`, `skill`)
            # force the `llm` capability tag.
            tags |= _type_tags(n.return_type)
            for p in n.params:
                tags |= _type_tags(p[0])
        elif isinstance(n, (VarDecl, ConstDecl)):
            tags |= _type_tags(n.var_type)
        elif isinstance(n, ForEach):
            tags |= _type_tags(n.var_type)
        elif isinstance(n, ArrayLiteral):
            tags.add('array')
        elif isinstance(n, StructInit):
            tags.add('struct')
        elif isinstance(n, Literal):
            if n.kind == 'float':
                tags.add('float')
            elif n.kind == 'string':
                tags.add('string')
        elif isinstance(n, CallExpr):
            tg = _CALL_TAG.get(n.callee)
            if tg:
                tags.add(tg)

    return tags, foreign


_ADVANCED = {'concurrency', 'llm', 'http', 'http_server', 'machine', 'optional', 'json',
             'cast', 'enum', 'trycatch', 'convfn', 'mathfn', 'mapremove', 'input',
             'firstclassfn', 'threads', 'gfx', 'crypto', 'vm_nest', 'polyglot'}


def _reason(backend: str, tags: Set[str], foreign: Set[str]) -> str:
    if foreign:
        langs = '/'.join(sorted(foreign))
        return f"foreign block ({langs}) is only emitted by the {backend} backend"
    if backend == 'pyro':
        return "pure core — Pyro bytecode (more lightweight, without external toolchain)"
    if backend == 'go':
        adv = sorted(tags & _ADVANCED)
        return ("features beyond the Pyro core"
                + (f" ({', '.join(adv)})" if adv else ""))
    return f"features covered by the {backend} backend"


def missing_capabilities(program, backend: str) -> Tuple[Set[str], Set[str]]:
    """Features required by the program that ``backend`` DOES NOT cover.

    Returns (missing_feature_tags, unissued_block_languages).
    Empty in both when the backend can handle everything.
    """
    tags, foreign = analyze(program)
    missing_tags = tags - _SUPPORTS.get(backend, set())
    missing_foreign = foreign - _LANG_OF.get(backend, set())
    return missing_tags, missing_foreign


def select_backend(program) -> Tuple[str, str]:
    """Chooses the ideal backend for the program. Returns (backend, reason)."""
    tags, foreign = analyze(program)

    # A program containing >html( or >CSS( blocks is a page, and only the
    # front-end backend renders one. Checked before the preference loop
    # because no entry in that list can emit these blocks: the loop would fall
    # through to the go fallback and quietly drop them.
    page = foreign & _PAGE_LANGS
    if page:
        langs = '/'.join(sorted(page))
        return 'frontend', (f"{langs} block(s) — only the front-end backend "
                            f"renders a page; the others drop them")

    for b in _PREF:
        if not tags <= _SUPPORTS[b]:
            continue
        if foreign and not foreign <= _LANG_OF[b]:
            continue
        return b, _reason(b, tags, foreign)

    # no backend covers everything (e.g., map + C block) — go as safe fallback
    return 'go', "combination of features without a single ideal backend; go as fallback"
