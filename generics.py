"""
Cryo Language - Monomorphization Pass (Generics)
Lowers generic templates (FunctionDecl / StructDecl with type_params) and
their instantiations (CallExpr / StructInit / VarDecl with type_args)
into concrete, non-generic AST nodes before codegen.
"""
from typing import Dict, List, Set, Tuple
import copy

import typesys
from ast_nodes import (
    Program, Node, FunctionDecl, StructDecl, StructField, EnumDecl, EnumMember,
    TraitMethodSig, VarDecl, ConstDecl, ForEach, TryCatch, CastExpr,
    CallExpr, StructInit, Lambda, TypeAliasDecl, carry_meta, map_children
)


def _mangle_type(t: str) -> str:
    """Mangles type string for unique concrete names, e.g. 'int[]' -> 'arr_int'."""
    s = t.replace(' ', '')
    s = s.replace('->', '_to_')       # before '>': `fn(int)->int` left a '-' in the name
    s = s.replace('[]', '_arr')
    s = s.replace('?', '_opt')
    s = s.replace('<', '_')
    s = s.replace('>', '_')
    s = s.replace(',', '_')
    s = s.replace('(', '_').replace(')', '_')
    return s.strip('_')


def _mangle_name(base: str, targs: List[str]) -> str:
    mangled_args = "_".join(_mangle_type(t) for t in targs)
    return f"{base}__{mangled_args}"


def expand_aliases(program: Program) -> Program:
    """Replace every `type Id = …;` name by what it stands for.

    Before anything else looks at a type: from here on an alias does not
    exist, so no later pass and no code generator has to know about them.
    """
    decls = {s.name: s for s in program.statements if isinstance(s, TypeAliasDecl)}
    if not decls:
        return program
    full: Dict[str, tuple] = {}

    def target(name, trail):
        if name in trail:
            line = decls[name].line
            raise RuntimeError(
                f"[Semantic Error] Line {line}: type alias '{name}' is defined in terms "
                f"of itself: {' -> '.join(trail + [name])}")
        if name not in full:
            full[name] = typesys.parse(typesys.rewrite(
                decls[name].target_type, lambda x: swap(x, trail + [name])))
        return full[name]

    def swap(x, trail=()):
        if x[0] == 'name' and x[1] in decls:
            return target(x[1], list(trail)) or x
        return x

    def ty(t):
        return typesys.rewrite(t, swap) if isinstance(t, str) else t

    def go(node):
        out = map_children(node, go)
        kw = {}
        for f in _TYPE_FIELDS:
            v = getattr(out, f, None)
            if isinstance(v, str):
                kw[f] = ty(v)
        if isinstance(out, (FunctionDecl, Lambda, TraitMethodSig)):
            kw['params'] = [(ty(pt), pn) for pt, pn in out.params]
        if getattr(out, 'type_args', None):
            kw['type_args'] = [ty(t) for t in out.type_args]
        if isinstance(out, EnumDecl):
            kw['members'] = [EnumMember(m.name, [ty(f) for f in m.fields], m.line)
                             for m in out.members]
        if isinstance(out, StructInit) and out.struct_name in decls:
            t = target(out.struct_name, [])       # `type P = Ponto; P { x: 1 }`
            if t[0] == 'gen':
                kw['type_args'] = [typesys.show(a) for a in t[2]]
            if t[0] in ('name', 'gen'):
                kw['struct_name'] = t[1]
        kw = {k: v for k, v in kw.items() if v != getattr(out, k)}
        if not kw:
            return out
        if out is node:
            out = copy.copy(node)
        for k, v in kw.items():
            setattr(out, k, v)
        return out

    return Program([go(s) for s in program.statements if not isinstance(s, TypeAliasDecl)])


_TYPE_FIELDS = ('var_type', 'return_type', 'field_type', 'target_type', 'catch_type')


def _calls(node):
    """Every call written in `node`, a node or lists of them."""
    if isinstance(node, CallExpr):
        yield node
    if isinstance(node, Node):
        node = list(vars(node).values())
    if isinstance(node, (list, tuple)):
        for x in node:
            yield from _calls(x)


def monomorphize(program: Program) -> Program:
    program = expand_aliases(program)
    fn_templates: Dict[str, FunctionDecl] = {}
    struct_templates: Dict[str, StructDecl] = {}
    
    non_generic_stmts: List[Node] = []
    
    for stmt in program.statements:
        if isinstance(stmt, FunctionDecl) and stmt.type_params:
            fn_templates[stmt.name] = stmt
        elif isinstance(stmt, StructDecl) and stmt.type_params:
            struct_templates[stmt.name] = stmt
        else:
            non_generic_stmts.append(stmt)
            
    instantiated_fns: Dict[Tuple[str, Tuple[str, ...]], str] = {}
    instantiated_structs: Dict[Tuple[str, Tuple[str, ...]], str] = {}
    
    # `[f(x) for T x in xs]` is, by now, a call to a function of its own that
    # the parser wrote beside the template. It says T too, so each copy of the
    # template needs one: they are templates with the parameters of whoever
    # calls them, and nobody else does.
    helpers = {s.name: s for s in non_generic_stmts if isinstance(s, FunctionDecl)
               and s.name.startswith(('__list_comp_', '__map_comp_'))}

    def adopt(node, params):
        for n in _calls(node):
            h = helpers.pop(n.callee, None)
            if h is not None:
                h = copy.copy(h)
                h.type_params = params
                fn_templates[h.name] = h
                adopted.add(h.name)
                adopt(h.body, params)

    adopted: Set[str] = set()
    for tmpl in list(fn_templates.values()):
        adopt([tmpl.body, tmpl.defaults], tmpl.type_params)
    non_generic_stmts = [s for s in non_generic_stmts
                         if not (isinstance(s, FunctionDecl) and s.name in adopted)]

    generated_fn_decls: List[FunctionDecl] = []
    generated_struct_decls: List[StructDecl] = []
    
    worklist_fns: Set[Tuple[str, Tuple[str, ...]]] = set()
    worklist_structs: Set[Tuple[str, Tuple[str, ...]]] = set()

    def request_fn_instantiation(name: str, targs: Tuple[str, ...]) -> str:
        if (name, targs) not in instantiated_fns:
            if name not in fn_templates:
                raise RuntimeError(f"[Generics Error] Unknown generic function template '{name}'")
            if len(targs) != len(fn_templates[name].type_params):
                raise RuntimeError(f"[Generics Error] Generic function '{name}' expects {len(fn_templates[name].type_params)} type arguments, got {len(targs)}")
            mangled = _mangle_name(name, list(targs))
            instantiated_fns[(name, targs)] = mangled
            worklist_fns.add((name, targs))
            return mangled
        return instantiated_fns[(name, targs)]

    def request_struct_instantiation(name: str, targs: Tuple[str, ...]) -> str:
        if (name, targs) not in instantiated_structs:
            if name not in struct_templates:
                raise RuntimeError(f"[Generics Error] Unknown generic struct template '{name}'")
            if len(targs) != len(struct_templates[name].type_params):
                raise RuntimeError(f"[Generics Error] Generic struct '{name}' expects {len(struct_templates[name].type_params)} type arguments, got {len(targs)}")
            mangled = _mangle_name(name, list(targs))
            instantiated_structs[(name, targs)] = mangled
            worklist_structs.add((name, targs))
            return mangled
        return instantiated_structs[(name, targs)]

    def transform_type_str(t: str, subst: Dict[str, str]) -> str:
        """Substitute type parameters and instantiate every generic mentioned,
        at any depth: `Box<T>[]`, `map<string,Box<int>>`, `fn(Box<T>)->T`."""
        def part(x):
            if x[0] == 'name' and x[1] in subst:
                return typesys.parse(subst[x[1]]) or x
            if x[0] == 'gen' and x[1] in struct_templates:
                targs = tuple(typesys.show(a) for a in x[2])
                return ('name', request_struct_instantiation(x[1], targs))
            return x
        return typesys.rewrite(t, part) if t else t

    def transform_params(params, subst):
        return [(transform_type_str(pt, subst), pn) for pt, pn in params]

    def transform_node(node: Node, subst: Dict[str, str]) -> Node:
        """Only the nodes that NAME a type are listed. Everything else goes
        through map_children, so a node class added later is covered."""
        if node is None:
            return None
        out = map_children(node, lambda c: transform_node(c, subst))
        # `out` may still be the original node; copy before writing to it.
        def edit(**kw):
            n = copy.copy(out)
            for k, v in kw.items():
                setattr(n, k, v)
            return n

        if isinstance(node, (VarDecl, ConstDecl, ForEach)):
            return edit(var_type=transform_type_str(node.var_type, subst))
        if isinstance(node, (FunctionDecl, Lambda, TraitMethodSig)):
            return edit(params=transform_params(node.params, subst),
                        return_type=transform_type_str(node.return_type, subst))
        if isinstance(node, StructField):
            return edit(field_type=transform_type_str(node.field_type, subst))
        if isinstance(node, EnumDecl):
            return edit(members=[
                EnumMember(m.name, [transform_type_str(f, subst) for f in m.fields], m.line)
                for m in node.members])
        if isinstance(node, CastExpr):
            return edit(target_type=transform_type_str(node.target_type, subst))
        if isinstance(node, TryCatch):
            return edit(catch_type=transform_type_str(node.catch_type, subst))
        if isinstance(node, CallExpr) and node.callee in adopted:
            # a default is written in at the call, where T is not known
            targs = tuple(subst.get(p, 'any') for p in fn_templates[node.callee].type_params)
            return edit(callee=request_fn_instantiation(node.callee, targs))
        if isinstance(node, CallExpr) and node.type_args:
            targs = tuple(transform_type_str(ta, subst) for ta in node.type_args)
            return edit(callee=request_fn_instantiation(node.callee, targs), type_args=[])
        if isinstance(node, StructInit) and node.type_args:
            targs = tuple(transform_type_str(ta, subst) for ta in node.type_args)
            return edit(struct_name=request_struct_instantiation(node.struct_name, targs),
                        type_args=[])
        return out

    empty_subst = {}
    transformed_stmts = [transform_node(stmt, empty_subst) for stmt in non_generic_stmts]
    
    depth = 0
    while (worklist_fns or worklist_structs):
        depth += 1
        if depth > 64:
            raise RuntimeError("[Generics Error] Exceeded maximum generic monomorphization depth")
        
        curr_structs = list(worklist_structs)
        worklist_structs.clear()
        for sname, targs in curr_structs:
            tmpl = struct_templates[sname]
            subst = dict(zip(tmpl.type_params, targs))
            mangled_name = instantiated_structs[(sname, targs)]
            new_fields = [transform_node(f, subst) for f in tmpl.fields]
            st = StructDecl(mangled_name, new_fields, line=tmpl.line, type_params=[])
            carry_meta(tmpl, st)
            generated_struct_decls.append(st)
            
        curr_fns = list(worklist_fns)
        worklist_fns.clear()
        for fname, targs in curr_fns:
            tmpl = fn_templates[fname]
            subst = dict(zip(tmpl.type_params, targs))
            mangled_name = instantiated_fns[(fname, targs)]
            new_params = [(transform_type_str(pt, subst), pn) for pt, pn in tmpl.params]
            new_ret = transform_type_str(tmpl.return_type, subst) if tmpl.return_type else None
            # A copy per instance: later passes write into the tree, and
            # `half<int>` must not see what they did to `half<number>`.
            new_body = [transform_node(s, subst) for s in copy.deepcopy(tmpl.body)]
            fn = FunctionDecl(mangled_name, new_params, new_ret, new_body, is_tool=tmpl.is_tool, line=tmpl.line, type_params=[],
                              defaults=[transform_node(d, subst) for d in copy.deepcopy(tmpl.defaults)])
            carry_meta(tmpl, fn)
            generated_fn_decls.append(fn)
            
    final_statements = generated_struct_decls + generated_fn_decls + transformed_stmts
    return Program(final_statements)
