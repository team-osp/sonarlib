# SPDX-License-Identifier: GPL-3.0-or-later
"""Byte-order puns (sl_port.py puns): the places where the decompilation reads or writes a value's bytes as another
width than they were written, which give the console's value on a big-endian CPU and another on a little-endian host.
`((u8 *)&word)[3]` is the console's low byte and the host's high one; a u32 written and read back as four u8 swaps
them. The check reports; it never edits.

It walks the code the build compiles: each unit as the build's tree holds it, after the rewrite passes, with an
override's body where the override replaces the original's, and the port's own units of [puns] units (seam/, adapter/
and importer/ by default) as they are. A finding is one of four patterns:

  cast    a pointer cast, explicit (C's, static_cast, reinterpret_cast) or an implicit conversion, between types whose
          bytes do not line up: a character type and a wider scalar, two scalars of other widths, or an aggregate
          holding them. The cast's source is followed through parentheses, other casts, void * and constant offsets,
          as far as the expression shows it.
  index   the same, where the cast's result is a character pointer that is subscripted or dereferenced: a byte of a
          wider value. `b[0] << 24 | b[1] << 16 | ...` is not one: no cast reinterprets b.
  copy    memcpy, memmove and the port's copy helpers ([puns] copies), whose destination and source point at types
          whose bytes do not line up.
  union   a member of a union read or written whose bytes overlap those of another member the program also reads or
          writes, of another width. A union the port declares host-order ([puns] host_order, by its name) is exempt,
          and so is a member of a type it names: the port has laid it out for the host's order. A write of a constant
          whose bytes are all one (0, -1, a float's 0.0) is no access: it reads the same in either order.

A byte or void pointer parameter is followed into its function: a call passing a pointer to one is judged by how the
callee reads it (its casts, subscripts and copies of it, and those of the functions it passes it on to, by their USRs
over every unit, up to _DEPTH calls), against the object the argument points into. The callee's own reads are findings
where one of its calls passes a pointer that shows no object, or no call is seen; a call to a function not seen
defined, or whose parameter's bytes it stores, returns or passes to a function pointer, is judged by the argument's
conversion. A finding whose text a macro of [puns] macros spells is none; the report counts them by macro.

Two types' bytes line up when each scalar of one, at its offset, meets a scalar of the other of the same offset and
size, or none: an int and a float of a size do; a u32 and a u8 at its offset do not. A bit-field is its bytes. A
pointer is no scalar here (the host64 pass has those).

A finding is keyed by its function (its qualified name and parameters, and its source for a static function), its
pattern, its types and its ordinal among the findings of that key in the function, in the order of their places: no
line is in the key, so an edit that moves the code leaves the key as it was. The port's safe list (puns --safe) names
the findings a review read as safe, each with its reason; a finding neither fixed nor listed fails the check, and so
does an entry no finding matches.

What the walk does not see: a value that reaches another type through a variable of void * or a pointer stored and
read back, a parameter's bytes a callee stores or returns (its calls are judged by their conversions), a parameter the
function moves (it is read at any offset), a template's parameters and instantiations (its definition's types are
dependent), a cast spelled by an expression no type here describes, and the port's units outside [puns] units (its
tests).
"""

import ctypes
import json
import os
import re
import tomllib

from . import locate
from .decomp import Error, format_address

NAME = "puns"
VERSION = 3
# copies: the port's copy helpers, by name, whose first argument is the destination and second the source; host_order:
# the types, by name, whose layout the port declares in the host's order; macros: the macros, by name, each with its
# reason, whose text the port has made the host's, as fdlibm's __HI under __LITTLE_ENDIAN.
DEFAULTS = {"copies": [], "host_order": [], "macros": {}}
# The port's directories whose units the check walks beside the decompilation's, by the port layout's convention.
UNITS = ("seam", "adapter", "importer")
SOLVE_KEYS = ()
CHECKED = ()
CHECK_FLAGS = []
# The files whose text the walk's facts depend on, beside rewrite.py's.
SOURCES = ("puns.py", "locate.py")
PATTERNS = ("cast", "index", "copy", "union")
_COPIES = ("memcpy", "memmove", "__memcpy", "__builtin_memcpy", "__builtin_memmove",
           "__builtin___memcpy_chk", "__builtin___memmove_chk", "__inline_memcpy_chk", "__inline_memmove_chk")
_COPY_CANONICAL = {
    "__builtin___memcpy_chk": "memcpy",
    "__builtin___memmove_chk": "memmove",
    "__inline_memcpy_chk": "memcpy",
    "__inline_memmove_chk": "memmove",
}
# The functions that write one byte everywhere they write: no order of bytes changes what they leave.
_FILLS = ("memset", "__memset", "__builtin_memset", "__builtin___memset_chk", "__inline_memset_chk",
          "bzero", "__builtin___bzero_chk")
# The bytes of a window a finding compares, at most.
_WINDOW = 4096
# libclang's CXUnaryOperatorKind and CXEvalResultKind.
_POST_INC, _POST_DEC, _PRE_INC, _PRE_DEC, _ADDR_OF, _DEREF = 1, 2, 3, 4, 5, 6
_EVAL_INT, _EVAL_FLOAT = 1, 2
# How far a byte or void pointer parameter is followed into the callees it is passed on to.
_DEPTH = 8


def config(table):
    out = dict(DEFAULTS)
    out.update(table or {})
    for key in ("copies", "host_order"):
        if not isinstance(out[key], list) or not all(isinstance(item, str) and item for item in out[key]):
            raise Error(f"port.toml: puns.{key} must be a list of names")
    macros = out["macros"]
    if not isinstance(macros, dict) or not all(isinstance(name, str) and name and isinstance(reason, str) and
                                               reason.strip() for name, reason in macros.items()):
        raise Error("port.toml: puns.macros must be a table of macro names, each with its reason")
    return out


_bound = False


def _bind(ci, lib):
    """The functions of libclang the walk calls that cindex does not wrap."""
    global _bound
    if _bound:
        return
    lib.clang_getCursorUnaryOperatorKind.argtypes = [ci.Cursor]
    lib.clang_getCursorUnaryOperatorKind.restype = ctypes.c_int
    lib.clang_getPresumedLocation.argtypes = [ci.SourceLocation, ctypes.POINTER(ci._CXString),
                                              ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
    lib.clang_getPresumedLocation.restype = None
    lib.clang_EvalResult_getAsLongLong.argtypes = [ctypes.c_void_p]
    lib.clang_EvalResult_getAsLongLong.restype = ctypes.c_longlong
    lib.clang_EvalResult_getAsDouble.argtypes = [ctypes.c_void_p]
    lib.clang_EvalResult_getAsDouble.restype = ctypes.c_double
    _bound = True


def _clean(text):
    """A type's or a name's spelling without its qualifiers and the places clang gives an unnamed record."""
    out = []
    i = 0
    while i < len(text):
        at = text.find("(", i)
        if at < 0:
            out.append(text[i:])
            break
        for word in ("unnamed", "anonymous"):
            if text.startswith("(" + word + " ", at):
                end = text.find(")", at)
                kind = text[at + len(word) + 2:end].split(" at ", 1)[0].strip()
                out.append(text[i:at] + f"<{word} {kind}>".replace(" >", ">"))
                i = end + 1
                break
        else:
            out.append(text[i:at + 1])
            i = at + 1
    text = "".join(out)
    for qualifier in ("const ", "volatile ", "struct ", "union ", "class ", "enum "):
        text = text.replace(qualifier, "")
    return " ".join(text.split())


class Walk:
    """The facts of a parse's puns, into ctx's buckets by each declaration's file."""

    def __init__(self, ctx, conf=None):
        """conf: [puns]'s settings, ctx's own where None; the layout pass follows parameters with its defaults."""
        self.ctx = ctx
        ci = ctx.ci
        self.ci = ci
        self.lib = ctx.lib
        _bind(ci, self.lib)
        K = ci.CursorKind
        T = ci.TypeKind
        self.K = K
        self.T = T
        self.chars = {T.CHAR_S, T.CHAR_U, T.SCHAR, T.UCHAR}
        self.scalars = {t for t in (T.INT, T.UINT, T.LONG, T.ULONG, T.SHORT, T.USHORT, T.SCHAR, T.UCHAR, T.CHAR_S,
                                    T.CHAR_U, T.LONGLONG, T.ULONGLONG, T.BOOL, T.CHAR16, T.CHAR32, T.INT128, T.UINT128,
                                    T.WCHAR, T.FLOAT, T.DOUBLE, T.LONGDOUBLE, T.HALF, getattr(T, "FLOAT16", None),
                                    T.ENUM) if t is not None}
        self.arrays = {T.CONSTANTARRAY, T.INCOMPLETEARRAY, T.VARIABLEARRAY, T.DEPENDENTSIZEDARRAY}
        self.functions = {K.FUNCTION_DECL, K.CXX_METHOD, K.CONSTRUCTOR, K.DESTRUCTOR, K.CONVERSION_FUNCTION,
                          K.FUNCTION_TEMPLATE}
        self.records = {K.STRUCT_DECL, K.CLASS_DECL, K.UNION_DECL}
        self.templates = {K.CLASS_TEMPLATE, K.CLASS_TEMPLATE_PARTIAL_SPECIALIZATION}
        self.typedefs = {k for k in (K.TYPEDEF_DECL, getattr(K, "TYPE_ALIAS_DECL", None)) if k is not None}
        self.elaborated = getattr(T, "ELABORATED", None)
        self.casts = {K.CSTYLE_CAST_EXPR, K.CXX_STATIC_CAST_EXPR, K.CXX_REINTERPRET_CAST_EXPR,
                      K.CXX_FUNCTIONAL_CAST_EXPR, K.CXX_CONST_CAST_EXPR}
        _, _, self.named = locate._scopes(ci)
        conf = ctx.config if conf is None else conf
        self.copies = set(_COPIES) | set(conf["copies"])
        self.host_order = set(conf["host_order"])
        self.macros = set(conf["macros"])
        self.facts = None
        self.function = None
        self.tmpl = False
        self.consumed = set()
        self.marks = {}
        self.full_leaves = {}
        self.uniform = {}
        self.opaque_names = {}
        self.defines = {}
        # The function walked: its keys, a callee's USR and those of the methods it overrides; its byte and void
        # pointer parameters and the local pointers that hold one, each (parameter's index, offset in bytes or None).
        self.keys = None
        self.params = {}
        # The expression source() ended at, where it ended at a pointer: what a parameter's use is found by.
        self.base = None
        self.addends = []
        # The member accesses an assignment writes a constant to whose bytes are the same in either order.
        self.symmetric = set()

    # places

    def place(self, cursor):
        """(file, line, column) where a cursor's text begins, as #line gives it: the original's file in the tree."""
        location = cursor.extent.start
        name = self.ci._CXString()
        line, column = ctypes.c_uint(), ctypes.c_uint()
        self.lib.clang_getPresumedLocation(location, ctypes.byref(name), ctypes.byref(line), ctypes.byref(column))
        path = self.ci._CXString.from_result(name)
        if not path or not os.path.isabs(path):
            file, _ = self.ctx.file_location(location)
            path = self.ctx.name(file) if file else (path or "")
        return os.path.normpath(path) if path else "", line.value, column.value

    # expressions

    def children(self, e):
        return [child for child in e.get_children() if child.kind.is_expression()]

    def only(self, e):
        found = self.children(e)
        return found[0] if len(found) == 1 else None

    def operand(self, cast):
        found = self.children(cast)
        return found[-1] if found else None

    def unary(self, e):
        return self.lib.clang_getCursorUnaryOperatorKind(e)

    def integer(self, e):
        """The value of an integer constant expression, or None."""
        if self.tmpl or e is None:
            return None
        found = self.lib.clang_Cursor_Evaluate(e)
        if not found:
            return None
        try:
            if self.lib.clang_EvalResult_getKind(found) != _EVAL_INT:
                return None
            return self.lib.clang_EvalResult_getAsLongLong(found)
        finally:
            self.lib.clang_EvalResult_dispose(found)

    def strip(self, e):
        """e under its parentheses and its implicit conversions of one operand."""
        K = self.K
        for _ in range(64):
            if e.kind == K.PAREN_EXPR or e.kind == K.UNEXPOSED_EXPR:
                child = self.only(e)
                if child is None:
                    return e
                e = child
            else:
                return e
        return e

    def decayed(self, e):
        """The array a subscript's base decays from, or None where the base is a pointer."""
        K = self.K
        for _ in range(64):
            if e.kind == K.PAREN_EXPR:
                e = self.only(e)
                if e is None:
                    return None
                continue
            if e.kind == K.UNEXPOSED_EXPR:
                child = self.only(e)
                if child is None:
                    return None
                if child.type.get_canonical().kind in self.arrays:
                    return child
                if child.kind == K.PAREN_EXPR:
                    e = child
                    continue
                return None
            return None
        return None

    # types

    def definition(self, t):
        decl = t.get_declaration()
        found = decl.get_definition()
        return found if found is not None else decl

    def qualified(self, decl):
        parts = []
        cursor = decl
        while cursor is not None and cursor.kind != self.K.TRANSLATION_UNIT:
            if cursor.kind in self.named or cursor.kind == self.K.ENUM_DECL:
                if cursor.is_anonymous():
                    kind = "union" if cursor.kind == self.K.UNION_DECL else "struct"
                    parts.insert(0, f"<anonymous {kind}>")
                elif cursor.spelling:
                    parts.insert(0, cursor.spelling)
            cursor = cursor.semantic_parent
        return "::".join(parts)

    def opaque(self, t):
        """Whether a canonical record type is one the port declares host-order."""
        if not self.host_order or t.kind != self.T.RECORD:
            return False
        decl = self.definition(t)
        key = decl.hash
        found = self.opaque_names.get(key)
        if found is None:
            found = decl.spelling in self.host_order or self.qualified(decl) in self.host_order
            self.opaque_names[key] = found
        return found

    def leaves(self, t, base, lo, hi, out, depth=0):
        """Adds to out each scalar (offset, size) of an object of type t at base that overlaps [lo, hi)."""
        t = t.get_canonical()
        size = t.get_size()
        if size <= 0 or base >= hi or base + size <= lo or depth > 32:
            return
        k = t.kind
        if k in self.scalars:
            out.append((base, size))
            return
        if k == self.T.CONSTANTARRAY:
            element = t.element_type
            step = element.get_canonical().get_size()
            if step <= 0:
                return
            first = max(0, (lo - base) // step)
            last = min(t.element_count, (hi - base + step - 1) // step)
            for index in range(first, last):
                self.leaves(element, base + index * step, lo, hi, out, depth + 1)
            return
        if k != self.T.RECORD:
            return  # a pointer, a vector, a member pointer: none here
        if self.opaque(t):
            out.append((base, size))
            return
        if size <= _WINDOW:
            for offset, length in self.full(t):
                if base + offset < hi and base + offset + length > lo:
                    out.append((base + offset, length))
            return
        self.record_leaves(t, base, lo, hi, out, depth)

    def full(self, t):
        key = t.spelling
        found = self.full_leaves.get(key)
        if found is None:
            out = []
            self.record_leaves(t, 0, 0, t.get_size(), out, 0)
            found = tuple(sorted(set(out)))
            self.full_leaves[key] = found
        return found

    def record_leaves(self, t, base, lo, hi, out, depth):
        K = self.K
        decl = self.definition(t)
        for child in decl.get_children():
            if child.kind == K.CXX_BASE_SPECIFIER and not self.ctx.is_virtual_base(child):
                offset = self.ctx.base_offsetof(child, decl)
                if offset >= 0:
                    self.leaves(child.type, base + offset // 8, lo, hi, out, depth + 1)
        for field in t.get_fields():
            offset = field.get_field_offsetof()
            if offset < 0:
                continue
            if field.is_bitfield():
                width = field.get_bitfield_width()
                if width <= 0:
                    continue
                begin, end = base + offset // 8, base + (offset + width + 7) // 8
                if begin < hi and end > lo:
                    out.append((begin, end - begin))
                continue
            self.leaves(field.type, base + offset // 8, lo, hi, out, depth + 1)

    def tiled(self, t, start, lo, hi):
        """The leaves in [lo, hi) of objects of type t laid one after another from start, either way."""
        step = t.get_canonical().get_size()
        out = []
        if step <= 0:
            return out
        first = (lo - start) // step
        last = (hi - start + step - 1) // step
        if (last - first) * step > 2 * _WINDOW:
            last = first + max(1, 2 * _WINDOW // step)
        for index in range(first, last):
            self.leaves(t, start + index * step, lo, hi, out)
        return out

    def base_offset(self, derived, base, depth=0):
        """A base class's offset in a derived one, in bytes, or None where it is not a non-virtual base of it."""
        if depth > 16:
            return None
        for child in derived.get_children():
            if child.kind != self.K.CXX_BASE_SPECIFIER or self.ctx.is_virtual_base(child):
                continue
            offset = self.ctx.base_offsetof(child, derived)
            if offset < 0:
                continue
            decl = self.definition(child.type.get_canonical())
            if decl == base:
                return offset // 8
            found = self.base_offset(decl, base, depth + 1)
            if found is not None:
                return offset // 8 + found
        return None

    def unknown(self, t):
        """Whether a type has no size the walk can place bytes by: void, a function, incomplete or dependent."""
        t = t.get_canonical()
        return t.kind in (self.T.VOID, self.T.FUNCTIONPROTO, self.T.FUNCTIONNOPROTO) or t.get_size() <= 0

    def same(self, a, b):
        a, b = a.get_canonical(), b.get_canonical()
        if _clean(a.spelling) == _clean(b.spelling):
            return True
        if a.kind == self.T.RECORD and b.kind == self.T.RECORD:
            da, db = self.definition(a), self.definition(b)
            return self.base_offset(da, db) is not None or self.base_offset(db, da) is not None
        return False

    def written(self, t):
        """A type's spelling as the code wrote it, resolving member typedefs of external classes (such as libc++'s
        std::vector<T>::value_type from data(), or libstdc++'s __alloc_traits::value_type from &v[0]) to their
        canonical type so findings key identically across standard libraries."""
        inner = t.get_named_type() if self.elaborated is not None and t.kind == self.elaborated else t
        if inner.kind == self.T.TYPEDEF:
            decl = inner.get_declaration()
            if decl is not None and decl.kind in self.typedefs:
                parent = decl.semantic_parent
                if parent is not None and (parent.kind in self.records or parent.kind in self.templates):
                    file, _ = self.ctx.file_location(decl.location)
                    if file and self.ctx.classify(self.ctx.name(file))[0] == "other":
                        t = t.get_canonical()
        return _clean(t.spelling)

    # the walk

    def run(self, tu):
        self.top(tu.cursor)

    def top(self, cursor):
        K = self.K
        for child in cursor.get_children():
            k = child.kind
            if k in (K.NAMESPACE, K.LINKAGE_SPEC, K.UNEXPOSED_DECL):
                self.top(child)
                continue
            file, _ = self.ctx.file_location(child.location)
            if file is None:
                continue
            path = self.ctx.name(file)
            facts = self.ctx.bucket(path)
            if facts is None:
                continue
            self.facts = facts
            self.tmpl = k in self.templates or k == K.FUNCTION_TEMPLATE
            self.declaration(child)

    def declaration(self, cursor):
        K = self.K
        k = cursor.kind
        if k in self.functions:
            if cursor.is_definition():
                saved = self.tmpl, self.function, self.keys, self.params
                self.tmpl = self.tmpl or k == K.FUNCTION_TEMPLATE
                self.function = self.identity(cursor, "function")
                self.enter(cursor)
                for child in cursor.get_children():
                    if child.kind == K.COMPOUND_STMT or child.kind.is_expression():
                        self.visit(child)
                self.tmpl, self.function, self.keys, self.params = saved
        elif k == K.VAR_DECL:
            if any(child.kind.is_expression() for child in cursor.get_children()):
                saved = self.function
                self.function = self.identity(cursor, "variable")
                self.visit(cursor)
                self.function = saved
        elif k in self.records or k in self.templates:
            saved = self.tmpl
            self.tmpl = self.tmpl or k in self.templates
            for child in cursor.get_children():
                if child.kind in self.functions or child.kind in self.records or child.kind in self.templates or \
                        child.kind == K.VAR_DECL:
                    self.declaration(child)
            self.tmpl = saved
        elif k in (K.NAMESPACE, K.LINKAGE_SPEC, K.UNEXPOSED_DECL):
            for child in cursor.get_children():
                self.declaration(child)

    def identity(self, cursor, kind):
        """A function's or a variable's id, its place, and its fact: what the solve names it by."""
        ci = self.ci
        where = self.place(cursor)
        qualifiers = tuple(locate._qualifiers(ci, cursor, self.named))
        spelling = cursor.spelling
        base = spelling.split("<", 1)[0] if not spelling.startswith("operator") else spelling
        if kind == "function":
            params = sum(1 for child in cursor.get_children() if child.kind == ci.CursorKind.PARM_DECL)
            const = cursor.kind == ci.CursorKind.CXX_METHOD and cursor.is_const_method()
            signature = locate._signature(ci, cursor)
            display = _clean(cursor.displayname)
        else:
            params, const, signature, display = None, False, None, base
        static = cursor.linkage == ci.LinkageKind.INTERNAL
        self.facts.append(("F", where, qualifiers, base, display, params, const, signature, static,
                           self.ctx.source, kind))
        return where

    def enter(self, cursor):
        """A function's keys and its byte and void pointer parameters, which the walk follows into it from its
        callers; the fact that it is defined, which tells a call to it from one to code the walk does not see."""
        self.keys, self.params = None, {}
        if self.tmpl:
            return
        index = 0
        for child in cursor.get_children():
            if child.kind != self.K.PARM_DECL:
                continue
            if self.byte_pointer(child.type):
                self.params[child.hash] = (index, 0)
            index += 1
        if not self.params:
            return
        usr = cursor.get_usr()
        if not usr:
            self.params = {}
            return
        keys = [usr]
        if cursor.kind == self.K.CXX_METHOD:
            keys += [found for found in self.ctx.overridden(cursor) if found and found not in keys]
        self.keys = tuple(keys)
        if self.facts is not None:
            self.facts.append(("D", self.keys))

    def byte_pointer(self, t):
        """Whether a type is a pointer to a character type or to void: what a function takes a value's bytes by."""
        t = t.get_canonical()
        if t.kind != self.T.POINTER:
            return False
        pointee = t.get_pointee().get_canonical()
        return pointee.kind == self.T.VOID or pointee.kind in self.chars

    def followed(self, e):
        """(the parameter's index, the offset in bytes or None) where e names a byte or void pointer parameter of the
        function walked, or a local pointer that holds one; else None."""
        if e is None or not self.params or e.kind != self.K.DECL_REF_EXPR:
            return None
        found = e.referenced
        return None if found is None else self.params.get(found.hash)

    def reaches(self, e):
        """followed() of the pointer e is, through parentheses, casts, conversions and constant or other offsets,
        reading nothing: (index, offset or None)."""
        K = self.K
        offset = 0
        for _ in range(64):
            if e is None:
                return None
            k = e.kind
            if k == K.PAREN_EXPR or k == K.UNEXPOSED_EXPR or k in self.casts:
                found = self.children(e)
                e = found[-1] if found else None
                continue
            if k == K.BINARY_OPERATOR and e.binary_operator in (self.ci.BinaryOperator.Add,
                                                                self.ci.BinaryOperator.Sub):
                found = [child for child in self.children(e) if child.type.get_canonical().kind == self.T.POINTER]
                e = found[0] if len(found) == 1 else None
                offset = None
                continue
            at = self.followed(e)
            if at is None:
                return None
            return at[0], None if offset is None or at[1] is None else at[1] + offset
        return None

    def escape(self, at):
        """A parameter's bytes reach code the walk does not follow: stored, returned, or passed where no callee is
        known. Its callers' arguments are judged as the casts they hold too."""
        if self.facts is not None and self.keys is not None:
            self.facts.append(("E", self.keys, at[0]))

    def macro(self, cursor):
        """The macro of [puns] macros whose definition spells the start of cursor's text, or None."""
        if not self.macros:
            return None
        file, offset = self.ctx.spelling_location(cursor.extent.start)
        if not file:
            return None
        path = self.ctx.name(file)
        found = self.defines.get(path)
        if found is None:
            found = _defines(self.ctx.data(path), self.macros)
            self.defines[path] = found
        for start, end, name in found:
            if start <= offset < end:
                return name
        return None

    def exempt(self, cursor):
        """Whether a macro the port has made the host's spells cursor: the fact of it, for the report, if so."""
        name = self.macro(cursor)
        if name is None:
            return False
        if self.facts is not None and self.function is not None:
            self.facts.append(("X", name, self.place(cursor)))
        return True

    def same_bytes(self, e, size):
        """Whether e is a constant whose size bytes are all one value, as 0, -1 and 0x01010101 are, or a float's
        zero, or an initializer list of zeros: the same bytes whichever order they are read in."""
        if self.tmpl or e is None or size <= 0:
            return False
        if e.kind == self.K.INIT_LIST_EXPR:
            return all(self.zero(child) for child in self.children(e))
        found = self.lib.clang_Cursor_Evaluate(e)
        if not found:
            return False
        try:
            kind = self.lib.clang_EvalResult_getKind(found)
            if kind == _EVAL_INT:
                value = self.lib.clang_EvalResult_getAsLongLong(found) & ((1 << (8 * size)) - 1)
                return len(set(value.to_bytes(size, "little"))) == 1
            if kind == _EVAL_FLOAT:
                value = self.lib.clang_EvalResult_getAsDouble(found)
                return value == 0.0 and str(value)[0] != "-"
            return False
        finally:
            self.lib.clang_EvalResult_dispose(found)

    def zero(self, e):
        """Whether an initializer's element is all zero bytes: a list of them fills the rest with zeros too."""
        if e.kind == self.K.INIT_LIST_EXPR:
            return all(self.zero(child) for child in self.children(e))
        found = self.lib.clang_Cursor_Evaluate(e)
        if not found:
            return False
        try:
            kind = self.lib.clang_EvalResult_getKind(found)
            if kind == _EVAL_INT:
                return self.lib.clang_EvalResult_getAsLongLong(found) == 0
            if kind == _EVAL_FLOAT:
                value = self.lib.clang_EvalResult_getAsDouble(found)
                return value == 0.0 and str(value)[0] != "-"
            return False
        finally:
            self.lib.clang_EvalResult_dispose(found)

    def null(self, e):
        """Whether an argument is a null pointer: no bytes go to the callee."""
        K = self.K
        for _ in range(64):
            if e.kind in (K.CXX_NULL_PTR_LITERAL_EXPR, K.GNU_NULL_EXPR):
                return True
            if e.kind == K.INTEGER_LITERAL:
                return self.integer(e) == 0
            if e.kind == K.PAREN_EXPR or e.kind == K.UNEXPOSED_EXPR or e.kind in self.casts:
                found = self.children(e)
                if not found:
                    return False
                e = found[-1]
                continue
            return False
        return False

    def element(self, t):
        """The leaves of one object of type t, at most a window's."""
        t = t.get_canonical()
        key = t.spelling
        found = self.full_leaves.get(("element", key))
        if found is None:
            out = []
            self.leaves(t, 0, 0, min(max(1, t.get_size()), _WINDOW), out)
            found = tuple(sorted(set(out)))
            self.full_leaves[("element", key)] = found
        return found

    def shown(self, found):
        """What a caller's argument shows of the object a callee reads: (whether it repeats, its leaves, its size or
        None, its type's size), or None where it shows none: a null pointer, void, or a byte pointer that is no
        object's, whose bytes the callee's reads are its own to judge."""
        t, size, offset = found
        if self.unknown(t):
            return None
        whole = t.get_canonical().get_size()
        if size is None and t.get_canonical().kind in self.chars:
            return None
        if size is not None or t.get_canonical().kind == self.T.RECORD:
            lo = max(0, offset or 0)
            out = []
            self.leaves(t, 0, 0, min(lo, _WINDOW), out)
            self.leaves(t, 0, lo, lo + 2 * _WINDOW, out)
            return False, tuple(sorted(set(out))), size, whole
        return True, self.element(t), size, whole

    def visit(self, root):
        """Each expression under root, parents first; with whether it is the object a member access or a subscript
        of an array continues from."""
        K = self.K
        stack = [(root, False)]
        while stack:
            e, inner = stack.pop()
            k = e.kind
            kids = list(e.get_children())
            self.expression(e, k, kids, inner)
            for index in range(len(kids) - 1, -1, -1):
                child = kids[index]
                flag = False
                if k == K.MEMBER_REF_EXPR:
                    field = e.referenced
                    flag = field is not None and field.kind == K.FIELD_DECL and \
                        child.type.get_canonical().kind != self.T.POINTER
                elif k == K.ARRAY_SUBSCRIPT_EXPR:
                    flag = index == 0 and self.decayed(child) is not None
                elif k == K.PAREN_EXPR or (k == K.UNEXPOSED_EXPR and len(kids) == 1):
                    flag = inner
                stack.append((child, flag))

    def expression(self, e, k, kids, inner):
        """What the walk takes from one expression e of kind k and children kids, visited before them: the follower's
        facts and the casts', copies' and unions'. The layout pass calls it from its own walk."""
        K = self.K
        if k == K.MEMBER_REF_EXPR or k == K.ARRAY_SUBSCRIPT_EXPR:
            if not inner:
                self.path(e)
            if k == K.ARRAY_SUBSCRIPT_EXPR:
                self.mark(kids[0] if kids else None, kids[1] if len(kids) > 1 else None)
        elif k == K.UNARY_OPERATOR:
            operator = self.unary(e)
            if operator == _DEREF:
                self.mark(self.only(e), None, deref=True)
            elif operator in (_POST_INC, _POST_DEC, _PRE_INC, _PRE_DEC) and self.params:
                self.moved(self.only(e))
        elif k == K.CALL_EXPR:
            self.call(e)
        elif k in self.casts:
            self.cast(e, explicit=True)
        elif k == K.UNEXPOSED_EXPR:
            self.cast(e, explicit=False)
        elif k == K.VAR_DECL:
            self.initializer(e)
            self.alias(e)
        elif k == K.BINARY_OPERATOR and e.binary_operator == self.ci.BinaryOperator.Assign:
            found = self.children(e)
            if len(found) == 2:
                if self.same_bytes(found[1], found[0].type.get_canonical().get_size()):
                    self.symmetric.add(self.strip(found[0]).hash)
                if self.params:
                    self.assigned(found[0], found[1])
        elif k == K.COMPOUND_ASSIGNMENT_OPERATOR and self.params:
            found = self.children(e)
            if found:
                self.moved(found[0])
        elif k == K.RETURN_STMT and self.params:
            found = self.children(e)
            at = self.reaches(found[0]) if found else None
            if at is not None:
                self.escape(at)

    def emit(self, pattern, types, cursor):
        if self.facts is not None and self.function is not None and not self.exempt(cursor):
            self.facts.append(("P", pattern, types, self.place(cursor), self.function))

    def read(self, cursor, at, t, extent, pattern, fallback, how=""):
        """A read of a parameter's bytes as type t, over extent from the parameter's offset at: what its callers'
        arguments are judged by, and fallback the finding where no caller shows what it passes."""
        if self.facts is None or self.function is None or self.keys is None or self.exempt(cursor):
            return
        index, offset = at
        step = t.get_canonical().get_size()
        if step <= 0:
            return
        self.facts.append(("R", self.keys, index, self.written(t), self.element(t), step,
                           t.get_canonical().kind in self.chars, extent, offset, pattern, fallback, how,
                           self.place(cursor), self.function))

    def assigned(self, target, value):
        """An assignment in a function whose byte or void pointer parameters the walk follows: one to a local that
        held one moves it; a parameter's bytes stored anywhere else reach code the walk does not follow."""
        self.moved(target)
        at = self.reaches(value)
        if at is None:
            return
        inner = self.strip(target)
        found = inner.referenced if inner.kind == self.K.DECL_REF_EXPR else None
        if found is not None and found.kind in (self.K.VAR_DECL, self.K.PARM_DECL) and \
                found.semantic_parent is not None and found.semantic_parent.kind in self.functions and \
                self.byte_pointer(found.type):
            self.params[found.hash] = (at[0], None)
            return
        self.escape(at)

    def moved(self, target):
        """A parameter, or a local holding one, the function moves: its offset is no longer known."""
        if target is None:
            return
        inner = self.strip(target)
        if inner.kind != self.K.DECL_REF_EXPR or inner.referenced is None:
            return
        found = self.params.get(inner.referenced.hash)
        if found is not None:
            self.params[inner.referenced.hash] = (found[0], None)

    def alias(self, var):
        """A local byte or void pointer initialized from a parameter the walk follows: the parameter's bytes too."""
        if not self.params or not self.byte_pointer(var.type):
            return
        found = [child for child in var.get_children() if child.kind.is_expression()]
        if len(found) != 1:
            return
        shown = self.source(found[0])
        if shown is None:
            return
        at = self.followed(self.base)
        if at is not None:
            index, offset = at
            self.params[var.hash] = (index, None if offset is None or shown[2] is None else offset + shown[2])

    # casts and copies

    def mark(self, base, index, deref=False):
        """A subscript's or a dereference's pointer: the cast it reads through, with the element it reads."""
        if base is None:
            return
        e = self.strip(base)
        offset = 0
        if e.kind == self.K.BINARY_OPERATOR and e.binary_operator in (self.ci.BinaryOperator.Add,
                                                                      self.ci.BinaryOperator.Sub):
            a, b = (self.children(e) + [None, None])[:2]
            if a is None or b is None:
                return
            if a.type.get_canonical().kind == self.T.POINTER:
                pointer, number = a, b
            elif b.type.get_canonical().kind == self.T.POINTER and e.binary_operator == self.ci.BinaryOperator.Add:
                pointer, number = b, a
            else:
                return
            value = self.integer(number)
            offset = None if value is None else (value if e.binary_operator == self.ci.BinaryOperator.Add
                                                 else -value)
            e = self.strip(pointer)
        if e.kind == self.K.UNARY_OPERATOR and self.unary(e) in (_POST_INC, _POST_DEC, _PRE_INC, _PRE_DEC):
            inner = self.only(e)
            if inner is None:
                return
            e = self.strip(inner)
            offset = None
        at = self.followed(e)
        if at is not None:
            pointee = e.type.get_pointee()
            if pointee.kind == self.T.INVALID:
                pointee = e.type.get_canonical().get_pointee()
            if pointee.get_canonical().kind in self.chars:
                value = 0 if deref else self.integer(index)
                extent = ("any",) if value is None or offset is None else ("at", value + offset)
                self.read(e, at, pointee, extent, "index", None)
            return
        if e.kind not in self.casts:
            return
        if deref:
            value = 0
        else:
            value = self.integer(index)
        self.marks[e.hash] = None if value is None or offset is None else value + offset

    def source(self, e):
        """(the type of the object a pointer expression points into, its size where the expression shows the
        whole object, else None, and the pointer's offset in it in bytes, or None where it is not constant), following
        parentheses, casts, conversions and constant offsets; None where the pointer is no object's."""
        K, T = self.K, self.T
        offset = 0
        self.base = None
        self.addends = []  # the offset's terms: (the expression, its step in bytes, whether it is added)
        for _ in range(64):
            k = e.kind
            if k == K.PAREN_EXPR:
                child = self.only(e)
                if child is None:
                    return None
                e = child
                continue
            if k == K.UNEXPOSED_EXPR:
                child = self.only(e)
                if child is None:
                    break
                ct = child.type.get_canonical()
                if ct.kind in self.arrays:
                    size = ct.get_size()
                    return child.type, size if size > 0 else None, offset
                if ct.kind == T.POINTER and e.type.get_canonical().kind == T.POINTER:
                    self.consumed.add(e.hash)
                    e = child
                    continue
                break
            if k in self.casts:
                child = self.operand(e)
                if child is not None and (child.type.get_canonical().kind == T.POINTER or
                                          child.type.get_canonical().kind in self.arrays):
                    self.consumed.add(e.hash)
                    e = child
                    continue
                break
            if k == K.BINARY_OPERATOR and e.binary_operator in (self.ci.BinaryOperator.Add,
                                                                self.ci.BinaryOperator.Sub):
                a, b = (self.children(e) + [None, None])[:2]
                if a is None or b is None:
                    break
                if a.type.get_canonical().kind == T.POINTER:
                    pointer, number = a, b
                elif b.type.get_canonical().kind == T.POINTER and e.binary_operator == self.ci.BinaryOperator.Add:
                    pointer, number = b, a
                else:
                    break
                step = pointer.type.get_canonical().get_pointee().get_canonical().get_size()
                value = self.integer(number)
                self.addends.append((number, step, e.binary_operator == self.ci.BinaryOperator.Add))
                if offset is not None and value is not None and step > 0:
                    offset += (value if e.binary_operator == self.ci.BinaryOperator.Add else -value) * step
                else:
                    offset = None
                e = pointer
                continue
            if k == K.UNARY_OPERATOR and self.unary(e) == _ADDR_OF:
                x = self.only(e)
                if x is None:
                    break
                inner = self.strip(x) if x.kind == K.PAREN_EXPR else x
                if inner.kind == K.ARRAY_SUBSCRIPT_EXPR:
                    kids = self.children(inner)
                    array = self.decayed(kids[0]) if kids else None
                    if array is not None and len(kids) > 1:
                        step = inner.type.get_canonical().get_size()
                        value = self.integer(kids[1])
                        size = array.type.get_canonical().get_size()
                        self.addends.append((kids[1], step, True))
                        if offset is not None and value is not None and step > 0:
                            offset += value * step
                        else:
                            offset = None
                        return array.type, size if size > 0 else None, offset
                    if kids and len(kids) > 1:
                        # &p[k] of a pointer: p + k
                        pointer = kids[0]
                        step = inner.type.get_canonical().get_size()
                        value = self.integer(kids[1])
                        self.addends.append((kids[1], step, True))
                        if offset is not None and value is not None and step > 0:
                            offset += value * step
                        else:
                            offset = None
                        e = pointer
                        continue
                size = x.type.get_canonical().get_size()
                return x.type, size if size > 0 else None, offset
            break
        pointer = e.type.get_canonical()
        if pointer.kind != T.POINTER:
            return None
        self.base = e
        pointee = e.type.get_pointee()
        if pointee.kind == T.INVALID:
            pointee = pointer.get_pointee()
        return pointee, None, offset

    def side(self, t, size, start, lo, hi):
        """The leaves in [lo, hi) of what a pointer shows: one object of a known size from 0, else objects of t
        from start (a buffer of scalars, or one record)."""
        out = []
        if size is not None:
            self.leaves(t, 0, lo, hi, out)
            return out
        if t.get_canonical().kind == self.T.RECORD:
            self.leaves(t, 0, lo, hi, out)
            return out
        return self.tiled(t, 0, lo, hi)

    def reference_cast(self, e):
        """Whether an explicit cast's type is a reference: `(u8 &)w`, `reinterpret_cast<u8 &>(w)`."""
        tokens = [token.spelling for token in e.get_tokens()]
        if not tokens:
            return False
        if tokens[0] == "(":
            depth = 0
            for index, token in enumerate(tokens):
                depth += token in ("(", "[") and 1 or 0
                depth -= token in (")", "]") and 1 or 0
                if depth == 0:
                    return index > 0 and tokens[index - 1] in ("&", "&&")
            return False
        if len(tokens) > 2 and tokens[1] == "<":
            depth = 0
            for index in range(1, len(tokens)):
                token = tokens[index]
                depth += token == "<" and 1 or 0
                depth -= token == ">" and 1 or 0
                depth -= token == ">>" and 2 or 0
                if depth <= 0:
                    return tokens[index - 1] in ("&", "&&")
        return False

    def cast(self, e, explicit):
        T = self.T
        if e.hash in self.consumed:
            return
        t = e.type.get_canonical()
        if explicit:
            child = self.operand(e)
            if child is None:
                return
            if t.kind != T.POINTER:
                if e.kind == self.K.CXX_FUNCTIONAL_CAST_EXPR or t.kind in self.arrays or \
                        child.type.get_canonical().kind == T.POINTER or not self.reference_cast(e):
                    return
                size = child.type.get_canonical().get_size()
                self.pun(e, e.type, (child.type, size if size > 0 else None, 0), self.marks.get(e.hash, "none"))
                return
        else:
            child = self.only(e)
            if child is None or t.kind != T.POINTER or child.type.get_canonical().kind != T.POINTER:
                return
        if t.get_pointee().get_canonical().kind == T.VOID:
            # Its value goes on as void *: a cast it holds is read by what takes it, as a copy is.
            inner = self.strip(child)
            if inner.kind in self.casts:
                self.consumed.add(inner.hash)
            return
        kind = child.type.get_canonical().kind
        if kind != T.POINTER and kind not in self.arrays:
            return
        found = self.source(child)
        if found is None:
            return
        target, mark = e.type.get_pointee(), self.marks.get(e.hash, "none")
        at = self.followed(self.base)
        if at is not None:
            # A conversion of a parameter's pointer that keeps its type, as to const, reads nothing of it.
            if not self.unknown(target) and not self.same(target, found[0]):
                char = target.get_canonical().kind in self.chars
                extent = ("none",) if mark == "none" else ("any",) if mark is None else ("at", mark)
                fallback = self.pun_types(target, found, mark)
                self.read(e, (at[0], None if at[1] is None or found[2] is None else at[1] + found[2]), target,
                          extent, "index" if mark != "none" and char else "cast", fallback)
            return
        self.pun(e, target, found, mark)

    def pun(self, e, target, found, mark):
        found = self.pun_types(target, found, mark)
        if found is not None:
            self.emit(found[0], found[1], e)

    def pun_types(self, target, found, mark):
        """(pattern, types) where a pointer to target reads the object found shows at another width, else None."""
        source, size, offset = found
        if self.unknown(target) or self.unknown(source) or self.same(target, source):
            return None
        step = target.get_canonical().get_size()
        whole = source.get_canonical().get_size()
        char = target.get_canonical().kind in self.chars
        start = offset if offset is not None else 0
        if mark == "none":
            lo = start
            if char:
                hi = size if size is not None else start + whole
            else:
                hi = start + step
        elif mark is None or offset is None:
            lo, hi = 0, size if size is not None else max(step, whole) * 2
            start = 0
        else:
            lo = start + mark * step
            hi = lo + step
        hi = min(hi, lo + _WINDOW)
        if hi <= lo:
            return None
        mine = self.tiled(target, start, lo, hi)
        theirs = self.side(source, size, 0, lo, hi)
        if _conflict(mine, theirs) is None:
            return None
        pattern = "index" if mark != "none" and char else "cast"
        return pattern, f"{self.written(target)} from {self.written(source)}"

    def call(self, e):
        callee = e.referenced
        name = callee.spelling if callee is not None else e.spelling
        if name in self.copies:
            self.copy(e, _COPY_CANONICAL.get(name, name))
        elif callee is not None and callee.kind in self.functions and name not in _FILLS and not self.tmpl:
            self.arguments(e, callee)
        elif self.params and (callee is None or callee.kind not in self.functions) and name not in _FILLS:
            for arg in e.get_arguments():
                at = self.reaches(arg) if arg is not None else None
                if at is not None:
                    self.escape(at)

    def callee_name(self, callee):
        scope = callee.semantic_parent
        outer = self.qualified(scope) if scope is not None and scope.kind != self.K.TRANSLATION_UNIT else ""
        return f"{outer}::{callee.spelling}" if outer else callee.spelling

    def arguments(self, e, callee):
        """Each argument a call passes as a byte or void pointer: what it shows of its object, judged in the solve
        by how the callee reads the parameter; or the parameter of the function walked it passes on."""
        params = [child for child in callee.get_arguments()]
        if not params or self.facts is None or self.function is None:
            return
        usr = callee.get_usr()
        if not usr:
            return
        name = self.callee_name(callee)
        for index, (arg, param) in enumerate(zip(e.get_arguments(), params)):
            if arg is None or param is None or not self.byte_pointer(param.type) or self.null(arg):
                continue
            found = self.source(arg)
            at = self.followed(self.base) if found is not None else None
            if at is not None:
                offset = None if at[1] is None or found[2] is None else at[1] + found[2]
                self.facts.append(("W", self.keys, at[0], usr, index, offset))
                continue
            shown = self.shown(found) if found is not None else None
            # The finding where the callee is not followed: the argument's own conversion, as its cast reads it.
            pointee = arg.type.get_pointee()
            if pointee.get_canonical().kind not in self.chars:
                pointee = param.type.get_pointee()
            fallback = None
            if found is not None and pointee.get_canonical().kind in self.chars:
                fallback = self.pun_types(pointee, found, "none")
            if fallback is not None and self.exempt(arg):
                fallback = None
            self.facts.append(("A", usr, index, shown, None if found is None else found[2],
                               None if found is None else self.written(found[0]), fallback, name,
                               self.place(arg), self.function))

    def copy(self, e, name):
        args = list(e.get_arguments())
        if len(args) < 2 or args[0] is None or args[1] is None:
            return
        destination = self.source(args[0])
        d_at = self.followed(self.base) if destination is not None else None
        source = self.source(args[1])
        s_at = self.followed(self.base) if source is not None else None
        if destination is None or source is None:
            return
        d_type, d_size, d_offset = destination
        s_type, s_size, s_offset = source
        count = self.integer(args[2]) if len(args) > 2 and args[2] is not None else None
        if count is None or count <= 0:
            known = [size - (offset or 0) for size, offset in ((d_size, d_offset), (s_size, s_offset))
                     if size is not None]
            count = min(known) if known else max(d_type.get_canonical().get_size(),
                                                  s_type.get_canonical().get_size())
        count = min(count, _WINDOW)
        if count <= 0:
            return
        found = None
        if not (self.unknown(d_type) or self.unknown(s_type) or self.same(d_type, s_type)):
            d_start = d_offset if d_offset is not None else 0
            s_start = s_offset if s_offset is not None else 0
            mine = [(o - d_start, n) for o, n in self.side(d_type, d_size, 0, d_start, d_start + count)]
            theirs = [(o - s_start, n) for o, n in self.side(s_type, s_size, 0, s_start, s_start + count)]
            if _conflict(mine, theirs) is not None:
                found = ("copy", f"{self.written(d_type)} from {self.written(s_type)} by {name}")
        if (d_at is None) != (s_at is None):
            # One end is a parameter the walk follows: the copy reads its bytes as the other end's type, or writes
            # them from it, which its callers' arguments are judged by.
            if s_at is not None:
                at, offset, other, start = s_at, s_offset, d_type, d_offset
            else:
                at, offset, other, start = d_at, d_offset, s_type, s_offset
            if not self.unknown(other):
                place = (at[0], None if at[1] is None or offset is None else at[1] + offset)
                self.read(e, place, other, ("bytes", count, start or 0), "copy", found, f" by {name}")
            return
        if d_at is not None and s_at is not None:
            # From one parameter's bytes to another's: what the bytes meet is the callers' to show, not the walk's.
            self.escape(d_at)
            self.escape(s_at)
            return
        if found is not None:
            self.emit(found[0], found[1], e)

    # unions

    def union_of(self, decl):
        """A union's (key, label) when its members' bytes do not all line up and the port does not declare it
        host-order; else None."""
        key = decl.hash
        if key in self.uniform:
            return self.uniform[key]
        found = None
        t = decl.type.get_canonical()
        size = t.get_size()
        if size > 0 and not self.opaque(t):
            members = []
            for field in t.get_fields():
                out = []
                offset = field.get_field_offsetof()
                if field.is_bitfield():
                    width = field.get_bitfield_width()
                    if width > 0:
                        out.append((offset // 8, (offset + width + 7) // 8 - offset // 8))
                else:
                    self.leaves(field.type, 0, 0, min(size, _WINDOW), out)
                members.append(out)
            if any(_conflict(a, b) is not None for i, a in enumerate(members) for b in members[i + 1:]):
                where = self.place(decl)
                found = (f"{decl.get_usr()}@{where[0]}:{where[1]}:{where[2]}", self.qualified(decl))
        self.uniform[key] = found
        return found

    def record_path(self, field, record):
        """[(record, the field's offset in it in bytes, its member holding the field)] from the field's record up to
        record, through anonymous members and bases; None where the field is not record's."""
        out = []
        rec = field.semantic_parent
        offset = field.get_field_offsetof()
        if offset < 0:
            return None
        offset //= 8
        member = field
        for _ in range(32):
            out.append((rec, offset, member))
            if rec == record:
                return out
            if rec.is_anonymous_record_decl():
                parent = rec.semantic_parent
                if parent is None or parent.kind not in self.records:
                    return None
                holder = None
                for candidate in parent.type.get_canonical().get_fields():
                    if self.definition(candidate.type.get_canonical()) == rec:
                        holder = candidate
                        break
                if holder is None or holder.get_field_offsetof() < 0:
                    return None
                offset += holder.get_field_offsetof() // 8
                member = holder
                rec = parent
                continue
            moved = self.base_offset(record, rec)
            if moved is None:
                return None
            out.append((record, offset + moved, None))
            return out
        return None

    def path(self, top):
        """A member access's or an array subscript's path, from the object it starts at: each union it reaches, at
        the offset and through the member it reads."""
        K, T = self.K, self.T
        steps = []
        e = top
        for _ in range(256):
            k = e.kind
            if k == K.PAREN_EXPR or k == K.UNEXPOSED_EXPR:
                child = self.only(e)
                if child is None:
                    break
                to, of = e.type.get_canonical(), child.type.get_canonical()
                if k == K.UNEXPOSED_EXPR and to.kind == T.RECORD and of.kind == T.RECORD and \
                        _clean(to.spelling) != _clean(of.spelling):
                    steps.append(("base", self.definition(of), self.definition(to)))
                elif k == K.UNEXPOSED_EXPR and to.kind != of.kind:
                    break
                e = child
                continue
            if k == K.MEMBER_REF_EXPR:
                field = e.referenced
                base = self.only(e)
                if field is None or field.kind != K.FIELD_DECL or base is None:
                    break
                bt = base.type.get_canonical()
                arrow = bt.kind == T.POINTER
                rt = bt.get_pointee().get_canonical() if arrow else bt
                if rt.kind != T.RECORD:
                    break
                steps.append(("member", field, self.definition(rt)))
                if arrow:
                    break
                e = base
                continue
            if k == K.ARRAY_SUBSCRIPT_EXPR:
                kids = self.children(e)
                array = self.decayed(kids[0]) if kids else None
                if array is None or len(kids) < 2:
                    break
                steps.append(("index", kids[1], array.type.get_canonical()))
                e = array
                continue
            break
        if not any(step[0] == "member" for step in steps):
            return
        steps.reverse()
        contexts = []  # [key, label, member, path, offsets, frozen]
        for step in steps:
            if step[0] == "base":
                moved = self.base_offset(step[1], step[2])
                if moved is None:
                    contexts = []
                    continue
                for context in contexts:
                    if context[5] is None:
                        context[4] = {offset + moved for offset in context[4]}
            elif step[0] == "member":
                field, record = step[1], step[2]
                chain = self.record_path(field, record)
                if chain is None:
                    contexts = []
                    continue
                total = chain[-1][1]
                name = field.spelling
                ft = field.type.get_canonical()
                field_opaque = ft.get_size() if self.opaque(ft) and ft.get_size() > 0 else None
                for context in contexts:
                    context[3] += "." + name
                    if context[5] is None:
                        context[4] = {offset + total for offset in context[4]}
                        if field_opaque is not None:
                            context[5] = field_opaque
                for rec, offset, member in chain:
                    if rec.kind != K.UNION_DECL or member is None:
                        continue
                    union = self.union_of(rec)
                    if union is None:
                        continue
                    mt = member.type.get_canonical()
                    if self.opaque(mt) and mt.get_size() > 0:
                        contexts.append([union[0], union[1], self.member_name(member), name, {0}, mt.get_size()])
                    else:
                        contexts.append([union[0], union[1], self.member_name(member), name, {offset}, field_opaque])
            else:
                if not contexts:
                    continue
                array = step[2]
                et = array.element_type.get_canonical() if array.kind == T.CONSTANTARRAY else None
                element = et.get_size() if et is not None else -1
                elem_opaque = element if et is not None and self.opaque(et) and element > 0 else None
                value = self.integer(step[1])
                for context in contexts:
                    if value is not None and element > 0:
                        context[3] += f"[{value}]"
                        if context[5] is None:
                            context[4] = {offset + value * element for offset in context[4]}
                            if elem_opaque is not None:
                                context[5] = elem_opaque
                    elif element > 0 and array.element_count > 0:
                        context[3] += "[]"
                        if context[5] is None:
                            count = min(array.element_count, max(1, _WINDOW // element))
                            context[4] = {offset + index * element for offset in context[4] for index in range(count)}
                            if elem_opaque is not None:
                                context[5] = elem_opaque
                    else:
                        context[3] += "[]"
        if not contexts or self.exempt(top):
            return
        final = top.type
        where = self.place(top)
        symmetric = top.hash in self.symmetric
        for key, label, member, text, offsets, frozen in contexts:
            out = []
            for offset in sorted(offsets)[:_WINDOW]:
                if frozen is not None:
                    out.append((offset, frozen))
                else:
                    self.leaves(final, offset, offset, offset + max(1, final.get_canonical().get_size()), out)
            if self.facts is not None and self.function is not None:
                self.facts.append(("U", key, label, member, text, self.written(final), tuple(sorted(set(out))),
                                   where, self.function, symmetric))

    def member_name(self, member):
        """A union's member by its name, or an unnamed one by its type and its place in the union."""
        if member.spelling and "(" not in member.spelling:
            return member.spelling
        return f"<{self.written(member.type)} at {member.get_field_offsetof() // 8}>"

    def initializer(self, var):
        """A union variable's initializer list: a write of its first member."""
        t = var.type.get_canonical()
        if t.kind != self.T.RECORD:
            return
        decl = self.definition(t)
        if decl.kind != self.K.UNION_DECL:
            return
        if not any(child.kind == self.K.INIT_LIST_EXPR for child in var.get_children()):
            return
        union = self.union_of(decl)
        if union is None:
            return
        fields = list(t.get_fields())
        if not fields:
            return
        first = fields[0]
        if self.exempt(var):
            return
        out = []
        size = first.type.get_canonical().get_size()
        self.leaves(first.type, 0, 0, max(1, size), out)
        name = self.member_name(first)
        lists = [child for child in var.get_children() if child.kind == self.K.INIT_LIST_EXPR]
        values = self.children(lists[0]) if lists else []
        symmetric = len(values) <= 1 and (not values or self.same_bytes(values[0], size))
        if self.facts is not None and self.function is not None:
            self.facts.append(("U", union[0], union[1], name, name + " (initializer)", self.written(first.type),
                               tuple(sorted(set(out))), self.place(var), self.function, symmetric))


def _conflict(mine, theirs, shared=False):
    """A pair of leaves, one of each side, that overlap with another offset or size; None where none do. Shared, a
    pair whose leaves both sides hold is none: the overlap of one type's own members (a union's, a bitfield's), which
    a read of that type, or of a base of it, meets in the object it reads."""
    if not mine or not theirs:
        return None
    cover = {}
    for leaf in mine:
        for at in range(leaf[0], leaf[0] + leaf[1]):
            cover.setdefault(at, set()).add(leaf)
    held = (set(mine), set(theirs)) if shared else None
    for leaf in theirs:
        for at in range(leaf[0], leaf[0] + leaf[1]):
            for other in cover.get(at, ()):
                if other != leaf and not (held and other in held[1] and leaf in held[0]):
                    return other, leaf
    return None


def _window(extent, char, offset, step, size, whole):
    """(where the reading type's objects start, the bytes [lo, hi) compared) for a read of a pointer's bytes: one
    object of the reading type, all the object's bytes for a character type, an element of them, any of them where
    the element or the offset is not constant, or a copy's count; None where it compares none."""
    start = offset if offset is not None else 0
    kind = extent[0]
    if kind == "none":
        lo = start
        hi = (size if size is not None else start + whole) if char else start + step
    elif kind == "any" or offset is None:
        lo, hi, start = 0, size if size is not None else max(step, whole) * 2, 0
    elif kind == "bytes":
        lo, hi = start, start + extent[1]
    else:
        lo = start + extent[1] * step
        hi = lo + step
    hi = min(hi, lo + _WINDOW)
    return (start, lo, hi) if hi > lo else None


def _tiles(leaves, step, start, lo, hi):
    """The leaves in [lo, hi) of objects of one object's leaves, step bytes apart from start, either way."""
    out = []
    if step <= 0:
        return out
    first = (lo - start) // step
    last = (hi - start + step - 1) // step
    if (last - first) * step > 2 * _WINDOW:
        last = first + max(1, 2 * _WINDOW // step)
    for index in range(first, last):
        base = start + index * step
        for offset, length in leaves:
            if base + offset < hi and base + offset + length > lo:
                out.append((base + offset, length))
    return out


def _judge(read, shown, offset):
    """Whether a callee's read of a parameter's bytes meets the bytes a caller's argument shows at another width."""
    leaves, step, char, extent = read
    tile, theirs, size, whole = shown
    window = _window(extent, char, offset, step, size, whole)
    if window is None:
        return False
    start, lo, hi = window
    shift = extent[2] if extent[0] == "bytes" and offset is not None else 0
    mine = _tiles(leaves, step, start - shift, lo, hi)
    if tile:
        theirs = _tiles(theirs, whole, 0, lo, hi)
    else:
        theirs = [leaf for leaf in theirs if leaf[0] < hi and leaf[0] + leaf[1] > lo]
    return _conflict(mine, theirs, shared=True) is not None


def _defines(text, names):
    """[(start, end, name)] of the definitions in a file's text of the macros names lists, each over its lines."""
    found = []
    for match in _DEFINE.finditer(text):
        name = match.group(1).decode()
        if name in names:
            found.append((match.start(), match.end(), name))
    return found


_DEFINE = re.compile(rb"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)(?:[^\n]*\\\r?\n)*[^\n]*", re.M)


# The solve


class Result:
    SECTIONS = []

    def __init__(self):
        self.edits = {}
        self.counts = {}
        self.left = []
        self.functions = {}  # place: its fact
        self.findings = []  # (pattern, types, place, function's place)
        self.exempt = {}  # a macro of [puns] macros: the places its text would be a finding at


class Calls:
    """The follower's facts over every unit, joined: each byte or void pointer parameter's reads, the parameters of
    the callees it is passed on to, whether its bytes reach code the walk does not follow, and its callers. The layout
    pass's solve joins its follower's the same way."""

    def __init__(self):
        self.done = set()
        self.defined = set()
        self.reads = {}  # (callee's key, parameter's index): its reads
        self.forwards = {}  # (callee's key, parameter's index): [(the callee it passes it to, that parameter, offset)]
        self.escaped = set()  # (callee's key, parameter's index): its bytes reach code the walk does not follow
        self.callers = {}  # (callee's key, parameter's index): [whether the caller shows its object, or the parameter]
        self.effective = {}

    def add(self, fact):
        """Joins a D, R, W, A or E fact: whether it is new, as a header's facts come once from each unit."""
        if fact in self.done:
            return False
        self.done.add(fact)
        kind = fact[0]
        if kind == "D":
            self.defined.update(fact[1])
        elif kind == "R":
            for key in fact[1]:
                self.reads.setdefault((key, fact[2]), []).append(fact)
        elif kind == "W":
            _, keys, index, usr, to, offset = fact
            for key in keys:
                self.forwards.setdefault((key, index), []).append((usr, to, offset))
            self.callers.setdefault((usr, to), []).append((keys, index))
        elif kind == "A":
            self.callers.setdefault((fact[1], fact[2]), []).append(fact[3] is not None)
        elif kind == "E":
            self.escaped.update((key, fact[2]) for key in fact[1])
        return True

    def reach(self, key, depth=0, visiting=frozenset()):
        """(a parameter's reads, its own and those of the parameters it is passed on to, each with its offset;
        whether its bytes reach code the walk does not follow: a callee not defined, or one stored or returned)."""
        if depth == 0 and key in self.effective:
            return self.effective[key]
        out = [(fact, 0) for fact in self.reads.get(key, ())]
        unseen = key in self.escaped
        for usr, to, offset in self.forwards.get(key, ()):
            if usr not in self.defined or depth >= _DEPTH:
                unseen = True
                continue
            if (usr, to) in visiting or (usr, to) == key:
                continue
            found, deeper = self.reach((usr, to), depth + 1, visiting | {key})
            unseen = unseen or deeper
            for fact, extra in found:
                out.append((fact, None if offset is None or extra is None else offset + extra))
        if depth == 0:
            self.effective[key] = out, unseen
        return out, unseen

    def shown(self, keys, index, depth=0, visiting=frozenset()):
        """Whether every call of a parameter, and there is one, shows the object it passes, or passes on a
        parameter whose calls do."""
        found = [caller for key in keys for caller in self.callers.get((key, index), ())]
        if not found or depth > _DEPTH:
            return False
        for caller in found:
            if caller is True:
                continue
            if caller is False or (caller[0], caller[1]) in visiting or \
                    not self.shown(caller[0], caller[1], depth + 1, visiting | {(keys, index)}):
                return False
        return True


def solve(facts, conf):
    result = Result()
    seen = set()
    unions = {}
    calls = Calls()
    arguments = []
    own = []

    def add(pattern, types, place, function):
        key = (pattern, types, place)
        if key not in seen:
            seen.add(key)
            result.findings.append((pattern, types, place, function))

    for fact in facts:
        kind = fact[0]
        if kind == "F":
            result.functions.setdefault(fact[1], fact)
        elif kind == "P":
            add(fact[1], fact[2], fact[3], fact[4])
        elif kind == "U":
            accesses = unions.setdefault(fact[1], {})
            accesses.setdefault((fact[3], fact[4], fact[5], fact[7]), fact)
        elif kind == "X":
            result.exempt.setdefault(fact[1], set()).add(fact[2])
        elif calls.add(fact):
            if kind == "R":
                own.append(fact)
            elif kind == "A":
                arguments.append(fact)

    reach, shown, defined = calls.reach, calls.shown, calls.defined

    # A call to a function the walk saw defined is judged by how the callee reads what it passes; another, or one
    # passing a byte pointer that is no object's, is judged as the cast it holds, and the callee's reads as theirs.
    for fact in arguments:
        _, usr, index, object_, offset, written, fallback, name, place, function = fact
        if usr not in defined:
            if fallback is not None:
                add(fallback[0], fallback[1], place, function)
            continue
        found, unseen = reach((usr, index))
        if unseen and fallback is not None:
            add(fallback[0], fallback[1], place, function)
        if object_ is None:
            continue
        for read, extra in found:
            _, _, _, read_type, leaves, step, char, extent, at, pattern, _, how, _, _ = read
            total = None if offset is None or extra is None or at is None else offset + extra + at
            if _judge((leaves, step, char, extent), object_, total):
                add(pattern, f"{read_type} from {written}{how} through {name}", place, function)
    for read in own:
        fallback = read[10]
        if fallback is not None and not shown(read[1], read[2]):
            add(fallback[0], fallback[1], read[12], read[13])
    # An access's types name the union's other members whose accesses' bytes its bytes do not line up with: not their
    # paths, so another access of one leaves its key. A write of a constant whose bytes are all one is no access here.
    for key, accesses in unions.items():
        found = [access for access in accesses.values() if not access[9]]
        for access in found:
            against = sorted({other[3] for other in found
                              if other[3] != access[3] and _conflict(access[6], other[6]) is not None})
            if against:
                types = f"{access[2]}.{access[4]} {access[5]} against {', '.join(against)}"
                result.findings.append(("union", types, access[7], access[8]))
    for pattern, *_ in result.findings:
        result.counts[pattern] = result.counts.get(pattern, 0) + 1
    return result


# The check


class Finding:
    def __init__(self, pattern, types, place, function):
        self.pattern = pattern
        self.types = types
        self.place = place  # (file, line, column), the file as the port names it
        self.function = function  # its key
        self.ordinal = 0
        self.unit = ""
        self.address = ""
        self.reason = None

    @property
    def key(self):
        return (self.function, self.pattern, self.types, self.ordinal)

    @property
    def where(self):
        return f"{self.place[0]}:{self.place[1]}"


class Entry:
    def __init__(self, function, pattern, types, ordinals, reason):
        self.function = function
        self.pattern = pattern
        self.types = types
        self.ordinals = ordinals
        self.reason = reason


def read_safe(path):
    """The safe list's entries, checked: each a [[safe]] table of function, pattern, types, ordinal (one or a list)
    and a reason."""
    try:
        with open(path, "rb") as file:
            data = tomllib.load(file)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise Error(f"puns: cannot read {path}: {error}") from None
    unknown = set(data) - {"safe"}
    if unknown:
        raise Error(f"{path} has tables puns does not take: {', '.join(sorted(unknown))}")
    entries = []
    keys = set()
    for index, table in enumerate(data.get("safe", [])):
        where = f"{path}: safe entry {index + 1}"
        unknown = set(table) - {"function", "pattern", "types", "ordinal", "reason"}
        if unknown:
            raise Error(f"{where} has keys no entry takes: {', '.join(sorted(unknown))}")
        function, pattern, types = table.get("function"), table.get("pattern"), table.get("types")
        if not isinstance(function, str) or not function:
            raise Error(f"{where}: function must name the function as the finding does")
        if pattern not in PATTERNS:
            raise Error(f"{where} ({function}): pattern must be one of {', '.join(PATTERNS)}")
        if not isinstance(types, str) or not types:
            raise Error(f"{where} ({function}): types must be the finding's types")
        ordinal = table.get("ordinal", 1)
        ordinals = ordinal if isinstance(ordinal, list) else [ordinal]
        if not ordinals or not all(isinstance(item, int) and not isinstance(item, bool) and item >= 1
                                   for item in ordinals):
            raise Error(f"{where} ({function}): ordinal must be a finding's ordinal, 1 or more, or a list of them")
        reason = table.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise Error(f"{where} ({function}): a reason is required")
        for item in ordinals:
            key = (function, pattern, types, item)
            if key in keys:
                raise Error(f"{path}: {function} {pattern} {types} #{item} is listed twice")
            keys.add(key)
        entries.append(Entry(function, pattern, types, sorted(set(ordinals)), " ".join(reason.split())))
    return entries


class _Index:
    """The decompilation's function symbols by name, its splits by address, its units by source."""

    def __init__(self, decomp):
        from . import cwnames
        import bisect
        self.bisect = bisect
        self.decomp = decomp
        self.by_name = {}
        self.splits = {}
        for module in sorted(decomp.modules):
            try:
                symbols = decomp.symbols(module)
                splits = decomp.splits(module)
            except Error:
                continue
            ranges = []
            for path, sections in splits:
                for section, (start, end) in sections.items():
                    ranges.append((section, start, end, path))
            ranges.sort()
            self.splits[module] = ranges
            for (section, address), (name, attributes) in symbols.items():
                if attributes.get("type") != "function":
                    continue
                parsed = cwnames.parse(name)
                key = (tuple(parsed.qualifiers), locate._spaced(parsed.base))
                self.by_name.setdefault(key, []).append((module, section, address, parsed))
        self.units = {}
        for unit in decomp.units:
            if unit.source:
                self.units.setdefault(decomp.path(unit.source), unit.name)
        self.split_units = {}

    def split_of(self, module, section, address):
        ranges = self.splits.get(module, [])
        at = self.bisect.bisect_right(ranges, (section, address, float("inf"), "")) - 1
        if at >= 0:
            found = ranges[at]
            if found[0] == section and found[1] <= address < found[2]:
                return found[3]
        return None

    def unit_of(self, module, path):
        key = (module, path)
        if key not in self.split_units:
            from .decomp import unit_of
            try:
                self.split_units[key] = unit_of(self.decomp.units, module, path)
            except Error:
                self.split_units[key] = None
        return self.split_units[key]

    def find(self, fact, source):
        """[(module, section, address, unit name)] of the symbols a function's fact names, in source's unit when
        source is a unit's."""
        _, _, qualifiers, base, _, params, const, signature, _, _, _ = fact
        found = []
        for module, section, address, name in self.by_name.get((tuple(qualifiers), locate._spaced(base)), ()):
            if name.params is not None and params is not None and name.params != params:
                continue
            if name.params is not None and name.const != const:
                continue
            if name.signature is not None and signature is not None and name.signature != signature:
                continue
            path = self.split_of(module, section, address)
            unit = self.unit_of(module, path) if path else None
            found.append((module, section, address, unit))
        if source in self.units:
            name = self.units[source]
            mine = [item for item in found if item[3] is not None and item[3].name == name]
            if mine or found:
                found = mine
        return [(module, section, address, unit.name if unit else "") for module, section, address, unit in found]


def _shown(path, port, tree):
    """A file as the port names it: decomp/<path> for the decompilation's and the tree's, else from the port's
    root."""
    decomp, root = port.decomp.root, port.manifest.root
    if path.startswith(tree + os.sep):
        return "decomp/" + os.path.relpath(path, tree).replace(os.sep, "/"), os.path.join(decomp,
                                                                                        os.path.relpath(path, tree))
    if path.startswith(decomp + os.sep):
        return "decomp/" + port.decomp.relative(path), path
    if path.startswith(root + os.sep):
        return os.path.relpath(path, root).replace(os.sep, "/"), path
    return path, path


def finish(port, result, out):
    """Each finding of the solve with its function's key, its ordinal, its unit and its address."""
    tree = os.path.join(os.path.abspath(out), "tree")
    lock = port.lock
    overrides = {}
    for entry in lock.get("overrides", []):
        overrides.setdefault(os.path.join(port.manifest.root, entry["file"]), []).append(entry)
    index = _Index(port.decomp)
    names = {}  # function place: (key, unit, address)

    def describe(where):
        if where in names:
            return names[where]
        fact = result.functions.get(where)
        shown, original = _shown(where[0], port, tree)
        if fact is None:
            names[where] = (f"<the code at {shown}:{where[1]}>", "", "")
            return names[where]
        _, _, qualifiers, base, display, params, const, signature, static, walker, kind = fact
        key = "::".join(list(qualifiers) + [display]) + (" const" if const else "")
        if kind == "variable":
            key += " (initializer)"
        unit, address = "", ""
        entries = overrides.get(original, [])
        if entries:
            from . import cwnames
            match = [entry for entry in entries
                     if locate.matches(cwnames.parse(entry.get("symbol", "")),
                                       locate.Definition("", 0, 0, list(qualifiers), base,
                                                         params if params is not None else 0, const, False, 0,
                                                         signature))] or (entries if len(entries) == 1 else [])
            if match:
                entry = match[0]
                unit = entry.get("unit", "")
                address = f"{entry.get('module', '')} {entry.get('address', '')}".strip()
                source = entry.get("source", "")
            else:
                source = shown
        else:
            source = port.decomp.relative(original) if original.startswith(port.decomp.root + os.sep) else shown
        if static:
            key += f" [{source}]"
        if not address and kind == "function":
            found = index.find(fact, original)
            if len(found) == 1:
                module, section, at, unit = found[0]
                address = f"{module} {format_address(section, at)}"
            elif found:
                module, section, at, unit = found[0]
                address = f"{module} {format_address(section, at)} and {len(found) - 1} more"
            else:
                address = "no symbol"
        if not unit:
            unit = index.units.get(original) or index.units.get(walker, "")
        if not unit and original.startswith(port.manifest.root + os.sep):
            unit = "port"
        names[where] = (key, unit, address or "-")
        return names[where]

    findings = []
    for pattern, types, place, function in result.findings:
        key, unit, address = describe(function)
        shown, _ = _shown(place[0], port, tree)
        item = Finding(pattern, types, (shown, place[1], place[2]), key)
        item.unit, item.address = unit, address
        findings.append(item)
    findings.sort(key=lambda item: (item.function, item.pattern, item.types, item.place))
    counts = {}
    for item in findings:
        group = (item.function, item.pattern, item.types)
        counts[group] = counts.get(group, 0) + 1
        item.ordinal = counts[group]
    findings.sort(key=lambda item: (PATTERNS.index(item.pattern), item.place, item.function))
    return findings


def compare(findings, entries):
    """(the findings no entry lists, the entries' ordinals no finding matches), each finding listed given its
    reason."""
    listed = {}
    for entry in entries:
        for ordinal in entry.ordinals:
            listed[(entry.function, entry.pattern, entry.types, ordinal)] = entry
    seen = set()
    new = []
    for item in findings:
        entry = listed.get(item.key)
        if entry is None:
            new.append(item)
        else:
            item.reason = entry.reason
            seen.add(item.key)
    stale = [(entry, ordinal) for entry in entries for ordinal in entry.ordinals
             if (entry.function, entry.pattern, entry.types, ordinal) not in seen]
    return new, stale


def entry_text(item):
    ordinal = f"ordinal = {item.ordinal}, " if item.ordinal != 1 else ""
    return (f"function = {json.dumps(item.function)}, pattern = \"{item.pattern}\", types = {json.dumps(item.types)}, "
            f"{ordinal}reason = \"...\"")


def report_text(report, findings, stale, safe, exempt=None):
    out = [f"# sl_port.py puns: the byte-order puns in the code the build compiles, each fixed or listed in {safe}.",
           "", f"units: {report.units}, parsed this time: {report.parsed}"]
    if exempt:
        out.append("exempt, by [puns] macros: " + ", ".join(f"{name} {len(places)}"
                                                           for name, places in sorted(exempt.items())))
    if report.errors:
        out.append(f"units libclang parsed with errors: {len(report.errors)}")
        out += [f"  {error}" for error in report.errors]
    for pattern in PATTERNS:
        mine = [item for item in findings if item.pattern == pattern]
        listed = sum(1 for item in mine if item.reason is not None)
        out += ["", f"{pattern}: {len(mine)}, listed safe {listed}, new {len(mine) - listed}"]
        for item in mine:
            state = f"safe: {item.reason}" if item.reason is not None else "NEW"
            out.append(f"  {item.unit} {item.where} {item.function} @ {item.address}: {item.types} #{item.ordinal}: "
                       f"{state}")
    out += ["", f"stale entries: {len(stale)}"]
    out += [f"  {entry.function} {entry.pattern} {entry.types} #{ordinal}" for entry, ordinal in stale]
    return "\n".join(out) + "\n"


def check(port, out, commands, safe, jobs=None):
    """(report, findings, new, stale, the report's path): every pun of the code the build compiles, against the
    safe list."""
    from . import rewrite
    entries = read_safe(safe)
    manifest = port.manifest
    conf = config({"copies": manifest.puns_copies, "host_order": manifest.puns_host_order,
                   "macros": manifest.puns_macros})
    units = [os.path.join(manifest.root, folder) for folder in
             (UNITS if manifest.puns_units is None else manifest.puns_units)]
    report = rewrite.run(port, out, [NAME], commands, jobs, check=True, cache_name="puns.sqlite",
                         configs={NAME: conf}, port_units=units)
    result = report.results[NAME]
    findings = finish(port, result, out)
    new, stale = compare(findings, entries)
    work = os.path.join(os.path.abspath(out), "rewrite")
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, "puns.txt")
    shown = os.path.relpath(safe, manifest.root) if os.path.abspath(safe).startswith(manifest.root + os.sep) else safe
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write(report_text(report, findings, stale, shown, result.exempt))
    return report, findings, new, stale, path
