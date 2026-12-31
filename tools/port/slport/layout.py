# SPDX-License-Identifier: GPL-3.0-or-later
"""The layout rewrite pass: where the decompilation reads a structure at a raw offset, `(u8 *)p + 0x34`, it names
the field the console's layout puts there, `(u8 *)p + __builtin_offsetof(T, m_field)`, so the host's compiler places
it wherever the host's layout does. A host's layout differs from the console's when its pointers are wider and, on
any host, wherever the console's compiler put a class's vtable pointer elsewhere: CodeWarrior puts it among the
members of the first class in a hierarchy that declares a virtual function, where that class declares its first one,
where the Itanium and Microsoft ABIs put it first. The console's layout is modeled here, from the declarations, by
CodeWarrior's rules for the GameCube and Wii. A size in the console's bytes of a whole number of records, given to an
allocator, becomes sizeof; one given to any other function is listed, and so is an array of them given to an
allocator of more than one argument. A scalar read at a record's start through a cast of its pointer, `*(u16 *)p`,
where the console has a field of that size and kind and the host, which puts any vtable pointer first, places it
elsewhere, becomes `*(u16 *)((char *)(p) + __builtin_offsetof(T, m_flags))`.

A count of bytes given to a function that takes one, the C library's `memcpy`, `memmove`, `memset`, `memcmp`, `bcopy`
and `bzero` and each one `[rewrite.layout] byte_counts` names, `copy_bytes(p, p, n)`, is judged by what the call's
pointers show of the bytes they point at, casts stripped. Where one shows objects the host sizes otherwise than the
console, a pointer or a record that holds one, the count must be of whole objects, and each of its terms the console's
size of one divides is named by sizeof: `memset(table, 0, 0x1000)` over 1024 pointers becomes
`memset(table, 0, (1024 * sizeof(void *)))`, and `(n - lo) * 4`, `4 * n` and `n << 2` become `(n - lo) * sizeof(void *)`
and the like, a record's count `sizeof(T)`. A count is the sum of its terms, through a condition's two values, a local
variable the function sets once and reads at such calls alone, and the function's own parameter where `byte_counts`
names the function, whose callers' counts are then the ones judged. A constant count that covers a run of a record's
members, from the address of one and past it or from the record's start and short of it, is named by where the run
ends, `__builtin_offsetof(T, m_next) - __builtin_offsetof(T, m_first)` or to `sizeof(T)`, where the host puts the same
members in the run. A count built on sizeof stays, and so does one over bytes of no type and over objects both size
alike. Any other, a count the console's size does not divide, one a macro spells, a copy between objects the host sizes
apart, one the host would make longer than the variable a pointer is the address of, and one in the port's own text,
is a fault rewrite --faults fails on, until the decompilation spells it by sizeof or `[rewrite.layout] bytes` names it,
`<file> <function> <call>: <count>`, where a review found it counts bytes; an entry that names no such call is a fault
too. A function that hands its own parameters to one of these as the pointer and the count, and that `byte_counts`
does not name, is listed for the port to name.

A pool of the game's that counts the console's bytes, its allocator one `[rewrite.layout] pools` names,
`THeap::heap_alloc(n)`, or a function that gives its own integer parameter to one as the size, as a class's operator
new over it does, is told the console's size of each record allocated from it that the host sizes otherwise: a
new-expression of a class whose operator new, its own or a base's, is a pool's, and a call of one given sizeof of the
record as the size, become `(sl_mem_console_size_next(sizeof(T), 0x2c), new T(...))`, and their file includes
sonar/mem.h. The allocator reads it by sl_mem_console_size, so the pool fills where the console's filled. One in an
override's text is said in the copy of it the tree holds. One a macro's body spells is said there, read from the
body's text, by `sizeof` of the type as the body spells it, a parameter's name too: once for all the macro's uses where
each allocates a record of one console size, and listed where they differ. One in the port's other text is listed.
Every allocation from a pool is counted, of a record both size alike, of one the host sizes otherwise and of a size
that is not one record's, which is listed: an array's by a class's operator new[] over the pool, and a call of one
given any other integer as the size.

Every definition of static storage whose type is an aggregate, an array or a record, of at least
`aggregate_alignment` bytes on the host as the decompilation declares it, before host64 widens it, and aligned below
that, is aligned to it, as GCC aligns such data on x86-64 and Clang does not: the console's linker placed the game's
buffers at 32 bytes, and its code may hand them to what needs that, as a disc read's DMA does. A variable aligned by an
attribute of its own keeps it, as GCC keeps it. The attribute goes just past the variable's declarator, where it
aligns that variable alone; a declaration spelled by a macro is listed.

Each cast in a function's body of a variable's address, or of an array that decays to it, to a pointer to a type
larger than the variable is listed: on the host it reads past the variable, where the console's linker had placed its
neighbors. One `in_bounds` names, which a review found stays in the variable, is listed apart; the others, and an
entry that names no cast, are the faults rewrite --faults fails on.

An object read as another type than it is declared as is checked against both layouts: the console's code agreed on
where each scalar it read lay, as the console laid both types out, and the host's places a pointer in 8 bytes,
aligned, and any vtable pointer first. Each object of static storage, and each object a call passes by a byte or
`void *` pointer, is followed as the puns check follows it, by its _Follow over puns.Walk: through casts, byte and
void pointers and calls by USR across units, up to puns' depth, and into a method called on it through a cast to an
unrelated class, `((TLobby *)&header)->bswap_vec3()`, where the method's reads of its own members and its casts of
`this` are the object's. Each type it is reached as is compared with its own at the bytes the code reads, the fields
no code names left out: a pair whose scalars meet on the console and not on the host is a finding, keyed
`<file> <function> <what>`. A cast of a pointer with no object behind it is compared only where a scalar meets one
datum of the same kind on the console, and not within one class hierarchy, where the pointer's type says only that its
object is of the base they share. So is a pointer member typed as one record whose object the
code stores as another and reads through the first, `model->chunk_model->r` where `chunk_model` holds a GinjaModel,
at a field a host pointer moves; byte storage, `u8 work[0x40]`, cast to a record whose host layout, to the bytes the
code reads, outgrows it; and a step past a record by its console size, `p += 0x14`, given to code that reads it as
that record. A union's member read as another of its members, and a method called through a cast to its object's
own hierarchy, are no finding. The fixes are mechanical where they are sound: a variable of static storage that every
read takes as one other type of its size is declared as that type, its initializer's values placed where the console
had them, an array of words as as many of the type as it holds, each word's bits read as the field they fill; a read
through a pointer member that `[rewrite.layout] data` says holds another type is spelled as that type's member at the
bytes the console read; a step becomes sizeof. Each other finding is a fault until an override replaces its function
or `[rewrite.layout] punned` names it, with the reason a review found it safe. This is the layout pass's, not puns',
since the comparison is of the layouts this pass models, and the fixes are edits of the build's tree; puns judges
byte order and edits nothing.

An offset inside a scalar field, at the vtable pointer, in padding or beyond the record stays as it is and is
listed: no name says on the host what it says on the console, so the decompilation's text is what to fix.

A function a source file defines inline whose first declaration, a class's or a header's, is not inline has the
`inline` removed: CodeWarrior gave it a weak copy other units link, and the class's vtable with it where it is the
key function, and the host's C++ ABI does neither. One defined inline in more than one file is listed and left.

The walk records facts by the original files' offsets: each structure a site reads, its bases, its fields and
where it declares its first virtual function, and each site. The solve lays each structure out as the console does
and finds, for each site, the field at its offset.
"""

import decimal
import os
import re
import struct

from . import puns
from .decomp import Error

NAME = "layout"
VERSION = 9
# compare()'s reason for a read at a count of bytes into an object whose member there the host places elsewhere.
_MOVED = "at an offset the host's layout moves"
# allocators: the port's own, beside C++'s and CodeWarrior's runtime ones: a size one is given in the console's bytes of
# the whole record its result is cast to a pointer to is that record's size. aggregate_alignment: the size in the host's
# bytes from which an aggregate of static storage is aligned to it, as GCC aligns them; 0 turns the rule off.
# in_bounds: the casts of a variable's address to a larger type that a review found stay in the variable's bytes, each
# '<file> <function> <variable>', the file from the decompilation's root.
# byte_counts: the port's own functions that take a count of bytes, beside the C library's: each '<function>(<role>,
# ...)', a role for each argument: p a pointer to the bytes, n their count, - any other. bytes: the counts a review
# found count the console's bytes and not the objects', each '<file> <function> <callee>: <the count's text>'.
# pools: the functions that allocate from one of the game's pools and count the console's bytes, each
# '<function>(<role>, ...)', a role for each argument: n the size, - any other.
DEFAULTS = {"allocators": [], "aggregate_alignment": 32, "in_bounds": [], "punned": [], "data": [],
            "byte_counts": [], "bytes": [], "pools": []}
# The keys only the solve reads, which a parse's facts do not depend on.
SOLVE_KEYS = ("in_bounds", "punned", "data", "bytes", "pools")
# The pass's edits are made at every build, so the tree a check reads has them: --check does not take it.
CHECKS = False
_ALLOCATORS = ("operator new", "operator new[]", "__construct_new_array", "malloc", "calloc", "realloc")
# The C library's functions that take a count of bytes, by their arguments' roles.
_BYTE_COUNTS = {"memcpy": "ppn", "memmove": "ppn", "memset": "p-n", "memcmp": "ppn", "bcopy": "ppn", "bzero": "pn"}
_BYTE_COUNT = re.compile(r"\s*((?:[A-Za-z_]\w*::)*[A-Za-z_]\w*)\s*\(\s*([pn-](?:\s*,\s*[pn-])*)\s*\)\s*")
_POOL = re.compile(r"\s*((?:[A-Za-z_]\w*::)*[A-Za-z_]\w*)\s*\(\s*([n-](?:\s*,\s*[n-])*)\s*\)\s*")
# The header that declares sl_mem_console_size_next, which a file the pass says a pool's size in includes.
_POOL_HEADER = "sonar/mem.h"
_SIZEOF = re.compile(rb"\b(sizeof|offsetof|__builtin_offsetof)\b")
_WORD = re.compile(rb"[A-Za-z_]\w*\Z")
_OPENS = (b"(", b"[", b"{")
_CLOSES = (b")", b"]", b"}")
CHECKED = ()
CHECK_FLAGS = []
SOURCES = ("puns.py", "locate.py")

_INT = re.compile(rb"\s*(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)[uUlL]*\s*")
_TOKEN = re.compile(rb"(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)[uUlL]*\b")
# The tokens that end a variable's declarator: its initializer's, an attribute's or an asm label's.
_DECLARATOR_ENDS = ("=", "{", ",", ";", "__attribute__", "asm", "__asm", "__asm__")
_ALIGNED = re.compile(rb"aligned\s*\(\s*(0[xX][0-9a-fA-F]+|[0-9]+)\s*\)")
_INCLUDE = re.compile(rb'#\s*include\s*[<"]([^>"\n]+)[>"]')


def config(table):
    out = dict(DEFAULTS)
    out.update(table or {})
    for entry in out["in_bounds"]:
        if len(entry.split()) != 3:
            raise Error(f"port.toml: rewrite.layout.in_bounds entry {entry!r} is not '<file> <function> <variable>'")
    for entry in out["punned"]:
        if len(entry.split(None, 2)) != 3:
            raise Error(f"port.toml: rewrite.layout.punned entry {entry!r} is not '<file> <function> <what>'")
    for entry in out["data"]:
        if _data_entry(entry) is None:
            raise Error(f"port.toml: rewrite.layout.data entry {entry!r} is not '<file> <function> <what> as <type>'")
    for entry in out["byte_counts"]:
        if _byte_count(entry) is None:
            raise Error(f"port.toml: rewrite.layout.byte_counts entry {entry!r} is not '<function>(<p, n or -> for "
                        "each argument)' with one n and a p")
    for entry in out["bytes"]:
        if len(entry.split(None, 2)) != 3:
            raise Error(f"port.toml: rewrite.layout.bytes entry {entry!r} is not '<file> <function> <call>: <count>'")
    for entry in out["pools"]:
        if _pool(entry) is None:
            raise Error(f"port.toml: rewrite.layout.pools entry {entry!r} is not '<function>(<n or - for each "
                        "argument>)' with one n")
    return out


def _pool(entry):
    """(function, the index of its size argument) of a [rewrite.layout] pools entry, 'THeap::heap_alloc(n)', or
    None."""
    match = _POOL.fullmatch(entry)
    if match is None:
        return None
    roles = "".join(match.group(2).replace(",", " ").split())
    return (match.group(1), roles.index("n")) if roles.count("n") == 1 else None


def _byte_count(entry):
    """(function, its arguments' roles) of a [rewrite.layout] byte_counts entry, 'copy_bytes(p, p, n)', or None."""
    match = _BYTE_COUNT.fullmatch(entry)
    if match is None:
        return None
    roles = "".join(match.group(2).replace(",", " ").split())
    if roles.count("n") != 1 or "p" not in roles:
        return None
    return match.group(1), roles


def _byte_counts(conf):
    """Each function that takes a count of bytes, the C library's and [rewrite.layout] byte_counts': its roles."""
    out = dict(_BYTE_COUNTS)
    out.update(_byte_count(entry) for entry in conf["byte_counts"])
    return out


def _usr(key):
    """The USR of a record's key, "{usr}@{original}:{offset}": a USR holds '@'s of its own."""
    return key.rsplit("@", 1)[0]


def _keep_record(records, fact):
    """Keeps a REC fact in records by its key: the first unit's, named as a C++ unit spells it where any unit does.
    A C unit spells a tag with its keyword ("struct NJS_CNK_MODEL"), a C++ unit without, so the name a report and
    port.toml's entries use must not depend on which unit's facts come first."""
    found = records.get(fact[1])
    if found is None:
        records[fact[1]] = fact
    elif _tagged(found[2]) and fact[2] and not _tagged(fact[2]):
        records[fact[1]] = found[:2] + (fact[2],) + found[3:]


def _tagged(name):
    return name.startswith(("struct ", "union ", "enum ", "class "))


def _data_entry(entry):
    """((file, function, what), type) of a [rewrite.layout] data entry, or None."""
    parts = entry.rsplit(" as ", 1)
    if len(parts) != 2 or not re.fullmatch(r"[A-Za-z_]\w*(::[A-Za-z_]\w*)*", parts[1].strip()):
        return None
    key = parts[0].split(None, 2)
    return (tuple(key), parts[1].strip()) if len(key) == 3 else None


# The text where an expression is spelled, which libclang's tokens do not show where a macro spells it: its extent
# ends where the macro's use ends.


def _directive(data, at):
    """Whether the logical line that holds at, over its backslashed newlines, is a preprocessing directive's."""
    begin = data.rfind(b"\n", 0, at) + 1
    while begin > 0:
        j = begin - 2
        if j >= 0 and data[j] == 0x0D:
            j -= 1
        if j < 0 or data[j] != 0x5C:
            break
        begin = data.rfind(b"\n", 0, j) + 1
    return data[begin:at].lstrip().startswith(b"#")


def _tokens(data, at):
    """The tokens of C text from at, each (start, stop), over whitespace, comments and backslashed newlines; in a
    directive, to its logical line's end."""
    directive = _directive(data, at)
    i, n = at, len(data)
    while i < n:
        c = data[i]
        if c == 0x5C and data[i + 1:i + 2] in (b"\n", b"\r"):
            j = data.find(b"\n", i)
            i = n if j < 0 else j + 1
        elif c == 0x0A:
            if directive:
                return
            i += 1
        elif c in b" \t\r\f\v":
            i += 1
        elif data.startswith(b"//", i):
            j = data.find(b"\n", i)
            i = n if j < 0 else j
        elif data.startswith(b"/*", i):
            j = data.find(b"*/", i + 2)
            if j < 0:
                return
            i = j + 2
        elif c in b"\"'":
            j = i + 1
            while j < n and data[j] != c and data[j] != 0x0A:
                j += 2 if data[j] == 0x5C else 1
            yield i, min(j + 1, n)
            i = j + 1
        elif c == 0x5F or chr(c).isalnum():
            j = i + 1
            while j < n and (data[j] == 0x5F or chr(data[j]).isalnum()):
                j += 1
            yield i, j
            i = j
        elif data[i:i + 2] in (b"::", b"->", b"##"):
            yield i, i + 2
            i += 2
        else:
            yield i, i + 1
            i += 1


def _group_end(data, tokens):
    """The stop of the group of brackets whose opening bracket tokens has just given, or None."""
    depth = 1
    for start, stop in tokens:
        text = data[start:stop]
        if text in _OPENS:
            depth += 1
        elif text in _CLOSES:
            depth -= 1
            if depth == 0:
                return stop
    return None


def _spelled_new(data, at):
    """(the type's start and stop, the end, the token after the type) of the new-expression whose `new` is spelled at
    at: the type's names over `::`, `##` and template arguments, and the end past its initializer's brackets where it
    has them; the type's start None where `(` follows `new`, a placement's; None where at is not `new`."""
    tokens = _tokens(data, at)
    first = next(tokens, None)
    if first is None or data[first[0]:first[1]] != b"new":
        return None
    start = stop = None
    angle = 0
    for token in tokens:
        text = data[token[0]:token[1]]
        if angle == 0 and not (text in (b"<", b"::", b"##") or _WORD.match(text)):
            if start is None:
                return (None, None, None, text) if text == b"(" else None
            if text in (b"(", b"{"):
                end = _group_end(data, tokens)
                return (start, stop, end, text) if end is not None else None
            return start, stop, stop, text
        if text == b"<":
            angle += 1
        elif text == b">" and angle:
            angle -= 1
        if start is None:
            start = token[0]
        stop = token[1]
    return (start, stop, stop, b"") if start is not None and angle == 0 else None


def _spelled_call(data, at):
    """The end of the call spelled at at, past its arguments' brackets, where its callee is spelled as names over
    `::`, `->`, `.` and `##`; else None."""
    tokens = _tokens(data, at)
    named = False
    for start, stop in tokens:
        text = data[start:stop]
        if text == b"(" and named:
            return _group_end(data, tokens)
        if not (_WORD.match(text) or text in (b"::", b"->", b".", b"##")):
            return None
        named = True
    return None


def _spelled_sizeof(data, at):
    """(start, stop) of the operand of the `sizeof(T)` spelled at at, or None."""
    tokens = _tokens(data, at)
    head = [data[start:stop] for start, stop in (next(tokens, (0, 0)), next(tokens, (0, 0)))]
    if head != [b"sizeof", b"("]:
        return None
    begin = stop = None
    depth = 1
    for token in tokens:
        text = data[token[0]:token[1]]
        if text in _OPENS:
            depth += 1
        elif text in _CLOSES:
            depth -= 1
            if depth == 0:
                return (begin, stop) if begin is not None else None
        if begin is None:
            begin = token[0]
        stop = token[1]
    return None


class Walk:
    """The facts of the raw offsets a parse holds, into ctx's buckets by each declaration's file."""

    def __init__(self, ctx):
        self.ctx = ctx
        ci = ctx.ci
        self.ci = ci
        K = ci.CursorKind
        T = ci.TypeKind
        self.K = K
        self.T = T
        self.bytes = {T.CHAR_S, T.CHAR_U, T.SCHAR, T.UCHAR, T.VOID}
        self.ints = {T.INT, T.UINT, T.LONG, T.ULONG, T.SHORT, T.USHORT, T.SCHAR, T.UCHAR, T.CHAR_S, T.CHAR_U,
                     T.LONGLONG, T.ULONGLONG, T.BOOL, T.CHAR16, T.CHAR32, T.INT128, T.UINT128}
        self.floats = {t for t in (T.FLOAT, T.DOUBLE, T.LONGDOUBLE, T.HALF, getattr(T, "FLOAT16", None)) if t is not None}
        self.pointers = {T.POINTER, T.LVALUEREFERENCE, T.RVALUEREFERENCE, T.BLOCKPOINTER, T.NULLPTR,
                         T.OBJCOBJECTPOINTER}
        self.functions = {K.FUNCTION_DECL, K.CXX_METHOD, K.CONSTRUCTOR, K.DESTRUCTOR, K.CONVERSION_FUNCTION,
                          K.FUNCTION_TEMPLATE}
        self.records = {K.STRUCT_DECL, K.CLASS_DECL, K.UNION_DECL}
        self.templates = {K.CLASS_TEMPLATE, K.CLASS_TEMPLATE_PARTIAL_SPECIALIZATION}
        self.casts = {K.CSTYLE_CAST_EXPR, K.CXX_STATIC_CAST_EXPR, K.CXX_REINTERPRET_CAST_EXPR,
                      K.CXX_FUNCTIONAL_CAST_EXPR, K.CXX_CONST_CAST_EXPR}
        self.add_op = ci.BinaryOperator.Add
        self.cxx = ctx.language == "c++"
        self.storage = ci.StorageClass
        self.rule = ctx.config["aggregate_alignment"]
        self.attribute = f"__attribute__((aligned({self.rule})))".encode()
        self.null = ctx.lib.clang_getNullCursor()
        self.facts = None
        self.tmpl = False
        self.function = None  # the function whose body the walk is in
        self.emitted = {}
        self.steps = {}  # a local pointer's hash: the record the function last read where it points
        self.follow = _Follow(self)
        self.byte_counts = _byte_counts(ctx.config)
        self.sets = None  # (the function's hash, each of its local variables' sets, changes and reads)

    # places

    def at(self, location):
        ctx = self.ctx
        file, offset = ctx.file_location(location)
        if file is None:
            return None, 0, False
        spelled = ctx.spelling_location(location) == (file, offset)
        return ctx.name(file), offset, spelled

    def span(self, cursor, overrides=False):
        """(original, begin, end, text) of a cursor's text where it is spelled in one file and maps to the
        original, or with overrides to an override's text, which the pass edits in a copy the tree holds; else a
        reason."""
        a_file, a, a_ok = self.at(cursor.extent.start)
        b_file, b, b_ok = self.at(cursor.extent.end)
        if a_file is None or a_file != b_file or not (a_ok and b_ok) or b <= a:
            return "in a macro"
        found = self.place(a_file, a, b, overrides)
        return found if isinstance(found, str) else found + (self.ctx.data(a_file)[a:b],)

    def place(self, path, begin, end, overrides=False):
        """(original, begin, end) of the text from begin to end of a file the parse read, where it maps to the
        decompilation's text, or with overrides to an override's; else a reason."""
        first = self.ctx.origin(path, begin)
        last = self.ctx.origin(path, end)
        if first is None or last is None:
            return "in an override's text"
        if first[0] != "decomp" and not (overrides and self.ctx.override(first[1])):
            return "in the port's text"
        return first[1], first[2], last[2]

    def spelled(self, cursor):
        """(path, its text, offset) of where a cursor's start is spelled, in a macro's body or its use's argument
        where a macro spells it; None where no file holds it."""
        file, offset = self.ctx.spelling_location(cursor.extent.start)
        if file is None:
            return None
        path = self.ctx.name(file)
        return path, self.ctx.data(path), offset

    def site(self, cursor):
        file, offset, _ = self.at(cursor.extent.start)
        if file is None:
            return None
        found = self.ctx.origin(file, offset)
        if found is None:
            return None
        return found[1], found[2]

    # types

    def inner(self, e):
        """e under its parentheses and implicit conversions."""
        K = self.K
        for _ in range(64):
            if e.kind in (K.PAREN_EXPR, K.UNEXPOSED_EXPR):
                children = list(e.get_children())
                if len(children) != 1:
                    return e
                e = children[0]
            else:
                return e
        return e

    def operand(self, cast):
        """A cast's operand: its last expression child."""
        found = None
        for child in cast.get_children():
            if child.kind.is_expression():
                found = child
        return found

    def literal(self, e):
        """(value, cursor) of an integer literal under parentheses, or None."""
        e = self.inner(e)
        if e.kind != self.K.INTEGER_LITERAL:
            return None
        span = self.span(e)
        if isinstance(span, str):
            # Spelled in a macro: its value where the macro spells it, for the report.
            file, offset = self.ctx.spelling_location(e.extent.start)
            data = self.ctx.data(self.ctx.name(file)) if file is not None else None
            match = _TOKEN.match(data, offset) if data else None
            return (int(match.group(1).decode(), 0), e) if match else None
        match = _INT.fullmatch(span[3])
        if match is None:
            return None
        return int(match.group(1).decode(), 0), e

    def record_of(self, t):
        """The canonical record type a pointer type points at, or None."""
        t = t.get_canonical()
        if t.kind != self.T.POINTER:
            return None
        p = t.get_pointee().get_canonical()
        if p.kind != self.T.RECORD:
            return None
        return p

    def definition(self, rt):
        """A record type's definition, or its declaration where it has none: libclang gives a type's first
        declaration, which may be a forward one."""
        decl = rt.get_declaration()
        found = decl.get_definition()
        return found if found is not None else decl

    def key(self, rt):
        """A record's key: its USR and the place of its definition, since two units' C structures may share a tag."""
        decl = self.definition(rt)
        usr = decl.get_usr()
        if not usr:
            return None
        place = self.site(decl)
        return f"{usr}@{place[0]}:{place[1]}" if place else usr

    def spelling(self, rt, written=None):
        """How a record's type is spelled in offsetof, or '' where it has no name."""
        decl = self.definition(rt)
        if decl.is_anonymous() or not decl.spelling:
            if written is not None:
                w = written.get_pointee() if written.kind == self.T.POINTER else written
                if w.kind in (self.T.TYPEDEF, self.T.ELABORATED) and "(" not in w.spelling:
                    text = w.spelling.replace("const ", "").replace("volatile ", "").strip()
                    return text
            return ""
        text = decl.type.get_canonical().spelling
        if "(unnamed" in text or "(anonymous" in text or "(lambda" in text:
            return ""
        return text

    def describe(self, t, depth=0):
        """The console's description of a type: ('s', size, align, host size, spelling) of a value, ('p', size,
        align, host size, spelling) of a pointer, ('a', element, count), ('r', key) or ('u', why)."""
        T = self.T
        t = t.get_canonical()
        k = t.kind
        if depth > 32:
            return ("u", "nested too deep")
        host = t.get_size()
        if k in self.pointers:
            return ("p", 4, 4, host, t.spelling)
        if k == T.MEMBERPOINTER:
            pointee = t.get_pointee().get_canonical()
            return ("p", 12, 4, host, t.spelling) if pointee.kind in (T.FUNCTIONPROTO, T.FUNCTIONNOPROTO) else \
                ("p", 4, 4, host, t.spelling)
        if k in (T.LONG, T.ULONG):
            return ("s", 4, 4, host, t.spelling)
        if k == T.LONGDOUBLE:
            return ("s", 8, 8, host, t.spelling)
        if k == T.ENUM:
            size = t.get_size()
            return ("s", size, size, host, t.spelling) if size in (1, 2, 4, 8) else ("u", "an enumeration")
        if k in self.ints or k in self.floats:
            size = t.get_size()
            if size <= 0:
                return ("u", t.spelling)
            return ("s", size, min(size, 8), host, t.spelling)
        if k == T.WCHAR:
            return ("u", "wchar_t")
        if k == T.CONSTANTARRAY:
            element = self.describe(t.element_type, depth + 1)
            return ("a", element, t.element_count)
        if k == T.RECORD:
            key = self.emit(t, depth + 1)
            return ("r", key) if key else ("u", t.spelling)
        return ("u", t.spelling or str(k))

    def emit(self, rt, depth=0):
        """A record's fact, once a walk, and the records it holds: ('REC', key, spelling, union, bases, virtual,
        packed, align, fields, complete, before, host); a base is (key, virtual), a field (name, description, bit
        width, align), and host the host's layout: (size, each base's offset in bits, each field's, pointer size)."""
        key = self.key(rt)
        if key is None:
            return None
        if key in self.emitted:
            return key
        self.emitted[key] = True
        K = self.K
        decl = self.definition(rt)
        complete = rt.get_size() >= 0
        union = decl.kind == K.UNION_DECL
        bases = []
        host_bases = []
        virtual = False
        packed = False
        align = 0
        first_virtual = None
        if complete:
            for child in decl.get_children():
                k = child.kind
                if k == K.CXX_BASE_SPECIFIER:
                    bt = child.type.get_canonical()
                    bkey = self.emit(bt, depth + 1) if bt.kind == self.T.RECORD else None
                    is_virt = self.ctx.is_virtual_base(child)
                    bases.append((bkey, is_virt))
                    host_bases.append(-1 if is_virt else self.ctx.base_offsetof(child, decl))
                elif k in (K.CXX_METHOD, K.DESTRUCTOR) and child.is_virtual_method():
                    if not virtual:
                        first_virtual = self.ctx.file_location(child.extent.start)
                    virtual = True
                elif k == K.PACKED_ATTR:
                    packed = True
                elif k == K.ALIGNED_ATTR:
                    align = max(align, self.aligned(child))
        fields = []
        host_fields = []
        before = 0  # the fields declared before the first virtual function, where the console puts the vtable pointer
        if complete:
            for field in rt.get_fields():
                if first_virtual is not None and self.ctx.file_location(field.extent.start) < first_virtual:
                    before += 1
                width = field.get_bitfield_width() if field.is_bitfield() else -1
                falign = 0
                for child in field.get_children():
                    if child.kind == K.ALIGNED_ATTR:
                        falign = max(falign, self.aligned(child))
                    elif child.kind == K.PACKED_ATTR:
                        falign = -1
                name = field.spelling
                if not name or "(" in name:
                    name = ""
                fields.append((name, self.describe(field.type, depth + 1), width, falign))
                host_fields.append(field.get_field_offsetof())
        host = (rt.get_size(), tuple(host_bases), tuple(host_fields), self.ctx.pointer_width // 8)
        self.facts.append(("REC", key, self.spelling(rt), union, tuple(bases), virtual, packed, align,
                           tuple(fields), complete, before, host))
        return key

    def aligned(self, attr):
        span = self.span(attr)
        text = span[3] if not isinstance(span, str) else b""
        if not text:
            file, a, _ = self.at(attr.extent.start)
            _, b, _ = self.at(attr.extent.end)
            if file is not None and b > a:
                text = self.ctx.data(file)[max(0, a - 64):b + 64]
        match = _ALIGNED.search(text) or re.search(rb"\(\s*(0[xX][0-9a-fA-F]+|[0-9]+)\s*\)", text)
        return int(match.group(1).decode(), 0) if match else 0

    # sites

    def raw_base(self, e):
        """(record type, written pointer type) when e is a cast of a pointer to a record into a byte pointer, or an
        integer; with the kind of cast: 'bytes', 'int' or ''."""
        e = self.inner(e)
        if e.kind not in self.casts:
            return None
        operand = self.operand(e)
        if operand is None:
            return None
        rt = self.record_of(operand.type)
        if rt is None:
            return None
        t = e.type.get_canonical()
        if t.kind == self.T.POINTER and t.get_pointee().get_canonical().kind in self.bytes:
            return rt, operand.type, "bytes"
        if t.kind in self.ints and t.get_size() >= 4:
            return rt, operand.type, "int"
        return None

    def ported(self, e):
        """Whether e is in an override's text or the port's."""
        file, offset, _ = self.at(e.extent.start)
        found = self.ctx.origin(file, offset) if file is not None else None
        return found is None or found[0] != "decomp"

    def untyped_base(self, e):
        """Whether e is a cast of a `void *` into a byte pointer, whose record no type says."""
        e = self.inner(e)
        if e.kind not in self.casts:
            return False
        operand = self.operand(e)
        if operand is None:
            return False
        to, of = e.type.get_canonical(), operand.type.get_canonical()
        return (to.kind == self.T.POINTER and to.get_pointee().get_canonical().kind in self.bytes and
                of.kind == self.T.POINTER and of.get_pointee().get_canonical().kind == self.T.VOID)

    def binary(self, e):
        children = list(e.get_children())
        if len(children) != 2:
            return
        try:
            op = e.binary_operator
        except Exception:
            return
        if op != self.add_op:
            return
        for base_side, lit_side in ((0, 1), (1, 0)):
            found = self.raw_base(children[base_side])
            lit = self.literal(children[lit_side])
            if found is None and lit is not None and self.untyped_base(children[base_side]):
                where = self.site(e)
                # The port's own text reads as its author writes it for the host.
                if where is not None and not self.tmpl and not self.ported(e):
                    self.facts.append(("UNTYPED", where[0], where[1], lit[0]))
                return
            if found is None or lit is None:
                continue
            rt, written, form = found
            if rt.get_size() < 0:
                self.add_site(e, lit, None, rt.spelling, "an incomplete record")
                return
            key = self.emit(rt)
            self.add_site(e, lit, key, self.spelling(rt, written), form)
            return

    def subscript(self, e):
        children = list(e.get_children())
        if len(children) != 2:
            return
        base = self.inner(children[0])
        lit = self.literal(children[1])
        if lit is None or base.kind not in self.casts:
            return
        operand = self.operand(base)
        if operand is None:
            return
        rt = self.record_of(operand.type)
        t = base.type.get_canonical()
        if rt is None or t.kind != self.T.POINTER:
            return
        element = t.get_pointee().get_canonical()
        size = element.get_size()
        if size <= 0 or element.kind not in self.ints | self.floats | self.pointers | {self.T.ENUM}:
            return
        if element.kind in self.pointers:
            return self.add_site(e, lit, None, rt.spelling, "an index of pointers")
        if rt.get_size() < 0:
            return self.add_site(e, lit, None, rt.spelling, "an incomplete record")
        key = self.emit(rt)
        self.add_site(e, lit, key, self.spelling(rt, operand.type), "index", size)

    def deref(self, e):
        """`*(u16 *)entry`, a value read at the start of the record a pointer points at: the cast's operand, which the
        solve names by the field the console's record starts with where the host's starts with another."""
        if self.follow.unary(e) != puns._DEREF:
            return
        children = list(e.get_children())
        if len(children) != 1:
            return
        cast = self.inner(children[0])
        if cast.kind not in self.casts:
            return
        operand = self.operand(cast)
        if operand is None:
            return
        rt = self.record_of(operand.type)
        t = cast.type.get_canonical()
        if rt is None or t.kind != self.T.POINTER or rt.get_size() < 0:
            return
        element = t.get_pointee().get_canonical()
        size = element.get_size()
        if size <= 0 or element.kind not in self.ints | self.floats | {self.T.ENUM}:
            return
        where = self.site(cast)
        span = self.span(operand)
        if where is None or isinstance(span, str):
            return
        self.facts.append(("DEREF", where[0], where[1], span[1], span[2], self.emit(rt),
                           self.spelling(rt, operand.type), size, element.spelling, span[3].decode("latin-1"),
                           self.tmpl))

    def add_site(self, e, lit, key, spelling, form, scale=1):
        value, cursor = lit
        span = self.span(cursor)
        where = self.site(e)
        if where is None:
            return
        if isinstance(span, str):
            self.facts.append(("SITE", where[0], where[1], None, None, key, spelling, form, value * scale, scale,
                               span, self.tmpl))
        else:
            self.facts.append(("SITE", where[0], where[1], span[1], span[2], key, spelling, form, value * scale,
                               scale, span[3].decode("latin-1"), self.tmpl))

    def sized(self, e):
        """A call whose result is cast to a pointer to a record, an integer literal among its arguments: the size an
        allocation of the console's bytes may spell."""
        operand = self.operand(e)
        if operand is None:
            return
        rt = self.record_of(e.type)
        call = self.inner(operand)
        if rt is None or call.kind != self.K.CALL_EXPR or rt.get_size() < 0:
            return
        where = self.site(e)
        if where is None:
            return
        key = None
        arguments = list(call.get_arguments())
        for argument in arguments:
            lit = self.literal(argument)
            if lit is None or lit[0] < 8:
                continue
            span = self.span(lit[1])
            if isinstance(span, str):
                continue
            key = key or self.emit(rt)
            self.facts.append(("SIZE", where[0], where[1], span[1], span[2], key, self.spelling(rt, e.type),
                               lit[0], call.spelling, len(arguments)))

    def neighbor(self, cast):
        """A cast of a variable's address, or of an array that decays to it, to a pointer to a type larger than the
        variable: the code reads past the variable through it, as CodeWarrior's code reaches the globals its linker
        placed after one from that one's address. The host need not place them there."""
        K, T = self.K, self.T
        t = cast.type.get_canonical()
        if t.kind != T.POINTER:
            return
        size = t.get_pointee().get_canonical().get_size()
        if size <= 0:
            return
        e = self.operand(cast)
        # Through a cast to a pointer to bytes or void on the way, as (T *)(u8 *)&x.
        while e is not None and (e := self.inner(e)).kind in self.casts:
            through = e.type.get_canonical()
            if through.kind != T.POINTER or through.get_pointee().get_canonical().kind not in self.bytes:
                return
            e = self.operand(e)
        if e is None:
            return
        address = e.kind == K.UNARY_OPERATOR
        if address:
            # An address-of, the one unary operator whose result points to its operand's type.
            children = list(e.get_children())
            if len(children) != 1 or e.type.get_canonical().kind != T.POINTER:
                return
            pointee = e.type.get_canonical().get_pointee().get_canonical()
            e = self.inner(children[0])
            if pointee != e.type.get_canonical():
                return
        if e.kind != K.DECL_REF_EXPR or e.referenced is None or e.referenced.kind != K.VAR_DECL:
            return
        variable = e.referenced.type.get_canonical()
        if not address and variable.kind != T.CONSTANTARRAY:
            return  # the value of a pointer, not a variable's address
        own = variable.get_size()
        if own <= 0 or size <= own:
            return
        file, offset, _ = self.at(cast.extent.start)
        where = self.ctx.origin(file, offset) if file is not None else None
        if where is None or where[0] != "decomp":
            return  # an override's text or the port's, which reads as its author writes it
        self.facts.append(("NEIGHBOR", where[1], where[2], e.referenced.spelling, own, t.get_pointee().spelling, size,
                           self.ctx.relative(where[1]).replace(os.sep, "/"), self.qualified(self.function),
                           e.referenced.get_usr()))

    def qualified(self, cursor):
        """A function's name with its classes' and namespaces', as C++ spells it; an anonymous one's left out."""
        if cursor is None:
            return "?"
        names = []
        while cursor is not None and cursor.kind != self.K.TRANSLATION_UNIT:
            if cursor.spelling and cursor.kind not in (self.K.LINKAGE_SPEC, self.K.UNEXPOSED_DECL):
                names.append(cursor.spelling)
            cursor = cursor.semantic_parent
        return "::".join(reversed(names))

    # static storage

    def defines(self, cursor):
        """Whether a variable's declaration defines it: in C also a tentative definition, which defines the variable
        where its unit has no other, as without -fcommon."""
        if cursor.is_definition():
            return True
        return not self.cxx and cursor.storage_class in (self.storage.NONE, self.storage.STATIC)

    def variable(self, cursor):
        """A definition of static storage of an aggregate the rule aligns: its fact, with the attribute and where it
        goes, or why it cannot go there."""
        if not self.rule or not self.defines(cursor):
            return
        t = cursor.type.get_canonical()
        if t.kind not in (self.T.CONSTANTARRAY, self.T.RECORD):
            return
        # A template's static member whose type the template's arguments give has no size here; its instantiations,
        # which libclang gives as members of the template's specializations, each have their own, as GCC aligns them.
        size = t.get_size()
        if size < self.rule or t.get_align() >= self.rule:
            return
        if any(child.kind == self.K.ALIGNED_ATTR for child in cursor.get_children()):
            return
        file, offset, spelled = self.at(cursor.location)
        if file is None:
            return
        where = self.ctx.origin(file, offset)
        if where is None or where[0] != "decomp":
            return  # the port's own text or an override's, aligned as its author writes it
        # A name a macro's argument spells is in the macro's expansion, which libclang's location says.
        spelled = spelled and cursor.location.offset == offset
        end = found = None
        if self.specialized(cursor.semantic_parent):
            # The template's text, which an attribute would align at every size: the template's own declaration aligns
            # it where its type is the same in each.
            reason = "a template's, which each instantiation sizes"
        elif not spelled or (end := self.declarator_end(cursor, file, offset)) is None:
            reason = "in a macro"
        elif (found := self.ctx.origin(file, end[0])) is None or found[0] != "decomp":
            reason = "in an override's text"
        else:
            reason = None
        if reason is not None:
            self.facts.append(("ALIGN", where[1], where[2], None, None, cursor.spelling, size, reason))
            return
        at, before = end
        if not before:
            text = b" " + self.attribute
        elif self.ctx.data(file)[at - 1:at].isspace():
            text = self.attribute + b" "
        else:
            text = b" " + self.attribute + b" "  # after a name or a bracket, which the attribute would join
        self.facts.append(("ALIGN", where[1], where[2], found[2], text, cursor.spelling, size, None))

    def specialized(self, cursor):
        """Whether a cursor is a specialization of a class template."""
        if cursor is None or cursor.kind not in self.records:
            return False
        found = self.ctx.lib.clang_getSpecializedCursorTemplate(cursor)
        return found is not None and found != self.null

    def declarator_end(self, cursor, file, name):
        """(offset, before) just past a variable's declarator, its name at offset name of file: before where the offset
        is a token's, its initializer's or an attribute's, else at the declaration's end; or None where a macro spells
        the end."""
        # The parentheses and brackets open from the declaration's first token, so that those a declarator opens before
        # its name, as (*name[4])(int, int) does, close before its end.
        depth = 0
        last = None
        for token in cursor.get_tokens():
            token_file, offset = self.ctx.file_location(token.location)
            if token_file is None or self.ctx.name(token_file) != file:
                continue
            text = token.spelling
            if last is not None and depth <= 0 and (text in _DECLARATOR_ENDS or
                                                    (text == "(" and last in (cursor.spelling, "]"))):
                return offset, True
            if text in ("(", "["):
                depth += 1
            elif text in (")", "]"):
                depth -= 1
            if offset >= name:
                last = text
        end_file, end, spelled = self.at(cursor.extent.end)
        if end_file != file or not spelled:
            return None
        return end, False

    # objects read as another type

    def static(self, var):
        """Whether a variable is of static storage and its type an aggregate: an object the solve may retype."""
        if var is None or var.kind != self.K.VAR_DECL:
            return False
        parent = var.semantic_parent
        if parent is not None and parent.kind in self.functions and var.storage_class != self.storage.STATIC:
            return False
        return var.type.get_canonical().kind in (self.T.RECORD, self.T.CONSTANTARRAY, self.T.INCOMPLETEARRAY)

    def used(self, e):
        """A use of a variable the solve may retype: each must be one the follower saw read as the type it gets. One
        in a template is one the follower does not see, so it keeps the variable's type."""
        var = e.referenced
        if not self.static(var) or self.facts is None:
            return
        usr = var.get_usr()
        if usr:
            self.facts.append(("USE", usr, self.follow.place(e)))

    def initializer_uses(self, cursor):
        """The uses of variables in the initializer of one of static storage, as another's address in a table."""
        for child in cursor.walk_preorder():
            if child.kind == self.K.DECL_REF_EXPR:
                self.used(child)

    def declared(self, cursor):
        """A declaration of a variable the solve may retype: where its type is spelled, and its initializer's values by
        their host offsets, or why the solve cannot spell it as another type."""
        if self.tmpl or self.facts is None or not self.static(cursor):
            return
        usr = cursor.get_usr()
        if not usr:
            return
        place = self.follow.place(cursor)
        kind = cursor.type.get_canonical().kind
        if kind == self.T.INCOMPLETEARRAY:
            self.facts.append(("VAR", usr, place, "an array declared with no bound", None))
            return
        found = self.type_span(cursor, kind == self.T.CONSTANTARRAY)
        lists = self.initializers(cursor)
        init = None
        if lists:
            init = "an initializer" if isinstance(found, str) else \
                self.initializer_values(cursor.type, lists[-1]) if len(lists) == 1 else "an initializer of parts"
        self.facts.append(("VAR", usr, place, found, init))

    def initializers(self, cursor):
        """The expressions that initialize a variable: its expression children, less an array's bounds, which come
        before the first '=', '{' or '(' past its name."""
        children = [child for child in cursor.get_children() if child.kind.is_expression()]
        if not children or cursor.type.get_canonical().kind not in (self.T.CONSTANTARRAY, self.T.INCOMPLETEARRAY):
            return children
        name_file, name_at, _ = self.at(cursor.location)
        if name_file is None:
            return children
        depth = 0
        start = None
        for token in cursor.get_tokens():
            file, offset = self.ctx.file_location(token.location)
            if file is None or self.ctx.name(file) != name_file or offset <= name_at:
                continue
            if token.spelling == "[":
                depth += 1
            elif token.spelling == "]":
                depth -= 1
            elif depth == 0 and token.spelling in ("=", "{", "("):
                start = offset
                break
        if start is None:
            return []
        out = []
        for child in children:
            file, offset = self.ctx.file_location(child.extent.start)
            if file is None or self.ctx.name(file) != name_file or offset >= start:
                out.append(child)
        return out

    def type_span(self, cursor, array=False):
        """(original, begin, end) of the name of the type a variable's declaration spells, which a retype replaces,
        and for an array of one bound, its element's type with a pointer's stars and (begin, end) of the bound's
        brackets; or why there is none: a declarator that adds to the type, a type spelled by more than its name, or a
        macro."""
        name_file, name_at, _ = self.at(cursor.location)
        if name_file is None:
            return "no place"
        before = []
        after = []
        for token in cursor.get_tokens():
            file, offset = self.ctx.file_location(token.location)
            if file is None or self.ctx.name(file) != name_file:
                return "in a macro"
            if offset < name_at:
                before.append((token.spelling, offset, token.extent))
            elif offset > name_at:
                after.append((token.spelling, offset, token.extent))
                if len(after) > 4:
                    break
        bound = None
        spelled_before = list(before)
        if array:
            # name[N] or name[], and then what ends the declarator.
            spelled = [token[0] for token in after]
            close = 2 if spelled[1:2] == ["]"] else 3
            if spelled[:1] != ["["] or spelled[close - 1:close] != ["]"] or \
                    (close == 3 and not re.fullmatch(r"[0-9]+|0[xX][0-9a-fA-F]+", spelled[1])):
                return "an array's declarator other than one bound"
            _, end = self.ctx.file_location(after[close - 1][2].end)
            bound = (after[0][1], end)
            after = after[close:]
        if after and after[0][0] not in ("=", ";", "{", "__attribute__", "asm", "__asm", "__asm__"):
            return "a declarator that adds to the type"
        # The name's own qualifier, Class::name, is not the type's.
        while len(before) >= 2 and before[-1][0] == "::" and re.fullmatch(r"[A-Za-z_]\w*", before[-2][0]):
            before = before[:-2]
            if before and before[-1][0] == ">":
                return "a template's member"
        kept = [item for item in before if item[0] not in _QUALIFIERS]
        if not kept or kept[0][0] in ("__declspec", "__attribute__", "alignas", "_Alignas"):
            return "a type spelled with an attribute"
        named = kept
        if bound is not None:
            while len(named) > 1 and named[-1][0] == "*":
                named = named[:-1]  # an array of pointers: the stars are its element's type's
        if not all(re.fullmatch(r"[A-Za-z_]\w*|::", item[0]) for item in named):
            return "a type spelled by more than its name"
        begin = kept[0][1]
        _, end = self.ctx.file_location(kept[-1][2].end)
        if bound is not None:
            # An array's element type and its stars, to what follows them: the name, or its class's, or a qualifier.
            # The retype spells the type and a space.
            following = [item[1] for item in spelled_before if item[1] > kept[-1][1]]
            end = following[0] if following else name_at
        first = self.ctx.origin(name_file, begin)
        last = self.ctx.origin(name_file, end)
        if first is None or last is None or first[0] != "decomp" or last[0] != "decomp":
            return "in the port's text"
        if bound is None:
            return first[1], first[2], last[2]
        opened = self.ctx.origin(name_file, bound[0])
        closed = self.ctx.origin(name_file, bound[1])
        if opened is None or closed is None or opened[1] != first[1] or closed[1] != first[1]:
            return "in the port's text"
        return first[1], first[2], last[2], opened[2], closed[2]

    def text(self, e):
        """(original, begin, end, text) of an expression's text in one file, a macro's use as it is spelled; or None."""
        a_file, a = self.ctx.file_location(e.extent.start)
        b_file, b = self.ctx.file_location(e.extent.end)
        if a_file is None or a_file != b_file or b <= a:
            return None
        path = self.ctx.name(a_file)
        first = self.ctx.origin(path, a)
        last = self.ctx.origin(path, b)
        if first is None or last is None or first[0] != "decomp" or last[0] != "decomp":
            return None
        return first[1], first[2], last[2], self.ctx.data(path)[a:b].decode("latin-1")

    def initializer_values(self, t, e):
        """(original, begin, end, values) of a record's initializer list, each value (host offset, host size, its text
        or None where it is zero): its elements as C's brace elision gives them to the record's scalars; or why the
        solve cannot spell them as another type's."""
        e = self.inner(e)
        if e.kind != self.K.INIT_LIST_EXPR:
            return "an initializer that is no list"
        where = self.text(e)
        if where is None:
            return "an initializer in a macro or the port's text"
        out = []
        try:
            self.fill(t, [e], 0, 0, out, 0)
        except _Unsound as why:
            return str(why)
        return where[0], where[1], where[2], tuple(out)

    def fill(self, t, items, i, host, out, depth):
        """Gives items from i to the scalars of an object of type t at host, as C's brace elision does: an object a
        list's braces hold takes that list; else its scalars take the items in turn. The next item's index."""
        K, T = self.K, self.T
        t = t.get_canonical()
        if depth > 32:
            raise _Unsound("nested too deep")
        if i >= len(items):
            return i
        item = items[i]
        inner = self.inner(item)
        tokens = [token.spelling for token in item.get_tokens()][:1]
        if tokens and tokens[0] in (".", "["):
            raise _Unsound("a designated initializer")
        if t.kind == T.RECORD:
            decl = self.definition(t)
            if decl.kind == K.UNION_DECL:
                raise _Unsound("a union")
            if any(child.kind == K.CXX_BASE_SPECIFIER for child in decl.get_children()):
                raise _Unsound("a record with bases")
            fields = list(t.get_fields())
            if any(field.is_bitfield() for field in fields):
                raise _Unsound("a bit-field")
            if inner.kind == K.INIT_LIST_EXPR:
                sub = [child for child in inner.get_children() if child.kind.is_expression()]
                j = 0
                for field in fields:
                    j = self.fill(field.type, sub, j, host + field.get_field_offsetof() // 8, out, depth + 1)
                if j < len(sub):
                    raise _Unsound("more values than members")
                return i + 1
            if inner.type.get_canonical().kind == T.RECORD:
                raise _Unsound("a record's value")
            for field in fields:
                i = self.fill(field.type, items, i, host + field.get_field_offsetof() // 8, out, depth + 1)
            return i
        if t.kind == T.CONSTANTARRAY:
            element = t.element_type
            step = element.get_canonical().get_size()
            if inner.kind == K.STRING_LITERAL:
                raise _Unsound("a string")
            if inner.kind == K.INIT_LIST_EXPR:
                sub = [child for child in inner.get_children() if child.kind.is_expression()]
                j = 0
                for index in range(t.element_count):
                    if j >= len(sub):
                        break
                    j = self.fill(element, sub, j, host + index * step, out, depth + 1)
                if j < len(sub):
                    raise _Unsound("more values than elements")
                return i + 1
            for index in range(t.element_count):
                if i >= len(items):
                    break
                i = self.fill(element, items, i, host + index * step, out, depth + 1)
            return i
        if t.kind in self.ints or t.kind in self.floats or t.kind in self.pointers or t.kind == T.ENUM:
            if inner.kind == K.INIT_LIST_EXPR:
                sub = [child for child in inner.get_children() if child.kind.is_expression()]
                if len(sub) > 1:
                    raise _Unsound("more values than a scalar")
                item = sub[0] if sub else None
            if item is None or self.follow.zero(item) or self.follow.null(item):
                out.append((host, t.get_size(), None, 0))
            else:
                found = self.text(item)
                if found is None:
                    raise _Unsound("a value in the port's text")
                # An integer's value, or a pointer's an integer is cast to: the bits a retype reads as another scalar.
                value = self.follow.integer(item)
                if value is None and t.kind in self.pointers:
                    value = self.follow.integer(self.stripped(item))
                out.append((host, t.get_size(), found[3], value))
            return i + 1
        raise _Unsound(f"a member of type {t.spelling}")

    # a pointer member's views

    def stripped(self, e):
        """e under its parentheses, conversions and casts."""
        for _ in range(64):
            e = self.inner(e)
            if e.kind not in self.casts:
                return e
            found = self.operand(e)
            if found is None:
                return e
            e = found
        return e

    def pointer_member(self, e):
        """The member e reads, under parentheses and conversions, where it is a pointer: its declaration, or None."""
        e = self.inner(e)
        if e.kind != self.K.MEMBER_REF_EXPR:
            return None
        m = e.referenced
        if m is None or m.kind != self.K.FIELD_DECL or m.type.get_canonical().kind != self.T.POINTER:
            return None
        return m

    def views(self, m):
        """The key of the views of the object a pointer member points to: its union's, whose pointer members each
        view one pointer's object, or the member's own; with the VIEW facts of the union's members, once a walk."""
        parent = m.semantic_parent
        if parent is None or parent.kind != self.K.UNION_DECL:
            usr = m.get_usr()
            if not usr:
                return None
            key = f"member {usr}"
            if ("views", key) not in self.emitted:
                self.emitted[("views", key)] = True
                self.view(key, m, m.type.get_canonical().get_pointee(), m)
            return key
        key = self.key(parent.type.get_canonical())
        if key is None:
            return None
        if ("views", key) not in self.emitted:
            self.emitted[("views", key)] = True
            for field in parent.type.get_canonical().get_fields():
                if field.type.get_canonical().kind == self.T.POINTER:
                    self.view(key, field, field.type.get_canonical().get_pointee(), field)
        return key

    def view(self, key, m, t, cursor):
        """A fact that the object member m points to is one of type t, where t is a complete record: as m declares
        it, or a cast or an assignment shows it."""
        t = t.get_canonical()
        if t.kind != self.T.RECORD or t.get_size() <= 0:
            return
        rkey = self.emit(t)
        if rkey is not None:
            self.facts.append(("VIEW", key, m.spelling, rkey, self.follow.place(cursor)))

    def view_cast(self, e):
        """A cast of a pointer member's value to a pointer to a record: a view of its object."""
        if self.tmpl:
            return
        operand = self.operand(e)
        m = self.pointer_member(operand) if operand is not None else None
        t = e.type.get_canonical()
        if m is None or t.kind != self.T.POINTER or self.follow.same(t.get_pointee(), m.type.get_pointee()):
            return  # a cast to a base or a derived class is the compiler's, which moves the pointer to it
        key = self.views(m)
        if key is not None:
            self.view(key, m, t.get_pointee(), e)

    def view_store(self, e):
        """An assignment of a pointer to a record to a pointer member: a view of the object it points to."""
        found = [child for child in e.get_children() if child.kind.is_expression()]
        if self.tmpl or len(found) != 2:
            return
        m = self.pointer_member(found[0])
        if m is None:
            return
        value = self.stripped(found[1]).type.get_canonical()
        if value.kind != self.T.POINTER or self.follow.same(value.get_pointee(), m.type.get_pointee()):
            return
        key = self.views(m)
        if key is not None:
            self.view(key, m, value.get_pointee(), e)

    def view_read(self, e):
        """A member read through a pointer member's value, or through a cast of it, `p->model->r`: the member's
        offsets, which each other view of the object is compared at."""
        if self.tmpl:
            return
        f = e.referenced
        found = [child for child in e.get_children() if child.kind.is_expression()]
        if f is None or f.kind != self.K.FIELD_DECL or not found:
            return
        base = found[0]
        t = base.type.get_canonical()
        if t.kind != self.T.POINTER:
            return
        rt = t.get_pointee().get_canonical()
        if rt.kind != self.T.RECORD or rt.get_size() <= 0:
            return
        inner = self.inner(base)
        operand = inner
        if inner.kind in self.casts:
            operand = self.operand(inner)
            m = self.pointer_member(operand) if operand is not None else None
            if m is not None and self.follow.same(rt, m.type.get_pointee()):
                m = None
        else:
            m = self.pointer_member(inner)
        if m is None:
            return
        key = self.views(m)
        owner = f.semantic_parent
        if key is None or owner is None or owner.kind not in self.records:
            return
        okey = self.key(owner.type.get_canonical())
        fields = list(owner.type.get_canonical().get_fields())
        index = next((i for i, field in enumerate(fields) if field == f), None)
        rkey = self.emit(rt)
        if okey is None or rkey is None or index is None:
            return
        self.emit(owner.type.get_canonical())
        if inner.kind in self.casts:
            self.view(key, m, rt, inner)
        # The read's text and its pointer member's, which a read the port's data list types otherwise is spelled from.
        self.facts.append(("V", key, m.spelling, rkey, okey, index, f.spelling, self.follow.place(e),
                           self.qualified(self.function), self.span(e), self.span(operand)))

    def named(self, e):
        """A field the code names, read or written, by its record's key: which of a punned record's fields any code
        reads at all. In a template, by its name alone, since its record may be the template's."""
        f = e.referenced
        if f is None or f.kind != self.K.FIELD_DECL or not f.spelling:
            return
        owner = f.semantic_parent
        key = None if self.tmpl or owner is None or owner.kind not in self.records else \
            self.key(owner.type.get_canonical())
        if ("named", key, f.spelling) not in self.emitted:
            self.emitted[("named", key, f.spelling)] = True
            self.facts.append(("FIELD", key, f.spelling))

    # steps past a record

    def local_pointer(self, e):
        """The local variable or parameter of pointer type e names, under parentheses and conversions, or None."""
        if e is None:
            return None
        e = self.inner(e)
        if e.kind != self.K.DECL_REF_EXPR:
            return None
        var = e.referenced
        if var is None or var.kind not in (self.K.VAR_DECL, self.K.PARM_DECL) or \
                var.type.get_canonical().kind != self.T.POINTER:
            return None
        parent = var.semantic_parent
        if var.kind == self.K.VAR_DECL and (parent is None or parent.kind not in self.functions or
                                            var.storage_class == self.storage.STATIC):
            return None
        return var

    def stride_cast(self, e):
        """A cast of a local pointer's value to a pointer to a record: the record a later step of it may step past."""
        if self.tmpl:
            return
        t = e.type.get_canonical()
        operand = self.operand(e)
        var = self.local_pointer(operand)
        if var is None or t.kind != self.T.POINTER:
            return
        rt = t.get_pointee().get_canonical()
        if rt.kind != self.T.RECORD or rt.get_size() <= 0 or \
                self.follow.same(rt, var.type.get_canonical().get_pointee()):
            return
        key = self.emit(rt)
        if key is not None:
            self.steps[var.hash] = ("cast", key)

    def stride_call(self, e):
        """A call given a local pointer as a byte or void pointer: the record its callee reads there is the one a
        later step of the pointer may step past."""
        callee = e.referenced
        if self.tmpl or callee is None or callee.kind not in self.functions:
            return
        usr = callee.get_usr()
        if not usr:
            return
        for index, (arg, param) in enumerate(zip(e.get_arguments(), callee.get_arguments())):
            if arg is None or param is None or not self.follow.byte_pointer(param.type):
                continue
            var = self.local_pointer(self.stripped(arg))
            if var is not None:
                self.steps[var.hash] = ("call", usr, index)

    # counts of bytes

    def byte_count(self, e):
        """BYTES: a call of a function that takes a count of bytes, `memcpy(slot, slot + 1, n * 4)`: what each pointer
        argument shows of the bytes it points at and the count's terms, which the solve names by sizeof where the host
        sizes those objects otherwise. WRAPS: such a call a function gives its own parameters to, which makes the
        function one that takes a count of bytes."""
        callee = e.referenced
        if self.tmpl or callee is None or callee.kind not in self.functions:
            return
        name = self.qualified(callee)
        roles = self.byte_counts.get(name)
        if roles is None and name.startswith("__builtin_"):
            base = name[len("__builtin_"):]
            if base.startswith("__") and base.endswith("_chk"):
                base = base[2:-4]
                chk = _BYTE_COUNTS.get(base)
                if chk is not None:
                    name, roles = base, chk + "-"
            else:
                roles = _BYTE_COUNTS.get(base)
        elif roles is None and name.startswith("__inline_") and name.endswith("_chk"):
            base = name[len("__inline_"):-4]
            chk = _BYTE_COUNTS.get(base)
            if chk is not None:
                name, roles = base, chk
        arguments = list(e.get_arguments())
        if roles is None or len(arguments) != len(roles):
            return
        file, offset, _ = self.at(e.extent.start)
        where = self.ctx.origin(file, offset) if file is not None else None
        if where is None or where[0] not in ("decomp", "port"):
            return
        K = self.K
        pointers = []
        objects = []
        params = list(self.function.get_arguments()) if self.function is not None else []
        own = ["-"] * len(params)
        length = None
        for argument, role in zip(arguments, roles):
            if role == "-":
                continue
            if role == "p":
                levels, last = self.pointed(argument)
                pointers.append(levels)
                objects.append(self.whole_object(last))
            else:
                length = argument
                last = self.own_parameter(argument)
            if last is not None and last.kind == K.DECL_REF_EXPR and last.referenced in params:
                own[params.index(last.referenced)] = role
        function = self.qualified(self.function)
        if own.count("n") == 1 and "p" in own:
            self.facts.append(("WRAPS", function, "".join(own), name, where[1], where[2]))
        terms = []
        self.count_terms(length, terms, None)
        text = ""
        a_file, a = self.ctx.file_location(length.extent.start)
        b_file, b = self.ctx.file_location(length.extent.end)
        if a_file is not None and a_file == b_file and a < b:
            text = " ".join(self.ctx.data(self.ctx.name(a_file))[a:b].decode("latin-1").split())
        total = None if self.sizeof_built(length) else self.follow.integer(length)
        self.facts.append(("BYTES", where[1], where[2], where[0], name, function, tuple(pointers), tuple(terms),
                           text[:120], self.ctx.relative(where[1]).replace(os.sep, "/"), tuple(objects), total))

    def own_parameter(self, e):
        """A count's expression under its casts, and where that is a local variable set once, by a parameter of the
        function alone, the parameter: `u32 sz = size;` makes sz the function's own count as size is."""
        K = self.K
        e = self.inner(e)
        for _ in range(4):
            while e.kind in self.casts and self.operand(e) is not None:
                e = self.inner(self.operand(e))
            found = e.referenced if e.kind == K.DECL_REF_EXPR else None
            parent = found.semantic_parent if found is not None else None
            if found is None or found.kind != K.VAR_DECL or self.function is None or parent is None or \
                    parent.kind not in self.functions or found.storage_class == self.storage.STATIC:
                break
            sets, changed, _ = self.local_sets().get(found.hash, ((), True, 0))
            if changed or len(sets) != 1:
                break
            e = self.inner(sets[0])
        return e

    def whole_object(self, e):
        """The one object a pointer argument is the address of, `&x`, `&this->x` or an array by its name, under the
        casts: ('m', its record's key, the member's name, its type's description) for a record's member and ('v',
        its name, the description) for a variable. None for any other pointer: how far its objects run, the walk
        cannot see."""
        K = self.K
        T = self.T
        e = self.inner(e)
        if e.kind == K.UNARY_OPERATOR and self.follow.unary(e) == puns._ADDR_OF:
            kids = [child for child in e.get_children() if child.kind.is_expression()]
            if len(kids) != 1:
                return None
            target = self.inner(kids[0])
        elif e.type.get_canonical().kind == T.CONSTANTARRAY:
            target = e
        else:
            return None
        found = target.referenced if target.kind in (K.MEMBER_REF_EXPR, K.DECL_REF_EXPR) else None
        if found is None or found.type.kind in (T.LVALUEREFERENCE, T.RVALUEREFERENCE):
            return None
        d = self.describe(target.type)
        if target.kind == K.MEMBER_REF_EXPR and found.kind == K.FIELD_DECL and not found.is_bitfield():
            parent = found.semantic_parent
            rt = parent.type.get_canonical() if parent is not None else None
            if rt is None or rt.kind != T.RECORD or not found.spelling:
                return None
            key = self.emit(rt)
            return ("m", key, found.spelling, d) if key else None
        if target.kind == K.DECL_REF_EXPR and found.kind == K.VAR_DECL:
            return ("v", found.spelling, d)
        return None

    def pointed(self, argument):
        """What a pointer argument shows of the bytes it points at, under its parentheses, conversions and casts, the
        outermost first: (each type's element's description, its size on the host, how sizeof spells it), an array's
        element for the array, and nothing for void; and the expression under them all."""
        T = self.T
        arrays = (T.CONSTANTARRAY, T.INCOMPLETEARRAY, T.VARIABLEARRAY)
        levels = []
        e = argument
        for _ in range(64):
            e = self.inner(e)
            t = e.type.get_canonical()
            if t.kind == T.POINTER:
                element = t.get_pointee().get_canonical()
                written = e.type if e.type.kind == T.POINTER else None
            elif t.kind in arrays:
                element = t
                written = e.type
                while written.kind in arrays:
                    written = written.element_type
            else:
                break
            while element.kind in arrays:
                element = element.element_type.get_canonical()
            if element.kind != T.VOID:
                d = self.describe(element)
                spelling = "void *" if element.kind == T.POINTER else \
                    self.spelling(element, written) if d[0] == "r" else element.spelling
                level = (d, element.get_size(), spelling)
                if level not in levels:
                    levels.append(level)
            if e.kind not in self.casts:
                break
            operand = self.operand(e)
            if operand is None:
                break
            e = operand
        return tuple(levels), e

    def sizeof_built(self, e):
        """Whether an expression holds a sizeof or an offsetof, in its tree or in its text where it is written: a
        count the host's compiler makes."""
        stack = [e]
        while stack:
            found = stack.pop()
            if found.kind == self.K.CXX_UNARY_EXPR:
                return True
            stack.extend(found.get_children())
        a_file, a = self.ctx.file_location(e.extent.start)
        b_file, b = self.ctx.file_location(e.extent.end)
        if a_file is None or a_file != b_file or not a < b:
            return False
        return _SIZEOF.search(self.ctx.data(self.ctx.name(a_file))[a:b]) is not None

    def count_terms(self, e, out, var):
        """The terms a count of bytes is the sum of, each one the solve can judge alone: ('sizeof',) one the host's
        compiler makes; ('lit', file, begin, end, value) a constant; ('mul', file, begin, end, value) a product's
        literal factor; ('shl', file, begin, middle, end, value) a shift by a literal, the value its factor;
        ('param', index, name) the function's own parameter; ('var', name, file, offset, reads, terms) a local
        variable set once and its one value's terms; ('fixed', value, why) a constant with no text to edit; and
        ('opaque', what) any other. var is the variable a term's expression sets, which is followed no further."""
        K = self.K
        ops = self.ci.BinaryOperator
        e = self.inner(e)
        k = e.kind
        kids = [child for child in e.get_children() if child.kind.is_expression()]
        if k in self.casts:
            operand = self.operand(e)
            kinds = self.ints | {self.T.ENUM}
            if operand is not None and e.type.get_canonical().kind in kinds and \
                    operand.type.get_canonical().kind in kinds:
                self.count_terms(operand, out, var)
                return
        if k == K.CONDITIONAL_OPERATOR and len(kids) == 3:
            self.count_terms(kids[1], out, var)
            self.count_terms(kids[2], out, var)
            return
        if k == K.BINARY_OPERATOR and len(kids) == 2 and e.binary_operator in (ops.Add, ops.Sub):
            self.count_terms(kids[0], out, var)
            self.count_terms(kids[1], out, var)
            return
        if self.sizeof_built(e):
            out.append(("sizeof",))
            return
        value = self.follow.integer(e)
        if k == K.BINARY_OPERATOR and len(kids) == 2 and e.binary_operator == ops.Mul:
            for factor in (kids[1], kids[0]):
                found = self.literal(factor)
                span = self.span(found[1]) if found is not None else ""
                if not isinstance(span, str):
                    out.append(("mul", span[0], span[1], span[2], found[0]))
                    return
        if k == K.BINARY_OPERATOR and len(kids) == 2 and e.binary_operator == ops.Shl and value is None:
            shift = self.follow.integer(kids[1])
            whole, left = self.span(e), self.span(kids[0])
            if shift is not None and 0 <= shift < 31:
                if isinstance(whole, str) or isinstance(left, str) or whole[0] != left[0]:
                    out.append(("opaque", "a shift " + (whole if isinstance(whole, str) else "in a macro")))
                else:
                    out.append(("shl", whole[0], left[1], left[2], whole[2], 1 << shift))
                return
        if value is not None:
            span = self.span(e)
            out.append(("fixed", value, span) if isinstance(span, str) else ("lit", span[0], span[1], span[2], value))
            return
        if k == K.DECL_REF_EXPR and e.referenced is not None and self.function is not None:
            found = e.referenced
            params = list(self.function.get_arguments())
            if found.kind == K.PARM_DECL and found in params:
                out.append(("param", params.index(found), found.spelling))
                return
            parent = found.semantic_parent
            if found.kind == K.VAR_DECL and var is None and parent is not None and parent.kind in self.functions and \
                    found.storage_class != self.storage.STATIC and found.type.get_canonical().kind in self.ints:
                own = self.own_parameter(e)
                if own.kind == K.DECL_REF_EXPR and own.referenced is not None and own.referenced in params:
                    out.append(("param", params.index(own.referenced), own.referenced.spelling))
                    return
                sets, changed, reads = self.local_sets().get(found.hash, ((), True, 0))
                place = self.site(found)
                if changed or len(sets) != 1 or place is None:
                    out.append(("opaque", f"{found.spelling}, a variable the function sets more than once"))
                    return
                terms = []
                self.count_terms(sets[0], terms, found)
                out.append(("var", found.spelling, place[0], place[1], reads, tuple(terms)))
                return
        found = self.text(e)
        out.append(("opaque", " ".join(found[3].split())[:80] if found is not None else "a count in the port's text"))

    def local_sets(self):
        """Of the function walked, by each variable's hash: [the expressions that set it, by its initializer or an
        assignment, whether anything else may change it (a compound assignment, a step, its address taken, a
        reference to it given to a call), the count of its reads]."""
        if self.sets is not None and self.sets[0] == self.function.hash:
            return self.sets[1]
        K = self.K
        table = {}
        written = set()
        stack = [self.function]
        steps = (puns._POST_INC, puns._POST_DEC, puns._PRE_INC, puns._PRE_DEC, puns._ADDR_OF)
        while stack:
            e = stack.pop()
            k = e.kind
            kids = list(e.get_children())
            if k == K.VAR_DECL:
                entry = table.setdefault(e.hash, [[], False, 0])
                values = [child for child in kids if child.kind.is_expression()]
                if values:
                    entry[0].append(values[-1])
            elif k in (K.BINARY_OPERATOR, K.COMPOUND_ASSIGNMENT_OPERATOR, K.UNARY_OPERATOR) and kids:
                target = self.inner(kids[0])
                if target.kind == K.DECL_REF_EXPR and target.referenced is not None:
                    entry = table.setdefault(target.referenced.hash, [[], False, 0])
                    if k == K.BINARY_OPERATOR:
                        if e.binary_operator == self.ci.BinaryOperator.Assign and len(kids) == 2:
                            entry[0].append(kids[1])
                            written.add(target.hash)
                    elif k == K.COMPOUND_ASSIGNMENT_OPERATOR or self.follow.unary(e) in steps:
                        entry[1] = True
            elif k == K.CALL_EXPR:
                for argument in e.get_arguments():
                    if argument.kind == K.DECL_REF_EXPR and argument.referenced is not None:
                        table.setdefault(argument.referenced.hash, [[], False, 0])[1] = True
            elif k == K.DECL_REF_EXPR and e.hash not in written and e.referenced is not None:
                table.setdefault(e.referenced.hash, [[], False, 0])[2] += 1
            stack.extend(kids)
        self.sets = (self.function.hash, table)
        return table

    def stride(self, e):
        """`p += K` where the last the function did with its local pointer p was to read a record there, by a cast or
        a call: a step past that record by K of p's elements, which the solve compares with its size."""
        if self.tmpl or e.binary_operator != self.ci.BinaryOperator.AddAssign:
            return
        found = [child for child in e.get_children() if child.kind.is_expression()]
        var = self.local_pointer(found[0]) if len(found) == 2 else None
        how = self.steps.pop(var.hash, None) if var is not None else None
        if how is None:
            return
        element = self.describe(var.type.get_canonical().get_pointee())
        if element[0] != "s" or element[1] != element[3]:
            return  # an element the host sizes otherwise
        value = self.follow.integer(found[1])
        if value is None or value <= 0:
            return
        span = self.span(found[1])
        if not isinstance(span, str):
            text = span[3].decode("latin-1")
            span = "named by sizeof" if "sizeof" in text else (span[0], span[1], span[2], text)
        self.facts.append(("STRIDE", how, element[1], value, span, self.follow.place(e), self.qualified(self.function)))

    def headers(self, main):
        """INC (header, name): each name the unit includes a header of the decompilation's by, which a retype's
        edit includes the header of its type by. In its main file's facts, as host64's visibility is."""
        facts = self.ctx.bucket(main)
        if facts is None:
            return
        seen = set()
        for source, location, included in self.ctx.inclusions:
            original = self.ctx.origin_path(included)
            file, offset = self.ctx.file_location(location)
            if original is None or file is None:
                continue
            data = self.ctx.data(source)
            begin = data.rfind(b"\n", 0, offset) + 1
            end = data.find(b"\n", offset)
            match = _INCLUDE.search(data[begin:end if end >= 0 else len(data)])
            if match is None:
                continue
            name = match.group(1).decode("latin-1")
            if name.startswith(".") or not included.replace(os.sep, "/").endswith("/" + name):
                continue
            if (original, name) not in seen:
                seen.add((original, name))
                facts.append(("INC", original, name))

    # pools

    def pool_call(self, e):
        """PASS: a call that gives the function the walk is in its own integer parameter, under its casts, which makes
        that function an allocator of the pool the callee allocates from, where the callee is one and the argument its
        size. SIZED: a call given a record's size by sizeof, which the solve says the console's size of before, where
        the callee allocates from a pool and the argument is its size. ASKED: a call of a function that returns a
        pointer given any other integer, which the solve counts, where the callee allocates from a pool and the
        argument is its size, as an allocation of a size that is not one record's."""
        callee = e.referenced
        if self.tmpl or callee is None or callee.kind not in self.functions:
            return
        usr = callee.get_usr()
        if not usr:
            return
        K = self.K
        name = self.qualified(callee)
        params = list(self.function.get_arguments()) if self.function is not None else []
        returns = callee.result_type.get_canonical().kind == self.T.POINTER
        for index, argument in enumerate(e.get_arguments()):
            a = self.inner(argument)
            while a.kind in self.casts and self.operand(a) is not None:
                a = self.inner(self.operand(a))
            if a.kind == K.DECL_REF_EXPR and a.referenced in params:
                place = self.site(self.function)
                if a.type.get_canonical().kind in self.ints and place is not None:
                    self.facts.append(("PASS", self.function.get_usr(), self.qualified(self.function),
                                       params.index(a.referenced), usr, name, index, place[0], place[1]))
                continue
            rt = self.sizeof_record(a) if a.kind == K.CXX_UNARY_EXPR else None
            if rt is None:
                if returns and a.type.get_canonical().kind in self.ints:
                    self.pool_asked(e, argument, usr, name, index)
                continue
            where = self.site(e)
            key = self.emit(rt) if where is not None else None
            if key is None:
                continue
            found = self.spelled(e)
            end = _spelled_call(found[1], found[2]) if found is not None else None
            operand = self.spelled(a) if end is not None else None
            if operand is not None and operand[0] == found[0] and found[2] <= operand[2] < end:
                operand = _spelled_sizeof(found[1], operand[2])
            else:
                operand = None
            place = self.pool_place(e, found, operand, end)
            self.facts.append(("SIZED", where[0], where[1], *place[1:3], usr, name, index, key, self.spelling(rt),
                               *place[3:]))

    def pool_asked(self, e, size, usr, name, index):
        """ASKED: the call or new-expression e, of the function usr given size as its argument index, and the size's
        text, or why it has none."""
        where = self.site(e)
        if where is None:
            return
        span = self.span(size)
        text = span if isinstance(span, str) else " ".join(span[3].decode("latin-1").split())
        self.facts.append(("ASKED", where[0], where[1], usr, name, index, text[:96]))

    def sizeof_record(self, e):
        """The record `sizeof(T)` is the size of, or None: read where it is spelled, a macro's body too."""
        kids = list(e.get_children())
        if len(kids) != 1 or kids[0].kind != self.K.TYPE_REF:
            return None
        found = self.spelled(e)
        if found is None or _spelled_sizeof(found[1], found[2]) is None:
            return None
        t = kids[0].type.get_canonical()
        return t if t.kind == self.T.RECORD and t.get_size() > 0 else None

    def pool_new(self, e):
        """NEW: a new-expression of one record, neither `::new`, a placement's nor an array's, and the operator new of
        one argument its class declares or inherits, which the solve says the console's size of the record before,
        where that operator allocates from a pool. An array's, by the operator new[] of one argument its class
        declares or inherits, is ASKED, of that operator."""
        if self.tmpl:
            return
        rt = self.record_of(e.type)
        kids = list(e.get_children())
        if rt is None or rt.get_size() <= 0 or not kids or kids[0].kind != self.K.TYPE_REF:
            return
        found = self.spelled(e)
        parts = _spelled_new(found[1], found[2]) if found is not None else None
        if parts is not None:
            if parts[0] is None:
                return
            array = parts[3] == b"["
        else:
            tokens = list(e.get_tokens())
            if len(tokens) < 2 or tokens[0].spelling != "new" or tokens[1].spelling == "(":
                return
            typed = kids[0].extent.end.offset
            after = [token.spelling for token in tokens if token.extent.start.offset >= typed]
            array = bool(after) and after[0] == "["
        if array:
            op = self.class_new(self.definition(rt), "operator new[]")
            if op is not None and op.get_usr():
                self.pool_asked(e, e, op.get_usr(), self.qualified(op), 0)
            return
        op = self.class_new(self.definition(rt))
        where = self.site(e) if op is not None else None
        key = self.emit(rt) if where is not None else None
        if key is None:
            return
        place = self.pool_place(e, found, parts and parts[:2], parts and parts[2])
        self.facts.append(("NEW", where[0], where[1], *place[1:3], op.get_usr(), self.qualified(op), key,
                           self.spelling(rt), *place[3:]))

    def pool_place(self, e, found, typed, end):
        """(original, begin, end, why or "", the file the edit is in, the type's text where a macro's body spells it
        or None) of an allocation from a pool, where the pass may say the console's size before it: in the
        decompilation's text or an override's. found is where e is spelled, end where its text ends read there, and
        typed the type's start and stop there; read from where it is spelled, the text of one a macro's body spells,
        or its use's argument, is the text the macro's expansions share. Else (None, None, None, why, None, None)."""
        if found is None or typed is None or end is None:
            span = self.span(e, overrides=True)
            if isinstance(span, str):
                return None, None, None, span, None, None
            return span[0], span[1], span[2], "", span[0], None
        path, data, at = found
        place = self.place(path, at, end, overrides=True)
        if isinstance(place, str):
            return None, None, None, place, None, None
        text = None if self.at(e.extent.start)[2] else data[typed[0]:typed[1]].decode("latin-1")
        return place[0], place[1], place[2], "", place[0], text

    def class_new(self, decl, operator="operator new", depth=0):
        """The operator new, or the operator new[] where operator is that, of one argument a class declares, else the
        one C++'s lookup finds among its bases', or None: the global one's, or one that a class's operator of other
        arguments hides."""
        K = self.K
        declared = False
        for child in decl.get_children():
            if child.kind == K.CXX_METHOD and child.spelling == operator:
                declared = True
                if len(list(child.get_arguments())) == 1:
                    return child
        if declared or depth >= 16:
            return None
        for child in decl.get_children():
            if child.kind == K.CXX_BASE_SPECIFIER:
                bt = child.type.get_canonical()
                found = self.class_new(self.definition(bt), operator, depth + 1) if bt.kind == self.T.RECORD else None
                if found is not None:
                    return found
        return None

    # inline definitions

    def inline_token(self, cursor):
        """(file, begin, end) of the `inline` a function's declaration spells among its specifiers, before its
        parameters; None where it spells none, and "" where a macro spells it."""
        for token in cursor.get_tokens():
            spelling = token.spelling
            if spelling in ("(", "{", ";"):
                return None
            if spelling in ("inline", "__inline", "__inline__"):
                file, begin, spelled = self.at(token.extent.start)
                _, end, _ = self.at(token.extent.end)
                if file is None or not spelled:
                    return ""
                data = self.ctx.data(file)
                while data[end:end + 1] in (b" ", b"\t"):
                    end += 1
                return file, begin, end
        return None

    def inline_definition(self, cursor):
        """The fact of a definition of a function spelled `inline` in a source file whose first declaration, in
        another file, a class's or a header's, is not: CodeWarrior gave such a function a weak copy any unit links,
        and a class's vtable with it where it is the class's key function, the first of its virtual functions its
        class does not define or declare inline. The host's C++ ABI emits neither for another unit: an inline
        function is emitted only where its unit uses it, and Clang does not emit the vtable of a class whose key
        function is defined inline where the unit does not use it either."""
        K = self.K
        if self.tmpl or cursor.kind == K.FUNCTION_TEMPLATE or cursor.semantic_parent.kind in self.templates:
            return
        if cursor.kind == K.FUNCTION_DECL and cursor.storage_class == self.storage.STATIC:
            return
        canonical = cursor.canonical
        if canonical == cursor or canonical.is_definition() or self.inline_token(canonical) is not None:
            return
        file, _, _ = self.at(cursor.extent.start)
        first, _, _ = self.at(canonical.extent.start)
        if file is None or first is None:
            return
        # An override spliced into a header belongs to that header even though the override file itself ends in .cpp.
        enclosing = self.ctx.override_source(file) or file
        first_origin = self.ctx.origin_path(first) or first
        if os.path.normcase(os.path.normpath(enclosing)) == os.path.normcase(os.path.normpath(first_origin)) \
                or not enclosing.endswith(_SOURCE_SUFFIXES):
            return
        token = self.inline_token(cursor)
        if not token:
            return
        place = self.place(*token, overrides=True)
        if isinstance(place, str):
            return
        self.facts.append(("INLINE", cursor.get_usr(), place[0], place[1], place[2], self.qualified(cursor)))

    # the walk

    def run(self, tu):
        self.top(tu.cursor)
        self.headers(tu.spelling)

    def top(self, cursor):
        K = self.K
        for child in cursor.get_children():
            k = child.kind
            if k in (K.NAMESPACE, K.LINKAGE_SPEC, K.UNEXPOSED_DECL):
                self.top(child)
                continue
            file, _, _ = self.at(child.location)
            if file is None:
                continue
            facts = self.ctx.bucket(file)
            if facts is None:
                continue
            self.facts = facts
            self.follow.facts = facts
            self.emitted = {}
            self.tmpl = child.kind in self.templates or child.kind == K.FUNCTION_TEMPLATE
            self.declaration(child)

    def declaration(self, cursor):
        K = self.K
        k = cursor.kind
        if k in self.functions:
            if cursor.is_definition():
                self.inline_definition(cursor)
                saved, function, steps = self.tmpl, self.function, self.steps
                self.steps = {}
                follow = self.follow
                followed = follow.tmpl, follow.function, follow.keys, follow.params
                self.tmpl = self.tmpl or k == K.FUNCTION_TEMPLATE
                self.function = cursor
                follow.tmpl, follow.function = self.tmpl, self.qualified(cursor)
                follow.enter(cursor)
                for child in cursor.get_children():
                    if child.kind == K.COMPOUND_STMT or (child.kind.is_expression() and k == K.CONSTRUCTOR):
                        self.visit(child)
                    elif child.kind == K.MEMBER_REF:
                        self.named(child)  # a constructor's member initializer
                self.tmpl, self.function, self.steps = saved, function, steps
                follow.tmpl, follow.function, follow.keys, follow.params = followed
        elif k == K.VAR_DECL:
            self.variable(cursor)
            self.declared(cursor)
            self.initializer_uses(cursor)
        elif k in self.records or k in self.templates:
            saved = self.tmpl
            self.tmpl = self.tmpl or k in self.templates
            for child in cursor.get_children():
                if child.kind in self.functions or child.kind in self.records or child.kind in self.templates:
                    self.declaration(child)
                elif child.kind == K.VAR_DECL:
                    self.declared(child)  # a static member's declaration
                    self.initializer_uses(child)
            self.tmpl = saved
        elif k in (K.NAMESPACE, K.LINKAGE_SPEC, K.UNEXPOSED_DECL):
            for child in cursor.get_children():
                self.declaration(child)

    def visit(self, cursor):
        K = self.K
        follow = self.follow
        stack = [cursor]
        while stack:
            e = stack.pop()
            k = e.kind
            kids = list(e.get_children())
            if k == K.BINARY_OPERATOR:
                self.binary(e)
                if e.binary_operator == self.ci.BinaryOperator.Assign:
                    self.view_store(e)
            elif k == K.COMPOUND_ASSIGNMENT_OPERATOR:
                self.stride(e)
            elif k == K.ARRAY_SUBSCRIPT_EXPR:
                self.subscript(e)
            elif k == K.UNARY_OPERATOR:
                self.deref(e)
            elif k == K.CALL_EXPR:
                self.stride_call(e)
                self.byte_count(e)
                self.pool_call(e)
            elif k == K.CXX_NEW_EXPR:
                self.pool_new(e)
            elif k in self.casts:
                self.sized(e)
                self.neighbor(e)
                self.view_cast(e)
                self.stride_cast(e)
            elif k == K.MEMBER_REF_EXPR:
                self.view_read(e)
                self.named(e)
            elif k == K.MEMBER_REF:
                self.named(e)
            elif k == K.VAR_DECL and e.storage_class == self.storage.STATIC:
                self.variable(e)
                self.declared(e)
            elif k == K.DECL_REF_EXPR:
                self.used(e)
            if not self.tmpl:
                follow.expression(e, k, kids, False)
            stack.extend(reversed(kids))


# The suffixes of a unit's own file, whose definitions no other unit reads.
_SOURCE_SUFFIXES = (".c", ".cc", ".cp", ".cpp", ".cxx", ".c++")
_QUALIFIERS = ("static", "extern", "const", "volatile", "struct", "class", "union", "enum", "inline", "thread_local",
               "__thread", "constexpr")


class _Unsound(Exception):
    """Why the solve cannot spell an initializer as another type's."""


_THIS = -1  # the index of a method's object among its parameters, as the follower follows it


class _Follow(puns.Walk):
    """puns' follower of byte and void pointers, as that pass follows them (through casts, offsets, local pointers and
    calls, by USR over every unit), with the layout pass's facts in place of the byte order's: each type a parameter's
    bytes are read as (R), each argument's object, the variable it is where it is one (A), and each cast of an object's
    pointer to another type's in the function that holds it (C)."""

    def __init__(self, walk):
        super().__init__(walk.ctx, puns.config({}))
        self.walk = walk
        self.var = None  # the variable of static storage the last source() ended at: (USR, place of its use, name)
        self.this = None  # the type of the method's object the walk is in, whose this it follows as a parameter
        self.this_read = False  # whether the method names a member of its object's directly

    # A method's object, its this, is followed as a parameter, _THIS among them: a call of the method on another
    # type's object cast to its class, `((TLobby *)&header)->bswap_vec3()`, passes that object, and what the method
    # reads of this is what the object is read as, the members it names directly as its class's.

    def enter(self, cursor):
        super().enter(cursor)
        self.this, self.this_read = None, False
        K = self.K
        if self.tmpl or cursor.kind != K.CXX_METHOD or cursor.is_static_method():
            return
        parent = cursor.semantic_parent
        if parent is None or parent.kind not in self.records:
            return
        if self.keys is None:
            usr = cursor.get_usr()
            if not usr:
                return
            keys = [usr] + [found for found in self.ctx.overridden(cursor) if found and found != usr]
            self.keys = tuple(keys)
            if self.facts is not None:
                self.facts.append(("D", self.keys))
        self.params[_THIS] = (_THIS, 0)
        self.this = parent.type

    def followed(self, e):
        if e is not None and e.kind == self.K.CXX_THIS_EXPR:
            return self.params.get(_THIS)
        return super().followed(e)

    def expression(self, e, k, kids, inner):
        super().expression(e, k, kids, inner)
        if k == self.K.MEMBER_REF_EXPR and self.this is not None and not self.this_read and \
                self.facts is not None and self.keys is not None:
            field = e.referenced
            if field is not None and field.kind == self.K.FIELD_DECL and \
                    (not kids or self.bare(kids[0]).kind == self.K.CXX_THIS_EXPR):
                self.this_read = True
                self.facts.append(("R", self.keys, _THIS, self.walk.describe(self.this), self.written(self.this),
                                   ("none",), 0, self.place(e), self.function))

    def bare(self, e):
        """e under its parentheses and implicit conversions, not its casts."""
        for _ in range(64):
            if e.kind not in (self.K.PAREN_EXPR, self.K.UNEXPOSED_EXPR):
                return e
            found = self.children(e)
            if len(found) != 1:
                return e
            e = found[0]
        return e

    def call(self, e):
        super().call(e)
        K = self.K
        callee = e.referenced
        if self.tmpl or self.facts is None or self.function is None or callee is None or \
                callee.kind != K.CXX_METHOD or callee.is_static_method():
            return
        usr = callee.get_usr()
        member = next((child for child in self.children(e) if child.kind == K.MEMBER_REF_EXPR), None)
        if not usr or member is None:
            return
        found = self.children(member)
        target = self.bare(found[0]) if found else None
        if target is None or target.kind == K.CXX_THIS_EXPR:
            # The method's own object, passed on to another of its class's methods.
            if self.this is not None and self.keys is not None:
                self.facts.append(("W", self.keys, _THIS, usr, _THIS, 0))
            self.facts.append(("OWN", usr))
            return
        if target.kind not in self.casts or target.type.get_canonical().kind != self.T.POINTER:
            # A call on an object of the method's class: its casts of this read the class's own objects.
            self.facts.append(("OWN", usr))
            return
        operand = self.operand(target)
        if operand is None or operand.type.get_canonical().kind not in (self.T.POINTER,) + tuple(self.arrays):
            self.facts.append(("OWN", usr))
            return
        found = self.source(operand)
        if found is None:
            return
        if self.unknown(found[0]) or found[0].get_canonical().kind in self.chars:
            # Bytes given to the method as its class's object: the class is the method's vehicle, and its casts of
            # this read no object of the class's.
            self.facts.append(("VEH", usr))
            return
        cls = self.definition(target.type.get_canonical().get_pointee())
        other = self.definition(found[0].get_canonical())
        if cls is not None and other is not None and (cls == other or self.base_offset(cls, other) is not None or
                                                      self.base_offset(other, cls) is not None):
            self.facts.append(("OWN", usr))
            return  # one class's object as its own, a base's or a derived class's, which the compiler adjusts
        # Another type's object given to the method as its class's: the class is the method's vehicle.
        self.facts.append(("VEH", usr))
        if cls is None or other is None:
            return
        self.consumed.add(target.hash)  # the cast reads nothing of it there: the method's reads of this do
        at = self.followed(self.base)
        if at is not None:
            if self.keys is not None:
                self.facts.append(("W", self.keys, at[0], usr, _THIS,
                                   None if at[1] is None or found[2] is None else at[1] + found[2]))
            return
        self.facts.append(("A", usr, _THIS, self.shown(found), found[2], self.written(found[0]), None,
                           self.callee_name(callee), self.place(target), self.function))

    def place(self, cursor):
        """(original, offset, the original's path from the decompilation's root) where a cursor's text begins: the
        decompilation's file, or the port's."""
        file, offset, _ = self.walk.at(cursor.extent.start)
        found = self.ctx.origin(file, offset) if file is not None else None
        if found is None:
            path, line, column = puns.Walk.place(self, cursor)
            if not path:
                return None, 0, ""
            data = self.ctx.data(path)
            at = 0
            for _ in range(max(0, line - 1)):
                at = data.find(b"\n", at) + 1
                if at <= 0:
                    at = 0
                    break
            found = (None, path, at + max(0, column - 1) if at or line <= 1 else 0)
        return found[1], found[2], self.ctx.relative(found[1]).replace(os.sep, "/")

    def emit(self, pattern, types, cursor):
        pass  # a byte-order pun, the puns check's

    def path(self, top):
        pass  # a union's member, the puns check's

    def initializer(self, var):
        pass

    def exempt(self, cursor):
        return False

    def pun_types(self, target, found, mark):
        return None

    def source(self, e):
        found = super().source(e)
        self.var = self.static_object(e) if found is not None else None
        return found

    def static_object(self, e):
        """(USR, place) of the variable of static storage a pointer expression points into, or None."""
        K = self.K
        for _ in range(64):
            k = e.kind
            if k in (K.PAREN_EXPR, K.UNEXPOSED_EXPR) or k in self.casts:
                found = self.children(e)
                if not found:
                    return None
                e = found[-1]
                continue
            if k == K.BINARY_OPERATOR and e.binary_operator in (self.ci.BinaryOperator.Add,
                                                                self.ci.BinaryOperator.Sub):
                found = [child for child in self.children(e) if child.type.get_canonical().kind == self.T.POINTER]
                if len(found) != 1:
                    return None
                e = found[0]
                continue
            if k == K.UNARY_OPERATOR and self.unary(e) == puns._ADDR_OF:
                e = self.only(e)
                if e is None:
                    return None
                continue
            if k == K.ARRAY_SUBSCRIPT_EXPR:
                found = self.children(e)
                if not found:
                    return None
                e = found[0]
                continue
            break
        if e.kind != K.DECL_REF_EXPR or not self.walk.static(e.referenced):
            return None
        usr = e.referenced.get_usr()
        return (usr, self.place(e), e.referenced.spelling) if usr else None

    def shown(self, found):
        """What an argument or a cast shows of its object: (its description, its size or None, the variable it is or
        None, its type as written), or None where it shows none: void, a byte pointer that is no object's."""
        t, size, _ = found
        if self.unknown(t):
            return None
        if t.get_canonical().kind in self.chars:
            return None
        return self.walk.describe(t), size, self.var, self.written(t)

    def read(self, cursor, at, t, extent, pattern, fallback, how=""):
        """A read of a parameter's bytes as type t: what its callers' arguments' objects are laid out against."""
        if self.facts is None or self.function is None or self.keys is None:
            return
        if self.unknown(t) or t.get_canonical().kind in self.chars:
            return
        index, offset = at
        self.facts.append(("R", self.keys, index, self.walk.describe(t), self.written(t), extent, offset,
                           self.place(cursor), self.function))
        if pattern == "cast" and offset and len(self.addends) == 1:
            # `*(s32 *)((char *)p + 0xd4)`: a parameter's bytes read at one literal count of bytes, which the solve
            # names by the field its callers' objects hold there on the console.
            number, step, added = self.addends[0]
            literal = self.walk.inner(number)
            if added and step == 1 and literal.kind == self.K.INTEGER_LITERAL and self.integer(literal) == offset:
                span = self.walk.span(literal)
                if not isinstance(span, str):
                    self.facts.append(("LIT", self.place(cursor), span[0], span[1], span[2],
                                       span[3].decode("latin-1")))
        if index == _THIS and cursor.kind in self.casts and self.this is not None:
            # A method's this cast to another type: its class's object read as that type, as any cast of an object's
            # pointer is, where its callers pass their own.
            self.facts.append(("C", self.walk.describe(t), self.written(t),
                               (self.walk.describe(self.this), None, None, self.written(self.this)), offset, extent,
                               self.place(cursor), self.function, self.keys))

    def pun(self, e, target, found, mark):
        """A cast in the function walked of a pointer to an object to a pointer to another type."""
        if self.facts is None or self.function is None:
            return
        source, _, offset = found
        if self.unknown(target) or self.unknown(source) or self.same(target, source) or \
                target.get_canonical().kind in self.chars:
            return
        shown = self.shown(found)
        if shown is None:
            return
        extent = ("none",) if mark == "none" else ("any",) if mark is None else ("at", mark)
        self.facts.append(("C", self.walk.describe(target), self.written(target), shown, offset, extent,
                           self.place(e), self.function))


# The solve


def _up(value, align):
    return (value + align - 1) // align * align if align > 1 else value


class _Layouts:
    """Each record's layout on the console, by CodeWarrior's rules: bases in order, each at its whole size, an empty
    one at none; fields in order; the vtable pointer the first base's when it has one, else, in a class that declares
    a virtual function, where among its fields it declares the first."""

    def __init__(self, records, named=None):
        self.records = records
        self.done = {}
        self.busy = set()
        # The fields some code names, (record's key, name), and in a template by name alone (None, name); None
        # where every field counts.
        self.named = named
        self.lineage = {}  # a record's key: its own and its bases' keys

    def describe(self, d):
        """(size, align) of a description, or a reason."""
        kind = d[0]
        if kind == "s" or kind == "p":
            return d[1], d[2]
        if kind == "a":
            found = self.describe(d[1])
            if isinstance(found, str):
                return found
            return found[0] * d[2], found[1]
        if kind == "r":
            found = self.get(d[1])
            if isinstance(found, str):
                return found
            return found["size"], found["align"]
        return f"a field of type {d[1]}"

    def get(self, key):
        """{'size', 'align', 'entries', 'dynamic', 'vptr', 'name', 'own'} or a reason it is not modeled."""
        if key is None:
            return "a base or a field the walk could not name"
        found = self.done.get(key)
        if found is not None:
            return found
        if key in self.busy:
            return "a record that holds itself"
        rec = self.records.get(key)
        if rec is None:
            return "a record the walk did not see"
        self.busy.add(key)
        found = self._lay(rec)
        self.busy.discard(key)
        self.done[key] = found
        return found

    def _lay(self, rec):
        _, key, name, union, bases, virtual, packed, attr_align, fields, complete, before = rec[:11]
        if not complete:
            return "an incomplete record"
        entries = []
        offset = 0
        align = 1
        dynamic = False
        vptr = None
        own = set()
        later_dynamic = False
        for i, (bkey, is_virtual) in enumerate(bases):
            if is_virtual:
                return "a virtual base"
            base = self.get(bkey)
            if isinstance(base, str):
                return base
            if base["empty"]:
                entries.append((offset, 0, "base", bkey, i))
                continue
            offset = _up(offset, base["align"])
            entries.append((offset, base["size"], "base", bkey, i))
            if base["dynamic"]:
                if i == 0:
                    dynamic = True
                    vptr = base["vptr"] + offset
                else:
                    later_dynamic = True
            offset += base["size"]
            align = max(align, base["align"])
        if virtual and not dynamic and later_dynamic:
            return "a vtable in a base after the first, and virtual functions of its own"
        unit_end = -1  # bit-fields: the end of the storage unit in use, in bits
        bit = 0
        for index, (fname, d, width, falign) in enumerate(fields):
            if virtual and not dynamic and index == before:
                dynamic = True
                offset = _up(max(offset, _up(bit, 8) // 8), 4)
                vptr = offset
                entries.append((offset, 4, "vptr", None, None))
                offset += 4
                bit = offset * 8
                unit_end = -1
                align = max(align, 4)
            own.add(fname)
            sized = self.describe(d)
            if isinstance(sized, str):
                return sized
            size, falign_natural = sized
            fa = 1 if packed or falign == -1 else max(falign_natural, falign)
            if width >= 0:
                if union:
                    entries.append((0, size, "bits", fname, index))
                    align = max(align, fa)
                    offset = max(offset, size)
                    continue
                unit_bits = size * 8
                if width == 0:
                    bit = _up(max(bit, offset * 8), unit_bits)
                    offset = bit // 8
                    unit_end = -1
                    continue
                if unit_end < 0 or bit + width > unit_end or (bit // unit_bits) != ((bit + width - 1) // unit_bits):
                    start = max(bit, offset * 8) if unit_end >= 0 else offset * 8
                    if (start // unit_bits) != ((start + width - 1) // unit_bits):
                        start = _up(start, unit_bits)
                    bit = start
                    unit_end = (bit // unit_bits + 1) * unit_bits
                byte = bit // 8
                entries.append((byte - byte % size, size, "bits", fname, index))
                bit += width
                offset = max(offset, _up(bit, 8) // 8)
                align = max(align, fa)
                continue
            unit_end = -1
            if union:
                entries.append((0, size, "field", (fname, d), index))
                offset = max(offset, size)
            else:
                offset = _up(offset, fa)
                entries.append((offset, size, "field", (fname, d), index))
                offset += size
                bit = offset * 8
            align = max(align, fa)
        if virtual and not dynamic:
            dynamic = True
            offset = _up(offset, 4)
            vptr = offset
            entries.append((offset, 4, "vptr", None, None))
            offset += 4
            align = max(align, 4)
        if attr_align:
            align = max(align, attr_align)
        empty = not entries or all(e[1] == 0 for e in entries)
        size = _up(offset, align)
        return {"size": size, "align": align, "entries": entries, "dynamic": dynamic, "vptr": vptr,
                "name": name, "own": own, "empty": empty and not dynamic}

    def host_size(self, d):
        """The host's size of a description, or None where the walk did not see it."""
        kind = d[0]
        if kind == "s" or kind == "p":
            return d[3]
        if kind == "a":
            found = self.host_size(d[1])
            return None if found is None else found * d[2]
        if kind == "r":
            rec = self.records.get(d[1])
            return rec[11][0] if rec is not None and rec[11][0] > 0 else None
        return None

    def leaves(self, d, c, h, lo, hi, out, name="", depth=0, host=False, used=False):
        """Adds to out each scalar of an object of description d, at the console's offset c and the host's h, that
        overlaps the bytes [lo, hi), the console's or, with host, the host's: (console's offset, size, host's offset,
        host's size, kind, spelling, name); kind 's' a value, 'p' a pointer, 'v' a vtable pointer. With used, only
        the fields some code names: what a read of the record can reach. A reason where the object is not
        modeled."""
        kind = d[0]
        if depth > 32:
            return "nested too deep"
        if kind == "s" or kind == "p":
            at, size = (h, d[3]) if host else (c, d[1])
            if at < hi and at + size > lo:
                out.append((c, d[1], h, d[3], kind, d[4], name))
            return None
        if kind == "a":
            sized = self.describe(d[1])
            if isinstance(sized, str):
                return sized
            step, host_step = sized[0], self.host_size(d[1])
            if host_step is None:
                return "an element the walk did not see"
            by, at = (host_step, h) if host else (step, c)
            if by <= 0:
                return None
            first = max(0, (lo - at) // by)
            last = min(d[2], (hi - at + by - 1) // by)
            for index in range(first, last):
                found = self.leaves(d[1], c + index * step, h + index * host_step, lo, hi, out, f"{name}[{index}]",
                                    depth + 1, host, used)
                if found is not None:
                    return found
            return None
        if kind != "r":
            return f"a field of type {d[1]}"
        lay = self.get(d[1])
        if isinstance(lay, str):
            return lay
        placed = self.records[d[1]][11]
        at, size = (h, placed[0]) if host else (c, lay["size"])
        if at >= hi or at + size <= lo:
            return None
        for start, size, entry, payload, index in lay["entries"]:
            if entry == "vptr":
                # The host's vtable pointer is first in the class that has its own: the Itanium and Microsoft ABIs'.
                at, size = (h, placed[3]) if host else (c + start, 4)
                if at < hi and at + size > lo:
                    out.append((c + start, 4, h, placed[3], "v", "",
                                f"{name}.<vtable pointer>" if name else "<vtable pointer>"))
            elif entry == "base":
                if placed[1][index] < 0:
                    return "a virtual base"
                found = self.leaves(("r", payload), c + start, h + placed[1][index] // 8, lo, hi, out, name,
                                    depth + 1, host, used)
                if found is not None:
                    return found
            elif entry == "field":
                fname, fd = payload
                if used and fname and self.named is not None and (d[1], fname) not in self.named and \
                        (None, fname) not in self.named:
                    continue  # a field no code names, which no read reaches
                if placed[2][index] < 0:
                    return "a field the host does not place"
                inner = (f"{name}.{fname}" if name else fname) if fname else name
                found = self.leaves(fd, c + start, h + placed[2][index] // 8, lo, hi, out, inner, depth + 1, host,
                                    used)
                if found is not None:
                    return found
            # A bit-field's storage unit: the host packs one as the console does, at the record's own offsets.
        return None

    def host_at(self, d, c, depth=0):
        """The host's offset of the console's offset c in an object of description d where c begins a member, an
        element or the object's end; None where it is inside a scalar, in padding or not modeled."""
        if c == 0:
            return 0
        if depth > 32:
            return None
        kind = d[0]
        if kind == "a":
            sized = self.describe(d[1])
            host_step = self.host_size(d[1])
            if isinstance(sized, str) or host_step is None or sized[0] <= 0:
                return None
            index, rest = divmod(c, sized[0])
            if index > d[2] or (index == d[2] and rest):
                return None
            inner = self.host_at(d[1], rest, depth + 1)
            return None if inner is None else index * host_step + inner
        if kind != "r":
            return None
        lay = self.get(d[1])
        if isinstance(lay, str):
            return None
        placed = self.records[d[1]][11]
        for start, size, entry, payload, index in lay["entries"]:
            if not start <= c < start + size:
                continue
            if entry == "base":
                inner = self.host_at(("r", payload), c - start, depth + 1)
                return None if inner is None or placed[1][index] < 0 else placed[1][index] // 8 + inner
            if entry == "field":
                inner = self.host_at(payload[1], c - start, depth + 1)
                return None if inner is None or placed[2][index] < 0 else placed[2][index] // 8 + inner
            return None
        return placed[0] if c == lay["size"] else None

    def compare(self, d, size, r, offset, extent, alike=False):
        """How a read as r, over extent from offset, of the object of description d a pointer shows, of size bytes
        or None where it points into objects of d of no known count, lays out: None where each scalar r reads meets
        the same of the object's on the host as on the console; else (the read's scalar, the object's it meets on the
        console, those it meets on the host) of the first that differs; or a reason the read is not modeled. A scalar
        of r's that no code names is none it reads. With alike, where d is only a pointer's type and no object's, a
        scalar differs only where it meets one datum of d's on the console, as the same pointer's or value's bytes:
        else the pointer's type is not its object's there, whichever the object's is."""
        if offset is None:
            return "at an offset that is not constant"
        if alike and self.related(d, r):
            # A cast within a class hierarchy, down or across: the pointer's type says only that its object is of
            # the base they share, which both lay out alike.
            return None
        if offset == 0 and extent[0] in ("none", "at") and (extent[0] == "none" or extent[1] == 0) and \
                self.member_of(d, r):
            # An object read as a union that has a member of its type: the union holds it, at its start on both.
            return None
        sized = self.describe(r)
        if isinstance(sized, str):
            return sized
        step, host_step = sized[0], self.host_size(r)
        if host_step is None:
            return "a type the walk did not see"
        if step <= 0:
            return None
        if d[0] != "r" and size is None:
            d = ("a", d, 1 << 30)
        if offset:
            # The offset is the code's bytes, as its pointer's arithmetic counts them on the host; where the host
            # puts the object's member there as the console does, it is the same member on both.
            at = self.host_at(d, offset)
            if at != offset:
                return _MOVED if at is not None else "at an offset inside a member"
        kind = extent[0]
        if kind in ("none", "bytes"):
            if kind == "bytes" and extent[2]:
                return "a copy into a member"
            elements = (0,)
        elif kind == "at":
            if extent[1] < 0:
                return "before the pointer"
            elements = (extent[1],)
        else:
            whole = self.describe(d)
            count = (whole[0] - offset) // step if size is not None and not isinstance(whole, str) else 2
            elements = range(max(1, min(count, 16)))
        for element in elements:
            console, host = offset + element * step, offset + element * host_step
            mine, theirs, placed = [], [], []
            for found in (self.leaves(r, console, host, console, console + step, mine, used=True),
                          self.leaves(d, 0, 0, console, console + step, theirs),
                          self.leaves(d, 0, 0, host, host + host_step, placed, host=True)):
                if found is not None:
                    return found
            for leaf in mine:
                c, s, h, n = leaf[:4]
                on_console = [x for x in theirs if x[0] < c + s and x[0] + x[1] > c]
                on_host = [x for x in placed if x[2] < h + n and x[2] + x[3] > h]
                if not on_console and not on_host:
                    continue  # past the object on both, or in its padding on both
                if any(x[:4] == (c, s, h, n) for x in on_console if x in on_host):
                    continue  # a member of the object's at the same bytes on both, a union's among others
                if set(on_console) == set(on_host) and s == n and \
                        all(x[1] == x[3] and x[2] - x[0] == h - c for x in on_console):
                    continue  # bytes the host places as the console does, whatever their types
                if alike and not (len(on_console) == 1 and _datum(leaf, on_console[0])):
                    continue
                return leaf, tuple(on_console), tuple(on_host)
        return None

    def member_of(self, d, r):
        """Whether r is a union one of whose members is of description d."""
        if r[0] != "r" or r[1] not in self.records or not self.records[r[1]][3]:
            return False
        if d[0] == "r" and not d[1]:
            return False
        same = (lambda x: x[0] == "r" and bool(x[1]) and _usr(x[1]) == _usr(d[1])) \
            if d[0] == "r" else (lambda x: x == d)
        return any(same(field[1]) for field in self.records[r[1]][8])

    def bases(self, key):
        """A record's key with its bases', theirs and so on."""
        found = self.lineage.get(key)
        if found is not None:
            return found
        self.lineage[key] = found = {key}
        lay = self.get(key)
        if not isinstance(lay, str):
            for entry in lay["entries"]:
                if entry[2] == "base":
                    found |= self.bases(entry[3])
        return found

    def related(self, a, b):
        """Whether two descriptions are records of one hierarchy: one derives from the other, or both from a base."""
        return a[0] == "r" and b[0] == "r" and bool(self.bases(a[1]) & self.bases(b[1]))

    def resolve(self, key, offset, path=(), shadow=frozenset()):
        """(designator, remainder, note) for the field at a byte offset, or a reason."""
        lay = self.get(key)
        if isinstance(lay, str):
            return lay
        if offset == lay["size"] and not path:
            return "the record's end"
        if offset >= lay["size"]:
            return "beyond the record" if not path else "beyond a field's record"
        best = None
        for start, size, kind, payload, _ in lay["entries"]:
            if start <= offset < start + size:
                if kind == "field" and best is not None and best[2] == "field":
                    continue
                best = (start, size, kind, payload)
                if kind != "base":
                    break
        if best is None:
            return "padding"
        start, size, kind, payload = best
        rel = offset - start
        if kind == "vptr":
            return "the vtable pointer"
        if kind == "bits":
            return "a bit-field"
        if kind == "base":
            return self.resolve(payload, rel, path, shadow | lay["own"])
        fname, d = payload
        if path and not fname:
            pass
        if fname and not path and fname in shadow:
            return "a base's field a derived class's field hides"
        return self._into(d, rel, path + ((fname,) if fname else ()))

    def _into(self, d, rel, path):
        if d[0] == "a":
            sized = self.describe(d[1])
            if isinstance(sized, str):
                return sized
            esize = sized[0]
            if esize <= 0:
                return "an array of empty elements"
            index, rem = divmod(rel, esize)
            path = path + (f"[{index}]",)
            if rem == 0 and d[1][0] != "r":
                return path, 0, ""
            return self._into(d[1], rem, path)
        if d[0] == "r":
            found = self.resolve(d[1], rel, path)
            if isinstance(found, str) and found in ("the record's end",):
                return path, rel, "inside a field"
            return found
        if rel == 0:
            return path, 0, ""
        return path, rel, "inside a field"


def _designator(path):
    out = ""
    for part in path:
        if part.startswith("["):
            out += part
        else:
            out += ("." if out else "") + part
    return out


class Result:
    SECTIONS = (("left", "raw offsets left as they are"),
                ("untyped", "raw offsets into a pointer of no type, for a review to name the record of"),
                ("sizes", "sizes in the console's bytes of whole records, left as they are"),
                ("vptrs", "records with a vtable pointer, as the console lays them out"),
                ("unaligned", "aggregates of static storage the alignment rule leaves as they are"),
                ("neighbors", "casts of a variable's address to a pointer to a larger type, which read past it"),
                ("in_bounds", "such casts [rewrite.layout] in_bounds names, which a review found stay in the variable"),
                ("stale", "[rewrite.layout] in_bounds entries that name no such cast"),
                ("punned", "objects read as a type the host lays out otherwise, where the console's layouts agree"),
                ("retyped", "such objects of static storage the pass declares as the type they are read as"),
                ("punned_reviewed", "such reads [rewrite.layout] punned names, which a review found safe"),
                ("typed", "members read through another view of their object, which [rewrite.layout] data types as "
                          "the data's type: read as it"),
                ("typed_reviewed", "such reads [rewrite.layout] data types as the type they read, or as one with the "
                                   "same scalar at the same bytes on both"),
                ("strides", "steps past a record by the console's size of it, which the pass names by sizeof"),
                ("offsets_named", "counts of bytes into a parameter's object that the host's layout moves, which the "
                                  "pass names by the field each caller's object holds there on the console"),
                ("punned_stale", "[rewrite.layout] punned entries that name no such read"),
                ("data_stale", "[rewrite.layout] data entries that name no such read"),
                ("punned_port", "such reads in the port's text, which its author writes for the host"),
                ("punned_left", "reads of an object as another type the pass does not model"),
                ("counts_named", "counts of bytes over objects the host sizes otherwise, which the pass names by "
                                 "sizeof, and a run of a record's members by offsetof"),
                ("counts_unproven", "such counts the pass cannot prove count whole objects"),
                ("counts_reviewed", "such counts [rewrite.layout] bytes names, which a review found count the "
                                    "console's bytes"),
                ("counts_stale", "[rewrite.layout] bytes entries that name no such count"),
                ("count_wrappers", "functions that give their own pointer and count to a function that takes a "
                                   "count of bytes, which [rewrite.layout] byte_counts does not name"),
                ("pools", "functions that allocate from a pool [rewrite.layout] pools names, or give their own size to "
                          "one"),
                ("pools_said", "allocations from a pool of a record the host sizes otherwise, before which the pass "
                               "says the console's size"),
                ("pools_left", "such allocations the pass cannot say the size of"),
                ("pools_other", "allocations from a pool of a size that is not one record's, an array's or one "
                                "computed, which the pool counts as the host's bytes"),
                ("inlines", "functions a source file defines inline and its class or a header declares otherwise, "
                            "made ordinary so that other units link them and their class's vtable"),
                ("inlines_left", "such functions left inline, defined in more than one file"))
    # What sl_port.py rewrite --faults fails on: a read past a variable the port neither overrides nor reviewed, an
    # object read as a type the host lays out otherwise that the pass neither retypes nor types by the data list and no
    # review names, and a review or a data entry of a cast or a read the decompilation no longer has.
    # And a count of bytes over objects the host sizes otherwise that the pass can neither name by sizeof nor finds
    # built on it, which no review names.
    FAULTS = ("neighbors", "stale", "punned", "punned_stale", "data_stale", "counts_unproven", "counts_stale")

    def __init__(self):
        self.edits = {}
        self.counts = {}
        self.includes = {}  # {file holding an edit: the headers it and each unit that reads it include first}
        self.left = []  # (file, offset, reason)
        self.untyped = []  # (file, offset, the offset's text)
        self.sizes = []  # (file, offset, record, size, call)
        self.vptrs = []  # (file, offset, record, vptr, size)
        self.unaligned = []  # (file, offset, variable, reason)
        self.neighbors = []  # (file, offset, variable, what it is read as, its in_bounds entry)
        self.in_bounds = []  # the same
        self.stale = []  # (None, 0, the entry)
        self.punned = []  # (file, offset, what differs, why the pass does not retype it, its punned entry)
        self.retyped = []  # (file, offset, variable, the type it is declared as)
        self.punned_reviewed = []  # (file, offset, what differs, its punned entry)
        self.strides = []  # (file, offset, the step, the record)
        self.offsets_named = []  # (file, offset, the count to its new text, the calls)
        self.punned_stale = []  # (None, 0, the entry)
        self.typed = []  # (file, offset, the read's text to its new text, its data entry)
        self.typed_reviewed = []  # (file, offset, what, its data entry)
        self.data_stale = []  # (None, 0, the entry)
        self.punned_left = []  # (file, offset, what, why it is not modeled)
        self.punned_port = []  # (file, offset, what differs)
        self.counts_named = []  # (file, offset, the function called, the object, the count to its new text)
        self.counts_unproven = []  # (file, offset, the function called, the object, the count, why, its bytes entry)
        self.counts_reviewed = []  # the same
        self.counts_stale = []  # (None, 0, the entry)
        self.count_wrappers = []  # (file, offset, the function and its roles, the function it calls)
        self.pools = []  # (file, offset, the function, its size argument): None and 0 for a function pools names
        self.pools_said = []  # (file, offset, the record, its sizes, the allocator)
        self.pools_left = []  # (file, offset, the record, its sizes, why)
        self.pools_other = []  # (file, offset, the allocator, the size's text)
        self.inlines = []  # (file, offset, the function)
        self.inlines_left = []  # (file, offset, the function and why)


def solve(facts, conf):
    records = {}
    sites = {}
    untyped = {}
    sizes = {}
    aligns = {}
    neighbors = {}
    derefs = {}
    inlines = {}
    named = set()
    for fact in facts:
        if fact[0] == "REC":
            _keep_record(records, fact)
        elif fact[0] == "SITE":
            sites.setdefault((fact[1], fact[2], fact[3]), fact)
        elif fact[0] == "UNTYPED":
            untyped.setdefault((fact[1], fact[2]), fact[3])
        elif fact[0] == "SIZE":
            sizes.setdefault((fact[1], fact[2], fact[3]), fact)
        elif fact[0] == "ALIGN":
            # A template's text, aligned by its own declaration, is also an instantiation's, which is listed.
            found = aligns.get((fact[1], fact[2]))
            if found is None or (found[3] is None and fact[3] is not None):
                aligns[(fact[1], fact[2])] = fact
        elif fact[0] == "NEIGHBOR":
            neighbors.setdefault((fact[1], fact[2]), fact)
        elif fact[0] == "FIELD":
            named.add((fact[1], fact[2]))
        elif fact[0] == "DEREF":
            derefs.setdefault((fact[1], fact[2]), fact)
        elif fact[0] == "INLINE":
            inlines.setdefault(fact[1], set()).add(fact[2:])
    layouts = _Layouts(records, named)
    result = Result()
    counts = result.counts
    result.untyped = [(file, offset, f"void * + {untyped[file, offset]:#x}") for file, offset in sorted(untyped)]
    edits = {}
    for where in sorted(sites, key=lambda w: (w[0], w[1], w[2] or 0)):
        _, file, offset, begin, end, key, spelling, form, value, scale, text, tmpl = sites[where]
        if key is None:
            result.left.append((file, offset, f"{spelling} + {value:#x}: {form}"))
            continue
        if begin is None:
            result.left.append((file, offset, f"{spelling} + {value:#x}: {text}"))
            continue
        if tmpl:
            result.left.append((file, offset, f"{spelling} + {value:#x}: in a template"))
            continue
        found = layouts.resolve(key, value)
        lay = layouts.get(key)
        name = lay["name"] if not isinstance(lay, str) else spelling
        if isinstance(found, str):
            result.left.append((file, offset, f"{spelling or name} + {value:#x}: {found}"))
            continue
        path, rem, note = found
        if not spelling:
            result.left.append((file, offset, f"{value:#x}: a record with no name to spell"))
            continue
        if form == "int":
            result.left.append((file, offset, f"{spelling} + {value:#x}: an integer's sum, {_designator(path)}"))
            continue
        designator = _designator(path)
        if note or rem:
            # Inside a scalar: the host's field differs in size or byte order, so no name says the same thing.
            result.left.append((file, offset, f"{spelling} + {value:#x}: inside {designator}, at {rem:#x}"))
            continue
        if form == "index":
            if scale <= 0:
                result.left.append((file, offset, f"{spelling} + {value:#x}: an index of an empty element"))
                continue
            new = f"__builtin_offsetof({spelling}, {designator})" + (f" / {scale}" if scale > 1 else "")
            counts["indexes named"] = counts.get("indexes named", 0) + 1
        else:
            new = f"__builtin_offsetof({spelling}, {designator})"
            counts["offsets named"] = counts.get("offsets named", 0) + 1
        edits.setdefault(file, []).append((begin, end, f"({new})".encode()))
    for where in sorted(sizes, key=lambda w: (w[0], w[1], w[2] or 0)):
        _, file, offset, begin, end, key, spelling, value, call, arity = sizes[where]
        lay = layouts.get(key)
        if isinstance(lay, str) or lay["size"] <= 0 or value % lay["size"]:
            continue
        count = value // lay["size"]
        if spelling and (call in _ALLOCATORS or call in conf["allocators"]) and (count == 1 or arity == 1):
            # A whole number of records from an allocator of one argument: an array of them.
            edits.setdefault(file, []).append(
                (begin, end, (f"sizeof({spelling})" if count == 1 else f"({count} * sizeof({spelling}))").encode()))
            counts["sizes named"] = counts.get("sizes named", 0) + 1
            continue
        # Given to a function not known to allocate, or more than one record to an allocator of more arguments: a size
        # the host's records may outgrow, which no rule here can name.
        size = f"{value:#x}" if count == 1 else f"{value:#x}, {count} records"
        result.sizes.append((file, offset, spelling or lay["name"], size, call))
    placed = set()
    for where in sorted(aligns):
        _, file, offset, at, text, name, size, reason = aligns[where]
        if reason is not None:
            result.unaligned.append((file, offset, name, f"{size:#x} bytes, {reason}"))
            continue
        if (file, at) in placed:
            continue
        placed.add((file, at))
        edits.setdefault(file, []).append((at, at, text))
        counts["aggregates aligned"] = counts.get("aggregates aligned", 0) + 1
    # A value read at the start of the record a pointer points at, `*(u16 *)entry`, where the console's record starts
    # with a field of the value's size and kind and the host's puts that field elsewhere, past its vtable pointer: the
    # field named, as a raw offset is.
    starts = set()
    for where in sorted(derefs):
        _, file, offset, begin, end, key, spelling, size, element, text, tmpl = derefs[where]
        if tmpl or not spelling:
            continue
        found = layouts.resolve(key, 0)
        if isinstance(found, str) or found[1] or found[2]:
            continue
        first = []
        if layouts.leaves(("r", key), 0, 0, 0, size, first) is not None or len(first) != 1:
            continue
        leaf = first[0]
        if not _datum((0, size, 0, size, "s", element, ""), leaf) or leaf[3] != size or leaf[2] == 0:
            continue
        edits.setdefault(file, []).append(
            (begin, end, f"((char *)({text}) + __builtin_offsetof({spelling}, {_designator(found[0])}))".encode()))
        starts.add((file, offset))
        counts["starts named"] = counts.get("starts named", 0) + 1
    # A variable the pass declares as the type it is read as is no longer read past.
    retyped = _punned(facts, conf, layouts, records, result, edits, starts)
    reviewed = {tuple(entry.split()): entry for entry in conf["in_bounds"]}
    named = set()
    for where in sorted(neighbors):
        _, file, offset, name, own, spelling, size, relative, function, usr = neighbors[where]
        key = (relative, function, name)
        if usr in retyped:
            continue
        entry = (file, offset, name, f"{own:#x} bytes, read as {spelling} of {size:#x}", " ".join(key))
        if key in reviewed:
            named.add(key)
            result.in_bounds.append(entry)
        else:
            result.neighbors.append(entry)
    for key in sorted(set(reviewed) - named):
        result.stale.append((None, 0, reviewed[key]))
    _counted(facts, conf, layouts, result, edits)
    _pools(facts, conf, layouts, records, result, edits)
    _inlines(inlines, result, edits)
    seen = set()
    for key in sorted(records):
        lay = layouts.get(key)
        if isinstance(lay, str) or not lay["dynamic"] or not lay["name"] or lay["name"] in seen:
            continue
        seen.add(lay["name"])
        place = key.rsplit("@", 1)[-1].rsplit(":", 1)
        if len(place) == 2 and place[1].isdigit():
            result.vptrs.append((place[0], int(place[1]), lay["name"], f"vptr {lay['vptr']:#x}",
                                 f"size {lay['size']:#x}"))
    result.edits = edits
    counts["records modeled"] = sum(1 for k in records if not isinstance(layouts.get(k), str))
    counts["records not modeled"] = sum(1 for k in records if isinstance(layouts.get(k), str))
    return result


# Inline definitions


def _inlines(inlines, result, edits):
    """Each function a source file defines inline where its first declaration is not: the definition made ordinary, so
    that its unit emits it, and its class's vtable where it is the key function, for every unit that links them, as
    CodeWarrior's weak copies were. One defined inline in more than one file is left, since each would then define
    it."""
    for usr in sorted(inlines):
        found = sorted(inlines[usr])
        files = {file for file, _, _, _ in found}
        for file, begin, end, name in found:
            if len(files) > 1:
                result.inlines_left.append((file, begin, f"{name}: defined inline in {len(files)} files"))
                continue
            edits.setdefault(file, []).append((begin, end, b""))
            result.inlines.append((file, begin, name))
            result.counts["inline definitions made ordinary"] = \
                result.counts.get("inline definitions made ordinary", 0) + 1


# Pools


def _pools(facts, conf, layouts, records, result, edits):
    """The console's size said before each allocation from a pool of a record the host sizes otherwise: a pool is a
    function [rewrite.layout] pools names or one that gives its own parameter to one as its size, so a class's
    operator new over a pool's allocator is one, and an allocation is a new-expression of a class whose operator new
    is one or a call of one given sizeof of the record as its size. The pool reads the size said and counts the
    console's bytes, so it fills where the console's filled."""
    counts = result.counts
    named = dict(_pool(entry) for entry in conf["pools"])
    passes = set()
    allocations = {}
    asked = {}
    for fact in facts:
        if fact[0] == "PASS":
            passes.add(fact[1:])
        elif fact[0] in ("NEW", "SIZED"):
            # Seen once for each unit that parses the line; a macro's allocations share its use's place, so each is
            # its record's and its allocator's there.
            record = fact[7] if fact[0] == "NEW" else fact[8]
            allocations.setdefault((fact[1], fact[2], fact[3], fact[5], str(record)), fact)
        elif fact[0] == "ASKED":
            asked.setdefault((fact[1], fact[2], fact[3], fact[5]), fact)
    pools = {}  # USR: (name, the size argument's index, the file and offset of its definition, or None and 0)
    for _, _, _, callee, name, index, _, _ in passes:
        if named.get(name) == index:
            pools[callee] = (name, index, None, 0)
    grown = True
    while grown:
        grown = False
        for caller, caller_name, param, callee, _, index, file, offset in sorted(passes):
            if caller not in pools and callee in pools and pools[callee][1] == index:
                pools[caller] = (caller_name, param, file, offset)
                grown = True
    for name, index, file, offset in sorted(pools.values(), key=lambda p: p[0]):
        result.pools.append((file, offset, name, f"its size argument {index + 1}"))
    # By the place of each edit: a macro's body is one place for all its uses, each of which says the size it says.
    uses = {}  # (file, begin): the console's sizes of the records its uses allocate, None where not modeled
    said = {}  # (file, begin): [(end, the type's text, the console's size, the pools_said row)]
    for where in sorted(allocations, key=lambda w: (w[0], w[1], w[2] or 0, w[3], w[4])):
        fact = allocations[where]
        if fact[0] == "NEW":
            _, file, offset, begin, end, usr, name, key, spelling, why, edited, text = fact
            index = 0
        else:
            _, file, offset, begin, end, usr, name, index, key, spelling, why, edited, text = fact
        found = pools.get(usr)
        if found is None and fact[0] == "SIZED" and named.get(name) == index:
            found = (name, index, None, 0)
        if found is None or found[1] != index:
            continue
        lay = layouts.get(key)
        place = (edited, begin) if begin is not None else None
        if isinstance(lay, str):
            uses.setdefault(place, set()).add(None)
            result.pools_left.append((file, offset, spelling or "?", f"by {name}", f"not modeled: {lay}"))
            continue
        console = lay["size"]
        host = records[key][11][0]
        if console <= 0 or console == host:
            uses.setdefault(place, set()).add(host)
            counts["pool allocations of a record sized alike"] = \
                counts.get("pool allocations of a record sized alike", 0) + 1
            continue
        uses.setdefault(place, set()).add(console)
        counts["pool allocations of a record the host sizes otherwise"] = \
            counts.get("pool allocations of a record the host sizes otherwise", 0) + 1
        sizes = f"{console:#x} bytes on the console, {host:#x} on the host"
        if place is None or not (text or spelling):
            result.pools_left.append((file, offset, spelling or lay["name"], sizes,
                                      why or "a record with no name to spell"))
            continue
        said.setdefault(place, []).append((end, text or spelling, console,
                                           (file, offset, spelling, sizes, f"by {name}")))
    for place in sorted(said):
        rows = said[place]
        edited, begin = place
        if len(uses[place]) != 1 or len({row[:3] for row in rows}) != 1:
            # A macro's uses of records the console sizes apart: one size said before all of them is wrong for some.
            for row in rows:
                result.pools_left.append(row[3][:4] + ("in a macro whose uses allocate records of other console "
                                                       "sizes",))
            continue
        end, text, console, _ = rows[0]
        edits.setdefault(edited, []).append(
            (begin, begin, f"(sl_mem_console_size_next(sizeof({text}), {console:#x}), ".encode()))
        edits[edited].append((end, end, b")"))
        names = result.includes.setdefault(edited, [])
        if _POOL_HEADER not in names:
            names.append(_POOL_HEADER)
        for row in rows:
            result.pools_said.append(row[3])
            counts["pool sizes said"] = counts.get("pool sizes said", 0) + 1
    for where in sorted(asked):
        _, file, offset, usr, name, index, text = asked[where]
        found = pools.get(usr)
        if found is None and named.get(name) == index:
            found = (name, index, None, 0)
        if found is None or found[1] != index:
            continue
        result.pools_other.append((file, offset, name, text))
        counts["pool allocations of a size not one record's"] = \
            counts.get("pool allocations of a size not one record's", 0) + 1


# Counts of bytes


def _counted(facts, conf, layouts, result, edits):
    """Each call of a function that takes a count of bytes, judged: where a pointer it is given shows objects the host
    sizes otherwise than the console, a pointer or a record that holds one, the count must be of whole objects, and
    each of its terms the console's size of one divides is named by sizeof. A count built on sizeof stays; so does
    one over objects both size alike, bytes among them. Any other is a fault, or reviewed where [rewrite.layout]
    bytes names it."""
    counts = result.counts
    known = _byte_counts(conf)
    calls = {}
    wraps = {}
    for fact in facts:
        if fact[0] == "BYTES":
            calls.setdefault((fact[1], fact[2]), fact)
        elif fact[0] == "WRAPS":
            wraps.setdefault((fact[1], fact[2]), fact)
    reviewed = {tuple(entry.split(None, 2)): entry for entry in conf["bytes"]}
    named = set()

    def shown(levels):
        """Of what a pointer shows: (the console's size, the host's, the spelling) of the element the host sizes
        otherwise; 'alike' where it shows a type and none such; None where it shows bytes alone; or why it cannot be
        judged."""
        found = None
        typed = False
        for d, host, spelling in levels:
            size = layouts.describe(d)
            if isinstance(size, str):
                if size == "an incomplete record" or d[0] == "u":
                    continue  # a type the unit does not define: no object's size is known there
                return f"{spelling or 'a record'} is not modeled: {size}"
            if size[0] == host:
                typed = typed or host > 1
                continue
            if found is not None and found[:2] != (size[0], host):
                return f"bytes read as {found[2]} and as {spelling}, which the host sizes apart"
            found = found or (size[0], host, spelling, d)
        return found or ("alike" if typed else None)

    def run(key, start, total, first):
        """The run of a record's members a count of total bytes covers from the console's offset start, where it is
        not of whole objects: ('alike',) where the host's run is as long; ('edit', the count that names it, what it
        shows, the host's length); or why the pass cannot name it."""
        lay = layouts.get(key)
        if isinstance(lay, str):
            return f"a run of the members of a record that is not modeled: {lay}"
        name = lay["name"]
        d = ("r", key)
        end = start + total
        begun = f"{name}.{first}" if first else name
        if end > lay["size"]:
            return f"{total:#x} bytes from {begun}, which run past the console's {lay['size']:#x} of {name}"
        if end == lay["size"]:
            end_text, ended = f"sizeof({name})", "its end"
        else:
            found = layouts.resolve(key, end)
            if isinstance(found, str):
                return f"{total:#x} bytes from {begun}, which end in {found}"
            if found[1] or found[2]:
                return f"{total:#x} bytes from {begun}, which end inside {name}.{_designator(found[0])}"
            end_text, ended = f"__builtin_offsetof({name}, {_designator(found[0])})", _designator(found[0])
        host_start, host_end = layouts.host_at(d, start), layouts.host_at(d, end)
        if host_start is None or host_end is None:
            return f"{total:#x} bytes from {begun}, where the host's layout of {name} is not known"
        # The same members on both: each base, field and vtable pointer that begins in the run on one begins in it on
        # the other, since the host puts a vtable pointer first and the console among the fields.
        placed = layouts.records[key][11]
        for at, size, kind, _, index in lay["entries"]:
            if not size:
                continue
            on_host = 0 if kind == "vptr" else (placed[1] if kind == "base" else placed[2])[index]
            if on_host < 0:
                return f"{total:#x} bytes from {begun}, where the host's layout of {name} is not known"
            if (start <= at < end) != (host_start <= on_host // 8 < host_end):
                return f"{total:#x} bytes from {begun}, a run the host puts other members in"
        if host_end - host_start == total:
            return ("alike",)
        if not name:
            return "a record with no name to spell"
        text = end_text if not start else f"({end_text} - __builtin_offsetof({name}, {first}))"
        return "edit", text, f"{begun} to {ended}", host_end - host_start

    def run_of(found, objects, total):
        """The run of members a call's constant count covers, as run gives it, or None where the count is of whole
        objects or of none the pass sees: past the member a pointer is the address of, or short of the record it
        points at."""
        runs = []
        for item, entity in zip(found, objects):
            runs.append(None)
            if entity is not None:
                sized = layouts.describe(entity[-1])
                if not isinstance(sized, str) and total > sized[0]:
                    if entity[0] == "v":
                        return f"{total:#x} bytes from {entity[1]}, an object of the console's {sized[0]:#x}"
                    lay = layouts.get(entity[1])
                    starts = [] if isinstance(lay, str) else \
                        [entry[0] for entry in lay["entries"] if entry[2] == "field" and entry[3][0] == entity[2]]
                    if len(starts) != 1:
                        return f"{total:#x} bytes from {entity[2]}, a member its record's layout does not place"
                    runs[-1] = run(entity[1], starts[0], total, entity[2])
                    continue
            if isinstance(item, tuple) and item[3][0] == "r" and total < item[0]:
                runs[-1] = run(item[3][1], 0, total, "")
        made = [item for item in runs if item is not None]
        if not made:
            return None
        for item in made:
            if isinstance(item, str):
                return item
        if len({item[3] if item[0] == "edit" else total for item in made}) > 1:
            return "a copy between two runs of members the host sizes apart"
        # What the other pointer shows must keep its size where the run does, and be a run as long where it does not.
        others = [item for item, mine in zip(found, runs) if mine is None]
        if made[0][0] == "edit" and others:
            return "a copy between a run of a record's members, which the host sizes otherwise, and other objects"
        if any(isinstance(item, tuple) for item in others):
            return "a copy between a run of a record's members and objects the host sizes otherwise"
        return made[0]

    # Each call's object, and each local variable its count is: the calls that take it.
    objects = {}
    uses = {}
    for where in sorted(calls):
        _, file, offset, kind, name, function, pointers, terms, text, relative, entities, total = calls[where]
        found = [shown(levels) for levels in pointers]
        reasons = [item for item in found if isinstance(item, str) and item != "alike"]
        differing = [item for item in found if isinstance(item, tuple)]
        members = run_of(found, entities, total) if total is not None and not reasons else None
        if members is not None:
            objects[where] = ("run", members)
        elif reasons:
            objects[where] = reasons[0]
        elif not differing:
            objects[where] = None
            key = "byte counts over objects the host sizes alike" if "alike" in found else \
                "byte counts over bytes of no type"
            counts[key] = counts.get(key, 0) + 1
        elif len({item[:2] for item in differing}) > 1:
            objects[where] = f"a copy between {differing[0][2]} and {differing[1][2]}, which the host sizes apart"
        elif "alike" in found:
            objects[where] = f"a copy between {differing[0][2]} and objects that keep their size"
        else:
            objects[where] = differing[0][:3] + (None in found,)
            for term in terms:
                if term[0] == "var":
                    uses.setdefault((term[2], term[3]), []).append(differing[0][:2])

    def name_of(count, spelling):
        return f"sizeof({spelling})" if count == 1 else f"({count} * sizeof({spelling}))"

    def judge(terms, function, size, spelling, out):
        """Why a count's terms are not of whole objects of the console's size, or None, their edits added to out; and
        whether any term is other than sizeof's."""
        if not terms:
            return "no count", False
        other = False
        for term in terms:
            kind = term[0]
            if kind == "sizeof":
                continue
            other = other or kind != "param"
            if kind in ("lit", "mul", "shl"):
                value = term[-1]
                if value % size:
                    return f"{value:#x} is not a whole number of the console's {size:#x} bytes of {spelling}", other
                if not spelling:
                    return "a record with no name to spell", other
                if kind == "shl":
                    out.append((term[1], term[2], term[2], "("))
                    out.append((term[1], term[3], term[4], f") * {name_of(value // size, spelling)}"))
                elif value:
                    out.append((term[1], term[2], term[3], name_of(value // size, spelling)))
            elif kind == "fixed":
                return f"{term[1]:#x} {term[2]}", other
            elif kind == "param":
                # The count a function that takes one was given: its callers' calls are judged.
                roles = known.get(function, "")
                if term[1] >= len(roles) or roles[term[1]] != "n":
                    return f"{term[2]}, the function's parameter", True
            elif kind == "var":
                taken = uses.get((term[2], term[3]), [])
                if len(set(taken)) > 1:
                    return f"{term[1]}, a variable that counts objects of two sizes", other
                if len(taken) != term[4]:
                    return f"{term[1]}, a variable the function reads elsewhere too", other
                why, _ = judge(term[5], function, size, spelling, out)
                if why is not None:
                    return f"{term[1]}: {why}", other
            else:
                return term[1], other
        return None, other

    placed = {}
    for where in sorted(calls):
        _, file, offset, kind, name, function, pointers, terms, text, relative, entities, total = calls[where]
        counts["byte counts, calls"] = counts.get("byte counts, calls", 0) + 1
        found = objects[where]
        if found is None:
            continue
        new = []
        bare = False
        if isinstance(found, str):
            why, spelling = found, "bytes"
        elif found[0] == "run":
            members = found[1]
            why, spelling = None, "a run of members"
            if isinstance(members, str):
                why = members
            elif members[0] == "alike":
                key = "byte counts over a run of members the host sizes alike"
                counts[key] = counts.get(key, 0) + 1
                continue
            elif len(terms) != 1 or terms[0][0] != "lit":
                why = "a run of a record's members, counted " + \
                    (terms[0][2] if len(terms) == 1 and terms[0][0] == "fixed" else "by more than a constant")
            else:
                spelling = members[2]
                new.append((terms[0][1], terms[0][2], terms[0][3], members[1]))
            if why is None and kind != "decomp":
                why = "in the port's text"
        else:
            size, host, spelling, bare = found
            why, other = judge(terms, function, size, spelling, new)
            if why is None and not other:
                key = "byte counts built on sizeof already, or the function's own"
                counts[key] = counts.get(key, 0) + 1
                continue
            if why is None and kind != "decomp":
                why = "in the port's text"
            if why is None and total is not None and not total % size:
                # A count the host makes longer must stay in each object a pointer is the address of.
                for entity in entities:
                    room = layouts.host_size(entity[-1]) if entity is not None else None
                    if room is not None and total // size * host > room:
                        why = f"{total // size * host:#x} bytes on the host, past the {room:#x} of {entity[-2]}"
        if why is None:
            before = dict(placed)
            for target, begin, end, new_text in new:
                if placed.setdefault((target, begin, end), new_text) != new_text:
                    why = "a term two counts name apart"
            if why is not None:
                placed = before
        if why is None:
            key = "byte counts over a run of members, named by offsetof" if found[0] == "run" else \
                "byte counts named by sizeof"
            counts[key] = counts.get(key, 0) + 1
            result.counts_named.append((file, offset, name, spelling + (", the other pointer's bytes of no type"
                                                                        if bare else ""), text))
            continue
        key = (relative, function, f"{name}: {text}")
        entry = (file, offset, name, spelling, text, why, " ".join(key))
        if key in reviewed:
            named.add(key)
            result.counts_reviewed.append(entry)
            counts["byte counts reviewed"] = counts.get("byte counts reviewed", 0) + 1
        else:
            result.counts_unproven.append(entry)
            counts["byte counts not proven"] = counts.get("byte counts not proven", 0) + 1
    for (target, begin, end), new_text in sorted(placed.items()):
        edits.setdefault(target, []).append((begin, end, new_text.encode()))
    for key in sorted(set(reviewed) - named):
        result.counts_stale.append((None, 0, reviewed[key]))
    for where in sorted(wraps):
        _, function, roles, callee, file, offset = wraps[where]
        if function not in known:
            result.count_wrappers.append((file, offset, f"{function}({', '.join(roles)})", callee))


# Objects read as another type


_FLOATS = ("float", "double", "long double")


def _leaf_text(leaf):
    return leaf[6] or leaf[5] or "the value"


def _differs(leaf, on_console, on_host):
    """What a read's scalar meets on the console and on the host, where the two differ."""
    console = " and ".join(_leaf_text(x) for x in on_console) or "nothing of it"
    host = " and ".join(_leaf_text(x) for x in on_host) or "nothing of it"
    return f"{_leaf_text(leaf)} ({leaf[5]}) at {leaf[0]:#x}, {leaf[2]:#x} on the host, is {console} on the console " \
           f"and {host} on the host"


def _datum(a, b):
    """Whether two scalars are one datum on the console: the same bytes, both pointers or both values of one kind."""
    return a[0] == b[0] and a[1] == b[1] and a[4] == b[4] and (a[5] in _FLOATS) == (b[5] in _FLOATS)


def _key(place, function, what):
    return place[2], (function or "").replace(" ", ""), what


def _float_text(bits, size, what):
    """The shortest literal of a float of size bytes whose bits are bits, or _Unsound where it is no finite value."""
    if size not in (4, 8):
        raise _Unsound(f"{what} read as a float of {size} bytes")
    form = "<f" if size == 4 else "<d"
    raw = bits.to_bytes(size, "little")
    value = struct.unpack(form, raw)[0]
    if value != value or value in (float("inf"), float("-inf")):
        raise _Unsound(f"{what}, {bits:#x}, read as a float that is no finite value")
    for digits in range(1, 18):
        text = f"{value:.{digits}g}"
        try:
            if struct.pack(form, float(text)) == raw:
                break
        except OverflowError:
            continue  # rounded past the largest float
    if "e" in text and 1e-4 <= abs(value) < 1e16:
        text = format(decimal.Decimal(text), "f")  # 1.6e+02 as 160
    if "." not in text and "e" not in text:
        text += ".0"
    return text + ("f" if size == 4 else "")


class _Retype:
    """Whether a variable of static storage can be declared as the one type the code reads it as, and the edits that
    do it: its declarations' type, its initializer's values placed as that type's, and the header of the type."""

    def __init__(self, layouts, records, headers):
        self.layouts = layouts
        self.records = records
        self.headers = headers

    def check(self, usr, d, reads, uses, declarations):
        """(edits {original: [(begin, end, bytes)]}, includes {original: [name]}, the type's name) or a reason."""
        if not declarations:
            return "no declaration the walk saw"
        if uses - {read[0] for read in reads}:
            return "used otherwise than as the reads show"
        if not all(read[4] for read in reads):
            return "passed to code the walk does not follow"
        types = {read[1] for read in reads}
        if len(types) != 1:
            return "read as more than one type"
        r = next(iter(types))
        if r[0] != "r" or any(read[2] != 0 or read[3] not in (("none",), ("at", 0)) for read in reads):
            return "read at an offset or as an array"
        lay = self.layouts.get(r[1])
        whole = self.layouts.describe(d)
        if isinstance(lay, str) or isinstance(whole, str):
            return lay if isinstance(lay, str) else whole
        if lay["size"] != whole[0]:
            return "of another size on the console than the type it is read as"
        if not lay["name"]:
            return "read as a type with no name"
        definition = r[1].rsplit("@", 1)[-1].rsplit(":", 1)[0] if "@" in r[1] else None
        edits = {}
        includes = {}
        inits = [found for found in declarations if found[4] is not None]
        array = d[0] == "a"
        for _, _, _, span, init in declarations:
            if isinstance(span, str):
                return span
            if span is None:
                return "a declaration of no type"
            edits.setdefault(span[0], []).append((span[1], span[2], lay["name"].encode() + (b" " if array else b"")))
            if array != (len(span) == 5):
                return "declared as an array and as no array"
            if array:
                # An array keeps its name's meaning, its first element's address: one element of the type it is read
                # as, whose size the console's array has.
                edits[span[0]].append((span[3], span[4], b"[1]"))
            if definition != span[0]:
                name = self.headers.get(definition)
                if name is None:
                    return "a type whose header no unit includes by a name"
                includes[span[0]] = [name]
        if len(inits) > 1:
            return "more than one initializer"
        if inits:
            init = inits[0][4]
            if isinstance(init, str):
                return init
            text = self.convert(d, r, init[3])
            if not isinstance(text, bytes):
                return text
            edits.setdefault(init[0], []).append((init[1], init[2], b"{ " + text + b" }" if array else text))
        return edits, includes, lay["name"]

    def convert(self, d, r, values):
        """The text of an initializer of type r that puts each value an initializer of d has where the console has
        it, as bytes; or why none does."""
        mine, theirs = [], []
        for found in (self.layouts.leaves(d, 0, 0, 0, 1 << 40, mine), self.layouts.leaves(r, 0, 0, 0, 1 << 40, theirs)):
            if found is not None:
                return found
        by_host = {(leaf[2], leaf[3]): leaf for leaf in mine}
        placed = {}
        for host, size, text, *value in values:
            leaf = by_host.get((host, size))
            if leaf is None:
                return "a value at a place of its type the layouts do not show"
            placed[(leaf[0], leaf[1])] = (leaf, text, value[0] if value else None)
        targets = {(leaf[0], leaf[1]): leaf for leaf in theirs}
        for at, (leaf, text, _) in placed.items():
            if text is not None and at not in targets:
                return f"a value of {_leaf_text(leaf)} where the type read has no member"
        try:
            return self.spell(r, 0, placed, 0).encode()
        except _Unsound as why:
            return str(why)

    def spell(self, d, c, placed, depth):
        if depth > 32:
            raise _Unsound("nested too deep")
        kind = d[0]
        if kind in ("s", "p"):
            found = placed.get((c, d[1]))
            if found is None or found[1] is None:
                return "0"
            leaf, text, value = found
            if leaf[5] == d[4]:
                return text
            if leaf[4] == kind and not (kind == "s" and (leaf[5] in _FLOATS or d[4] in _FLOATS)):
                return f"({d[4]})({text})"
            # A word the console holds as an integer or a pointer, read as another scalar of its size: its bits.
            if value is None or leaf[1] != d[1] or leaf[5] in _FLOATS:
                raise _Unsound(f"{_leaf_text(leaf)} ({leaf[5]}) read as {d[4]}")
            bits = value & ((1 << (8 * d[1])) - 1)
            if kind == "p":
                raise _Unsound(f"{_leaf_text(leaf)} ({leaf[5]}), {bits:#x}, read as a pointer")
            if d[4] in _FLOATS:
                return _float_text(bits, d[1], f"{_leaf_text(leaf)} ({leaf[5]})")
            return f"({d[4]}){bits:#x}"
        if kind == "a":
            step = self.layouts.describe(d[1])
            if isinstance(step, str):
                raise _Unsound(step)
            return "{ " + ", ".join(self.spell(d[1], c + i * step[0], placed, depth + 1) for i in range(d[2])) + " }"
        if kind != "r":
            raise _Unsound(f"a member of type {d[1]}")
        lay = self.layouts.get(d[1])
        if isinstance(lay, str):
            raise _Unsound(lay)
        if lay["dynamic"]:
            raise _Unsound("a type with a vtable pointer")
        rec = self.records[d[1]]
        parts = []
        for start, size, entry, payload, _ in lay["entries"]:
            if entry == "base":
                raise _Unsound("a type with a base")
            if entry == "bits":
                raise _Unsound("a type with a bit-field")
            if rec[3] and parts:
                # A union's initializer is its first member's: a value in another's bytes has no place in it.
                first = []
                self.layouts.leaves(lay["entries"][0][3][1], c, 0, c, c + lay["size"], first)
                kept = {(leaf[0], leaf[1]) for leaf in first}
                if any(text is not None and c <= at[0] < c + lay["size"] and at not in kept
                       for at, (_, text, _) in placed.items()):
                    raise _Unsound("a value in a union's member past its first")
                break
            parts.append(self.spell(payload[1], c + start, placed, depth + 1))
        return "{ " + ", ".join(parts) + " }" if parts else "{}"


class _Typer:
    """A member read through a pointer member's view of an object the port's data list says is of another type: the
    read spelled as that type's member at the same bytes on the console, `((T *)(p->member))->field`."""

    def __init__(self, layouts, records, headers):
        self.layouts = layouts
        self.records = records
        self.headers = headers
        self.names = None

    def named(self, name):
        """The key of the one record of a name, or a reason."""
        if self.names is None:
            self.names = {}
            for key in self.records:
                lay = self.layouts.get(key)
                if not isinstance(lay, str) and lay["name"]:
                    self.names.setdefault(lay["name"], set()).add(key)
        keys = self.names.get(name)
        if not keys:
            return "no record of that name the walk saw"
        if len({_usr(key) for key in keys}) != 1:
            return "a name more than one record has"
        return sorted(keys)[0]

    def type(self, mine, rkey, name, espan, bspan):
        """('reviewed',) where the read is the type's already or meets the same scalar at the same bytes on both;
        ('typed', the read's span, its new text, the header the file needs or None); or a reason."""
        tkey = self.named(name)
        if tkey not in self.records:
            return tkey
        if _usr(tkey) == _usr(rkey):
            return ("reviewed",)
        pairs = []
        for leaf in mine:
            theirs = []
            found = self.layouts.leaves(("r", tkey), 0, 0, leaf[0], leaf[0] + leaf[1], theirs)
            if found is not None:
                return found
            same = [x for x in theirs if _datum(leaf, x) and (leaf[4] != "p" or x[5] == leaf[5])]
            if len(same) != 1:
                return f"no one member of it is {_leaf_text(leaf)}'s datum on the console"
            pairs.append((leaf, same[0]))
        if all((x[2], x[3]) == (leaf[2], leaf[3]) for leaf, x in pairs):
            return ("reviewed",)
        if len(pairs) != 1:
            return "a read of more than one scalar, which no one member of it spells"
        x = pairs[0][1]
        if not x[6]:
            return "a member with no name to spell"
        if isinstance(espan, str):
            return f"a read {espan}"
        if isinstance(bspan, str):
            return f"a pointer {bspan}"
        if bspan[0] != espan[0] or not espan[1] <= bspan[1] <= bspan[2] <= espan[2]:
            return "a pointer spelled apart from its read"
        new = f"(({name} *)({bspan[3].decode('latin-1')}))->{x[6]}"
        definition = tkey.rsplit("@", 1)[-1].rsplit(":", 1)[0]
        include = None
        if definition != espan[0]:
            include = self.headers.get(definition)
            if include is None:
                return "a type whose header no unit includes by a name"
        return "typed", espan, new, include


def _punned(facts, conf, layouts, records, result, edits, starts):
    """Objects read as a type the host lays out otherwise: arguments a callee reads as another type, casts of an
    object's pointer, members read through another view of a pointer member's object, and steps past a record by its
    console size. The fixes: a variable of static storage read as one type is declared as it, and a step named by
    sizeof; what is left is listed, a fault unless a review names it. starts: the casts whose read the solve named by
    the record's first field."""
    calls = puns.Calls()
    arguments, casts, reads, strides = [], set(), set(), set()
    vehicles, owned = set(), set()  # methods called on bytes or another class's object; on their class's own
    views, uses, declarations, headers = {}, {}, {}, {}
    literals = {}  # a parameter's read's place: its LIT fact, the literal count of bytes it is read at
    for fact in facts:
        kind = fact[0]
        if kind in ("D", "R", "W", "E"):
            calls.add(fact)
        elif kind == "LIT":
            literals.setdefault(fact[1], fact)
        elif kind == "A":
            if calls.add(fact):
                arguments.append(fact)
        elif kind == "C":
            casts.add(fact)
        elif kind == "VIEW":
            views.setdefault(fact[1], {}).setdefault(fact[3], fact)
        elif kind == "V":
            reads.add(fact)
        elif kind == "STRIDE":
            strides.add(fact)
        elif kind == "VEH":
            vehicles.add(fact[1])
        elif kind == "OWN":
            owned.add(fact[1])
        elif kind == "USE":
            uses.setdefault(fact[1], set()).add(fact[2])
        elif kind == "VAR":
            declarations.setdefault(fact[1], {}).setdefault(fact[2], fact)
        elif kind == "INC":
            known = headers.get(fact[1])
            if known is None or len(fact[2]) > len(known):
                headers[fact[1]] = fact[2]
    counts = result.counts
    found = {}  # key: (place, what, function, var)
    kept = set()  # reads of storage that stay in it on the host
    left = {}
    seen_reads = {}  # a variable's USR: [(its use's place, the type read, offset, extent, whether all is seen)]
    types = {}  # a variable's USR: its description
    counted = {}  # a read at a literal count of bytes, by its place: [(callee, parameter, read, object, offsets)]
    moved = {}  # the same: the findings' keys where the count meets another member on the host

    def finding(place, function, what, var, why=None, port=False):
        key = _key(place, function, what[0])
        if key not in found:
            found[key] = (place, what, var, why, port)

    def storage(var, d):
        """Whether a variable is storage, which holds no object of its own type: an array of bytes of static storage
        that no declaration initializes, at a size the alignment rule aligns."""
        if var is None or d[0] != "a" or d[1][0] != "s" or d[1][1] != 1 or d[2] < max(1, conf["aggregate_alignment"]):
            return False
        decls = declarations.get(var[0], {}).values()
        return bool(decls) and all(f[4] is None for f in decls)

    def stored(place, function, d, r, at, extent, what, text):
        """A read of storage as r: kept where it stays in the storage as the host lays r out, else a finding. A type
        the host sizes as the console does reads the same bytes on both, where they lie past the storage or not."""
        host = layouts.host_size(r)
        console = layouts.describe(r)
        if host is not None and not isinstance(console, str) and console[0] == host:
            return
        count = 1 if extent[0] == "none" else extent[1] + 1 if extent[0] == "at" and extent[1] >= 0 else None
        if at is not None and host is not None and count is not None and at + host * count <= d[2]:
            kept.add((place[0], place[1], what))
            return
        need = f"to {at + host * count:#x} bytes" if at is not None and host is not None and count is not None else \
            "by bytes no constant counts"
        finding(place, function, (what, f"{text}: storage of {d[2]:#x} bytes, read {need} on the host"), None,
                "storage the host's layout of the type it holds outgrows")

    for fact in arguments:
        _, usr, index, shown, offset, written, _, name, place, function = fact
        if shown is None or usr not in calls.defined:
            continue
        d, size, var, _ = shown
        if var is None and d[0] in ("s", "p"):
            continue  # a cursor of scalars or pointers, which shows no object's type
        reach, unseen = calls.reach((usr, index))
        if var is not None:
            types.setdefault(var[0], d)
        if var is not None and not reach:
            seen_reads.setdefault(var[0], []).append((var[1], None, None, None, False))
        for read, extra in reach:
            r, read_written, extent, at = read[3], read[4], read[5], read[6]
            total = None if offset is None or extra is None or at is None else offset + extra + at
            if storage(var, d):
                stored(place, function, d, r, total, extent, f"{written} as {read_written}",
                       f"{written} {var[2]} read as {read_written} by {name}")
                continue
            if var is not None:
                seen_reads.setdefault(var[0], []).append((var[1], r, total, extent, not unseen))
            outcome = layouts.compare(d, size, r, total, extent, var is None and size is None)
            if read[7] in literals:
                counted.setdefault(read[7], []).append((usr, index, read, d, offset, extra))
            if outcome is None:
                continue
            what = f"{written} as {read_written}"
            if outcome == _MOVED and d[0] == "r":
                # The code counts the console's bytes to a member the host places elsewhere: it reads another.
                at = layouts.resolve(d[1], total)
                member = _designator(at[0]) if not isinstance(at, str) and at[0] else "a member"
                host = layouts.host_at(d, total)
                finding(place, function, (what, f"{written}{' ' + var[2] if var else ''} read as {read_written} by "
                                                f"{name} at {total:#x}: {member} on the console, at {host:#x} on "
                                                f"the host"), None, "a count of bytes into the object that the "
                                                                    "host's layout moves",
                        port=read[-2][2].startswith("../"))
                moved.setdefault(read[7], []).append(_key(place, function, what))
                continue
            if isinstance(outcome, str):
                left.setdefault((place[0], place[1], what), (place, f"{what} by {name}: {outcome}"))
                continue
            # A read in the port's text, an override's, is its author's for the host.
            finding(place, function, (what, f"{written}{' ' + var[2] if var else ''} read as {read_written} by "
                                            f"{name}: {_differs(*outcome)}"), var,
                    port=read[-2][2].startswith("../"))
    for fact in sorted(casts, key=repr):
        _, r, read_written, shown, offset, extent, place, function, *method = fact
        if method and set(method[0]) & vehicles and not set(method[0]) & owned:
            # A method's this cast to another type, where every call seen gives the method bytes or another class's
            # object: no object of its class's is read, and its callers' arguments are laid out against the cast.
            continue
        d, size, var, written = shown
        if var is None and d[0] in ("s", "p"):
            continue  # a cursor of scalars or pointers, which shows no object's type
        if (place[0], place[1]) in starts:
            continue  # read by the field's name
        if storage(var, d):
            stored(place, function, d, r, offset, extent, f"{written} as {read_written}",
                   f"{written} {var[2]} cast to {read_written}")
            continue
        if var is not None:
            types.setdefault(var[0], d)
            seen_reads.setdefault(var[0], []).append((var[1], r, offset, extent, True))
        outcome = layouts.compare(d, size, r, offset, extent, var is None and size is None)
        if outcome is None:
            continue
        what = f"{written} as {read_written}"
        if isinstance(outcome, str):
            left.setdefault((place[0], place[1], what), (place, f"{what}: {outcome}"))
            continue
        finding(place, function, (what, f"{written}{' ' + var[2] if var else ''} cast to {read_written}: "
                                        f"{_differs(*outcome)}"), var)
    data = {}
    for entry in conf["data"]:
        key, type_name = _data_entry(entry)
        data[key] = (type_name, entry)
    typer = _Typer(layouts, records, headers)
    typed = set()
    for fact in sorted(reads, key=repr):
        _, group, member, rkey, okey, index, field, place, function, espan, bspan = fact
        mine = _field_leaves(layouts, records, rkey, okey, index)
        if isinstance(mine, str):
            continue
        rname = _name(layouts, rkey)
        against = []
        for other, view in sorted(views.get(group, {}).items()):
            if other == rkey:
                continue
            for leaf in mine:
                theirs = []
                if layouts.leaves(("r", other), 0, 0, leaf[0], leaf[0] + leaf[1], theirs) is not None:
                    break
                for x in theirs:
                    if _datum(leaf, x) and (x[2], x[3]) != (leaf[2], leaf[3]):
                        against.append(f"{_name(layouts, other)}.{_leaf_text(x)} at {x[2]:#x} on the host")
        if against:
            what = f"{rname}.{field} through {member}"
            leaf = mine[0]
            text = f"{rname}.{field} ({leaf[5]}) through {member}, at {leaf[0]:#x} on the console and " \
                   f"{leaf[2]:#x} on the host, is {', '.join(sorted(set(against)))}"
            why = "the object's type is the data's, which no declaration shows"
            key = _key(place, function, what)
            if key in data and not place[2].startswith("../"):
                # The port's data list says which type the object is: the read is spelled as that type's.
                type_name, entry = data[key]
                if key in typed:
                    continue
                typed.add(key)
                outcome = typer.type(mine, rkey, type_name, espan, bspan)
                if isinstance(outcome, str):
                    finding(place, function, (what, text), None, f"[rewrite.layout] data types it as {type_name}: "
                                                                 f"{outcome}")
                    continue
                if outcome[0] == "reviewed":
                    result.typed_reviewed.append((place[0], place[1], text, entry))
                    counts["reads typed by data, already that type's"] = \
                        counts.get("reads typed by data, already that type's", 0) + 1
                    continue
                _, span, new, include = outcome
                if (span[1], span[2]) not in {(a, b) for a, b, _ in edits.get(span[0], [])}:
                    edits.setdefault(span[0], []).append((span[1], span[2], new.encode()))
                if include:
                    names = result.includes.setdefault(span[0], [])
                    if include not in names:
                        names.append(include)
                result.typed.append((place[0], place[1], f"{span[3].decode('latin-1')} to {new}", entry))
                counts["reads typed by data"] = counts.get("reads typed by data", 0) + 1
                continue
            finding(place, function, (what, text), None, why)
    for fact in sorted(strides, key=repr):
        _, how, element, value, span, place, function = fact
        if how[0] == "cast":
            rkeys = {how[1]}
        else:
            reach, _ = calls.reach((how[1], how[2]))
            rkeys = {read[3][1] for read, extra in reach if read[3][0] == "r" and read[6] == 0 and extra == 0}
        if len(rkeys) != 1:
            continue
        rkey = next(iter(rkeys))
        lay = layouts.get(rkey)
        if isinstance(lay, str) or value * element != lay["size"] or rkey not in records:
            continue
        host = records[rkey][11][0]
        if host == lay["size"]:
            continue
        name = lay["name"]
        what = f"a step past {name or 'a record'}"
        step = f"{value} * {element} bytes, {host:#x} on the host"
        if isinstance(span, str) or not name or host % element:
            why = span if isinstance(span, str) else "a record with no name" if not name else \
                "a host size that is no whole number of elements"
            finding(place, function, (what, f"{what} by {step}"), None, why)
            continue
        new = f"sizeof({name})" if element == 1 else f"(sizeof({name}) / {element})"
        edits.setdefault(span[0], []).append((span[1], span[2], new.encode()))
        result.strides.append((place[0], place[1], f"{span[3]} to {new}", name))
        counts["strides named"] = counts.get("strides named", 0) + 1
    # A parameter's bytes read at a literal count of bytes that every call's object holds one member at on the
    # console, which the host places elsewhere: the count named by that member, as a raw offset is.
    for where in sorted(moved):
        outcome = _name_count(layouts, records, calls, typer, headers, literals[where], counted[where])
        keys = [key for key in moved[where] if key in found]
        if isinstance(outcome, str):
            for key in keys:
                place, what, var, _, port = found[key]
                found[key] = (place, what, var, outcome, port)
            continue
        file, begin, end, new, include, text = outcome
        edits.setdefault(file, []).append((begin, end, f"({new})".encode()))
        if include:
            names = result.includes.setdefault(file, [])
            if include not in names:
                names.append(include)
        for key in keys:
            del found[key]
        result.offsets_named.append((where[0], where[1], f"{text} to {new}", f"{len(counted[where])} calls"))
        counts["counts of bytes named"] = counts.get("counts of bytes named", 0) + 1
    # A variable whose every read is as one other type is declared as it.
    retype = _Retype(layouts, records, headers)
    retyped = {}
    for key, (place, what, var, why, _) in found.items():
        if var is None or var[0] in retyped:
            continue
        d = types.get(var[0])
        outcome = retype.check(var[0], d, seen_reads.get(var[0], []), uses.get(var[0], set()),
                               list(declarations.get(var[0], {}).values())) if d is not None else "no type"
        retyped[var[0]] = outcome
        if isinstance(outcome, str):
            continue
        more, includes, name = outcome
        for path, spans in more.items():
            edits.setdefault(path, []).extend(spans)
        for path, names in includes.items():
            result.includes.setdefault(path, []).extend(n for n in names if n not in result.includes.get(path, []))
        decl = sorted(declarations[var[0]].values(), key=lambda f: f[4] is None)[0]
        result.retyped.append((decl[2][0], decl[2][1], var[2], f"as {name}"))
        counts["objects retyped"] = counts.get("objects retyped", 0) + 1
    reviewed = {tuple(entry.split(None, 2)): entry for entry in conf["punned"]}
    named = set()
    for key in sorted(found, key=lambda k: (k[0], found[k][0][1], k[2])):
        place, what, var, why, port = found[key]
        counts["punned found"] = counts.get("punned found", 0) + 1
        if var is not None and not isinstance(retyped.get(var[0]), str):
            continue
        if port or place[2].startswith("../"):
            # The port's text, an override's, reads as its author writes it for the host, as a neighbor's does.
            counts["punned in the port's text"] = counts.get("punned in the port's text", 0) + 1
            result.punned_port.append((place[0], place[1], what[1]))
            continue
        if why is None:
            why = retyped.get(var[0]) if var is not None else "no variable of static storage"
        entry = " ".join(key)
        if key in reviewed:
            named.add(key)
            result.punned_reviewed.append((place[0], place[1], what[1], entry))
        else:
            result.punned.append((place[0], place[1], what[1], why, entry))
    for key in sorted(set(reviewed) - named):
        result.punned_stale.append((None, 0, reviewed[key]))
    for key in sorted(set(data) - typed):
        result.data_stale.append((None, 0, data[key][1]))
    if kept:
        counts["reads of byte storage the host's type fits"] = len(kept)
    for where in sorted(left):
        place, text = left[where]
        result.punned_left.append((place[0], place[1], text))
    return {usr for usr, outcome in retyped.items() if not isinstance(outcome, str)}


def _name_count(layouts, records, calls, typer, headers, literal, uses):
    """(file, begin, end, the count's new text, the header the file needs or None, its text) for a literal count of
    bytes a parameter is read at, where each call of its function passes an object of a record that holds one base at
    its start on both, which holds one member at the count on the console; or a reason."""
    _, _, file, begin, end, text = literal
    keys, index = uses[0][2][1], uses[0][2][2]
    callers = [caller for key in keys for caller in calls.callers.get((key, index), ())]
    if not all(caller is True for caller in callers) or len(callers) != len(uses):
        return "a function some of whose calls the walk does not see pass an object"
    value = uses[0][2][6]
    rkeys = set()
    for usr, _, read, d, offset, extra in uses:
        if usr not in read[1] or offset != 0 or extra != 0 or read[6] != value:
            return "a function some of whose calls pass a pointer into an object"
        if d[0] != "r":
            return "a function some of whose calls pass no record"
        rkeys.add(d[1])
    common = None
    for rkey in rkeys:
        common = layouts.bases(rkey) if common is None else common & layouts.bases(rkey)
    reason = "records that share no base at their start holding one member at the count"
    for base in sorted(common or (), key=lambda k: (-len(layouts.bases(k)), k)):
        lay = layouts.get(base)
        if isinstance(lay, str) or not lay["name"]:
            continue
        named = typer.named(lay["name"])
        if named not in records or _usr(named) != _usr(base):
            continue
        at = layouts.resolve(base, value)
        if isinstance(at, str) or at[1] or at[2] or not at[0]:
            continue
        designator = _designator(at[0])
        if any(_base_at(layouts, records, rkey, base, 0, 0, 0) != (0, 0) for rkey in rkeys):
            continue
        definition = base.rsplit("@", 1)[-1].rsplit(":", 1)[0]
        include = None
        if definition != file:
            include = headers.get(definition)
            if include is None:
                reason = "a record whose header no unit includes by a name"
                continue
        return file, begin, end, f"__builtin_offsetof({lay['name']}, {designator})", include, text
    return reason


def _name(layouts, key):
    lay = layouts.get(key)
    return lay["name"] if not isinstance(lay, str) and lay["name"] else "an unnamed record"


def _field_leaves(layouts, records, rkey, okey, index):
    """The scalars of field index of record okey, where record rkey is or holds it as a base, by the console's and
    the host's offsets in rkey; or a reason."""
    at = _base_at(layouts, records, rkey, okey, 0, 0, 0)
    if at is None:
        return "a member of no base of the type read"
    lay = layouts.get(okey)
    if isinstance(lay, str):
        return lay
    placed = records[okey][11]
    for start, size, entry, payload, i in lay["entries"]:
        if entry == "field" and i == index:
            if placed[2][index] < 0:
                return "a field the host does not place"
            out = []
            found = layouts.leaves(payload[1], at[0] + start, at[1] + placed[2][index] // 8, 0, 1 << 40, out,
                                   payload[0])
            return found if found is not None else out
    return "a bit-field"


def _base_at(layouts, records, rkey, okey, c, h, depth):
    """(console's offset, host's) of base okey in record rkey, or None."""
    if rkey == okey:
        return c, h
    lay = layouts.get(rkey)
    if depth > 32 or isinstance(lay, str) or rkey not in records:
        return None
    placed = records[rkey][11]
    for start, size, entry, payload, index in lay["entries"]:
        if entry == "base" and placed[1][index] >= 0:
            found = _base_at(layouts, records, payload, okey, c + start, h + placed[1][index] // 8, depth + 1)
            if found is not None:
                return found
    return None
