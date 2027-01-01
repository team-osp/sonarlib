# SPDX-License-Identifier: GPL-3.0-or-later
"""The overlays a port's build compiles in place of the decompilation's files, and the CMake file that names them.

An overlay is the original's text with each overridden definition replaced by an #include of its override and a
#line back to the original, and each quoted #include the original resolves in its own directory made absolute,
pointing at that file's overlay or shadow where it has one. A file that includes an overlaid or shadowed header by its
own directory is overlaid too, until none is left.

An override a rewrite pass edits stays as its author wrote it: the pass's edits are made in a copy of the file in the
tree, under COPIES by the file's path from the port's root, which begins with a #line that names the override, and the
overlay includes the copy in the override's place.
"""

import hashlib
import os
import re
from dataclasses import dataclass, field

from .decomp import Error, decomp_units
from .locate import take
from .manifest import write_if_changed

_INCLUDE = re.compile(rb'^([ \t]*#[ \t]*include[ \t]*)"([^"\n]+)"', re.M)
# The folder of a tree that holds the copies of the port's overrides a rewrite pass edits. No file of a decompilation
# is overlaid there: the folders whose names begin with a dot are not scanned.
COPIES = ".port"


def _path_bytes(path):
    text = path.replace(os.sep, "/")
    if '"' in text or "\n" in text:
        raise Error(f"a path the overlays cannot name: {path!r}")
    return text.encode()


_CW_SECTION = re.compile(rb'__declspec[ \t]*\([ \t]*section[ \t]*"\.([cd]tors)"[ \t]*\)[ \t]*')
_CTORS_ENTRY = re.compile(rb'(?:(?:static|extern)\s+)?void\s*\*\s*const\s+([A-Za-z_]\w*)\s*=[^;{}]*;')


def ctors_edits(path, data, relative):
    """[(begin, end, bytes)]: for each declaration data places in CodeWarrior's `.ctors`, of the form
    `[static|extern] void *const name = ...;`, the edits that drop its `__declspec(section ".ctors")` and write
    ` SL_CW_CTOR(name)` after its semicolon, on the same line. A `.ctors` declaration of another form, or any
    `.dtors` one, is an Error naming relative(path) and its line. A match in a line comment is left alone."""
    edits = []
    for match in _CW_SECTION.finditer(data):
        line_start = data.rfind(b"\n", 0, match.start()) + 1
        before = data[line_start:match.start()]
        if b"//" in before or before.lstrip().startswith((b"*", b"/*")):
            continue
        line = data.count(b"\n", 0, match.start()) + 1
        where = f"{relative(path)}:{line}"
        if match.group(1) == b"dtors":
            raise Error(f"{where}: a .dtors entry, which the host has no table to run; give the port a seam for it")
        entry = _CTORS_ENTRY.match(data, match.end())
        if before.strip() or entry is None or b"\n" in data[match.start():entry.end()]:
            raise Error(f"{where}: a .ctors entry the overlay cannot rewrite; it rewrites "
                        f"`__declspec(section \".ctors\") [static|extern] void *const name = ...;` on one line")
        edits.append((match.start(), match.end(), b""))
        edits.append((entry.end(), entry.end(), b" SL_CW_CTOR(" + entry.group(1) + b")"))
    return edits


def own_includes(path, data):
    """[(start, end, target)] for each quoted #include in data that resolves in path's own directory: the quoted
    name's span, quotes included, and the absolute path it resolves to."""
    directory = os.path.dirname(path)
    found = []
    for match in _INCLUDE.finditer(data):
        name = match.group(2).decode("utf-8", "replace")
        target = os.path.normpath(os.path.join(directory, name))
        if os.path.isfile(target):
            found.append((match.start(2) - 1, match.end(2) + 1, target))
    return found


def replacement(data, begin, end, include, original):
    """(start, end, bytes): the edit that puts an override's #include and a #line back in place of the bytes from
    begin to end. The rest of the definition's last line goes with it when it is blank."""
    prefix = b"" if begin == 0 or data[begin - 1:begin] == b"\n" else b"\n"
    line = data.count(b"\n", 0, end) + 1
    stop = data.find(b"\n", end)
    stop = len(data) if stop < 0 else stop
    if not data[end:stop].strip():
        end = min(stop + 1, len(data))
        line += 1
    text = (prefix + b'#include "' + _path_bytes(include) + b'"\n#line ' + str(line).encode() + b' "' +
            _path_bytes(original) + b'"\n')
    return begin, end, text


@dataclass
class Plan:
    overlays: dict = field(default_factory=dict)  # original's absolute path: its overlay's
    texts: dict = field(default_factory=dict)  # overlay's absolute path: its bytes
    # original's absolute path: (the length of the lines put before its text, [(begin, end, bytes)] its edits in order)
    maps: dict = field(default_factory=dict)
    overlaid: set = field(default_factory=set)  # the originals whose includers name their overlay
    copies: dict = field(default_factory=dict)  # an override's absolute path: its edited copy's, where a pass edits it


def original_offset(map_, offset):
    """The original's offset of an overlay's, by the overlay's map; None for an offset in an edit's new text or in
    the lines before the text."""
    prefix, edits = map_
    at = offset - prefix
    if at < 0:
        return None
    delta = 0
    for begin, end, new in edits:
        start = begin + delta
        if at < start:
            break
        if at < start + len(new):
            return None
        delta += len(new) - (end - begin)
    return at - delta


def scan_files(manifest, decomp):
    """The files whose quoted includes can need an overlay: each unit's source and every file under the include
    roots."""
    files = set()
    for unit in decomp.units:
        if unit.compiles:
            path = decomp.path(unit.source)
            if os.path.isfile(path):
                files.add(path)
    for root in manifest.include:
        base = decomp.path(root)
        for directory, folders, names in os.walk(base):
            folders[:] = [f for f in folders if not f.startswith(".")]
            for name in names:
                files.add(os.path.join(directory, name))
    return sorted(files)


def _edited(data, edits, shown):
    """data with its edits made, [(begin, end, bytes)] in order; shown names the file where two overlap."""
    pieces = []
    last = 0
    for begin, end, new in edits:
        if begin < last:
            raise Error(f"two edits overlap in {shown} at byte {begin}")
        pieces += [data[last:begin], new]
        last = end
    pieces.append(data[last:])
    return b"".join(pieces)


def plan(manifest, decomp, lock, out, folder="tree", extra=None, units=(), port=None):
    """The overlays for the lock's overrides, shadowed headers and `.ctors` entries (ctors_edits; none in a unit the
    port leaves out or replaces), read from the decompilation's working tree, in out/folder. extra holds a rewrite
    pass's edits, {original's absolute path: [(begin, end, bytes)]}, made in its overlay beside the overrides'; each of
    units, the absolute paths of sources, gets a file in the folder whatever it holds. port holds a pass's edits of
    the lock's override files, by each file's absolute path: they are made in a copy of the file under COPIES in the
    folder, which the overlay includes in the override's place."""
    extra = dict(extra or {})
    port = {os.path.normpath(path): list(edits) for path, edits in (port or {}).items() if edits}
    result = Plan()
    tree = os.path.join(out, folder)
    copies = {path: os.path.normpath(os.path.join(tree, COPIES, os.path.relpath(path, manifest.root))) for path in port}
    copies_nc = {os.path.normcase(path): copy for path, copy in copies.items()}

    def overlay_of(path):
        return os.path.join(tree, os.path.relpath(path, decomp.root))

    redirect = {}
    shadowed = set()
    for entry in lock["headers"]:
        original = decomp.path(entry["original"])
        redirect[original] = os.path.normpath(os.path.join(manifest.root, entry["file"]))
        shadowed.add(original)
    by_source = {}
    for entry in lock["overrides"]:
        source = decomp.path(entry["source"])
        if source in shadowed:
            raise Error(f"{entry['file']} overrides a definition in {entry['source']}, which include/ shadows; "
                        f"make the edit in the shadow")
        by_source.setdefault(source, []).append(entry)
        redirect[source] = overlay_of(source)
    # The sources of the units the port does not compile, whose `.ctors` and `.dtors` entries never run.
    compiled = set(unit_sets(manifest, decomp).units)
    unbuilt = {decomp.path(unit.source) for unit in decomp.units if unit.source and unit.name not in compiled}
    unbuilt -= {decomp.path(unit.source) for unit in decomp.units if unit.name in compiled}
    includes = {}
    includers = {}
    for path in scan_files(manifest, decomp):
        try:
            with open(path, "rb") as file:
                data = file.read()
        except OSError:
            continue
        if path not in shadowed and path not in unbuilt and b"__declspec" in data and b"tors" in data:
            found = ctors_edits(path, data, decomp.relative)
            if found:
                extra[path] = list(extra.get(path, ())) + found
        if b"include" not in data:
            continue
        found = own_includes(path, data)
        if found:
            includes[path] = (data, found)
            for _, _, target in found:
                includers.setdefault(target, set()).add(path)
    if not lock["overrides"] and not lock["headers"] and not extra and not units:
        return result
    for path in extra:
        if path in shadowed:
            raise Error(f"a rewrite pass edits {decomp.relative(path)}, which include/ shadows")
        redirect[path] = overlay_of(path)

    overlaid = set(by_source) | set(extra)
    queue = list(redirect)
    while queue:
        target = queue.pop()
        for path in sorted(includers.get(target, ())):
            if path not in overlaid and path not in shadowed:
                overlaid.add(path)
                redirect[path] = overlay_of(path)
                queue.append(path)

    result.overlaid = set(overlaid)
    for path in sorted(overlaid | set(units)):
        if path in includes:
            data, found = includes[path]
        else:
            with open(path, "rb") as file:
                data = file.read()
            found = own_includes(path, data)
        edits = []
        for entry in by_source.get(path, ()):
            override = os.path.normpath(os.path.join(manifest.root, entry["file"]))
            edits.append(replacement(data, entry["begin"], entry["end"],
                                     copies_nc.get(os.path.normcase(override), override), path))
        replaced = list(edits)
        edits += extra.get(path, ())
        for start, end, target in found:
            if any(begin <= start < stop for begin, stop, _ in replaced):
                continue
            edits.append((start, end, b'"' + _path_bytes(redirect.get(target, target)) + b'"'))
        edits.sort(key=lambda edit: (edit[0], edit[1]))
        head = b'#line 1 "' + _path_bytes(path) + b'"\n'
        result.overlays[path] = overlay_of(path)
        result.texts[overlay_of(path)] = head + _edited(data, edits, decomp.relative(path))
        result.maps[path] = (len(head), edits)
    # An override's copy: its text with the pass's edits, under a #line that names the override, so the compiler's
    # messages and the debugger's lines are the override's own. The quoted includes it resolves in its own directory,
    # which the copy is not in, are made absolute.
    for path in sorted(copies):
        with open(path, "rb") as file:
            data = file.read()
        edits = port[path]
        for start, end, target in own_includes(path, data):
            edits.append((start, end, b'"' + _path_bytes(copies_nc.get(os.path.normcase(target), target)) + b'"'))
        edits.sort(key=lambda edit: (edit[0], edit[1]))
        head = b'#line 1 "' + _path_bytes(path) + b'"\n'
        result.copies[path] = copies[path]
        result.texts[copies[path]] = head + _edited(data, edits, os.path.relpath(path, manifest.root))
    return result


def write(plan_, out, folder="tree"):
    """Writes each overlay whose text changed and removes those no longer planned."""
    tree = os.path.join(out, folder)
    planned = {os.path.normcase(os.path.normpath(p)) for p in plan_.texts}
    for path, text in plan_.texts.items():
        write_if_changed(path, text)
    for directory, folders, names in os.walk(tree, topdown=False):
        for name in names:
            path = os.path.join(directory, name)
            if os.path.normcase(os.path.normpath(path)) not in planned:
                os.remove(path)
        if directory != tree and not os.listdir(directory):
            os.rmdir(directory)


@dataclass
class UnitSets:
    units: list
    replaced: list
    left_out: list
    missing: list


def unit_sets(manifest, decomp):
    """The units the port compiles, replaces, leaves out, and has no source for; a unit both patterns take is an
    error."""
    sets = UnitSets([], [], [], [])
    for unit in decomp.units:
        replaced = take(manifest.replace, unit.name)
        left_out = take(manifest.leave_out, unit.name)
        if replaced and left_out:
            raise Error(f"the unit {unit.name} is both replaced and left out")
        if replaced:
            sets.replaced.append(unit.name)
        elif left_out:
            sets.left_out.append(unit.name)
        elif unit.compiles:
            sets.units.append(unit.name)
        else:
            sets.missing.append(unit.name)
    return sets


def shadows_dir(lock, out):
    """The empty folder named by the port's set of shadowed headers, out/shadows/<hash>, last in the port's include
    directories. A header newly shadowed changes no file a unit's depfile names, which lists the decompilation's copy
    the unit found before; its compile command changes instead, with this folder's name, so the build compiles every
    unit again."""
    shadows = sorted(f"{e['file']}\t{e['original']}" for e in lock["headers"])
    return os.path.join(out, "shadows", hashlib.sha256("\n".join(shadows).encode()).hexdigest()[:16])


def cmake_text(manifest, decomp, lock, plan_, sets, out, passes=()):
    prefix = manifest.prefix
    bracket = decomp_units.bracket

    def names(values):
        return bracket(";".join(v for v in values if ";" not in v))

    def paths(values):
        return bracket(";".join(v.replace(os.sep, "/") for v in values))

    include_dirs = [os.path.join(manifest.root, "include")]
    for root in manifest.include:
        include_dirs += [os.path.join(out, "tree", root), decomp.path(root)]
    include_dirs.append(shadows_dir(lock, out))
    depends = [manifest.toml, manifest.lock_path]
    depends += [os.path.join(manifest.root, e["file"]) for e in lock["overrides"]]
    depends += [os.path.join(manifest.root, e["file"]) for e in lock["headers"]]
    lines = [
        f"# Generated by sonarlib's tools/port/sl_port.py configure from {manifest.toml.replace(os.sep, '/')}.",
        "",
        f"set({prefix}_DECOMP_ROOT {paths([decomp.root])})",
        f"set({prefix}_OBJDIFF {paths([decomp.path('objdiff.json')])})",
        f"set({prefix}_DECOMP_COMMIT {lock['decomp']['commit']})",
        f"set({prefix}_PORT_UNITS {names(sets.units)})",
        f"set({prefix}_PORT_REPLACED {names(sets.replaced)})",
        f"set({prefix}_PORT_LEFT_OUT {names(sets.left_out)})",
        f"set({prefix}_PORT_MISSING {names(sets.missing)})",
        f"set({prefix}_PORT_INCLUDE_DIRS {paths(include_dirs)})",
        f"set({prefix}_PORT_DEPENDS {paths(depends)})",
    ]
    # With rewrite passes, the step's outputs: each pass's report first, which its depfile names, then every unit's
    # file in tree/.
    outputs = [os.path.join(out, "rewrite", f"{name}.txt") for name in passes]
    for unit in decomp.units:
        if unit.compiles and ";" not in unit.name:
            overlay = plan_.overlays.get(decomp.path(unit.source))
            if overlay:
                lines.append(f"set({prefix}_UNIT_{unit.name}_OVERLAY {paths([overlay])})")
                if passes:
                    outputs.append(overlay)
    lines.append(f"set({prefix}_REWRITE_PASSES {names(passes)})")
    lines.append(f"set({prefix}_REWRITE_OUTPUTS {paths(outputs)})")
    depfile = [os.path.join(out, "rewrite", "rewrite.d")] if passes else []
    lines.append(f"set({prefix}_REWRITE_DEPFILE {paths(depfile)})")
    return "\n".join(lines) + "\n", include_dirs
