# SPDX-License-Identifier: GPL-3.0-or-later
"""Rewrite passes (D54): edits a port's build makes to the decompilation's text, in the overlay tree, by what
libclang's parse of each unit says. A pass walks each parse into facts and solves the facts of every unit into edits;
this file parses, caches the facts, and writes the tree with every edit.

The parse reads each unit as configure's overlays without passes would compile it, from <out>/base. A file's facts
are kept in a bucket, by its path and the unit's flags: a header many units read is walked once. A unit is parsed
again when a file it read changes; a bucket is walked again when a file its walker read changes.
"""

import ctypes
import hashlib
import json
import marshal
import multiprocessing
import os
import re
import shlex
import sqlite3
import struct
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

from . import convert, folders, host64, layout, overlay, puns
from .decomp import Error, clang_arguments, split_command, strip_launcher
from .manifest import write_if_changed

PASSES = {host64.NAME: host64, layout.NAME: layout, convert.NAME: convert}
# The walks that edit nothing: a check's alone, by its own command, with its own cache.
ANALYSES = {puns.NAME: puns}
FRAMEWORK = 1
# CXTranslationUnit_KeepGoing: a missing header does not end the parse.
_KEEP_GOING = 0x200
_SOURCES = ("rewrite.py", "host64.py", "layout.py", "convert.py", "decomp.py", "folders.py")


def check_passes(names):
    for name in names:
        if name not in PASSES:
            raise Error(f"no rewrite pass {name}; the passes are {', '.join(sorted(PASSES))}")


def _module(name):
    return PASSES[name] if name in PASSES else ANALYSES[name]


# libclang


_loaded = None


def _configure_libclang(ci):
    """Configures clang.cindex to find libclang via LIBCLANG_PATH or standard LLVM locations when default loading fails."""
    if ci.Config.loaded:
        return
    env_path = os.environ.get("LIBCLANG_PATH")
    if env_path:
        if os.path.isfile(env_path):
            ci.Config.set_library_file(env_path)
        elif os.path.isdir(env_path):
            ci.Config.set_library_path(env_path)
        return
    try:
        ci.Index.create()
        return
    except Exception:
        pass
    import glob
    import shutil
    candidates = []
    clang_exe = shutil.which("clang")
    if clang_exe:
        clang_bin = os.path.dirname(os.path.realpath(clang_exe))
        candidates.extend([
            os.path.join(clang_bin, "libclang.dll"),
            os.path.join(clang_bin, os.pardir, "lib", "libclang.dylib"),
            os.path.join(clang_bin, os.pardir, "lib", "libclang.so"),
        ])
    candidates.extend([
        "/opt/homebrew/opt/llvm/lib/libclang.dylib",
        "/usr/local/opt/llvm/lib/libclang.dylib",
        "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/libclang.dylib",
        "/Library/Developer/CommandLineTools/usr/lib/libclang.dylib",
    ])
    for pattern in (
        "/opt/homebrew/opt/llvm@*/lib/libclang.dylib",
        "/usr/local/opt/llvm@*/lib/libclang.dylib",
        "/usr/lib/sdk/llvm*/lib/libclang.so*",
        "/usr/lib/llvm-*/lib/libclang-*.so.1",
        "/usr/lib/llvm-*/lib/libclang.so*",
        "/usr/lib/*-linux-gnu/libclang-*.so.1",
        "/usr/lib/*-linux-gnu/libclang.so*",
        "/usr/lib64/libclang.so*",
    ):
        candidates.extend(sorted(glob.glob(pattern), reverse=True))
    for candidate in candidates:
        candidate = os.path.normpath(candidate)
        if os.path.isfile(candidate):
            ci.Config.loaded = False
            ci.Config.set_library_file(candidate)
            return


def load():
    """clang.cindex, with the few functions this file calls that it does not wrap, and libclang's resource
    directory; an Error naming what is missing when they do not load."""
    global _loaded
    if _loaded is not None:
        return _loaded
    try:
        import clang.cindex as ci
        _configure_libclang(ci)
        ci.Index.create()
        lib = ci.conf.lib
    except Exception as error:  # an ImportError, or libclang's own failure to load
        raise Error(f"rewrite passes need clang's Python bindings (clang.cindex) and libclang: {error}")
    location = [ci.SourceLocation, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint),
                ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
    for name in ("clang_getFileLocation", "clang_getSpellingLocation"):
        function = getattr(lib, name)
        function.argtypes = location
        function.restype = None
    lib.clang_getOverriddenCursors.argtypes = [ci.Cursor, ctypes.POINTER(ctypes.POINTER(ci.Cursor)),
                                               ctypes.POINTER(ctypes.c_uint)]
    lib.clang_getOverriddenCursors.restype = None
    lib.clang_disposeOverriddenCursors.argtypes = [ctypes.POINTER(ci.Cursor)]
    lib.clang_disposeOverriddenCursors.restype = None
    lib.clang_getTranslationUnitTargetInfo.argtypes = [ctypes.c_void_p]
    lib.clang_getTranslationUnitTargetInfo.restype = ctypes.c_void_p
    lib.clang_TargetInfo_getPointerWidth.argtypes = [ctypes.c_void_p]
    lib.clang_TargetInfo_getPointerWidth.restype = ctypes.c_int
    lib.clang_TargetInfo_dispose.argtypes = [ctypes.c_void_p]
    lib.clang_TargetInfo_dispose.restype = None
    lib.clang_Cursor_Evaluate.argtypes = [ci.Cursor]
    lib.clang_Cursor_Evaluate.restype = ctypes.c_void_p
    lib.clang_EvalResult_getKind.argtypes = [ctypes.c_void_p]
    lib.clang_EvalResult_getKind.restype = ctypes.c_int
    lib.clang_EvalResult_dispose.argtypes = [ctypes.c_void_p]
    lib.clang_EvalResult_dispose.restype = None
    if hasattr(lib, "clang_isVirtualBase"):
        lib.clang_isVirtualBase.argtypes = [ci.Cursor]
        lib.clang_isVirtualBase.restype = ctypes.c_uint
    if not hasattr(ci.Cursor, "is_function_inlined") and hasattr(lib, "clang_Cursor_isFunctionInlined"):
        lib.clang_Cursor_isFunctionInlined.argtypes = [ci.Cursor]
        lib.clang_Cursor_isFunctionInlined.restype = ctypes.c_uint
        ci.Cursor.is_function_inlined = lambda self: bool(lib.clang_Cursor_isFunctionInlined(self))
    if not hasattr(ci.Cursor, "is_anonymous_record_decl") and hasattr(lib, "clang_Cursor_isAnonymousRecordDecl"):
        lib.clang_Cursor_isAnonymousRecordDecl.argtypes = [ci.Cursor]
        lib.clang_Cursor_isAnonymousRecordDecl.restype = ctypes.c_uint
        ci.Cursor.is_anonymous_record_decl = lambda self: bool(lib.clang_Cursor_isAnonymousRecordDecl(self))
    if getattr(ci.SourceLocation, "__lt__", object.__lt__) is object.__lt__ and hasattr(
            lib, "clang_isBeforeInTranslationUnit"):
        lib.clang_isBeforeInTranslationUnit.argtypes = [ci.SourceLocation, ci.SourceLocation]
        lib.clang_isBeforeInTranslationUnit.restype = ctypes.c_uint
        ci.SourceLocation.__lt__ = lambda self, other: bool(lib.clang_isBeforeInTranslationUnit(self, other))
    if not hasattr(ci, "BinaryOperator") and hasattr(lib, "clang_getCursorBinaryOperatorKind"):
        import enum

        class BinaryOperator(enum.IntEnum):
            Invalid = 0
            PtrMemD = 1
            PtrMemI = 2
            Mul = 3
            Div = 4
            Rem = 5
            Add = 6
            Sub = 7
            Shl = 8
            Shr = 9
            Cmp = 10
            LT = 11
            GT = 12
            LE = 13
            GE = 14
            EQ = 15
            NE = 16
            And = 17
            Xor = 18
            Or = 19
            LAnd = 20
            LOr = 21
            Assign = 22
            MulAssign = 23
            DivAssign = 24
            RemAssign = 25
            AddAssign = 26
            SubAssign = 27
            ShlAssign = 28
            ShrAssign = 29
            AndAssign = 30
            XorAssign = 31
            OrAssign = 32
            Comma = 33

        lib.clang_getCursorBinaryOperatorKind.argtypes = [ci.Cursor]
        lib.clang_getCursorBinaryOperatorKind.restype = ctypes.c_int
        ci.BinaryOperator = BinaryOperator
        ci.Cursor.binary_operator = property(lambda self: BinaryOperator(lib.clang_getCursorBinaryOperatorKind(self)))
    if getattr(lib.clang_getClangVersion, "errcheck", None) is None:
        lib.clang_getClangVersion.argtypes = []
        lib.clang_getClangVersion.restype = ci._CXString
    version = lib.clang_getClangVersion()
    version = version if isinstance(version, str) else ci._CXString.from_result(version)
    _loaded = (ci, version, _resource_dir(version, getattr(lib, "_name", None)))
    return _loaded


def _resource_dir(version, loaded=None):
    """The resource directory of the libclang this process loaded: clang/<major> beside it, or in the lib folder
    beside its bin folder on Windows, else what `clang -print-resource-dir` says. The library is found by the path it
    was loaded from, or on Linux in the process's map."""
    major = re.search(r"(\d+)\.\d+", version)
    libraries = {loaded} if loaded and os.path.isabs(loaded) else set()
    try:
        with open("/proc/self/maps") as maps:
            libraries |= {line.split()[-1] for line in maps if "libclang" in line and "/" in line}
    except OSError:
        pass
    for library in sorted(libraries):
        folder = os.path.dirname(library)
        for candidate in (os.path.join(folder, "clang"), os.path.join(folder, os.pardir, "lib", "clang")):
            candidate = os.path.normpath(os.path.join(candidate, major.group(1))) if major else None
            if candidate and os.path.isdir(os.path.join(candidate, "include")):
                return candidate
    bins = [f"clang-{major.group(1)}"] if major else []
    bins.append("clang")
    for binary in bins:
        try:
            found = subprocess.run([binary, "-print-resource-dir"], capture_output=True, text=True).stdout.strip()
        except OSError:
            found = ""
        if found and os.path.isdir(found):
            return found
    raise Error(f"rewrite passes need libclang's resource directory, which {version} does not show; install clang")


def remove_outputs(out):
    """What the step wrote, when configure turns passes off: the base view, the reports, the depfile and the build's
    copy of compile_commands.json. The cache stays, for when they are turned on again."""
    import shutil
    shutil.rmtree(os.path.join(out, "base"), ignore_errors=True)
    work = os.path.join(out, "rewrite")
    if os.path.isdir(work):
        for name in os.listdir(work):
            if name.endswith(".txt") or name in ("rewrite.d", "compile_commands.json"):
                os.remove(os.path.join(work, name))


# The commands


@dataclass
class Job:
    key: str  # the unit's key: its file, arguments and the version
    file: str  # what the parse reads
    source: str  # the original source, absolute
    args: list
    language: str  # 'c' or 'c++'
    flags: str  # the digest of the arguments without the file, which a bucket's key takes


def _language(args, file):
    if "-x" in args:
        found = args[args.index("-x") + 1] if args.index("-x") + 1 < len(args) else ""
        return "c++" if "++" in found else "c"
    if "++" in os.path.basename(args[0]):
        return "c++"
    return "c++" if os.path.splitext(file)[1] in (".cpp", ".cp", ".cc", ".cxx", ".C", ".c++") else "c"


def _file_path(name):
    """A file's path as libclang names it, with its . and .. taken out. libclang can name a library's headers through
    a .. after a symbolic link, as /../lib64/gcc/<target>/16/../../../../include/c++/16/cstdio, where /lib64 links to
    /usr/lib: only the file system resolves that, and taking the .. out by the text names a file that is not there."""
    path = os.path.normpath(name)
    if os.pardir in name.split(os.sep) and os.path.exists(name) and \
            not (os.path.exists(path) and os.path.samefile(path, name)):
        return os.path.realpath(name)
    return path


def _digest(*parts):
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(part if isinstance(part, bytes) else str(part).encode())
        hasher.update(b"\0")
    return hasher.hexdigest()


def read_entries(path):
    """A compile_commands.json's entries."""
    try:
        with open(path) as file:
            return json.load(file)
    except (OSError, ValueError) as error:
        raise Error(f"cannot read {path}: {error}")


_cross_cache = {}


def _sysroot_of(args):
    """The -isysroot path from a compile command's arguments, or None."""
    for index, arg in enumerate(args):
        if arg == "-isysroot" and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith("-isysroot") and len(arg) > len("-isysroot"):
            return arg[len("-isysroot"):]
    return None


def _cross_args(compiler, language, resource, sysroot=None):
    """Extra libclang flags when a compile command invokes a 32-bit cross-compiler (such as kos-cc/sh-elf-gcc), a
    Windows toolchain, or a macOS Apple Clang toolchain whose system headers a standalone libclang (such as Homebrew
    LLVM) cannot match from argv[0]: a matching target triple and the compiler's own system include search path."""
    key = (compiler, language, sysroot)
    if key in _cross_cache:
        return _cross_cache[key]
    host_bits = struct.calcsize("P") * 8
    lang_flag = "c++" if language == "c++" else "c"
    probe = [compiler, "-E", "-Wp,-v", "-dM", "-x", lang_flag]
    if sysroot:
        probe += ["-isysroot", sysroot]
    probe.append("-")
    try:
        proc = subprocess.run(probe, input="", capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        _cross_cache[key] = ()
        return ()
    if proc.returncode != 0:
        _cross_cache[key] = ()
        return ()
    ptr_size = re.search(r"^#define __SIZEOF_POINTER__ (\d+)$", proc.stdout, re.M)
    is_cross = bool(ptr_size and int(ptr_size.group(1)) * 8 != host_bits)
    if not is_cross and os.name != "nt" and sys.platform != "darwin":
        _cross_cache[key] = ()
        return ()
    if is_cross:
        big_align = re.search(r"^#define __BIGGEST_ALIGNMENT__ (\d+)$", proc.stdout, re.M)
        align = int(big_align.group(1)) if big_align else 8
        triple = "i386-unknown-linux-gnu" if align <= 4 else "armv7-unknown-linux-gnueabihf"
    else:
        triple = ""
        try:
            dm = subprocess.run([compiler, "-dumpmachine"], capture_output=True, text=True, timeout=10)
            if dm.returncode == 0:
                triple = dm.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            triple = ""
    dirs = []
    frameworks = []
    in_search = False
    for line in proc.stderr.splitlines():
        if line.startswith("#include <...> search starts here:"):
            in_search = True
        elif line.startswith("End of search list."):
            break
        elif in_search:
            text = line.strip()
            if text.endswith(" (framework directory)"):
                path = os.path.normpath(text[:-len(" (framework directory)")].strip())
                if path and os.path.isdir(path):
                    frameworks.append(path)
            else:
                path = os.path.normpath(text)
                if path and os.path.isdir(path):
                    dirs.append(path)
    if not dirs:
        _cross_cache[key] = ()
        return ()
    extra = []
    if triple:
        extra += ["-target", triple]
    extra.append("-nostdinc")
    if language == "c++":
        extra.append("-nostdinc++")
    res_inc = os.path.normpath(os.path.join(resource, "include"))
    res_inc_nc = os.path.normcase(res_inc)
    # Put libclang's own resource headers ahead of GCC's or another Clang's private include dirs so builtins match
    # libclang while preserving C++ stdlib (c++/v1) before resource headers and SDK usr/include after them.
    gcc_private = [d for d in dirs if "/lib/gcc/" in d.replace("\\", "/")]
    other_dirs = [d for d in dirs if "/lib/gcc/" not in d.replace("\\", "/")]
    has_res = any(os.path.normcase(d) == res_inc_nc for d in other_dirs)
    inserted_res = has_res
    for d in other_dirs:
        if not inserted_res and "/lib/clang/" in d.replace("\\", "/"):
            extra += ["-isystem", res_inc]
            inserted_res = True
        extra += ["-isystem", d]
    if not inserted_res:
        extra += ["-isystem", res_inc]
    for d in gcc_private:
        extra += ["-isystem", d]
    for fw in frameworks:
        extra += ["-iframework", fw]
    if is_cross and re.search(r"^#define __DREAMCAST__\b", proc.stdout, re.M):
        extra.append("-D__DREAMCAST__=1")
    _cross_cache[key] = tuple(extra)
    return _cross_cache[key]


def read_commands(entries, tree, decomp, base, version, resource, check_flags, mapped=True, port_units=()):
    """A Job for each of a compile_commands.json's entries whose file is in tree/: with mapped, its file and include
    directories as the base view's. Unmapped, for --check, a command whose file is the decompilation's own is one too,
    as a build without passes compiles it, and so is one whose file is under a directory of port_units, the port's
    own, as it is."""
    base_dir = os.path.join(os.path.dirname(tree), "base")
    tree_prefix = os.path.normcase(tree) + os.sep
    decomp_prefix = os.path.normcase(decomp.root) + os.sep
    units = tuple(os.path.normcase(os.path.normpath(folder)) + os.sep for folder in port_units)
    jobs = {}
    for entry in entries:
        directory = entry.get("directory", "")
        file = os.path.normpath(os.path.join(directory, entry.get("file", "")))
        file_nc = os.path.normcase(file)
        own = False
        if file_nc.startswith(tree_prefix):
            rel = os.path.relpath(file, tree)
        elif not mapped and file_nc.startswith(decomp_prefix):
            rel = os.path.relpath(file, decomp.root)
        elif not mapped and units and file_nc.startswith(units):
            rel, own = file, True
        else:
            continue
        args = strip_launcher(entry.get("arguments") or split_command(entry.get("command", "")))
        if not args:
            continue
        language = _language(args, file)
        source = file if own else decomp.path(rel)
        rest = clang_arguments(directory, args, file, ())
        cross = list(_cross_args(args[0], language, resource, _sysroot_of(rest)))
        if cross:
            rest = [arg for arg in rest if not arg.startswith("--sysroot=")]
        if mapped:
            rest = [_map_path(arg, tree, base_dir) for arg in rest]
            target = os.path.join(base_dir, rel) if source in base.overlays else source
        else:
            target = file
        # Disable libc fortification macros (<secure/_string.h>, <secure/_stdio.h>, <bits/string_fortified.h>) during
        # libclang AST parsing so memcpy/memmove/memset/snprintf keep their standard declarations and std:: calls
        # (such as std::memcpy and std::snprintf) are not macro-expanded into invalid std::__builtin___*_chk calls.
        parse = (["-Wno-unknown-warning-option", "-resource-dir", resource] + cross + rest +
                 ["-Wno-error", "-ferror-limit=0", "-U_FORTIFY_SOURCE", "-D_FORTIFY_SOURCE=0",
                  "-U_USE_FORTIFY_LEVEL", "-D_USE_FORTIFY_LEVEL=0",
                  "-U__USE_FORTIFY_LEVEL", "-D__USE_FORTIFY_LEVEL=0", "-x", language] +
                 (["-fms-extensions"] if language == "c++" else list(_OLD_C)) + list(check_flags))
        flags = _digest(json.dumps(parse))
        key = _digest(target, flags, version)
        jobs.setdefault(key, Job(key, target, source, parse, language, flags))
    return sorted(jobs.values(), key=lambda job: job.file)


# What C compilers of the originals' time accepted and clang now rejects by default: the parse keeps them warnings,
# since the tree they leave is whole, and a pass may be the edit that makes them compile. A check's flags come after.
_OLD_C = ("-Wno-error=int-conversion", "-Wno-error=incompatible-function-pointer-types",
          "-Wno-error=implicit-function-declaration", "-Wno-error=implicit-int")


def _map_path(arg, tree, base):
    tree_n = os.path.normpath(tree)
    tree_nc = os.path.normcase(tree_n)
    for prefix in ("-I", "-isystem", "-iquote", ""):
        if arg.startswith(prefix):
            raw = arg[len(prefix):]
            rest = os.path.normpath(raw) if raw else ""
            rest_nc = os.path.normcase(rest)
            if rest_nc.startswith(tree_nc) and (len(rest) == len(tree_n) or rest[len(tree_n)] in ("/", "\\")):
                return prefix + base + rest[len(tree_n):]
    return arg


# The parse, in a worker


class Unit:
    """What one parse found: the files it read, the buckets it holds facts in, the buckets it walked, its
    diagnostics."""

    def __init__(self, key):
        self.key = key
        self.reads = []
        self.buckets = []
        self.walked = {}  # bucket key: (its file, {pass: facts})
        self.diagnostics = []  # (file, line, option, text)
        self.errors = 0
        self.first_error = ""


class Worker:
    """A process's libclang and what it has read; the context a pass's walk asks for places and buckets."""

    def __init__(self, env):
        self.ci, _, _ = load()
        self.lib = self.ci.conf.lib
        self.index = self.ci.Index.create()
        self.env = env
        self.roots = env["roots"]
        self.maps = env["maps"]
        self.valid = env["valid"]
        self.version = env["version"]
        self.done = set()
        self.names = {}
        self.kinds = {}
        self.texts = {}
        self.unit = None
        self.current = {}
        self.flags = ""
        self.pass_name = ""
        self.config = None
        self.pointer_width = 0
        self.language = "c"
        self.inclusions = []
        self.source = ""

    # places

    def file_location(self, location):
        file, offset = ctypes.c_void_p(), ctypes.c_uint()
        self.lib.clang_getFileLocation(location, ctypes.byref(file), None, None, ctypes.byref(offset))
        return file.value, offset.value

    def spelling_location(self, location):
        file, offset = ctypes.c_void_p(), ctypes.c_uint()
        self.lib.clang_getSpellingLocation(location, ctypes.byref(file), None, None, ctypes.byref(offset))
        return file.value, offset.value

    def name(self, file):
        """A file's path by libclang's handle of it, which holds only while its unit lives: libclang gives a later
        unit's files the handles of a unit it has freed, so parse starts each unit with none kept."""
        found = self.names.get(file)
        if found is None:
            pointer = ctypes.cast(ctypes.c_void_p(file), self.ci.c_object_p)
            found = _file_path(self.ci.File(pointer).name)
            self.names[file] = found
        return found

    def data(self, path):
        found = self.texts.get(path)
        if found is None:
            try:
                with open(path, "rb") as file:
                    found = file.read()
            except OSError:
                found = b""
            self.texts[path] = found
        return found

    def classify(self, path):
        """(kind, original's path, map or None): kind 'decomp', 'port' or 'other', by the nearest of the step's
        folders that holds the file (folders.py). 'other' is every file that is neither's: the host's, the
        library's wherever its root lies, and what a build fetched or generated."""
        found = self.kinds.get(path)
        if found is None:
            root, kind = folders.nearest(path, self.roots)
            if kind == "base":
                original = os.path.join(self.env["decomp"], os.path.relpath(path, root))
                found = ("decomp", original, self.maps.get(original))
            else:
                found = (kind or "other", path, None)
            self.kinds[path] = found
        return found

    def origin(self, path, offset):
        """(kind, original, offset) of a place in a file the parse read; None in a line an overlay put there."""
        kind, original, map_ = self.classify(path)
        if map_ is not None:
            offset = overlay.original_offset(map_, offset)
            if offset is None:
                return None
        return kind, original, offset

    def origin_path(self, path):
        kind, original, _ = self.classify(os.path.normpath(path))
        return None if kind == "other" else original

    def override(self, path):
        """Whether a file of the port's is one of its overrides, whose text a pass may edit in a copy the tree
        holds (overlay.COPIES), or, in a check's parse of the tree, such a copy."""
        norm = os.path.normcase(os.path.normpath(path))
        return norm in self.env["overrides"] or norm.startswith(self.env["copies"])

    def override_source(self, path):
        """The decompilation file an override replaces, when path is one of the port's overrides or its copy under
        overlay.COPIES; else None."""
        return self.env["overrides"].get(os.path.normcase(os.path.normpath(path)))

    def relative(self, original):
        return os.path.relpath(original, self.env["relative_to"]).replace(os.sep, "/")

    def bucket(self, path):
        """The list a walk adds the facts of the declarations in a file to; None where they are known or not
        wanted."""
        path = os.path.normpath(path)
        if path not in self.current:
            kind = self.classify(path)[0]
            facts = None
            if kind != "other":
                key = _digest(path, self.flags, self.version)
                self.unit.buckets.append(key)
                if key not in self.valid and key not in self.done:
                    self.done.add(key)
                    facts = {name: [] for name in self.env["passes"]}
                    self.unit.walked[key] = (path, facts)
            self.current[path] = facts
        facts = self.current[path]
        return None if facts is None else facts[self.pass_name]

    def is_virtual_base(self, cursor):
        """Whether a CXX_BASE_SPECIFIER cursor is a virtual base (supports libclang < 20)."""
        fn = getattr(cursor, "is_virtual_base", None)
        if fn is not None:
            return bool(fn())
        return bool(self.lib.clang_isVirtualBase(cursor))

    def _is_dynamic_record(self, decl, depth=0):
        if depth > 16 or decl is None:
            return False
        K = self.ci.CursorKind
        for ch in decl.get_children():
            if ch.kind in (K.CXX_METHOD, K.DESTRUCTOR) and ch.is_virtual_method():
                return True
            if ch.kind == K.CXX_BASE_SPECIFIER:
                if self.is_virtual_base(ch):
                    return True
                bdecl = ch.type.get_canonical().get_declaration().get_definition() or ch.type.get_canonical().get_declaration()
                if self._is_dynamic_record(bdecl, depth + 1):
                    return True
        return False

    def _is_empty_record(self, decl, depth=0):
        if depth > 16 or decl is None:
            return False
        K = self.ci.CursorKind
        for ch in decl.get_children():
            if ch.kind == K.FIELD_DECL:
                return False
            if ch.kind in (K.CXX_METHOD, K.DESTRUCTOR) and ch.is_virtual_method():
                return False
            if ch.kind == K.CXX_BASE_SPECIFIER:
                if self.is_virtual_base(ch):
                    return False
                bdecl = ch.type.get_canonical().get_declaration().get_definition() or ch.type.get_canonical().get_declaration()
                if not self._is_empty_record(bdecl, depth + 1):
                    return False
        return True

    def base_offsetof(self, base_spec, decl):
        """Non-virtual base offset in bits within decl (falls back to Itanium ABI on libclang < 20)."""
        fn = getattr(base_spec, "get_base_offsetof", None)
        if fn is not None:
            return fn(decl)
        K = self.ci.CursorKind
        ptr_bytes = max(4, self.pointer_width // 8)
        bases = []
        own_virtual = False
        for ch in decl.get_children():
            if ch.kind == K.CXX_BASE_SPECIFIER:
                bases.append(ch)
            elif ch.kind in (K.CXX_METHOD, K.DESTRUCTOR) and ch.is_virtual_method():
                own_virtual = True
        primary = None
        for idx, b in enumerate(bases):
            if not self.is_virtual_base(b):
                bt = b.type.get_canonical()
                bdecl = bt.get_declaration().get_definition() or bt.get_declaration()
                if self._is_dynamic_record(bdecl):
                    primary = idx
                    break
        dsize = 0
        offsets = {}
        if primary is not None:
            bt = bases[primary].type.get_canonical()
            offsets[primary] = 0
            dsize = max(0, bt.get_size())
        elif own_virtual:
            dsize = ptr_bytes
        for idx, b in enumerate(bases):
            if idx == primary or self.is_virtual_base(b):
                continue
            bt = b.type.get_canonical()
            bdecl = bt.get_declaration().get_definition() or bt.get_declaration()
            if self._is_empty_record(bdecl):
                offsets[idx] = 0
                continue
            align = max(1, bt.get_align())
            off = (dsize + align - 1) & ~(align - 1)
            offsets[idx] = off
            dsize = off + max(0, bt.get_size())
        for idx, b in enumerate(bases):
            if b == base_spec:
                return offsets.get(idx, -1) * 8
        return -1

    def overridden(self, cursor):
        """The USRs of the methods cursor overrides."""
        found = ctypes.POINTER(self.ci.Cursor)()
        count = ctypes.c_uint()
        self.lib.clang_getOverriddenCursors(cursor, ctypes.byref(found), ctypes.byref(count))
        usrs = [found[i].get_usr() for i in range(count.value)]
        if count.value:
            self.lib.clang_disposeOverriddenCursors(found)
        return usrs

    # a unit

    def _inclusions(self, tu):
        """[(including file, location of the directive, included file)] of a unit.

        cindex's get_includes keeps each location as a view into memory libclang frees when its
        callback returns, so this copies the location inside the callback.
        """
        ci = self.ci
        found = []

        def visit(included, stack, depth, _):
            if depth > 0:
                location = ci.SourceLocation.from_buffer_copy(stack.contents)
                file, _ = self.file_location(location)
                if file:
                    included = ctypes.cast(included, ctypes.c_void_p).value
                    found.append((self.name(file), location, self.name(included)))

        cb = getattr(ci, "translation_unit_includes_callback", None) or ci.callbacks["translation_unit_includes"]
        self.lib.clang_getInclusions(tu, cb(visit), None)
        return found

    def parse(self, job):
        ci = self.ci
        unit = Unit(job.key)
        self.unit = unit
        self.current = {}
        self.names = {}
        self.flags = job.flags
        self.language = job.language
        self.source = job.source
        try:
            tu = self.index.parse(job.file, job.args, options=_KEEP_GOING)
        except ci.TranslationUnitLoadError as error:
            raise Error(f"libclang cannot parse {job.file}: {error} "
                        f"(exists={os.path.isfile(job.file)}, args={job.args!r})")
        info = self.lib.clang_getTranslationUnitTargetInfo(tu.obj)
        self.pointer_width = self.lib.clang_TargetInfo_getPointerWidth(info)
        self.lib.clang_TargetInfo_dispose(info)
        self.inclusions = self._inclusions(tu)
        reads = {os.path.normpath(job.file)}
        for _, _, included in self.inclusions:
            reads.add(included)
        unit.reads = sorted(reads)
        for name in self.env["passes"]:
            self.pass_name = name
            self.config = self.env["configs"][name]
            _module(name).Walk(self).run(tu)
        for path in unit.reads:
            self.bucket(path)
        unit.buckets = sorted(set(unit.buckets))
        checked = self.env["checked"]
        for diagnostic in tu.diagnostics:
            if diagnostic.severity < ci.Diagnostic.Warning:
                continue
            location = diagnostic.location
            path = _file_path(location.file.name) if location.file else ""
            if diagnostic.severity >= ci.Diagnostic.Error:
                unit.errors += 1
                if not unit.first_error:
                    unit.first_error = f"{path}:{location.line}: {diagnostic.spelling}"
            if not checked or not path or self.classify(path)[0] == "other":
                continue
            option = diagnostic.option.replace("-Werror=", "-W")
            if option in checked or (self.language == "c++" and diagnostic.severity >= ci.Diagnostic.Error and
                                     "smaller" in diagnostic.spelling and "pointer" in diagnostic.spelling):
                unit.diagnostics.append((path, location.line, option, diagnostic.spelling))
        del tu
        self.unit = None
        return unit


_worker = None


def _start(env):
    global _worker
    _worker = Worker(env)


def _parse(job):
    try:
        return _worker.parse(job)
    except Error:
        raise
    except Exception as error:  # a fault in a pass's walk: name the unit
        raise Error(f"rewrite: {job.file}: {type(error).__name__}: {error}") from error


def parse_all(jobs, env, count):
    """The Unit of each job, by count workers."""
    if not jobs:
        return []
    if count <= 1 or len(jobs) == 1:
        _start(env)
        return [_parse(job) for job in jobs]
    method = "fork" if sys.platform not in ("win32", "darwin") and "fork" in multiprocessing.get_all_start_methods() else "spawn"
    context = multiprocessing.get_context(method)
    with ProcessPoolExecutor(max_workers=min(count, len(jobs)), mp_context=context, initializer=_start,
                             initargs=(env,)) as pool:
        ordered = sorted(jobs, key=lambda job: -_size(job.file))
        return list(pool.map(_parse, ordered, chunksize=1))


def _size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


# The cache


class Cache:
    """The units' and buckets' facts in sqlite, and each file's digest by its size and time."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.executescript(
            "PRAGMA journal_mode=WAL;"
            "CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, mtime INTEGER, size INTEGER, sha TEXT);"
            "CREATE TABLE IF NOT EXISTS units(key TEXT PRIMARY KEY, reads TEXT, data BLOB);"
            "CREATE TABLE IF NOT EXISTS reads(key TEXT PRIMARY KEY, data BLOB);"
            "CREATE TABLE IF NOT EXISTS buckets(key TEXT PRIMARY KEY, reads TEXT, main TEXT, data BLOB);")
        self.stats = {row[0]: row[1:] for row in self.db.execute("SELECT path, mtime, size, sha FROM files")}
        self.changed = {}
        self.seen = {}
        self.read_sets = {}

    def sha(self, path):
        cached = self.seen.get(path)
        if cached is not None:
            return cached
        try:
            stat = os.stat(path)
        except OSError:
            self.seen[path] = ""
            return ""
        known = self.stats.get(path)
        if known and known[0] == stat.st_mtime_ns and known[1] == stat.st_size:
            self.seen[path] = known[2]
            return known[2]
        with open(path, "rb") as file:
            digest = hashlib.sha256(file.read()).hexdigest()
        self.stats[path] = (stat.st_mtime_ns, stat.st_size, digest)
        self.changed[path] = self.stats[path]
        self.seen[path] = digest
        return digest

    def read_set(self, key):
        found = self.read_sets.get(key)
        if found is None:
            row = self.db.execute("SELECT data FROM reads WHERE key = ?", (key,)).fetchone()
            found = marshal.loads(row[0]) if row else {}
            self.read_sets[key] = found
        return found

    def current(self, reads, skip=None):
        """Every file of a read set holds what it held, but skip."""
        return all(path == skip or self.sha(path) == sha for path, sha in reads.items())

    def put_reads(self, paths):
        reads = {path: self.sha(path) for path in paths}
        key = _digest(json.dumps(sorted(reads.items())))
        if key not in self.read_sets:
            self.read_sets[key] = reads
            self.db.execute("INSERT OR REPLACE INTO reads VALUES (?, ?)", (key, marshal.dumps(reads)))
        return key

    def units(self, keys):
        found = {}
        for key in keys:
            row = self.db.execute("SELECT reads, data FROM units WHERE key = ?", (key,)).fetchone()
            if row:
                found[key] = (row[0], marshal.loads(row[1]))
        return found

    def save(self):
        self.db.executemany("INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?)",
                            [(path,) + value for path, value in self.changed.items()])
        self.changed = {}
        self.db.commit()


# The step


@dataclass
class Report:
    parsed: int = 0
    units: int = 0
    errors: list = field(default_factory=list)  # (unit, its first error)
    results: dict = field(default_factory=dict)  # pass: its solve's Result
    diagnostics: list = field(default_factory=list)


def run(port, out, passes, commands, jobs=None, check=False, write=True, cache_name=None, configs=None,
        port_units=()):
    """The rewrite step: the tree with every pass's edits, its reports and its depfile; with check, what would fail
    the check, and without write, the build's results, each writing nothing but the cache and the base view. An
    analysis (ANALYSES) runs only as a check's, with the configs and the cache name its command gives, and walks the
    units of the port's directories port_units too."""
    analyses = [name for name in passes if name in ANALYSES]
    check_passes([name for name in passes if name not in ANALYSES])
    if analyses and (not check or len(analyses) != len(passes) or cache_name is None):
        raise Error(f"rewrite: {', '.join(analyses)} runs alone, as a check, with its own cache")
    unchecked = [name for name in passes if check and not getattr(_module(name), "CHECKS", True)]
    if unchecked:
        raise Error(f"rewrite: --check does not take {', '.join(unchecked)}: its edits are made at every build, so "
                    "the tree a check reads has them")
    ci, clang_version, resource = load()
    manifest, decomp, lock = port.manifest, port.decomp, port.lock
    given = configs or {}
    configs = {name: given[name] if name in given else _module(name).config(manifest.rewrite.get(name))
               for name in passes}
    out = os.path.abspath(out)
    tree = os.path.join(out, "tree")
    base_dir = os.path.join(out, "base")
    work = os.path.join(out, "rewrite")
    sets = overlay.unit_sets(manifest, decomp)
    sources = [decomp.path(unit.source) for unit in decomp.units if unit.name in set(sets.units)]

    here = os.path.dirname(os.path.abspath(__file__))
    named = _SOURCES + tuple(item for name in passes for item in getattr(_module(name), "SOURCES", ()))
    own = b"".join(open(os.path.join(here, name), "rb").read() for name in named)
    # A pass's keys only its solve reads leave the parse's facts as they are.
    walked = {name: {key: value for key, value in configs[name].items()
                     if key not in getattr(_module(name), "SOLVE_KEYS", ())} for name in passes}
    entries = read_entries(commands)
    # The folders under the port's root, as they may be, whose files are not the port's text: the library's own
    # and the build's. The nearest folder to a file decides whose it is.
    foreign = folders.foreign([entry.get("directory", "") for entry in entries], manifest.root)
    version = _digest(FRAMEWORK, own, sys.version, clang_version, json.dumps(walked, sort_keys=True),
                      "check" if check else "build",
                      json.dumps(sorted((e["original"], e["file"]) for e in lock["headers"])),
                      json.dumps(sorted((e["file"], e["source"]) for e in lock["overrides"])), json.dumps(foreign))
    copies = os.path.join(tree, overlay.COPIES)
    if check:
        base = overlay.Plan()
        # The tree's copies of the overrides a pass edited are the port's text, as the overrides are.
        roots = [(copies, "port"), (tree, "decomp"), (decomp.root, "decomp"), (manifest.root, "port")]
        checked = set()
        flags = []
        for name in passes:
            checked.update(_module(name).CHECKED)
            flags += _module(name).CHECK_FLAGS
    else:
        base = overlay.plan(manifest, decomp, lock, out, folder="base")
        overlay.write(base, out, folder="base")
        roots = [(base_dir, "base"), (decomp.root, "decomp"), (manifest.root, "port")]
        checked = set()
        flags = []
    roots += [(folder, "other") for folder in foreign]
    all_jobs = read_commands(entries, tree, decomp, base, version, resource, flags, mapped=not check,
                             port_units=port_units if check else ())

    cache = Cache(os.path.join(work, "cache", cache_name or ("check.sqlite" if check else "build.sqlite")))
    known = cache.units([job.key for job in all_jobs])
    records = {}
    stale = []
    for job in all_jobs:
        found = known.get(job.key)
        if found and cache.current(cache.read_set(found[0])):
            records[job.key] = found
        else:
            stale.append(job)
    valid = set()
    rows = cache.db.execute("SELECT key, reads, main FROM buckets").fetchall()
    for key, reads, main in rows:
        if cache.current(cache.read_set(reads), skip=main):
            valid.add(key)

    override_files = {}
    overrides = {}
    for entry in lock["overrides"]:
        override = os.path.normpath(os.path.join(manifest.root, entry["file"]))
        copy = os.path.normpath(os.path.join(copies, entry["file"]))
        source = os.path.normpath(os.path.join(decomp.root, entry["source"]))
        override_files[os.path.normcase(override)] = override
        overrides[os.path.normcase(override)] = source
        overrides[os.path.normcase(copy)] = source
    env = {"roots": roots, "maps": base.maps, "valid": valid, "version": version, "passes": list(passes),
           "configs": configs, "decomp": decomp.root, "relative_to": tree if check else decomp.root,
           "checked": checked, "overrides": overrides, "copies": os.path.normcase(os.path.normpath(copies)) + os.sep}
    count = jobs or min(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1,
                        8)
    report = Report(units=len(all_jobs))

    by_file = {job.key: os.path.normpath(job.file) for job in all_jobs}

    def take(units):
        for unit in units:
            reads = cache.put_reads(unit.reads)
            data = (unit.buckets, unit.diagnostics, unit.errors, unit.first_error, unit.reads)
            cache.db.execute("INSERT OR REPLACE INTO units VALUES (?, ?, ?)",
                             (unit.key, reads, marshal.dumps(data)))
            records[unit.key] = (reads, data)
            main = by_file[unit.key]
            for key, (path, facts) in unit.walked.items():
                if key in valid:
                    continue
                valid.add(key)
                cache.db.execute("INSERT OR REPLACE INTO buckets VALUES (?, ?, ?, ?)",
                                 (key, reads, "" if path == main else main, marshal.dumps(facts)))

    take(parse_all(stale, env, count))
    report.parsed = len(stale)
    # A bucket that a unit holds facts in and no parse walked: its walker read a file that changed, and no longer
    # reads it. One unit of those that hold it walks it again.
    missing = {}
    for key, (_, data) in records.items():
        for bucket in data[0]:
            if bucket not in valid:
                missing.setdefault(bucket, key)
    if missing:
        again = sorted({job.key: job for job in all_jobs if job.key in set(missing.values())}.values(),
                       key=lambda job: job.file)
        env["valid"] = set(valid)
        for unit in parse_all(again, env, count):
            for key, (path, facts) in unit.walked.items():
                if key in valid:
                    continue
                valid.add(key)
                main = by_file[unit.key]
                cache.db.execute("INSERT OR REPLACE INTO buckets VALUES (?, ?, ?, ?)",
                                 (key, records[unit.key][0], "" if path == main else main, marshal.dumps(facts)))
        report.parsed += len(again)

    # The facts of every bucket a unit holds; then the rows nothing holds go.
    held = sorted({bucket for _, data in records.values() for bucket in data[0]})
    facts = {name: [] for name in passes}
    for key in held:
        row = cache.db.execute("SELECT data FROM buckets WHERE key = ?", (key,)).fetchone()
        if row is None:
            raise Error(f"rewrite: the cache lost a bucket; remove {os.path.join(work, 'cache')} and build again")
        for name, found in marshal.loads(row[0]).items():
            if name in facts:
                facts[name].extend(found)
    _prune(cache, set(records), set(held))
    cache.save()

    for key, (_, data) in sorted(records.items(), key=lambda item: item[0]):
        if data[2]:
            report.errors.append(data[3])
        for diagnostic in data[1]:
            report.diagnostics.append(diagnostic)
    report.diagnostics = sorted(set(report.diagnostics))
    edits = {}
    for name in passes:
        result = _module(name).solve(facts[name], configs[name])
        if not check and hasattr(PASSES[name], "prove"):
            # A pass that proves its result by the console's code: the check's parse reads the tree, whose files are
            # not the units' sources.
            compiled = set(sets.units)
            PASSES[name].prove(result, port, configs[name], [unit for unit in decomp.units if unit.name in compiled])
        report.results[name] = result
        for path, found in result.edits.items():
            edits.setdefault(path, []).extend(found)
    if check or not write:
        return report

    reads_of = {}
    for job in all_jobs:
        if job.key in records:
            reads_of.setdefault(job.source, set()).update(records[job.key][1][4])
    # The edits of an override are made in a copy of it the tree holds; the port's other files stay as they are.
    port_edits = {}
    decomp_prefix = os.path.normcase(os.path.normpath(decomp.root)) + os.sep
    for path in list(edits):
        norm = os.path.normcase(os.path.normpath(path))
        if not norm.startswith(decomp_prefix):
            found = edits.pop(path)
            override = override_files.get(norm)
            if override is not None:
                port_edits.setdefault(override, []).extend(found)
    plan = overlay.plan(manifest, decomp, lock, out, folder="tree", extra=edits, units=sources, port=port_edits)
    shas = {}

    def text_sha(original):
        if original not in shas:
            shas[original] = _digest(plan.texts[plan.overlays.get(original) or plan.copies[original]])
        return shas[original]

    # The headers a pass's edits need, its result's includes by the file holding the edits: that file includes them
    # first, before the line that keeps the original's numbers, and so does each unit that reads it, before any
    # header it reads. An override's copy, which an overlay includes where the definition was, in whatever scope
    # that is, leaves them to the units that read it.
    includes = {}
    for result in report.results.values():
        for path, names in getattr(result, "includes", {}).items():
            target = override_files.get(os.path.normcase(os.path.normpath(path)), path)
            if target in edits or target in plan.copies:
                includes.setdefault(target, []).extend(name for name in names if name not in includes.get(target, ()))
    unit_set = set(sources)
    for path in sorted(set(includes) - unit_set):
        if path in plan.overlays:
            overlay_path = plan.overlays[path]
            plan.texts[overlay_path] = (b"".join(b"#include <" + name.encode() + b">\n" for name in includes[path]) +
                                        plan.texts[overlay_path])
    for source in sources:
        parts = []
        read = {source}
        for path in sorted(reads_of.get(source, ())):
            original = _original(path, base_dir, decomp.root)
            original = override_files.get(os.path.normcase(os.path.normpath(original)), original)
            read.add(original)
            if original != source and original in plan.overlays:
                parts.append((decomp.relative(original), text_sha(original)))
            elif original in plan.copies:
                parts.append((os.path.relpath(original, manifest.root).replace(os.sep, "/"), text_sha(original)))
        head = b"// sonar-rewrite " + _digest(json.dumps(parts))[:16].encode() + b"\n"
        names = []
        for path in sorted(read & set(includes)):
            names.extend(name for name in includes[path] if name not in names)
        head += b"".join(b"#include <" + name.encode() + b">\n" for name in names)
        overlay_path = plan.overlays[source]
        plan.texts[overlay_path] = head + plan.texts[overlay_path]
    overlay.write(plan, out, folder="tree")

    os.makedirs(work, exist_ok=True)
    for name in passes:
        write_if_changed(os.path.join(work, f"{name}.txt"), _report_text(name, report, decomp, manifest).encode())
    depends = set()
    for _, data in records.values():
        for path in data[4]:
            depends.add(_original(path, base_dir, decomp.root))
    for result in report.results.values():
        depends.update(getattr(result, "reads", ()))
    target = os.path.join(work, f"{passes[0]}.txt")
    write_if_changed(os.path.join(work, "rewrite.d"),
                     (_escape(target) + ":" + "".join(" \\\n  " + _escape(path) for path in sorted(depends)) +
                      "\n").encode())
    return report


def _original(path, base_dir, decomp_root):
    if os.path.normcase(os.path.normpath(path)).startswith(os.path.normcase(os.path.normpath(base_dir)) + os.sep):
        return os.path.normpath(os.path.join(decomp_root, os.path.relpath(path, base_dir)))
    return os.path.normpath(path)


def _escape(path):
    if os.sep != "/":
        path = path.replace(os.sep, "/")
    return path.replace("\\", "\\\\").replace(" ", "\\ ").replace("#", "\\#").replace("$", "$$")


def _prune(cache, units, buckets):
    db = cache.db
    db.execute("CREATE TEMP TABLE IF NOT EXISTS keep(key TEXT PRIMARY KEY)")
    db.execute("DELETE FROM keep")
    db.executemany("INSERT OR IGNORE INTO keep VALUES (?)", [(key,) for key in units])
    db.execute("DELETE FROM units WHERE key NOT IN (SELECT key FROM keep)")
    db.execute("DELETE FROM keep")
    db.executemany("INSERT OR IGNORE INTO keep VALUES (?)", [(key,) for key in buckets])
    db.execute("DELETE FROM buckets WHERE key NOT IN (SELECT key FROM keep)")
    db.execute("DELETE FROM reads WHERE key NOT IN (SELECT reads FROM units UNION SELECT reads FROM buckets)")


class _Lines:
    def __init__(self):
        self.starts = {}

    def line(self, path, offset):
        starts = self.starts.get(path)
        if starts is None:
            try:
                with open(path, "rb") as file:
                    data = file.read()
            except OSError:
                data = b""
            starts = [0] + [m.end() for m in re.finditer(b"\n", data)]
            self.starts[path] = starts
        import bisect
        return bisect.bisect_right(starts, offset)


def _place(lines, path, offset, decomp, manifest):
    if path is None:
        return "port.toml"  # an entry of the pass's table, not a place in a file
    path_nc = os.path.normcase(path)
    if path_nc.startswith(os.path.normcase(decomp.root) + os.sep):
        shown = decomp.relative(path)
    elif path_nc.startswith(os.path.normcase(manifest.root) + os.sep):
        shown = os.path.relpath(path, manifest.root).replace(os.sep, "/")
    else:
        shown = path
    return f"{shown}:{lines.line(path, offset)}"


def place_list(result, decomp, manifest):
    """The result's lists, its SECTIONS, with each place as 'file:line'."""
    lines = _Lines()
    return {name: sorted({(_place(lines, entry[0], entry[1], decomp, manifest),) + tuple(entry[2:])
                          for entry in getattr(result, name)})
            for name, _ in result.SECTIONS}


def fault_list(report, decomp, manifest):
    """Each pass's entries in the sections its results name FAULTS, as 'file:line: title: entry', in order."""
    out = []
    for name, result in report.results.items():
        places = place_list(result, decomp, manifest)
        titles = dict(result.SECTIONS)
        for key in getattr(result, "FAULTS", ()):
            out += [f"{entry[0]}: {name}: {titles[key]}: " + ": ".join(str(part) for part in entry[1:])
                    for entry in places[key]]
    return out


def _report_text(name, report, decomp, manifest):
    result = report.results[name]
    places = place_list(result, decomp, manifest)
    out = [f"# sl_port.py rewrite --pass {name}: what the pass edited, and what it left.", ""]
    out.append(f"units: {report.units}, parsed this time: {report.parsed}")
    if report.errors:
        out.append(f"units libclang parsed with errors: {len(report.errors)}")
        out += [f"  {error}" for error in report.errors]
    out += ["", "edits:"]
    out += [f"  {kind}: {count}" for kind, count in sorted(result.counts.items())] or ["  none"]
    for key, title in result.SECTIONS:
        entries = places[key]
        out += ["", f"{title}: {len(entries)}"]
        out += ["  " + ": ".join(str(part) for part in entry) for entry in entries]
    return "\n".join(out) + "\n"
