# SPDX-License-Identifier: GPL-3.0-or-later
"""A decompilation's own tables, in decomp-toolkit's project template's forms (dtk-template).

  config.yml              the DOL's name and files, and each REL's ('modules'); read in the subset those use
  splits.txt              each unit's path and its sections' ranges
  symbols.txt             each symbol's section, address and type
  objdiff.json            each unit's name, source and whether it matches
  compile_commands.json   each source's compiler arguments, for clang

and the decompilation's git: its HEAD, its blobs and its tracked changes.
"""

import json
import os
import re
import shlex
import subprocess
import sys

_SCRIPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "cmake", "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
import decomp_units  # noqa: E402  (the units' languages and flags, as the CMake build reads them)


class Error(Exception):
    """A failure the command reports and exits on."""


def read_text(path):
    with open(path, encoding="utf-8") as file:
        return file.read()


# config.yml


def _scalar(value):
    value = value.strip()
    if value[:1] in ("'", '"'):
        end = value.find(value[0], 1)
        return value[1:end] if end > 0 else value[1:]
    at = value.find(" #")
    if at >= 0:
        value = value[:at]
    return value.strip()


def read_config(path):
    """The top level's scalars and the 'modules' list's mappings of scalars, as {key: value, 'modules': [..]}.

    The subset dtk-template's configs use: 'key: value' at column 0 starts a key; under 'modules:', '- key: value'
    at the list's own indent starts an item and 'key: value' at its keys' indent continues it. Anything else, such as
    flow lists, nested lists and nested mappings, belongs to the key before it and is skipped."""
    top = {"modules": []}
    key = None
    item = None
    item_indent = None
    try:
        lines = read_text(path).splitlines()
    except OSError as error:
        raise Error(f"cannot read {path}: {error}")
    for raw in lines:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        line = raw.strip()
        if indent == 0 and not line.startswith("- "):
            name, colon, value = line.partition(":")
            if not colon:
                continue
            key = name.strip()
            item = None
            item_indent = None
            value = _scalar(value)
            if value and key != "modules":
                top[key] = value
            continue
        if key != "modules":
            continue
        if line.startswith("- ") and (item_indent is None or indent == item_indent):
            item_indent = indent
            item = {}
            top["modules"].append(item)
            line = line[2:].strip()
        elif item is None or indent != item_indent + 2 or line.startswith("- "):
            continue
        name, colon, value = line.partition(":")
        if colon and _scalar(value):
            item.setdefault(name.strip(), _scalar(value))
    return top


class Module:
    """A module: the DOL or a REL, by name, with its splits and symbols files from the decompilation's root."""

    def __init__(self, name, splits, symbols):
        self.name = name
        self.splits = splits
        self.symbols = symbols

    def __repr__(self):
        return f"Module({self.name!r})"


def module_name(obj):
    """A REL's name: its object's file name without its extension, after any archive's ':'."""
    base = obj.rsplit(":", 1)[-1].replace("\\", "/").rsplit("/", 1)[-1]
    return base.rsplit(".", 1)[0]


def read_modules(root, config):
    """{name: Module} for the DOL and every REL of the config at root/config."""
    data = read_config(os.path.join(root, config))
    if "name" not in data or "splits" not in data or "symbols" not in data:
        raise Error(f"{config}: no name, splits or symbols")
    modules = {data["name"]: Module(data["name"], data["splits"], data["symbols"])}
    for item in data["modules"]:
        if "object" not in item or "splits" not in item or "symbols" not in item:
            continue
        name = module_name(item["object"])
        if name in modules:
            raise Error(f"{config}: two modules named {name}")
        modules[name] = Module(name, item["splits"], item["symbols"])
    return modules


# splits.txt and symbols.txt


def parse_address(text):
    """'.text:0x80012345' or '0x80012345' as ('.text', 0x80012345)."""
    section, colon, number = text.strip().rpartition(":")
    if not colon:
        section = ".text"
    try:
        return section or ".text", int(number, 16)
    except ValueError:
        raise Error(f"not an address: {text!r}")


def format_address(section, address):
    return f"{section}:0x{address:08X}"


_SYMBOL = re.compile(r"^\s*(\S+)\s*=\s*(\S+?):0x([0-9A-Fa-f]+);\s*(?://\s*(.*))?$")


def read_symbols(path):
    """{(section, address): (name, {attribute: value})} for each line of a symbols.txt; a label at another symbol's
    address, as __RAS_OSDisableInterrupts_begin at OSDisableInterrupts', leaves that symbol."""
    symbols = {}
    try:
        lines = read_text(path).splitlines()
    except OSError as error:
        raise Error(f"cannot read {path}: {error}")
    for line in lines:
        match = _SYMBOL.match(line)
        if not match:
            continue
        attributes = {}
        for word in (match.group(4) or "").split():
            name, colon, value = word.partition(":")
            attributes[name] = value if colon else True
        key = (match.group(2), int(match.group(3), 16))
        if attributes.get("type") == "label" and key in symbols:
            continue
        symbols[key] = (match.group(1), attributes)
    return symbols


_RANGE = re.compile(r"^\s+(\S+)\s+start:0x([0-9A-Fa-f]+)\s+end:0x([0-9A-Fa-f]+)")


def read_splits(path):
    """[(unit path, {section: (start, end)})] for each unit of a splits.txt, in its order."""
    units = []
    try:
        lines = read_text(path).splitlines()
    except OSError as error:
        raise Error(f"cannot read {path}: {error}")
    current = None
    for line in lines:
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        if not line[0].isspace():
            name = line.split(":", 1)[0].strip()
            current = None if name == "Sections" else (name, {})
            if current:
                units.append(current)
            continue
        if current is None:
            continue
        match = _RANGE.match(line)
        if match:
            sec = match.group(1)
            span = (int(match.group(2), 16), int(match.group(3), 16))
            if sec in current[1]:
                # dtk splits.txt can list multiple spans for the same section under one unit (e.g. .inc files).
                units.append((current[0], {sec: span}))
            else:
                current[1][sec] = span
    return units


def split_of(splits, section, address):
    """The unit path whose section covers the address, or None."""
    for path, sections in splits:
        if section in sections:
            start, end = sections[section]
            if start <= address < end:
                return path
    return None


# objdiff.json and compile_commands.json


class Unit:
    """An objdiff.json unit: its name, its source from the decompilation's root ('' for none), whether it matches, its
    language, 'C', 'CXX', 'ASM' or '', and the console's object of it from the root, its target_path ('' for none)."""

    def __init__(self, name, source, complete, language, target=""):
        self.name = name
        self.source = source
        self.complete = complete
        self.language = language
        self.target = target

    @property
    def compiles(self):
        return bool(self.source) and self.language in ("C", "CXX")


def read_units(root):
    """[Unit] from root/objdiff.json, in its order."""
    path = os.path.join(root, "objdiff.json")
    try:
        data = json.loads(read_text(path))
    except (OSError, ValueError) as error:
        raise Error(f"cannot read {path}: {error}")
    units = []
    for unit in data.get("units", []):
        name = unit.get("name", "")
        if not name:
            continue
        metadata = unit.get("metadata") or {}
        source = metadata.get("source_path") or ""
        flags = decomp_units.read_flags((unit.get("scratch") or {}).get("c_flags", ""))
        language = decomp_units.language(source, flags["lang"]) if source else ""
        units.append(Unit(name, source, bool(metadata.get("complete")), language, unit.get("target_path") or ""))
    return units


def unit_of(units, module, split_path):
    """The unit whose name ends in '/' and the split's path without its extension; where several do, the one named
    under the module."""
    stem = split_path.rsplit(".", 1)[0] if "." in split_path.rsplit("/", 1)[-1] else split_path
    found = [u for u in units if u.name.endswith("/" + stem) or u.name == stem]
    if len(found) > 1:
        found = [u for u in found if u.name.startswith(module + "/")]
    if len(found) != 1:
        raise Error(f"{len(found)} units for the split {split_path} in {module}")
    return found[0]


def split_command(text):
    """Splits a compile_commands.json command string into argv, preserving Windows backslashes."""
    if os.name != "nt":
        return shlex.split(text)
    args = []
    current = []
    in_quotes = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\":
            slashes = 0
            while i < n and text[i] == "\\":
                slashes += 1
                i += 1
            if i < n and text[i] == '"':
                current.append("\\" * (slashes // 2))
                if slashes % 2 == 1:
                    current.append('"')
                else:
                    in_quotes = not in_quotes
                i += 1
            else:
                current.append("\\" * slashes)
        elif ch == '"':
            in_quotes = not in_quotes
            i += 1
        elif ch.isspace() and not in_quotes:
            if current:
                args.append("".join(current))
                current = []
            i += 1
        else:
            current.append(ch)
            i += 1
    if current:
        args.append("".join(current))
    return args


def read_commands(root):
    """{absolute source path: [arguments]} from root/compile_commands.json."""
    path = os.path.join(root, "compile_commands.json")
    try:
        data = json.loads(read_text(path))
    except (OSError, ValueError) as error:
        raise Error(f"cannot read {path}: {error}")
    commands = {}
    for entry in data:
        directory = entry.get("directory", root)
        args = entry.get("arguments")
        if args is None:
            args = split_command(entry.get("command", ""))
        file = os.path.normpath(os.path.join(directory, entry["file"]))
        commands[file] = (directory, args)
    return commands


_LAUNCHERS = frozenset({"ccache", "sccache", "distcc", "icecc"})


def strip_launcher(args):
    """Drops a leading compiler cache/wrapper (ccache, sccache, etc.) from a compile command."""
    if len(args) >= 2:
        base = os.path.basename(args[0].replace("\\", "/")).lower()
        if base.endswith(".exe"):
            base = base[:-4]
        if base in _LAUNCHERS:
            return args[1:]
    return args


def clang_arguments(directory, args, file, extra):
    """A compile command's arguments for libclang: the compiler, '-c', '-o <file>' and the source dropped, response
    files expanded, and the include directories made absolute."""
    args = strip_launcher(args)
    expanded = []
    for raw in args[1:]:
        if raw.startswith("@") and len(raw) > 1:
            rsp = os.path.normpath(os.path.join(directory, raw[1:]))
            if os.path.isfile(rsp):
                expanded.extend(split_command(read_text(rsp)))
                continue
        expanded.append(raw)
    out = []
    target = os.path.normcase(os.path.abspath(os.path.join(directory, file)))
    i = 0
    while i < len(expanded):
        arg = expanded[i]
        i += 1
        if arg in ("-o", "-MF", "-MT", "-MQ", "-MJ", "-dependency-file", "--dependency-file"):
            i += 1
            continue
        if arg.startswith(("-o", "-MF", "-MT", "-MQ", "-MJ")) and len(arg) > 2:
            continue
        if arg in ("-c", "-MD", "-MMD"):
            continue
        if not arg.startswith("-") and os.path.normcase(os.path.abspath(os.path.join(directory, arg))) == target:
            continue
        for flag in ("-isystem", "-iquote", "-I"):
            if arg == flag and i < len(expanded):
                out += [flag, os.path.normpath(os.path.join(directory, expanded[i]))]
                i += 1
                break
            if arg.startswith(flag) and len(arg) > len(flag):
                out.append(flag + os.path.normpath(os.path.join(directory, arg[len(flag):])))
                break
        else:
            out.append(arg)
    return out + list(extra)


# git


def _git_env():
    if os.name != "nt":
        return None
    env = os.environ.copy()
    # Prevent MSYS2 git from glob/brace-expanding revspecs such as FETCH_HEAD^{commit}.
    msys = env.get("MSYS", "")
    if "noglob" not in msys.split():
        env["MSYS"] = f"{msys} noglob".strip()
    return env


def git(root, *args, check=True):
    result = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, env=_git_env())
    if check and result.returncode != 0:
        raise Error(f"git {' '.join(args)} in {root}: {result.stderr.strip()}")
    return result


def git_bytes(root, *args):
    result = subprocess.run(["git", "-C", root, *args], capture_output=True, env=_git_env())
    if result.returncode != 0:
        raise Error(f"git {' '.join(args)} in {root}: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def head(root):
    return git(root, "rev-parse", "HEAD").stdout.strip()


def branch(root):
    """The branch checked out in the decompilation, or None when its HEAD is detached."""
    result = git(root, "symbolic-ref", "--quiet", "--short", "HEAD", check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def head_file(root):
    """The file whose time changes when HEAD moves."""
    path = git(root, "rev-parse", "--git-path", "HEAD").stdout.strip()
    return path if os.path.isabs(path) else os.path.join(root, path)


def blob_of(root, path):
    """The git blob hash of a file in the working tree."""
    return git(root, "hash-object", "--", path).stdout.strip()


def blobs_of(root, paths):
    """{path: git blob hash} for files in the working tree, paths from the root."""
    paths = list(dict.fromkeys(paths))
    if not paths:
        return {}
    result = subprocess.run(["git", "-C", root, "hash-object", "--stdin-paths"], input="\n".join(paths) + "\n",
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise Error(f"git hash-object in {root}: {result.stderr.strip()}")
    return dict(zip(paths, result.stdout.split()))


def show(root, commit, path):
    """The bytes of path at commit."""
    return git_bytes(root, "show", f"{commit}:{path}")


def blob_at(root, commit, path):
    """The blob hash of path at commit, or None."""
    result = git(root, "rev-parse", "--verify", "--quiet", f"{commit}:{path}", check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def modified(root):
    """The tracked files changed in the working tree or the index."""
    out = git(root, "status", "--porcelain", "--untracked-files=no").stdout
    return [line[3:] for line in out.splitlines() if line.strip()]


class Decomp:
    """A decompilation at a root, read through its config, each table read once."""

    def __init__(self, root, config):
        self.root = os.path.abspath(root)
        self.config = config
        self._modules = None
        self._symbols = {}
        self._splits = {}
        self._units = None
        self._commands = None

    @property
    def modules(self):
        if self._modules is None:
            self._modules = read_modules(self.root, self.config)
        return self._modules

    def module(self, name):
        if name not in self.modules:
            raise Error(f"no module {name}; the modules are {', '.join(sorted(self.modules))}")
        return self.modules[name]

    def symbols(self, name):
        if name not in self._symbols:
            self._symbols[name] = read_symbols(os.path.join(self.root, self.module(name).symbols))
        return self._symbols[name]

    def splits(self, name):
        if name not in self._splits:
            self._splits[name] = read_splits(os.path.join(self.root, self.module(name).splits))
        return self._splits[name]

    @property
    def units(self):
        if self._units is None:
            self._units = read_units(self.root)
        return self._units

    @property
    def commands(self):
        if self._commands is None:
            self._commands = read_commands(self.root)
        return self._commands

    def path(self, relative):
        return os.path.normpath(os.path.join(self.root, relative))

    def relative(self, path):
        return os.path.relpath(path, self.root).replace(os.sep, "/")
