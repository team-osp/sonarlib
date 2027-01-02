#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""tools_port: tools/port/sl_port.py and cmake/SonarPort.cmake on a fixture decompilation and its port.

fixture/decomp is a decompilation in dtk-template's form, a DOL and two RELs with C and C++ units, and a configure.py
that writes objdiff.json and compile_commands.json; fixture/port is a port of it with three overrides, a shadowed
header, a replaced unit and units left out. Each case copies them to a temporary directory, the decompilation as a
git repository, "origin", that the port's decomp/ is a clone of, its changes commits there.

ctest runs it with SL_TEST_CMAKE, SL_TEST_GENERATOR, SL_TEST_C_COMPILER and SL_TEST_CXX_COMPILER for the build case,
and SL_TEST_TMP_DIR for its files. Run by hand without them, the build case is skipped.
"""

import atexit
import hashlib
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
SONARLIB = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
TOOL = os.path.join(SONARLIB, "tools", "port", "sl_port.py")
FIXTURE = os.path.join(HERE, "fixture")
sys.path.insert(0, os.path.join(SONARLIB, "tools", "port"))

from slport import cwnames  # noqa: E402
from slport import decomp as dc  # noqa: E402
from slport import folders  # noqa: E402
from slport import host64  # noqa: E402
from slport import layout  # noqa: E402
from slport.decomp import Error  # noqa: E402
from slport import rewrite  # noqa: E402
from slport.locate import locate  # noqa: E402
from slport.port import Port  # noqa: E402
from slport.update import link_disc, renamed_units  # noqa: E402

# Commits made the same way on every machine, whatever the user's git configuration.
os.environ.update({
    "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "fixture", "GIT_AUTHOR_EMAIL": "fixture@none", "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z",
    "GIT_COMMITTER_NAME": "fixture", "GIT_COMMITTER_EMAIL": "fixture@none",
    "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z", "PYTHONDONTWRITEBYTECODE": "1",
})

TMP_ROOT = os.environ.get("SL_TEST_TMP_DIR") or None
# The toolchain's nm, which reads the objects the host's C compiler makes.
NM = os.environ.get("SL_TEST_NM") or "nm"
if TMP_ROOT:
    os.makedirs(TMP_ROOT, exist_ok=True)


def git(root, *args):
    result = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise AssertionError(f"git {' '.join(args)}: {result.stderr}")
    return result.stdout.strip()


def read(path):
    with open(path, "rb") as file:
        return file.read()


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as file:
        file.write(data.encode() if isinstance(data, str) else data)


def snapshot(root):
    """{path: bytes} of a port's own files: decomp/, .sl_port/ and build/ left out."""
    found = {}
    for directory, folders, names in os.walk(root):
        if directory == root:
            folders[:] = [f for f in folders if f not in ("decomp", ".sl_port", "build")]
        for name in names:
            path = os.path.join(directory, name)
            found[os.path.relpath(path, root)] = read(path)
    return found


class Workspace:
    """A copy of the fixture: origin, the decompilation's repository, at commit A on main; port, the port, with
    decomp/ a clone of origin detached at A."""

    def __init__(self, root):
        self.root = root
        self.origin = os.path.join(root, "origin")
        self.port = os.path.join(root, "port")
        self.decomp = os.path.join(self.port, "decomp")

    def sl(self, *args):
        return subprocess.run([sys.executable, TOOL, "--port", self.port, *args], capture_output=True, text=True)

    def ok(self, case, *args):
        result = self.sl(*args)
        case.assertEqual(result.returncode, 0, f"sl_port.py {' '.join(args)}:\n{result.stdout}\n{result.stderr}")
        return result

    def fails(self, case, text, *args):
        result = self.sl(*args)
        case.assertEqual(result.returncode, 1, f"sl_port.py {' '.join(args)} passed:\n{result.stdout}")
        case.assertIn(text, result.stderr)
        return result

    def path(self, relative):
        return os.path.join(self.port, relative)

    def lock(self):
        with open(self.path("port.lock"), encoding="utf-8") as file:
            return json.load(file)

    def set_lock(self, lock):
        write(self.path("port.lock"), json.dumps(lock, sort_keys=True, indent=2) + "\n")

    def edit(self, relative, old, new, root=None):
        path = os.path.join(root or self.port, relative)
        text = read(path).decode()
        if old not in text:
            raise AssertionError(f"{relative} has no {old!r}")
        write(path, text.replace(old, new, 1))

    def commit(self, message, edits=(), moves=(), files=None, removes=()):
        """Commits to origin: moves (old, new) by git mv, then edits (path, old, new), files {path: text} and
        removes; returns the commit."""
        for old, new in moves:
            git(self.origin, "mv", old, new)
        for path, old, new in edits:
            self.edit(path, old, new, self.origin)
        for path, text in (files or {}).items():
            write(os.path.join(self.origin, path), text)
        for path in removes:
            git(self.origin, "rm", "-q", path)
        git(self.origin, "add", "-A")
        git(self.origin, "commit", "-q", "-m", message)
        return git(self.origin, "rev-parse", "HEAD")

    def head(self):
        return git(self.decomp, "rev-parse", "HEAD")


_TEMPLATES = {}


def _template(locked):
    """A workspace made once, copied for each case."""
    if locked in _TEMPLATES:
        return _TEMPLATES[locked]
    root = tempfile.mkdtemp(prefix="sl_port-template-", dir=TMP_ROOT)
    atexit.register(shutil.rmtree, root, True)
    ws = Workspace(os.path.realpath(root))
    shutil.copytree(os.path.join(FIXTURE, "decomp"), ws.origin)
    git(ws.origin, "init", "-q", "-b", "main")
    git(ws.origin, "add", "-A")
    git(ws.origin, "commit", "-q", "-m", "A")
    shutil.copytree(os.path.join(FIXTURE, "port"), ws.port)
    subprocess.run(["git", "clone", "-q", ws.origin, ws.decomp], check=True)
    git(ws.decomp, "checkout", "-q", "--detach")
    if locked:
        result = ws.sl("lock")
        if result.returncode != 0:
            raise AssertionError(f"sl_port.py lock: {result.stderr}")
    _TEMPLATES[locked] = ws
    return ws


def workspace(case, locked=True, cleanup=None):
    template = _template(locked)
    root = os.path.realpath(tempfile.mkdtemp(prefix="sl_port-test-", dir=TMP_ROOT))
    (cleanup or case.addCleanup)(shutil.rmtree, root, True)
    shutil.copytree(template.root, root, symlinks=True, dirs_exist_ok=True)
    ws = Workspace(root)
    git(ws.decomp, "remote", "set-url", "origin", ws.origin)
    # Their absolute paths are the template's: the next command's configure writes them again.
    for name in ("objdiff.json", "compile_commands.json"):
        if os.path.exists(os.path.join(ws.decomp, name)):
            os.remove(os.path.join(ws.decomp, name))
    return ws


def repin(case, ws, message, edits):
    """Commits edits (path, old, new) to the decompilation's origin and pins the port to that commit."""
    ws.commit(message, edits=edits)
    git(ws.decomp, "fetch", "-q", "origin")
    git(ws.decomp, "checkout", "-q", "origin/main")
    ws.ok(case, "lock", "--repin")


def configured_decomp(cls):
    """A workspace, for a test class, whose decompilation has run its configure, and a Decomp of it."""
    ws = workspace(cls, locked=False, cleanup=cls.addClassCleanup)
    subprocess.run([sys.executable, "configure.py"], cwd=ws.decomp, check=True)
    return ws, dc.Decomp(ws.decomp, "config/GFXE01/config.yml")


class Names(unittest.TestCase):
    def name(self, mangled, qualifiers, base, params, const=False, signature=None):
        name = cwnames.parse(mangled)
        self.assertEqual((name.qualifiers, name.base, name.params, name.const), (qualifiers, base, params, const),
                         mangled)
        if signature is not None:
            self.assertEqual(name.signature, signature, mangled)

    def test_c_names(self):
        self.name("OSReport", [], "OSReport", None)
        self.name("fn_80012345", [], "fn_80012345", None)
        self.assertTrue(cwnames.parse("fn_80012345").is_c)
        self.assertIsNone(cwnames.parse("OSReport").signature)

    def test_free_function_and_methods(self):
        self.name("dKyr_odour_init__Fv", [], "dKyr_odour_init", 0, signature="v")
        self.name("create__10daObjIto_cFv", ["daObjIto_c"], "create", 0)
        self.name("value__Q24game5ValueCFv", ["game", "Value"], "value", 0, True)
        self.name("getMainBckData__9daAlink_cCFQ29daAlink_c11daAlink_ANM", ["daAlink_c"], "getMainBckData", 1, True)

    def test_special_names(self):
        self.name("__ct__5ActorFv", ["Actor"], "Actor", 0)
        self.name("__dt__5ActorFv", ["Actor"], "~Actor", 0)
        self.name("__eq__5ActorCFRC5Actor", ["Actor"], "operator==", 1, True, signature="RC5Actor")
        self.name("__as__5ActorFRC5Actor", ["Actor"], "operator=", 1)

    def test_templates(self):
        self.name("set__8TVec3<f>Ffff", ["TVec3"], "set", 3)
        self.name("sinShort__Q25JMath18TSinCosTable<13,f>CFs", ["JMath", "TSinCosTable"], "sinShort", 1, True)

    def test_parameters(self):
        self.name("f__FPiRCiPA4_iPFi_vPM5ActorFPvi_v", [], "f", 5, signature="PiRCiPA4_iPFi_vPM5ActorFPvi_v")
        self.name("mtx_to_posAngle__FPA4_fP4cXyzP5csXyz", [], "mtx_to_posAngle", 3)
        self.name("DspBoot__FPFPv_v", [], "DspBoot", 1)
        self.name("setProcess__10daBullet_cFM10daBullet_cFPCvPvPv_i", ["daBullet_c"], "setProcess", 1)
        self.name("checkBck__8daE_YM_cFPCci", ["daE_YM_c"], "checkBck", 2)


class Tables(unittest.TestCase):
    def test_fixture_modules(self):
        modules = dc.read_modules(os.path.join(FIXTURE, "decomp"), "config/GFXE01/config.yml")
        self.assertEqual(sorted(modules), ["fixture", "r_obj", "r_two"])
        self.assertEqual(modules["r_obj"].splits, "config/GFXE01/rels/r_obj/splits.txt")
        self.assertEqual(dc.module_name("files/RELS.arc:rels/mmem/d_a_obj_ito.rel"), "d_a_obj_ito")
        self.assertEqual(dc.module_name("files/rel/Final/Release/d_a_obj_ito.rel"), "d_a_obj_ito")

    def test_fixture_splits_and_symbols(self):
        root = os.path.join(FIXTURE, "decomp", "config", "GFXE01")
        splits = dc.read_splits(os.path.join(root, "splits.txt"))
        self.assertEqual([path for path, _ in splits], ["main/boot.c", "main/calc.c", "main/actor.cpp",
                                                        "main/legacy.c"])
        self.assertEqual(dict(splits)["main/calc.c"], {".text": (0x80003040, 0x80003200),
                                                       ".data": (0x80004000, 0x80004010)})
        self.assertEqual(dc.split_of(splits, ".text", 0x800031FC), "main/calc.c")
        self.assertEqual(dc.split_of(splits, ".text", 0x80003200), "main/actor.cpp")
        self.assertIsNone(dc.split_of(splits, ".text", 0x80003700))
        symbols = dc.read_symbols(os.path.join(root, "symbols.txt"))
        self.assertEqual(symbols[(".text", 0x80003080)], ("fn_80003080", {"type": "function", "size": "0x40",
                                                                          "scope": "local"}))
        self.assertEqual(symbols[(".data", 0x80004000)][1]["type"], "object")
        self.assertEqual(dc.parse_address("0x80003080"), (".text", 0x80003080))
        self.assertEqual(dc.parse_address(".data:0x80004000"), (".data", 0x80004000))
        self.assertEqual(dc.format_address(".text", 0xEC), ".text:0x000000EC")

    def test_twilight_princess_form(self):
        forms = os.path.join(FIXTURE, "forms", "tp")
        config = dc.read_config(os.path.join(forms, "config.yml"))
        self.assertEqual(config["name"], "framework")
        self.assertEqual(config["splits"], "config/GZ2E01/splits.txt")
        self.assertEqual([dc.module_name(m["object"]) for m in config["modules"]],
                         ["f_pc_profile_lst", "d_a_grass", "d_a_obj_ito", "d_a_mant"])
        self.assertEqual(config["modules"][1]["splits"], "config/GZ2E01/rels/d_a_grass/splits.txt")
        splits = dict(dc.read_splits(os.path.join(forms, "splits.txt")))
        self.assertEqual(splits["REL/executor.c"], {".text": (0, 0x78)})
        self.assertEqual(splits["REL/global_destructor_chain.c"][".dtors"], (0, 8))
        self.assertEqual(splits["d/actor/d_a_obj_ito.cpp"][".text"], (0xEC, 0x25FC))
        symbols = dc.read_symbols(os.path.join(forms, "symbols.txt"))
        self.assertEqual(symbols[(".text", 0x25C0)], ("__sinit_d_a_obj_ito_cpp", {"type": "function",
                                                                                  "size": "0x3C",
                                                                                  "scope": "local"}))
        self.assertEqual(symbols[(".rodata", 0)][1]["type"], "object")

    def test_phantasy_star_online_form(self):
        forms = os.path.join(FIXTURE, "forms", "pso")
        config = dc.read_config(os.path.join(forms, "config.yml"))
        self.assertEqual(config["name"], "psov3")
        self.assertEqual(config["symbols"], "config/GPOE8P/psov3/symbols.txt")
        self.assertEqual(config["modules"], [])
        splits = dict(dc.read_splits(os.path.join(forms, "splits.txt")))
        self.assertEqual(splits["pso/unk/text_8000F740.cpp"], {".text": (0x8000F740, 0x8000F764)})
        self.assertEqual(splits["pso/player/TObjPlayer_80011014.cpp"][".sdata2"], (0x805D7D18, 0x805D7DCC))
        symbols = dc.read_symbols(os.path.join(forms, "symbols.txt"))
        self.assertEqual(symbols[(".init", 0x8000C040)], ("__start", {"type": "function", "size": "0x138",
                                                                      "scope": "weak"}))
        self.assertEqual(symbols[(".text", 0x80019038)][0], "__ct__9TObjCharaFP7TObject")


class Locate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws, cls.decomp = configured_decomp(cls)

    def text(self, module, address, name=None, override=None, section=".text"):
        override = override.encode() if override is not None else None
        return locate(self.decomp, module, section, address, (), name, override).text.decode()

    def error(self, text, module, address, name=None, override=None, section=".text"):
        override = override.encode() if override is not None else None
        with self.assertRaises(Error) as caught:
            locate(self.decomp, module, section, address, (), name, override)
        self.assertIn(text, str(caught.exception))

    def test_c_function(self):
        located = locate(self.decomp, "fixture", ".text", 0x80003040)
        self.assertEqual((located.source, located.line, located.symbol.unit.name),
                         ("src/main/calc.c", 4, "fixture/main/calc"))
        self.assertEqual(located.text, b"int calc_add(int a, int b)\n{\n    return a + b;\n}")
        source = read(os.path.join(self.ws.decomp, "src/main/calc.c"))
        self.assertEqual(source[located.begin:located.end], located.text)

    def test_methods(self):
        self.assertEqual(self.text("fixture", 0x80003280), "int Actor::get() const\n{\n    return m_value;\n}")
        self.assertTrue(self.text("fixture", 0x80003200).startswith("Actor::Actor()\n"))
        self.assertTrue(self.text("fixture", 0x80003240).startswith("Actor::~Actor()\n"))
        self.assertTrue(self.text("fixture", 0x80003480).startswith("int Actor::operator==(const Actor& other)"))

    def test_static_by_name(self):
        self.assertEqual(self.text("fixture", 0x80003080, name="helper"),
                         "static int helper(int x)\n{\n    return x + CALC_LOCAL_STEP;\n}")
        self.error("no definition of fn_80003080", "fixture", 0x80003080)

    def test_overloads(self):
        # By the count of parameters, then by their types.
        self.assertTrue(self.text("fixture", 0x80003300).startswith("void Actor::set(int a, int b)\n"))
        self.assertTrue(self.text("fixture", 0x800032C0).startswith("void Actor::set(int v)\n"))
        self.assertTrue(self.text("fixture", 0x80003340).startswith("void Actor::scale(int v)\n"))
        self.assertTrue(self.text("fixture", 0x80003380).startswith("void Actor::scale(float v)\n"))
        self.assertTrue(self.text("fixture", 0x800033C0).startswith("void Actor::twin(long v)\n"))
        self.assertTrue(self.text("fixture", 0x80003400).startswith("void Actor::twin(char v)\n"))

    def test_overloads_by_text(self):
        # A tag's name has no parameters: the override's text decides, when it is near enough one definition.
        nearer = "void Actor::scale(int v)\n{\n    m_value = m_value * v * 2;\n}\n"
        self.assertTrue(self.text("fixture", 0x80003340, "Actor::scale", nearer).startswith("void Actor::scale(int"))
        self.error("2 definitions of scale__5ActorFi", "fixture", 0x80003340, "Actor::scale")
        twin = "void Actor::twin(long v)\n{\n    m_value += (int)v;\n}\n"
        self.error("too near the override's text to tell apart", "fixture", 0x800033C0, "Actor::twin", twin)

    def test_inline_in_a_header(self):
        located = locate(self.decomp, "fixture", ".text", 0x80003500)
        self.assertEqual((located.source, located.line, located.symbol.unit.name),
                         ("include/game/value.h", 9, "fixture/main/actor"))
        self.assertEqual(located.text, b"int value() const\n    {\n        return v + BONUS_VALUE;\n    }")

    def test_an_object(self):
        located = locate(self.decomp, "fixture", ".data", 0x80004000)
        self.assertEqual((located.source, located.symbol.type), ("src/main/calc.c", "object"))
        self.assertEqual(located.text, b"int calc_table[4] = {1, 2, 3, 4};")
        source = read(os.path.join(self.ws.decomp, "src/main/calc.c"))
        self.assertEqual(source[located.begin:located.end], located.text)

    def test_a_rel(self):
        located = locate(self.decomp, "r_obj", ".text", 0x20)
        self.assertEqual((located.source, located.symbol.unit.name), ("src/r_obj/r_obj.cpp", "r_obj/r_obj/r_obj"))

    def test_errors(self):
        self.error("fixture: no symbol at .text:0x80003020", "fixture", 0x80003020)
        self.error("unit fixture/main/legacy has no source", "fixture", 0x80003600)
        self.error("defined by a macro or across files at src/main/actor.cpp:", "fixture", 0x80003440)
        self.error("no module nothing", "nothing", 0x0)


def cmake_variables(text):
    found = {}
    for match in re.finditer(r"^set\((\S+) (?:\[(=*)\[(.*?)\]\2\]|(\S*))\)$", text, re.M | re.S):
        found[match.group(1)] = match.group(3) if match.group(3) is not None else match.group(4)
    return found


class Overlay(unittest.TestCase):
    def test_overlays_and_cmake_file(self):
        ws = workspace(self)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out)
        decomp, port, tree = ws.decomp, ws.port, os.path.join(out, "tree")
        calc = f"{decomp}/src/main/calc.c"
        self.assertEqual(read(f"{tree}/src/main/calc.c").decode(), (
            f'#line 1 "{calc}"\n'
            '#include "game/bonus.h"\n'
            f'#include "{decomp}/src/main/calc_local.h"\n'
            "\n"
            "int calc_add(int a, int b)\n{\n    return a + b;\n}\n"
            "\n"
            f'#include "{port}/override/helper.c"\n'
            f'#line 13 "{calc}"\n'
            "\n"
            "int fn_800030C0(int x)\n{\n    return x * 3;\n}\n"
            "\n"
            f'#include "{port}/override/calc_value.c"\n'
            f'#line 23 "{calc}"\n'
            "\n"
            "int calc_table[4] = {1, 2, 3, 4};\n"))
        value = f"{decomp}/include/game/value.h"
        original = read(value).decode()
        self.assertEqual(read(f"{tree}/include/game/value.h").decode(), f'#line 1 "{value}"\n' + original.replace(
            '#include "bonus.h"', f'#include "{port}/include/game/bonus.h"').replace(
            "    int value() const\n    {\n        return v + BONUS_VALUE;\n    }\n",
            f'    \n#include "{port}/override/game_Value_value.cpp"\n#line 13 "{value}"\n'))
        shape = f"{decomp}/include/game/shape.h"
        self.assertEqual(read(f"{tree}/include/game/shape.h").decode(), f'#line 1 "{shape}"\n' + read(
            shape).decode().replace('#include "value.h"', f'#include "{tree}/include/game/value.h"'))
        self.assertEqual(sorted(os.path.relpath(os.path.join(d, n), tree) for d, _, ns in os.walk(tree) for n in ns),
                         ["include/game/shape.h", "include/game/value.h", "src/main/calc.c"])

        variables = cmake_variables(read(f"{out}/sl_port.cmake").decode())
        # Last, the empty folder named by the set of shadowed headers.
        shadows = variables["FX_PORT_INCLUDE_DIRS"].split(";")[-1]
        self.assertRegex(shadows, f"^{re.escape(out)}/shadows/[0-9a-f]{{16}}$")
        self.assertEqual(os.listdir(shadows), [])
        self.assertEqual(variables, {
            "FX_DECOMP_ROOT": decomp,
            "FX_OBJDIFF": f"{decomp}/objdiff.json",
            "FX_DECOMP_COMMIT": ws.head(),
            "FX_PORT_UNITS": "fixture/main/calc;fixture/main/actor;r_obj/r_obj/r_obj",
            "FX_PORT_REPLACED": "fixture/main/boot",
            "FX_PORT_LEFT_OUT": "r_obj/REL/executor;r_two/REL/executor",
            "FX_PORT_MISSING": "fixture/main/legacy",
            "FX_PORT_INCLUDE_DIRS": f"{port}/include;{tree}/include;{decomp}/include;{tree}/src;{decomp}/src;{shadows}",
            "FX_PORT_DEPENDS": ";".join(f"{port}/{f}" for f in (
                "port.toml", "port.lock", "override/calc_value.c", "override/game_Value_value.cpp",
                "override/helper.c", "include/game/bonus.h")),
            "FX_UNIT_fixture/main/calc_OVERLAY": f"{tree}/src/main/calc.c",
            "FX_REWRITE_PASSES": "",
            "FX_REWRITE_OUTPUTS": "",
            "FX_REWRITE_DEPFILE": "",
        })

    def test_unchanged_kept_and_stale_removed(self):
        ws = workspace(self)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out)
        overlay = os.path.join(out, "tree", "src", "main", "calc.c")
        os.utime(overlay, (1, 1))
        ws.ok(self, "configure", "--out", out)
        self.assertEqual(os.path.getmtime(overlay), 1)
        shadows = os.listdir(os.path.join(out, "shadows"))
        os.remove(ws.path("override/game_Value_value.cpp"))
        os.remove(ws.path("include/game/bonus.h"))
        ws.ok(self, "lock")
        ws.ok(self, "configure", "--out", out)
        self.assertFalse(os.path.exists(os.path.join(out, "tree", "include", "game")))
        self.assertTrue(os.path.exists(overlay))
        # A header no longer shadowed renames the folder in the include directories, so every unit compiles again.
        self.assertEqual(len(shadows), 1)
        self.assertNotIn(shadows[0], os.listdir(os.path.join(out, "shadows")))
        self.assertEqual(len(os.listdir(os.path.join(out, "shadows"))), 1)


    def test_ctors_entries(self):
        # A `.ctors` entry, static or extern, loses its section and gains SL_CW_CTOR on its own line; one in a comment
        # stays; a `.dtors` entry or a `.ctors` one of another form stops the configure at its line, but in a unit
        # the port leaves out.
        ws = workspace(self)
        out = os.path.join(ws.root, "out")
        repin(self, ws, "B", [("src/main/actor.cpp", "int actor_total()\n",
                               "static void actor_init()\n{\n}\n\n"
                               "// __declspec(section \".ctors\") is how CodeWarrior's units register one.\n"
                               "__declspec(section \".ctors\") static void *const actor_init_ref = "
                               "(void *)actor_init;\n\nint actor_total()\n")])
        ws.ok(self, "configure", "--out", out)
        actor = f"{ws.decomp}/src/main/actor.cpp"
        original = read(actor).decode()
        overlay = read(os.path.join(out, "tree", "src", "main", "actor.cpp")).decode()
        self.assertEqual(overlay, f'#line 1 "{actor}"\n' + original.replace(
            '__declspec(section ".ctors") static void *const actor_init_ref = (void *)actor_init;',
            "static void *const actor_init_ref = (void *)actor_init; SL_CW_CTOR(actor_init_ref)").replace(
            '#include "actor_local.h"', f'#include "{ws.decomp}/src/main/actor_local.h"'))
        self.assertEqual(overlay.count("\n"), original.count("\n") + 1)
        variables = cmake_variables(read(f"{out}/sl_port.cmake").decode())
        self.assertEqual(variables["FX_UNIT_fixture/main/actor_OVERLAY"], f"{out}/tree/src/main/actor.cpp")

        repin(self, ws, "C", [("src/main/actor.cpp", "static void *const actor_init_ref",
                               "extern void *const actor_init_ref")])
        ws.ok(self, "configure", "--out", out)
        self.assertIn("extern void *const actor_init_ref = (void *)actor_init; SL_CW_CTOR(actor_init_ref)\n",
                      read(os.path.join(out, "tree", "src", "main", "actor.cpp")).decode())

        repin(self, ws, "D", [("src/main/actor.cpp", "extern void *const actor_init_ref = (void *)actor_init;",
                               "static void (*const actor_init_ref)() = actor_init;")])
        ws.fails(self, "src/main/actor.cpp:62: a .ctors entry the overlay cannot rewrite", "configure", "--out", out)
        repin(self, ws, "E", [("src/main/actor.cpp", '__declspec(section ".ctors") static void (*const',
                               '__declspec(section ".dtors") static void (*const')])
        ws.fails(self, "src/main/actor.cpp:62: a .dtors entry", "configure", "--out", out)
        # The units the port leaves out are not compiled, so their entries are not read.
        repin(self, ws, "F", [("src/main/actor.cpp", '__declspec(section ".dtors") static void (*const',
                               "static void (*const"),
                              ("src/REL/executor.c", "void _prolog(void)\n",
                               '__declspec(section ".dtors") extern void (*const fini)(void) = _epilog;\n'
                               "void _prolog(void)\n")])
        ws.ok(self, "configure", "--out", out)
        self.assertFalse(os.path.exists(os.path.join(out, "tree", "src", "REL", "executor.c")))


class Check(unittest.TestCase):
    def test_passes(self):
        ws = workspace(self)
        self.assertEqual(ws.ok(self, "check").stdout, "sl_port: check passed\n")

    def failure(self, text, change):
        ws = workspace(self)
        change(ws)
        ws.fails(self, text, "check")

    def lock_edit(self, ws, function):
        lock = ws.lock()
        function(lock)
        ws.set_lock(lock)

    def test_failures(self):
        def entry(ws, file):
            return next(e for e in ws.lock()["overrides"] if e["file"] == file)

        cases = {
            "no port.lock": lambda ws: os.remove(ws.path("port.lock")),
            "port.lock is for the decompilation at elsewhere": lambda ws: self.lock_edit(
                ws, lambda lock: lock["decomp"].update(path="elsewhere")),
            "the decompilation is at": lambda ws: (
                ws.commit("B", edits=[("src/main/calc.c", "a + b", "b + a")]),
                git(ws.decomp, "fetch", "-q", "origin"), git(ws.decomp, "checkout", "-q", "origin/main")),
            "the decompilation's files are modified": lambda ws: ws.edit("decomp/src/main/calc.c", "a + b", "b + a"),
            "override/extra.c has no lock entry": lambda ws: write(
                ws.path("override/extra.c"),
                "// sonar-override: fixture 0x80003040 change\nint calc_add(int a, int b)\n{\n    return b + a;\n}\n"),
            "override/calc_value.c's tag is not its lock entry's": lambda ws: ws.edit(
                "override/calc_value.c", " change\n", " seam\n"),
            "port.lock has override/helper.c, which does not exist": lambda ws: os.remove(
                ws.path("override/helper.c")),
            "override/calc_value.c: the first line is not": lambda ws: ws.edit(
                "override/calc_value.c", "// sonar-override:", "// override:"),
            "include/game/shape.h has no lock entry": lambda ws: write(
                ws.path("include/game/shape.h"), "// sonar-shadow: change\n"),
            "include/game/bonus.h's tag is not its lock entry's": lambda ws: ws.edit(
                "include/game/bonus.h", "sonar-shadow: change", "sonar-shadow: portability"),
            "port.lock has include/game/bonus.h, which does not exist": lambda ws: os.remove(
                ws.path("include/game/bonus.h")),
            "which the decompilation does not have": lambda ws: self.lock_edit(
                ws, lambda lock: lock["headers"][0].update(original="include/game/gone.h")),
            "override/helper.c's original, src/main/calc.c, is not the lock's": lambda ws: self.lock_edit(
                ws, lambda lock: next(e for e in lock["overrides"] if e["file"] == "override/helper.c").update(
                    blob="0" * 40)),
            "override/helper.c's original definition in src/main/calc.c is not the lock's": lambda ws: self.lock_edit(
                ws, lambda lock: next(e for e in lock["overrides"] if e["file"] == "override/helper.c").update(
                    text_sha256="0" * 64)),
            "include/game/bonus.h's original, include/game/bonus.h, is not the lock's": lambda ws: self.lock_edit(
                ws, lambda lock: lock["headers"][0].update(base="0" * 40)),
            "units.replace's pattern 'nothing/*' takes no unit": lambda ws: ws.edit(
                "port.toml", 'replace = ["fixture/main/boot"]', 'replace = ["fixture/main/boot", "nothing/*"]'),
            "override/calc_value.c is in fixture/main/calc, which units.replace takes": lambda ws: ws.edit(
                "port.toml", 'replace = ["fixture/main/boot"]', 'replace = ["fixture/main/boot", "*/calc"]'),
            "override/calc_value.c is in fixture/main/calc, which units.leave_out takes": lambda ws: ws.edit(
                "port.toml", 'leave_out = ["*/REL/executor"]', 'leave_out = ["*/REL/executor", "*/calc"]'),
            "port.toml: unknown key decomp.branches": lambda ws: ws.edit(
                "port.toml", 'branch = "main"', 'branches = "main"'),
            "port.toml: port.prefix 'F X' is not a CMake name": lambda ws: ws.edit(
                "port.toml", 'prefix = "FX"', 'prefix = "F X"'),
            "port.toml: decomp.config is required": lambda ws: ws.edit(
                "port.toml", 'config = "config/GFXE01/config.yml"\n', ""),
            "units.leave_out's pattern '!fixture/main/calc' takes no unit": lambda ws: ws.edit(
                "port.toml", 'leave_out = ["*/REL/executor"]', 'leave_out = ["*/REL/executor", "!fixture/main/calc"]'),
            "units.leave_out's pattern '!r_two/REL/executor' takes no unit": lambda ws: ws.edit(
                "port.toml", 'leave_out = ["*/REL/executor"]', 'leave_out = ["!r_two/REL/executor", "*/REL/executor"]'),
            "port.toml: rewrite must be a table of passes' tables": lambda ws: ws.edit(
                "port.toml", "[port]\n", 'rewrite = "host64"\n\n[port]\n'),
            "port.toml: rewrite.host64 must be a table": lambda ws: ws.edit(
                "port.toml", "[port]\n", "rewrite = { host64 = 1 }\n\n[port]\n"),
            "port.toml: unknown rewrite pass [rewrite.host32]": lambda ws: ws.edit(
                "port.toml", "[gate]\n", "[rewrite.host32]\n\n[gate]\n"),
            "port.toml: unknown key rewrite.host64.unsinged": lambda ws: ws.edit(
                "port.toml", "[gate]\n", '[rewrite.host64]\nunsinged = "uaddr"\n\n[gate]\n'),
            "port.toml: rewrite.host64.unsigned must be a string": lambda ws: ws.edit(
                "port.toml", "[gate]\n", "[rewrite.host64]\nunsigned = 1\n\n[gate]\n"),
        }
        self.assertTrue(entry)
        for text, change in cases.items():
            with self.subTest(text):
                self.failure(text, change)

    def test_configure_commands(self):
        ws = workspace(self)
        ws.edit("port.toml", 'configure = ["python3", "configure.py"]',
                'configure = [["python3", "-c", "print(1)"], ["python3", "configure.py"]]')
        ws.ok(self, "check")
        ws.edit("port.toml", '[["python3", "-c", "print(1)"], ["python3", "configure.py"]]',
                '[["python3", "-c", "import sys; sys.exit(3)"]]')
        ws.ok(self, "check")  # its outputs are newer than HEAD and configure.py: not run
        os.remove(os.path.join(ws.decomp, "objdiff.json"))
        ws.fails(self, "the decompilation's configure, python3 -c import sys; sys.exit(3), failed with 3", "check")


class Commands(unittest.TestCase):
    def test_new(self):
        ws = workspace(self)
        result = ws.ok(self, "new", "fixture", "0x80003040", "portability")
        self.assertEqual(result.stdout, "sl_port: wrote override/calc_add.c, calc_add from src/main/calc.c:4\n")
        self.assertEqual(read(ws.path("override/calc_add.c")).decode(),
                         "// sonar-override: fixture .text:0x80003040 portability\n"
                         "int calc_add(int a, int b)\n{\n    return a + b;\n}\n")
        source = read(os.path.join(ws.decomp, "src/main/calc.c"))
        entry = next(e for e in ws.lock()["overrides"] if e["file"] == "override/calc_add.c")
        begin = source.index(b"int calc_add")
        self.assertEqual(entry, {
            "file": "override/calc_add.c", "module": "fixture", "address": ".text:0x80003040", "kind": "portability",
            "symbol": "calc_add", "unit": "fixture/main/calc", "source": "src/main/calc.c",
            "blob": git(ws.decomp, "rev-parse", "HEAD:src/main/calc.c"), "begin": begin, "end": begin + 48,
            "text_sha256": hashlib.sha256(source[begin:begin + 48]).hexdigest(),
        })
        ws.ok(self, "check")
        ws.ok(self, "new", "fixture", ".text:0x80003300", "interpolation")
        self.assertTrue(os.path.exists(ws.path("override/Actor_set.cpp")))
        ws.ok(self, "new", "r_obj", "0x20", "seam", "rel/obj_value.cpp")
        self.assertTrue(read(ws.path("override/rel/obj_value.cpp")).startswith(
            b"// sonar-override: r_obj .text:0x00000020 seam\nint obj_value()\n"))
        ws.ok(self, "check")
        ws.fails(self, "fixture .text:0x80003100 already has an override", "new", "fixture", "0x80003100", "change",
                 "other.c")
        ws.fails(self, "override/calc_add.c exists", "new", "fixture", "0x800030C0", "change", "calc_add.c")
        ws.fails(self, "the kind 'tweak' is not one of", "new", "fixture", "0x800030C0", "tweak")

    def test_shadow(self):
        ws = workspace(self)
        result = ws.ok(self, "shadow", "game/shape.h", "portability")
        self.assertEqual(result.stdout, "sl_port: wrote include/game/shape.h, a copy of include/game/shape.h\n")
        original = read(os.path.join(ws.decomp, "include/game/shape.h"))
        self.assertEqual(read(ws.path("include/game/shape.h")), b"// sonar-shadow: portability\n" + original)
        self.assertIn({"file": "include/game/shape.h", "original": "include/game/shape.h", "kind": "portability",
                       "base": git(ws.decomp, "rev-parse", "HEAD:include/game/shape.h")}, ws.lock()["headers"])
        ws.ok(self, "shadow", "main/calc_local.h", "change")
        self.assertIn("src/main/calc_local.h", [h["original"] for h in ws.lock()["headers"]])
        ws.ok(self, "check")
        ws.fails(self, "no include root or stand-in of the decompilation has game/none.h", "shadow", "game/none.h",
                 "change")
        ws.fails(self, "include/game/bonus.h exists", "shadow", "game/bonus.h", "change")

    def test_show(self):
        ws = workspace(self)
        self.assertEqual(ws.ok(self, "show", "fixture", "0x80003100").stdout,
                         "symbol  calc_value\nunit    fixture/main/calc\nsource  src/main/calc.c:19-22\n"
                         "int calc_value(void)\n{\n    return helper(10) + BONUS_VALUE;\n}\n")
        self.assertIn("source  src/main/calc.c:9-12\nstatic int helper", ws.ok(self, "show", "fixture",
                                                                             "0x80003080").stdout)
        before = snapshot(ws.port)
        ws.ok(self, "show", "fixture", "0x80003500")
        self.assertEqual(snapshot(ws.port), before)

    def test_status(self):
        ws = workspace(self)
        self.assertEqual(ws.ok(self, "status").stdout,
                         "units       7\nmatched     7\nwith source 6\nreplaced    1\nleft out    2\nmissing     1\n"
                         "overrides   3 (change 3)\nheaders     1 (change 1)\nmissing units:\n  fixture/main/legacy\n")

    def test_left_out_but_one(self):
        ws = workspace(self)
        ws.edit("port.toml", 'leave_out = ["*/REL/executor"]', 'leave_out = ["*/REL/executor", "!r_two/*"]')
        ws.ok(self, "check")
        self.assertIn("left out    1\n", ws.ok(self, "status").stdout)

    def test_lock(self):
        ws = workspace(self, locked=False)
        result = ws.ok(self, "lock")
        self.assertIn(", 3 overrides and 1 shadowed header\n", result.stdout)
        first = read(ws.path("port.lock"))
        self.assertTrue(first.endswith(b"}\n"))
        ws.ok(self, "lock")
        self.assertEqual(read(ws.path("port.lock")), first)
        ws.commit("B", edits=[("src/main/calc.c", "a + b", "b + a")])
        git(ws.decomp, "fetch", "-q", "origin")
        git(ws.decomp, "checkout", "-q", "origin/main")
        ws.fails(self, "'lock --repin' takes the decompilation's HEAD", "lock")
        ws.ok(self, "lock", "--repin")
        self.assertEqual(ws.lock()["decomp"]["commit"], ws.head())


# CodeWarrior asm functions added to calc.c, in the forms the locator takes whole, and one with C under #else.
ASM_SYMBOLS = ("asm_plain = .text:0x80003140; // type:function size:0x20 scope:global\n"
               "asm_static = .text:0x80003160; // type:function size:0x20 scope:local\n"
               "asm_inline = .text:0x80003180; // type:function size:0x20 scope:global\n"
               "asm_guarded = .text:0x800031A0; // type:function size:0x20 scope:global\n")
ASM_PLAIN = "asm\nint asm_plain(int x)\n{\n    nofralloc\n    addi r3, r3, 1\n    blr\n}"
ASM_STATIC = "static /* local */ asm int asm_static(int x)\n{\n    nofralloc\n    addi r3, r3, 2\n    blr\n}"
ASM_INLINE = "inline asm int asm_inline(int x)\n{\n    nofralloc\n    addi r3, r3, 3\n    blr\n}"
ASM_GUARDED = ("#ifdef __MWERKS__\nasm int asm_guarded(int x)\n{\n    nofralloc\n    addi r3, r3, 4\n    blr\n}\n"
               "#else\nint asm_guarded(int x)\n{\n    return x + 4;\n}\n#endif\n")
ASM_CALC = ("int calc_table[4] = {1, 2, 3, 4};\n", "int calc_table[4] = {1, 2, 3, 4};\n\n"
            + "\n\n".join((ASM_PLAIN, ASM_STATIC, ASM_INLINE, ASM_GUARDED)))


OBJECT_SYMBOLS = ("calc_name = .data:0x80004010; // type:object size:0x4 scope:local\n"
                  "calc_low = .data:0x80004014; // type:object size:0x4 scope:global\n"
                  "calc_high = .data:0x80004018; // type:object size:0x4 scope:global\n"
                  "calc_end = .data:0x8000401C; // type:label scope:global\n")
OBJECT_NAME = 'static const char *calc_name = "calc";'
OBJECT_CALC = ("int calc_table[4] = {1, 2, 3, 4};\n", "int calc_table[4] = {1, 2, 3, 4};\n"
               + OBJECT_NAME + " /* its name */\nint calc_low = 1, calc_high = 2;\n")


class Objects(unittest.TestCase):
    """An object's definition, overridden as a function's is: its extent with its ';', and refused where the
    declaration defines others too."""

    def test_located_and_overridden(self):
        ws = workspace(self)
        symbols = read(os.path.join(FIXTURE, "decomp/config/GFXE01/symbols.txt")).decode() + OBJECT_SYMBOLS
        splits = read(os.path.join(FIXTURE, "decomp/config/GFXE01/splits.txt")).decode()
        ws.commit("objects", edits=[("src/main/calc.c", *OBJECT_CALC)],
                  files={"config/GFXE01/symbols.txt": symbols,
                         "config/GFXE01/splits.txt": splits.replace("end:0x80004010", "end:0x80004020")})
        git(ws.decomp, "fetch", "-q", "origin")
        git(ws.decomp, "checkout", "-q", "origin/main")
        ws.ok(self, "lock", "--repin")
        decomp = dc.Decomp(ws.decomp, "config/GFXE01/config.yml")
        source = read(os.path.join(ws.decomp, "src/main/calc.c"))
        located = locate(decomp, "fixture", ".data", 0x80004010)
        self.assertEqual(located.text.decode(), OBJECT_NAME)
        self.assertEqual(source[located.begin:located.end], located.text)
        self.assertEqual(located.line, source[:located.begin].count(b"\n") + 1)
        for address in (0x80004014, 0x80004018):
            with self.assertRaises(Error) as caught:
                locate(decomp, "fixture", ".data", address)
            self.assertIn("is defined in one declaration with others at src/main/calc.c:", str(caught.exception))
        with self.assertRaises(Error) as caught:
            locate(decomp, "fixture", ".data", 0x8000401C)
        self.assertIn("calc_end at .data:0x8000401C is not a function or an object", str(caught.exception))

        ws.ok(self, "new", "fixture", ".data:0x80004000", "portability")
        tag = "// sonar-override: fixture .data:0x80004000 portability\n"
        self.assertEqual(read(ws.path("override/calc_table.c")).decode(), tag + "int calc_table[4] = {1, 2, 3, 4};\n")
        write(ws.path("override/calc_table.c"), tag + "int calc_table[4] = {5, 6, 7, 8};\n")
        ws.ok(self, "new", "fixture", ".data:0x80004010", "portability")
        write(ws.path("override/calc_name.c"), "// sonar-override: fixture .data:0x80004010 portability\n"
              'static const char *calc_name = "port";\n')
        ws.ok(self, "check")
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out)
        overlay = read(os.path.join(out, "tree", "src", "main", "calc.c")).decode()
        self.assertIn(f'\n#include "{ws.port}/override/calc_table.c"\n#line ', overlay)
        self.assertIn(f'\n#include "{ws.port}/override/calc_name.c"\n#line ', overlay)
        self.assertNotIn("{1, 2, 3, 4}", overlay)
        self.assertNotIn(OBJECT_NAME, overlay)
        self.assertIn(" /* its name */\nint calc_low = 1, calc_high = 2;\n", overlay)

        compiler = host_compiler(False)
        if not compiler:
            self.skipTest("no GCC or Clang C compiler")
        includes = cmake_variables(read(os.path.join(out, "sl_port.cmake")).decode())["FX_PORT_INCLUDE_DIRS"]
        command = [compiler, "-fsyntax-only", "-DFIXTURE=1"] + ["-I" + d for d in includes.split(";")]
        result = subprocess.run(command + [os.path.join(out, "tree", "src", "main", "calc.c")], capture_output=True,
                                text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class Asm(unittest.TestCase):
    """CodeWarrior asm functions: the locator's extent takes 'asm' and the 'static' or 'inline' before it, so an
    override leaves none of it in the unit; one under #ifdef __MWERKS__ is overridden in its #else's C."""

    def test_located_whole_and_overridden(self):
        ws = workspace(self)
        symbols = read(os.path.join(FIXTURE, "decomp/config/GFXE01/symbols.txt")).decode() + ASM_SYMBOLS
        ws.commit("asm", edits=[("src/main/calc.c", *ASM_CALC)], files={"config/GFXE01/symbols.txt": symbols})
        git(ws.decomp, "fetch", "-q", "origin")
        git(ws.decomp, "checkout", "-q", "origin/main")
        ws.ok(self, "lock", "--repin")
        decomp = dc.Decomp(ws.decomp, "config/GFXE01/config.yml")
        source = read(os.path.join(ws.decomp, "src/main/calc.c"))
        guarded_c = ASM_GUARDED.split("#else\n")[1].split("\n#endif")[0]
        functions = (("asm_plain", 0x80003140, ASM_PLAIN, "int asm_plain(int x)\n{\n    return x + 1;\n}\n"),
                     ("asm_static", 0x80003160, ASM_STATIC, "static int asm_static(int x)\n{\n    return x + 2;\n}\n"),
                     ("asm_inline", 0x80003180, ASM_INLINE, "inline int asm_inline(int x)\n{\n    return x + 3;\n}\n"),
                     ("asm_guarded", 0x800031A0, guarded_c, "int asm_guarded(int x)\n{\n    return x * 4;\n}\n"))
        for name, address, text, override in functions:
            located = locate(decomp, "fixture", ".text", address)
            self.assertEqual(located.text.decode(), text)
            self.assertEqual(source[located.begin:located.end], located.text)
            self.assertEqual(located.line, source[:located.begin].count(b"\n") + 1)
            ws.ok(self, "new", "fixture", hex(address), "portability")
            tag = f"// sonar-override: fixture .text:0x{address:08X} portability\n"
            self.assertEqual(read(ws.path(f"override/{name}.c")).decode(), tag + text + "\n")
            write(ws.path(f"override/{name}.c"), tag + override)
        ws.ok(self, "check")
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out)
        overlay = read(os.path.join(out, "tree", "src", "main", "calc.c")).decode()
        for name, _, text, _ in functions:
            self.assertIn(f'\n#include "{ws.port}/override/{name}.c"\n#line ', overlay)
            self.assertNotIn(text, overlay)
        self.assertNotIn("asm int asm_plain", overlay)
        self.assertNotIn("asm\n", overlay.split("#ifdef __MWERKS__")[0])
        self.assertIn("#ifdef __MWERKS__\nasm int asm_guarded(int x)\n", overlay)

        compiler = host_compiler(False)
        if not compiler:
            self.skipTest("no GCC or Clang C compiler")
        includes = cmake_variables(read(os.path.join(out, "sl_port.cmake")).decode())["FX_PORT_INCLUDE_DIRS"]
        command = [compiler, "-fsyntax-only", "-DFIXTURE=1"] + ["-I" + d for d in includes.split(";")]
        result = subprocess.run(command + [os.path.join(out, "tree", "src", "main", "calc.c")], capture_output=True,
                                text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run(command + [os.path.join(ws.decomp, "src", "main", "calc.c")], capture_output=True,
                                text=True)
        self.assertNotEqual(result.returncode, 0, "the original's asm compiles on the host")


R_OBJ = "int obj_value()\n{\n    return 7;\n}\n"
# port.toml's edit that names the stand-in include/libc.
STAND_IN = ('include = ["include", "src"]\n', 'include = ["include", "src"]\nstand_ins = ["include/libc"]\n')


class Headers(unittest.TestCase):
    SOURCES = ("src/main/calc.c", "src/main/actor.cpp", "src/r_obj/r_obj.cpp")

    def port(self, files=None):
        """A workspace pinned to origin's next commit, which adds the stand-in include/libc and files; its overlays in
        out/, outside the port's root; and a compile_commands.json for the units it compiles, with the host's cc, as a
        build writes it: (the workspace, out, the file's path, its entries)."""
        ws = workspace(self)
        ws.commit("B", files={"include/libc/stdio.h": "/* The console's stdio.h. */\n", **(files or {})})
        git(ws.decomp, "fetch", "-q", "origin")
        git(ws.decomp, "checkout", "-q", "origin/main")
        ws.edit("port.toml", *STAND_IN)
        ws.ok(self, "lock", "--repin")
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out)
        include_dirs = cmake_variables(read(os.path.join(out, "sl_port.cmake")).decode())["FX_PORT_INCLUDE_DIRS"]
        build = os.path.join(ws.root, "build")
        os.makedirs(build)
        entries = []
        for source in self.SOURCES:
            overlay = os.path.join(out, "tree", source)
            file = overlay if os.path.exists(overlay) else os.path.join(ws.decomp, source)
            obj = f"CMakeFiles/fixture.dir/{source}.o"
            args = ["cc", "-x", "c++" if source.endswith(".cpp") else "c", "-DFIXTURE=1",
                    *("-I" + folder for folder in include_dirs.split(";")),
                    "-MD", "-MT", obj, "-MF", obj + ".d", "-o", obj, "-c", file]
            if source.endswith(".cpp"):
                entries.append({"directory": build, "command": shlex.join(args), "file": file})
            else:
                entries.append({"directory": build, "arguments": args, "file": file})
        commands = os.path.join(build, "compile_commands.json")
        write(commands, json.dumps(entries, indent=2))
        return ws, out, commands, entries

    def test_passes(self):
        ws, out, commands, _ = self.port()
        # calc_local.h and actor_local.h; bonus.h's shadow, the overlays of shape.h and value.h, and three overrides.
        self.assertEqual(ws.ok(self, "headers", "--out", out, commands).stdout,
                         "units       3\nheaders     2 in the decompilation, 6 in the port\n")

    def test_missing_header(self):
        ws, out, commands, _ = self.port({"src/r_obj/r_obj.cpp": '#include "game/missing.h"\n\n' + R_OBJ})
        result = ws.fails(self, "sl_port: 1 of 3 units failed:\nr_obj/r_obj/r_obj does not preprocess:\n", "headers",
                          "--out", out, commands)
        self.assertRegex(result.stderr, r"\n  .*r_obj\.cpp:1:10: fatal error: .*game/missing\.h")

    def test_stand_in_through_two_headers(self):
        ws, out, commands, _ = self.port({
            "include/game/outer.h": '#include "inner.h"\n',
            "include/game/inner.h": "#include <libc/stdio.h>\n",
            "src/r_obj/r_obj.cpp": '#include "game/outer.h"\n\n' + R_OBJ})
        result = ws.fails(self, "sl_port: 1 of 3 units failed:\n", "headers", "--out", out, commands)
        self.assertTrue(result.stderr.endswith(
            "\nr_obj/r_obj/r_obj reaches the stand-in include/libc:\n  src/r_obj/r_obj.cpp\n  include/game/outer.h\n"
            "  include/game/inner.h\n  include/libc/stdio.h\n"), result.stderr)

    def test_unit_with_no_command(self):
        ws, out, commands, entries = self.port()
        write(commands, json.dumps(entries[:1]))
        result = ws.fails(self, "sl_port: 2 of 3 units failed:\n", "headers", "--out", out, commands)
        self.assertIn(f"\nfixture/main/actor has no command for src/main/actor.cpp in {commands}\n", result.stderr)
        self.assertIn(f"\nr_obj/r_obj/r_obj has no command for src/r_obj/r_obj.cpp in {commands}\n", result.stderr)

    def test_header_taken_back_from_a_stand_in(self):
        ws, out, commands, _ = self.port({
            "include/libc/math.h": "/* The console's math.h, which the units may reach. */\n",
            "src/r_obj/r_obj.cpp": "#include <libc/math.h>\n\n" + R_OBJ})
        ws.fails(self, "r_obj/r_obj/r_obj reaches the stand-in include/libc:\n", "headers", "--out", out, commands)
        ws.edit("port.toml", 'stand_ins = ["include/libc"]', 'stand_ins = ["include/libc", "!include/libc/math.h"]')
        ws.ok(self, "check")
        ws.ok(self, "headers", "--out", out, commands)
        ws.edit("port.toml", '"include/libc", "!include/libc/math.h"', '"!include/libc/math.h", "include/libc"')
        ws.fails(self, "decomp.stand_ins's '!include/libc/math.h' is under no stand-in before it", "check")

    def test_stand_in_that_does_not_exist(self):
        ws = workspace(self)
        ws.edit("port.toml", *STAND_IN)
        write(os.path.join(ws.decomp, "include/libc/stdio.h"), "")  # untracked: not at the pin
        ws.fails(self, f"decomp.stand_ins's 'include/libc' is not in the decompilation at {ws.head()[:12]}", "check")
        ws.edit("port.toml", 'stand_ins = ["include/libc"]', 'stand_ins = ["include", "!include/libc/stdio.h"]')
        ws.fails(self, f"decomp.stand_ins's '!include/libc/stdio.h' is not in the decompilation at {ws.head()[:12]}",
                 "check")


def compile_objects(test, prefix, sources, flags=()):
    """The C sources compiled by the host's C compiler into objects in a folder of their own; the test skipped when
    there is no GCC or Clang."""
    cc = host_compiler(False)
    if not cc:
        test.skipTest("no GCC or Clang C compiler")
    folder = tempfile.mkdtemp(prefix=prefix, dir=TMP_ROOT)
    test.addCleanup(shutil.rmtree, folder, True)
    paths = []
    for name, text in sources.items():
        source = os.path.join(folder, name + ".c")
        write(source, text)
        paths.append(os.path.join(folder, name + ".o"))
        subprocess.run([cc, *flags, "-c", "-o", paths[-1], source], check=True)
    return paths


class Libm(unittest.TestCase):
    """sl_port.py libm on objects the host's C compiler compiles; it reads no port."""

    def objects(self, sources):
        return compile_objects(self, "sl_port-libm-", sources, ("-O0", "-fno-builtin"))

    def libm(self, *args):
        return subprocess.run([sys.executable, TOOL, "libm", "--nm", NM, *args], capture_output=True, text=True,
                              cwd=TMP_ROOT)

    def test_passes_and_fails(self):
        good, bad = self.objects({
            "good": "double sl_legacy_sin(double);\ndouble fma(double, double, double);\n"
                    "double f(double x) { return fma(sl_legacy_sin(x), x, x); }\n",
            "bad": "double sin(double);\nfloat sqrtf(float);\nint __fpclassifyf(float);\n"
                   "double f(double x) { return sin(x) + sqrtf((float)x) + __fpclassifyf((float)x); }\n"})
        result = self.libm(good)
        self.assertEqual((result.returncode, result.stdout),
                         (0, "sl_port: libm passed, 1 object calling none of the host's math library\n"), result.stderr)
        result = self.libm(good, bad)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("1 of 2 objects call the host's math library", result.stderr)
        self.assertIn(f"  {bad} calls the host's math library: __fpclassifyf, sin, sqrtf\n", result.stderr)
        result = self.libm("--nm", "no-such-nm", good)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("cannot run no-such-nm", result.stderr)


class Symbols(unittest.TestCase):
    """sl_port.py symbols on objects the host's C compiler compiles and an archive of one; it reads no port."""

    def objects(self, sources):
        return compile_objects(self, "sl_port-symbols-", sources, ("-O0",))

    def symbols(self, *args):
        return subprocess.run([sys.executable, TOOL, "symbols", "--nm", NM, *args], capture_output=True, text=True,
                              cwd=TMP_ROOT)

    def test_passes_and_fails(self):
        # good names GX only in a constant, a string and a name that does not start with it; bad defines GX's FIFO
        # and calls one of its functions.
        good, bad = self.objects({
            "good": "int GX_TRUE_ = 1;\nconst char* s = \"GXBegin\";\nvoid sGXNotOne(void) {}\n",
            "bad": "volatile unsigned GXWGFifo;\nvoid GXSetZMode(int, int, int);\n"
                   "void f(void) { GXSetZMode(1, 3, 1); GXWGFifo = 0; }\n"})
        result = self.symbols("--none", "^GX[A-Z]", good)
        self.assertEqual((result.returncode, result.stdout),
                         (0, "sl_port: symbols passed, 1 file with no symbol ^GX[A-Z] finds\n"), result.stderr)
        result = self.symbols("--none", "^GX[A-Z]", good, bad)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("1 of 2 files define or use a symbol ^GX[A-Z] finds", result.stderr)
        self.assertIn(f"  {bad}: GXSetZMode, GXWGFifo\n", result.stderr)

        # An archive's members are read together.
        ar = shutil.which(os.environ.get("SL_TEST_AR") or "ar")
        if ar:
            archive = os.path.join(os.path.dirname(bad), "libbad.a")
            subprocess.run([ar, "rcs", archive, good, bad], check=True)
            result = self.symbols("--none", "^GX[A-Z]", archive)
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertIn(f"  {archive}: GXSetZMode, GXWGFifo\n", result.stderr)

        result = self.symbols("--none", "^GX[", good)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("is not a regular expression", result.stderr)
        result = self.symbols("--none", "^GX[A-Z]", "--nm", "no-such-nm", good)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("cannot run no-such-nm", result.stderr)


# The fixture's SDK for sl_port.py sdk: two units, os and gx, their functions in the symbols, a label at one's address
# as the SDK's interrupt functions have, a header's macro on one, and a game unit that calls three, one through the macro and none in its comments or strings.
SDK_SPLITS = ("main/legacy.c:\n\t.text       start:0x80003600 end:0x80003700\n",
              "main/legacy.c:\n\t.text       start:0x80003600 end:0x80003700\n\n"
              "sdk/os.c:\n\t.text       start:0x80003700 end:0x80003800\n\n"
              "sdk/gx.c:\n\t.text       start:0x80003800 end:0x80003900\n")
SDK_SYMBOLS = ("OSReport = .text:0x80003700; // type:function size:0x40 scope:global\n"
               "__RAS_OSReport_begin = .text:0x80003700; // type:label scope:global\n"
               "OSAllocFromHeap = .text:0x80003740; // type:function size:0x40 scope:global\n"
               "OSUnused = .text:0x80003780; // type:function size:0x40 scope:global\n"
               "OSLocal = .text:0x800037C0; // type:function size:0x40 scope:local\n"
               "GXBegin = .text:0x80003800; // type:function size:0x40 scope:global\n")
SDK_HEADER = "#define OSAlloc(size) \\\n    OSAllocFromHeap(__OSCurrHeap, (size))\n"
SDK_CALLS = ('int calc_table[4] = {1, 2, 3, 4};\n',
             'int calc_table[4] = {1, 2, 3, 4};\n\n'
             '/* OSUnused, in a comment and strings only; OSLocal, local to the SDK. */\n'
             'void calc_log(void)\n{\n    OSReport("OSUnused");\n    OSReport(\'x\');\n    OSLocal();\n'
             '    GXBegin();\n    OSAlloc(32); // OSUnused\n}\n')
SDK_TABLE = '\n[sdk]\nunits = ["fixture/sdk/*"]\nlater = ["*/gx"]\n'


class Sdk(unittest.TestCase):
    """sl_port.py sdk on the fixture port given an SDK, against glue objects the host's C compiler compiles."""

    def glue(self, sources):
        return compile_objects(self, "sl_port-sdk-", sources)

    def test_missing_and_ok(self):
        ws = workspace(self)
        ws.commit("B", edits=[("config/GFXE01/splits.txt", *SDK_SPLITS), ("src/main/calc.c", *SDK_CALLS)],
                  files={"config/GFXE01/symbols.txt": read(os.path.join(FIXTURE, "decomp/config/GFXE01/symbols.txt"))
                         .decode() + SDK_SYMBOLS, "include/game/sdk.h": SDK_HEADER})
        git(ws.decomp, "fetch", "-q", "origin")
        git(ws.decomp, "checkout", "-q", "origin/main")
        ws.edit("port.toml", 'leave_out = ["*/REL/executor"]', 'leave_out = ["*/REL/executor", "fixture/sdk/*"]')
        ws.ok(self, "lock", "--repin")
        none, report, alloc = self.glue({
            "none": "int glue_none(void) { return 0; }\n",
            "report": "void OSReport(const char* text) { (void)text; }\n",
            "alloc": "void* OSAllocFromHeap(int heap, unsigned size) { (void)heap; (void)size; return (void*)0; }\n"})
        ws.fails(self, "port.toml has no [sdk] units", "sdk", "--nm", NM, report)
        write(ws.path("port.toml"), read(ws.path("port.toml")).decode() + SDK_TABLE)
        result = ws.fails(self, "2 of the 2 SDK functions the game calls are not defined", "sdk", "--nm", NM, none)
        self.assertEqual(result.stdout, "missing OSReport 2\nmissing OSAllocFromHeap 1\nok 0\n")
        result = ws.fails(self, "1 of the 2 SDK functions the game calls are not defined", "sdk", "--nm", NM, report)
        self.assertEqual(result.stdout, "missing OSAllocFromHeap 1\nok 1\n")
        result = ws.ok(self, "sdk", "--nm", NM, report, alloc)
        self.assertEqual(result.stdout, "ok 2\n")
        ws.edit("port.toml", 'later = ["*/gx"]', 'later = []')
        result = ws.fails(self, "1 of the 3 SDK functions", "sdk", "--nm", NM, report, alloc)
        self.assertEqual(result.stdout, "missing GXBegin 1\nok 2\n")
        ws.fails(self, "cannot run no-such-nm", "sdk", "--nm", "no-such-nm", report)


TAG_CALC_VALUE = "// sonar-override: fixture .text:0x80003100 change\n"


class Update(unittest.TestCase):
    def update(self, ws, *args):
        return ws.ok(self, "update", *args)

    def passed(self, ws, commit):
        self.assertEqual(ws.head(), commit)
        self.assertEqual(ws.lock()["decomp"]["commit"], commit)
        ws.ok(self, "check")
        self.assertEqual(read(ws.path(".sl_port/update/gate.log")).replace(b"\r\n", b"\n"), b"gate: passed\n")

    def test_renamed_file_and_placeholder(self):
        ws = workspace(self)
        ws.ok(self, "new", "fixture", "0x800030C0", "change")
        ws.edit("override/fn_800030C0.c", "x * 3;", "x * 3 + 1;")
        b = ws.commit("rename calc.c and fn_800030C0", moves=[("src/main/calc.c", "src/main/calculator.c")], edits=[
            ("config/GFXE01/splits.txt", "main/calc.c:", "main/calculator.c:"),
            ("config/GFXE01/symbols.txt", "fn_800030C0 = ", "triple = "),
            ("src/main/calculator.c", "int fn_800030C0(int x)", "int triple(int x)")])
        out = self.update(ws).stdout
        self.assertIn("  merged    override/fn_800030C0.c: its original changed\n", out)
        self.assertIn("  moved     override/calc_value.c: src/main/calc.c:19 -> src/main/calculator.c:19\n", out)
        self.assertIn("  renamed   unit fixture/main/calc -> fixture/main/calculator, as its source was\n", out)
        self.assertNotIn("added     unit", out)
        self.assertNotIn("removed   unit", out)
        self.assertNotIn("followed  port.toml", out)
        self.passed(ws, b)
        self.assertEqual(read(ws.path("override/fn_800030C0.c")).decode(),
                         "// sonar-override: fixture .text:0x800030C0 change\nint triple(int x)\n{\n"
                         "    return x * 3 + 1;\n}\n")
        entry = next(e for e in ws.lock()["overrides"] if e["file"] == "override/fn_800030C0.c")
        self.assertEqual((entry["symbol"], entry["source"], entry["unit"]),
                         ("triple", "src/main/calculator.c", "fixture/main/calculator"))
        out_dir = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out_dir)
        self.assertIn(f'#include "{ws.port}/override/fn_800030C0.c"',
                      read(os.path.join(out_dir, "tree/src/main/calculator.c")).decode())

    def test_unit_split_in_two(self):
        ws = workspace(self)
        ws.ok(self, "new", "fixture", "0x80003540", "change")
        ws.edit("override/actor_total.cpp", "ACTOR_START, 2", "ACTOR_START, 4")
        actor = read(os.path.join(ws.origin, "src/main/actor.cpp")).decode()
        moved = actor[actor.index("int Actor::operator=="):]
        b = ws.commit("split actor_total.cpp from actor.cpp", edits=[
            ("src/main/actor.cpp", moved, ""),
            ("config/GFXE01/splits.txt", "end:0x80003600\n", "end:0x80003480\n\nmain/actor_total.cpp:\n"
             "\t.text       start:0x80003480 end:0x80003600\n")],
            files={"src/main/actor_total.cpp": '#include "actor_local.h"\n#include "game/shape.h"\n\n'
                   "int get_seven();\n\n" + moved})
        out = self.update(ws).stdout
        self.assertIn("  moved     override/actor_total.cpp: src/main/actor.cpp:57 -> src/main/actor_total.cpp:11\n",
                      out)
        self.assertIn("  added     unit fixture/main/actor_total\n", out)
        self.passed(ws, b)
        units = {e["file"]: e["unit"] for e in ws.lock()["overrides"]}
        self.assertEqual(units["override/actor_total.cpp"], "fixture/main/actor_total")
        self.assertEqual(units["override/game_Value_value.cpp"], "fixture/main/actor_total")

    def test_clean_merge_and_dry_run(self):
        ws = workspace(self)
        a = ws.head()
        b = ws.commit("B", edits=[("src/main/calc.c", "int calc_value(void)", "int calc_value()")])
        before = snapshot(ws.port)
        out = ws.ok(self, "update", "--dry-run").stdout
        self.assertEqual(out, f"sl_port: update from {a[:12]} to {b[:12]}\n"
                              "  merged    override/calc_value.c: its original changed\n"
                              "sl_port: --dry-run: nothing changed\n")
        self.assertEqual((snapshot(ws.port), ws.head()), (before, a))
        out = self.update(ws).stdout
        self.assertTrue(out.endswith(f"sl_port: the pin is at {b[:12]}; the gate passed; commit the port's changes "
                                     "and the submodule\n"))
        self.passed(ws, b)
        self.assertEqual(read(ws.path("override/calc_value.c")).decode(),
                         TAG_CALC_VALUE + "int calc_value()\n{\n    return helper(20) + BONUS_VALUE;\n}\n")

    def test_conflict_and_resolved(self):
        ws = workspace(self)
        a = ws.head()
        b = ws.commit("B", edits=[("src/main/calc.c", "helper(10) + BONUS_VALUE;", "helper(10) + BONUS_VALUE + 0;")])
        before = snapshot(ws.port)
        ws.fails(self, "1 merge conflicts, nothing changed: calc_value.c; resolve them in .sl_port/update", "update")
        self.assertEqual((snapshot(ws.port), ws.head()), (before, a))
        conflict = read(ws.path(".sl_port/update/calc_value.c")).decode()
        self.assertTrue(conflict.startswith(TAG_CALC_VALUE + "int calc_value(void)\n{\n<<<<<<< "
                                            "override/calc_value.c (the port)\n"))
        resolved = os.path.join(ws.root, "resolved")
        write(os.path.join(resolved, "calc_value.c"), conflict)
        ws.fails(self, "still holds a conflict's marker", "update", "--resolved", resolved)
        write(os.path.join(resolved, "calc_value.c"), "// sonar-override: fixture 0x80003080 change\n")
        ws.fails(self, "the resolved calc_value.c is tagged for another function", "update", "--resolved", resolved)
        text = TAG_CALC_VALUE + "int calc_value(void)\n{\n    return helper(20) + BONUS_VALUE + 0;\n}\n"
        write(os.path.join(resolved, "calc_value.c"), text)
        out = self.update(ws, "--resolved", resolved).stdout
        self.assertIn("  resolved  override/calc_value.c\n", out)
        self.passed(ws, b)
        self.assertEqual(read(ws.path("override/calc_value.c")).decode(), text)

    def test_resolved_in_place(self):
        # Resolved where the conflicts' message says, in the update's state folder, which the update empties.
        ws = workspace(self)
        b = ws.commit("B", edits=[("src/main/calc.c", "helper(10) + BONUS_VALUE;", "helper(10) + BONUS_VALUE + 0;")])
        ws.fails(self, "1 merge conflicts, nothing changed: calc_value.c; resolve them in .sl_port/update and run "
                 "update again with --resolved .sl_port/update", "update")
        text = TAG_CALC_VALUE + "int calc_value(void)\n{\n    return helper(20) + BONUS_VALUE + 0;\n}\n"
        write(ws.path(".sl_port/update/calc_value.c"), text)
        out = self.update(ws, "--resolved", ws.path(".sl_port/update")).stdout
        self.assertIn("  resolved  override/calc_value.c\n", out)
        self.passed(ws, b)
        self.assertEqual(read(ws.path("override/calc_value.c")).decode(), text)
        ws.fails(self, "is not a folder", "update", "--resolved", ws.path("nowhere"))

    def test_override_retired(self):
        # The decompilation makes the override's change: the override, its note before the definition aside, reads
        # as the new original, and goes.
        ws = workspace(self)
        ws.edit("override/calc_value.c", " change\n", " change\n// The port's note.\n\n")
        b = ws.commit("B", edits=[("src/main/calc.c", "helper(10) + BONUS_VALUE;", "helper(20) + BONUS_VALUE;")])
        out = self.update(ws).stdout
        self.assertIn(f"  retired   override/calc_value.c: its original at {b[:12]} now reads as it does\n", out)
        self.assertNotIn("merged    override/calc_value.c", out)
        self.passed(ws, b)
        self.assertFalse(os.path.exists(ws.path("override/calc_value.c")))
        self.assertNotIn("override/calc_value.c", [e["file"] for e in ws.lock()["overrides"]])

    def test_conflict_resolved_to_original_retires(self):
        # The decompilation makes the change its own way, and the conflict is resolved by taking its text.
        ws = workspace(self)
        b = ws.commit("B", edits=[("src/main/calc.c", "helper(10) + BONUS_VALUE;", "helper(10 + 10) + BONUS_VALUE;")])
        ws.fails(self, "1 merge conflicts", "update")
        write(ws.path(".sl_port/update/calc_value.c"),
              TAG_CALC_VALUE + "int calc_value(void)\n{\n    return helper(10 + 10) + BONUS_VALUE;\n}\n")
        out = self.update(ws, "--resolved", ws.path(".sl_port/update")).stdout
        self.assertIn(f"  retired   override/calc_value.c: its original at {b[:12]} now reads as it does\n", out)
        self.passed(ws, b)
        self.assertFalse(os.path.exists(ws.path("override/calc_value.c")))

    def test_gate_fails(self):
        ws = workspace(self)
        a = ws.head()
        lock = read(ws.path("port.lock"))
        ws.commit("B", edits=[("src/main/calc.c", "int calc_value(void)", "int calc_value()")])
        write(ws.path("gate_fails"), "")
        before = snapshot(ws.port)
        ws.fails(self, "the gate failed with 1, everything restored; its output is in .sl_port/update/gate.log",
                 "update")
        self.assertEqual((snapshot(ws.port), ws.head(), read(ws.path("port.lock"))), (before, a, lock))
        self.assertIn(b"gate_fails is here", read(ws.path(".sl_port/update/gate.log")))
        ws.ok(self, "check")

    def test_gate_fails_keeps_resolved(self):
        # The resolved merges an update took from its state folder go back there when the gate fails, which the next
        # --resolved reads again; the gate's new log stays.
        ws = workspace(self)
        a = ws.head()
        b = ws.commit("B", edits=[("src/main/calc.c", "helper(10) + BONUS_VALUE;", "helper(10) + BONUS_VALUE + 0;")])
        ws.fails(self, "1 merge conflicts", "update")
        text = TAG_CALC_VALUE + "int calc_value(void)\n{\n    return helper(20) + BONUS_VALUE + 0;\n}\n"
        write(ws.path(".sl_port/update/calc_value.c"), text)
        write(ws.path("gate_fails"), "")
        before = snapshot(ws.port)
        state = ws.path(".sl_port/update")
        ws.fails(self, "everything restored; its output is in .sl_port/update/gate.log; the resolved merges are back "
                 "in .sl_port/update, for --resolved .sl_port/update", "update", "--resolved", state)
        self.assertEqual((snapshot(ws.port), ws.head()), (before, a))
        self.assertEqual(read(ws.path(".sl_port/update/calc_value.c")).decode(), text)
        self.assertIn(b"gate_fails is here", read(ws.path(".sl_port/update/gate.log")))
        os.remove(ws.path("gate_fails"))
        self.assertIn("  resolved  override/calc_value.c\n", self.update(ws, "--resolved", state).stdout)
        self.passed(ws, b)

    def test_pin_ahead_of_branch(self):
        # The branch port.toml follows behind the pin, as when the pin is on a branch not yet merged: update alone
        # refuses to take the newer work away, a named commit still moves there.
        ws = workspace(self)
        a = ws.head()
        b = ws.commit("B", edits=[("src/main/calc.c", "a + b", "b + a")])
        self.update(ws, b[:12])
        git(ws.origin, "reset", "-q", "--hard", a)
        before = snapshot(ws.port)
        ws.fails(self, f"the pin {b[:12]} is ahead of main at {a[:12]}, which would take the decompilation's newer "
                 "work away; nothing changed; name the commit to move to", "update")
        self.assertEqual((snapshot(ws.port), ws.head()), (before, b))
        self.update(ws, a[:12])
        self.passed(ws, a)

    def test_shadowed_header_merged(self):
        ws = workspace(self)
        b = ws.commit("B", edits=[("include/game/bonus.h", "BONUS_STEP 1", "BONUS_STEP 2")])
        self.assertIn("  merged    include/game/bonus.h: its original changed\n", self.update(ws).stdout)
        self.passed(ws, b)
        header = read(ws.path("include/game/bonus.h")).decode()
        self.assertEqual(header, "// sonar-shadow: change\n" + read(os.path.join(
            ws.decomp, "include/game/bonus.h")).decode().replace("BONUS_VALUE 100", "BONUS_VALUE 200"))
        self.assertIn("BONUS_STEP 2", header)

    def test_shadowed_header_retired(self):
        ws = workspace(self)
        b = ws.commit("B", edits=[("include/game/bonus.h", "BONUS_VALUE 100", "BONUS_VALUE 200")])
        out = self.update(ws).stdout
        self.assertIn(f"  retired   include/game/bonus.h: its original at {b[:12]} now reads as it does\n", out)
        self.passed(ws, b)
        self.assertFalse(os.path.exists(ws.path("include/game/bonus.h")))
        self.assertEqual(ws.lock()["headers"], [])

    def test_shadowed_stand_in(self):
        # The console's include/libc/stdio.h, which <stdio.h> reached on the console: the shadow at include/stdio.h
        # stays there as its original changes, and is never taken for libc/stdio.h's under the include root include.
        ws = workspace(self)
        ws.commit("B", files={"include/libc/stdio.h": "int printf(const char *format, ...);\nint dprint(int);\n"})
        git(ws.decomp, "fetch", "-q", "origin")
        git(ws.decomp, "checkout", "-q", "origin/main")
        ws.edit("port.toml", *STAND_IN)
        ws.ok(self, "lock", "--repin")
        result = ws.ok(self, "shadow", "stdio.h", "portability")
        self.assertEqual(result.stdout, "sl_port: wrote include/stdio.h, a copy of include/libc/stdio.h\n")
        ws.ok(self, "check")
        c = ws.commit("C", edits=[("include/libc/stdio.h", "int dprint(int);", "int dprint(int level);")])
        self.assertIn("  merged    include/stdio.h: its original changed\n", self.update(ws).stdout)
        self.passed(ws, c)
        self.assertEqual(read(ws.path("include/stdio.h")), b"// sonar-shadow: portability\n"
                         b"int printf(const char *format, ...);\nint dprint(int level);\n")
        self.assertEqual(sorted((h["file"], h["original"]) for h in ws.lock()["headers"]), [
            ("include/game/bonus.h", "include/game/bonus.h"), ("include/stdio.h", "include/libc/stdio.h")])

    def test_shadowed_header_renamed(self):
        ws = workspace(self)
        shadow = read(ws.path("include/game/bonus.h"))
        b = ws.commit("B", moves=[("include/game/bonus.h", "include/game/reward.h")], edits=[
            ("include/game/value.h", '"bonus.h"', '"reward.h"'),
            ("src/main/calc.c", '"game/bonus.h"', '"game/reward.h"')])
        self.assertIn("  renamed   include/game/bonus.h -> include/game/reward.h, as its original was\n",
                      self.update(ws).stdout)
        self.passed(ws, b)
        self.assertFalse(os.path.exists(ws.path("include/game/bonus.h")))
        self.assertEqual(read(ws.path("include/game/reward.h")), shadow)
        self.assertEqual([(h["file"], h["original"]) for h in ws.lock()["headers"]],
                         [("include/game/reward.h", "include/game/reward.h")])

    def test_unit_renamed_in_port_toml(self):
        ws = workspace(self)
        ws.edit("port.toml", 'leave_out = ["*/REL/executor"]',
                'leave_out = ["*/REL/executor", "fixture/main/calc", "!fixture/main/calc"]  # fixture/main/calc\n'
                '\n[rewrite.layout]\npunned = ["src/main/calc.c calc_add Table as Value"]')
        ws.ok(self, "lock", "--repin")
        moves = [("src/main/boot.c", "src/main/startup.c"), ("src/main/calc.c", "src/main/calculator.c")]
        b = ws.commit("B", moves=moves,
                      edits=[("config/GFXE01/splits.txt", "main/boot.c:", "main/startup.c:"),
                             ("config/GFXE01/splits.txt", "main/calc.c:", "main/calculator.c:")])
        out = self.update(ws, "--dry-run").stdout
        self.assertIn("  renamed   unit fixture/main/boot -> fixture/main/startup, as its source was\n", out)
        self.assertIn("  renamed   unit fixture/main/calc -> fixture/main/calculator, as its source was\n", out)
        self.assertIn("  followed  port.toml: 4 names of units and files the decompilation renamed\n", out)
        self.update(ws)
        self.passed(ws, b)
        text = read(ws.path("port.toml")).decode()
        self.assertIn('replace = ["fixture/main/startup"]', text)
        # A pattern's "!" is kept, and a comment is left as it was.
        self.assertIn('leave_out = ["*/REL/executor", "fixture/main/calculator", "!fixture/main/calculator"]  '
                      '# fixture/main/calc\n', text)
        self.assertIn('punned = ["src/main/calculator.c calc_add Table as Value"]', text)
        self.assertIn('name = "fixture"', text)

    def test_unit_renamed_past_rename_detection(self):
        # A source git cannot pair, cut to a stub or turned from C++ to C, pairs by its file's stem when only one gone
        # and one new unit's source have it; two of either leave the stem's units unpaired.
        def units(*pairs):
            return {name: dc.Unit(name, source, True, "C") for name, source in pairs}
        old = units(("g/audio/dsp", "src/audio/dsp.c"), ("g/render/Font", "src/render/Font.cpp"),
                    ("g/a/util", "src/a/util.c"), ("g/b/util", "src/b/util.c"), ("g/kept", "src/kept.c"))
        new = units(("g/dsp", "lib/audio/src/dsp.c"), ("g/Font", "lib/ginja/src/Font.c"), ("g/util", "lib/util.c"),
                    ("g/kept", "src/kept.c"))
        self.assertEqual(renamed_units(old, new, {}), {"g/audio/dsp": "g/dsp", "g/render/Font": "g/Font"})

    def test_pattern_left_without_a_unit(self):
        ws = workspace(self)
        a = ws.head()
        ws.commit("B", removes=["src/main/boot.c"], edits=[
            ("config/GFXE01/splits.txt", "main/boot.c:\n\t.text       start:0x80003000 end:0x80003040\n\n", "")])
        before = snapshot(ws.port)
        ws.fails(self, "units.replace's pattern 'fixture/main/boot' takes no unit at", "update")
        self.assertEqual((snapshot(ws.port), ws.head()), (before, a))

    def test_already_pinned_and_a_named_commit(self):
        ws = workspace(self)
        self.assertIn("the pin is already at", self.update(ws).stdout)
        b = ws.commit("B", edits=[("src/main/calc.c", "a + b", "b + a")])
        c = ws.commit("C", edits=[("src/main/calc.c", "b + a", "a + b")])
        self.update(ws, b[:12])
        self.passed(ws, b)
        self.update(ws)
        self.passed(ws, c)

    def on_own_branch(self, ws, edit):
        """The manifest following the branch work of decomp/ itself, checked out there with a commit B making edit;
        returns B."""
        ws.edit("port.toml", 'remote = "origin"\nbranch = "main"', 'remote = "."\nbranch = "work"')
        git(ws.decomp, "switch", "-q", "-c", "work")
        ws.edit(*edit, root=ws.decomp)
        git(ws.decomp, "commit", "-q", "-am", "B")
        return ws.head()

    def branch(self, ws):
        return git(ws.decomp, "symbolic-ref", "--quiet", "--short", "HEAD")

    def test_commit_on_own_branch(self):
        ws = workspace(self)
        b = self.on_own_branch(ws, ("src/main/calc.c", "int calc_value(void)", "int calc_value()"))
        ws.fails(self, "the decompilation is at", "check")
        before = snapshot(ws.port)
        ws.ok(self, "update", "--dry-run")
        self.assertEqual((snapshot(ws.port), ws.head(), self.branch(ws)), (before, b, "work"))
        out = self.update(ws).stdout
        self.assertIn("planning from the pin\n", out)
        self.assertIn("  merged    override/calc_value.c: its original changed\n", out)
        self.passed(ws, b)
        self.assertEqual(self.branch(ws), "work")

    def test_conflict_on_own_branch(self):
        ws = workspace(self)
        b = self.on_own_branch(ws, ("src/main/calc.c", "helper(10) + BONUS_VALUE;", "helper(10) + BONUS_VALUE + 0;"))
        before = snapshot(ws.port)
        ws.fails(self, "1 merge conflicts, nothing changed: calc_value.c", "update")
        self.assertEqual((snapshot(ws.port), ws.head(), self.branch(ws)), (before, b, "work"))

    def test_disc_linked_into_the_new_tree(self):
        with tempfile.TemporaryDirectory(prefix="sl_port-disc-", dir=TMP_ROOT) as folder:
            root, tree, elsewhere = (os.path.join(folder, name) for name in ("decomp", "tree", "elsewhere"))
            disc = os.path.join(root, "orig", "GFXE01")
            write(os.path.join(disc, "disc.iso"), "iso")
            write(os.path.join(disc, "sys", "main.dol"), "main")
            write(os.path.join(disc, "sys", "apploader.img"), "apploader")
            write(os.path.join(elsewhere, "files", "game.rel"), "rel")
            try:  # a disc extracted elsewhere
                os.symlink(os.path.join(elsewhere, "files"), os.path.join(disc, "files"), target_is_directory=True)
            except OSError:
                self.skipTest("this host makes no symbolic links")
            write(os.path.join(tree, "orig", "GFXE01", "sys", "main.dol"), "its own")
            link_disc(root, tree)
            linked = os.path.join(tree, "orig", "GFXE01")
            self.assertEqual(read(os.path.join(linked, "disc.iso")), b"iso")
            self.assertEqual(read(os.path.join(linked, "sys", "apploader.img")), b"apploader")
            self.assertEqual(read(os.path.join(linked, "files", "game.rel")), b"rel")
            self.assertEqual(read(os.path.join(linked, "sys", "main.dol")), b"its own")


# fixture/host64: units that keep addresses in 32-bit integers, as a 32-bit original does, added to the fixture with an
# override of one of their functions, for the host64 rewrite pass.
HOST64 = os.path.join(FIXTURE, "host64")
HOST64_SPLITS = ("\nmain/addr.c:\n\t.text       start:0x80003700 end:0x80003800\n"
                 "\nmain/addr_use.c:\n\t.text       start:0x80003800 end:0x80003900\n"
                 "\nmain/addr_cls.cpp:\n\t.text       start:0x80003900 end:0x80003A00\n"
                 "\nmain/addr_raw.c:\n\t.text       start:0x80003A00 end:0x80003A40\n"
                 "\nmain/addr_box.c:\n\t.text       start:0x80003A40 end:0x80003A80\n"
                 "\nmain/addr_id.c:\n\t.text       start:0x80003A80 end:0x80003AC0\n")
HOST64_SYMBOLS = "addr_override = .text:0x800037C0; // type:function size:0x40 scope:global\n"
HOST64_TABLE = '\n[rewrite.host64]\nunsigned = "uaddr"\nsigned = "saddr"\n'
# The program that runs the units: each function gives back 1 when every slot carried an address above 4 GiB whole.
HOST64_MAIN = """#include <stdint.h>
#include <stdio.h>

int addr_run(void *p);
int addr_class(void *p);
int addr_class_text(void *p);
void *addr_raw(void *p);

int main(void)
{
    char local[16];
    void *p = local + 1;
    if ((uintptr_t)p <= 0xFFFFFFFFu) {
        printf("low\\n");
        return 2;
    }
    printf("addr %d %d %d %d\\n", addr_run(p), addr_class(p), addr_class_text(p), addr_raw(p) == p);
    return 0;
}
"""
CHECK_ERRORS = ("-Werror=int-to-pointer-cast", "-Werror=pointer-to-int-cast", "-Werror=int-conversion")


def fixture_workspace(case, fixture, splits, table, symbols=""):
    """A workspace whose decompilation has a fixture's units, at main/ with splits' ranges, and its port the fixture's
    overrides, its port/ files and a rewrite pass's table."""
    ws = workspace(case)
    files = {}
    for directory, _, names in os.walk(fixture):
        for name in names:
            relative = os.path.relpath(os.path.join(directory, name), fixture)
            if relative.startswith("port" + os.sep):
                write(ws.path(relative[len("port" + os.sep):]), read(os.path.join(fixture, relative)))
            elif not relative.startswith("override"):
                files[relative] = read(os.path.join(fixture, relative)).decode()
    for name, extra in (("splits.txt", splits), ("symbols.txt", symbols)):
        relative = f"config/GFXE01/{name}"
        files[relative] = read(os.path.join(ws.origin, relative)).decode() + extra
    ws.commit(os.path.basename(fixture), files=files)
    git(ws.decomp, "fetch", "-q", "origin")
    git(ws.decomp, "checkout", "-q", "origin/main")
    overrides = os.path.join(fixture, "override")
    for name in os.listdir(overrides) if os.path.isdir(overrides) else ():
        write(ws.path(f"override/{name}"), read(os.path.join(overrides, name)))
    write(ws.path("port.toml"), read(ws.path("port.toml")) + table.encode())
    ws.ok(case, "lock", "--repin")
    return ws


def host64_workspace(case):
    """A workspace whose decompilation has fixture/host64's units, and its port their override and [rewrite.host64]."""
    return fixture_workspace(case, HOST64, HOST64_SPLITS, HOST64_TABLE, HOST64_SYMBOLS)


def compile_commands(ws, out, extra=(), cxx_extra=()):
    """compile_commands.json, as CMake writes it, for each unit the port compiles: from its file in out's tree/ where
    sl_port.cmake points it there, from the decompilation's otherwise, with extra's flags and a C++ unit's with
    cxx_extra's too. Returns its path and its entries."""
    variables = cmake_variables(read(os.path.join(out, "sl_port.cmake")).decode())
    includes = [f"-I{d}" for d in variables["FX_PORT_INCLUDE_DIRS"].split(";")]
    objdiff = json.loads(read(os.path.join(ws.decomp, "objdiff.json")))
    sources = {unit["name"]: os.path.join(ws.decomp, unit["metadata"]["source_path"])
               for unit in objdiff["units"] if unit.get("metadata", {}).get("source_path")}
    entries = []
    for name in variables["FX_PORT_UNITS"].split(";"):
        source = variables.get(f"FX_UNIT_{name}_OVERLAY") or sources[name]
        cxx = source.endswith(".cpp")
        entries.append({"directory": ws.root, "file": source,
                        "arguments": ["c++" if cxx else "cc", *extra, *(cxx_extra if cxx else ["-std=gnu17"]),
                                      *includes, "-DFIXTURE=1", "-c", source, "-o", source + ".o"]})
    path = os.path.join(ws.root, "compile_commands.json")
    write(path, json.dumps(entries, indent=2))
    return path, entries


def host_compiler(cxx):
    """The host's C or C++ compiler, GCC's or Clang's form, or None."""
    found = os.environ.get("SL_TEST_CXX_COMPILER" if cxx else "SL_TEST_C_COMPILER") or \
        shutil.which("c++" if cxx else "cc")
    if not found or os.path.basename(found).lower() in ("cl", "cl.exe"):
        return None
    return found


class Host64(unittest.TestCase):
    """The host64 rewrite pass: sl_port.py configure --rewrite host64, then sl_port.py rewrite."""

    def prepared(self, extra=()):
        ws = host64_workspace(self)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out, "--rewrite", "host64")
        commands, entries = compile_commands(ws, out, extra)
        return ws, out, commands, entries

    def rewrite(self, ws, out, commands, *args):
        return ws.ok(self, "rewrite", "--out", out, "--pass", "host64", *args, commands)

    def test_format_addresses(self):
        """The arguments after a printf format that it reads as addresses, by index: a * takes an argument, %% none,
        a conversion it cannot read ends the format, and a position leaves it unknown."""
        for text, found in (("%s %s", {0, 1}), ("%d%s", {1}), ("%x\n", set()), ("%*.*s %p", {2, 3}), ("%%s %n", {0}),
                            ("%010lu", set()), ("%3d%", set()), ("%y %s", set()), ("%-5.2f %ls", {1}),
                            ("%1$s", None)):
            self.assertEqual(host64.format_addresses(text), found, text)
        self.assertEqual(host64._literal(['"%s"', '" \\045d\\n"']), "%s %d_")
        self.assertIsNone(host64._literal(['L"%s"']))

    def test_edits_compile_and_run(self):
        ws, out, commands, entries = self.prepared()
        # One parse at a time, in the units' order: addr.c's parse records addr.h's facts.
        self.rewrite(ws, out, commands, "--jobs", "1")
        tree = os.path.join(out, "tree")
        header = read(os.path.join(tree, "include/game/addr.h")).decode()
        for line in ("    uaddr addr;\n", "    u32 size;\n", "    s32 delta;\n", "    uaddr table[2];\n",
                     "extern uaddr addr_last;\n", "uaddr addr_of(void *p);\n", "void *addr_back(uaddr a);\n",
                     "void *addr_offset(Slot *slot, int n);\n", "u32 addr_span(char *begin, char *end);\n",
                     "u32 addr_macro(void *p);\n"):
            self.assertIn(line, header)
        addr = read(os.path.join(tree, "src/main/addr.c")).decode()
        for text in ("\nuaddr addr_last;\n", "    addr_last = (uaddr)p;\n", "    slot->size = 4;\n",
                     "    return (void *)(slot->addr + n);\n", "    return (uaddr)end - (uaddr)begin;\n",
                     "    uaddr *view = (uaddr *)slots;\n", "    uaddr x = (uaddr)(p);\n",
                     "    char *q = (void *)(x);\n", "#define TO_U32(p) ((u32)(p))\n",
                     "    return TO_U32((uaddr)p);\n", '    return printf("%x\\n", (u32)(uaddr)p) > 0;\n',
                     "    saddr s = (saddr)p;\n", "override/addr_override.c\"\n", "    saddr t = (saddr)text;\n",
                     "    s32 n = 7;\n", "        saddr u = (saddr)text;\n", "    s32 k = (s32)(uaddr)text;\n"):
            self.assertIn(text, addr)
        classes = read(os.path.join(tree, "src/main/addr_cls.cpp")).decode()
        for text in ("    virtual void hold(uaddr v);\n", "    uaddr get() const { return m_held; }\n",
                     "    uaddr m_held;\n", "    void hold(uaddr v);\n", "void Holder::hold(uaddr v)\n",
                     "void Twice::hold(uaddr v)\n", "    uaddr a = (uaddr)p, b = 2;\n", "    holder.hold((uaddr)p);\n",
                     "    class_key = (u32)(uaddr &)q;\n", "    uaddr back = (uaddr &)q;\n",
                     "static void class_append(saddr text, int mode)\n",
                     "    class_append((saddr)(class_text(p)), static_cast<int>(0));\n",
                     '    return printf("%x\\n", (u32)(uaddr)p) > 0;\n'):
            self.assertIn(text, classes)
        # A header that relies on its unit for the types header has the name where each unit that reads it declared
        # it first, and the compiler's name where one did not. Through C's conversion of a pointer to another, the
        # pointer takes the type of the field it points at.
        self.assertIn("    uaddr held;\n    uaddr base;\n", read(os.path.join(tree, "include/game/addr_box.h")).decode())
        self.assertIn("    __UINTPTR_TYPE__ mark;\n", read(os.path.join(tree, "include/game/addr_early.h")).decode())
        box = read(os.path.join(tree, "src/main/addr_box.c")).decode()
        for text in ("    uaddr *w = &box.held;\n", "    s32 d;\n", "    box.base = (uaddr)p;\n",
                     "    early.mark = addr_box_mark(p);\n", "    d = box.held - early.mark;\n",
                     "static __UINTPTR_TYPE__ addr_box_mark(void *p)\n{\n    return (__UINTPTR_TYPE__)p;\n}\n",
                     "    return (void *)(*w + d) == (void *)box.base ? (void *)*w : 0;\n"):
            self.assertIn(text, box)
        # A slot widens only where an address reaches it and something uses it as one: an id from an address
        # type's getter, an id carried in a pointer and a pointer's low bits kept as a key stay 32 bits; a slot
        # stored into an address type's integer widens.
        ids = read(os.path.join(tree, "src/main/addr_id.c")).decode()
        for text in ("\nu32 addr_id_keep;\n", "\nu32 addr_id_seen;\n", "\nuaddr addr_id_held;\n",
                     "void *addr_id_wrap(u32 id)\n", "u32 addr_id_unwrap(void *p)\n",
                     "    addr_id_seen = (u32)(uaddr)p;\n", "    addr_id_held = (uaddr)p;\n"):
            self.assertIn(text, ids)
        # A global and a parameter that one unit declares as integers and another as pointers hold addresses, though
        # the first unit never reads them as addresses.
        for text in ("\nuaddr addr_id_table;\n", "int addr_id_put(uaddr p)\n"):
            self.assertIn(text, ids)
        raw = read(os.path.join(tree, "src/main/addr_raw.c")).decode()
        self.assertIn("__UINTPTR_TYPE__ addr_raw_of(void *p)\n", raw)
        self.assertIn("    return (__UINTPTR_TYPE__)p;\n", raw)
        use = read(os.path.join(tree, "src/main/addr_use.c")).decode()
        self.assertTrue(use.startswith("// sonar-rewrite "), use[:80])
        self.assertIn("    uaddr a = addr_of(p);\n", use)
        # A unit it does not edit is the original, after its head.
        calc = read(os.path.join(tree, "src/main/calc.c")).decode()
        self.assertIn("int calc_add(int a, int b)\n", calc)
        report = read(os.path.join(out, "rewrite", "host64.txt")).decode()
        # On Clang 21+, -Wincompatible-pointer-types is a default error in C; on Clang 19-20 it is a warning.
        if "units libclang parsed with errors:" in report:
            self.assertRegex(report, r"units libclang parsed with errors: 1\n  \S+/src/main/addr_box\.c:16: "
                                     r"incompatible pointer types initializing 'u32 \*'")
        self.assertIn("pointer casts narrowed into a narrow slot: 6\n", report)
        self.assertRegex(report, r"src/main/addr_id\.c:\d+: a slot never used as an address")
        self.assertRegex(report, r"src/main/addr\.c:\d+: a cast it cannot respell")
        self.assertRegex(report, r"src/main/addr\.c:\d+: an SDK's, a variadic or an unknown callee's argument")
        self.assertIn("names declared beside an address slot, widened with it: 1\n  src/main/addr_cls.cpp:32: b\n",
                      report)
        # Built by the host's compilers with 64-bit casts as errors, every slot carries an address above 4 GiB
        # through and back.
        cc, cxx = host_compiler(False), host_compiler(True)
        if not cc or not cxx or sys.maxsize <= 2 ** 32 or sys.platform == "win32":
            return
        objects = []
        for entry in entries:
            source = entry["file"]
            compiler, args = (cxx, []) if source.endswith(".cpp") else (cc, list(CHECK_ERRORS))
            result = subprocess.run([compiler, *args, *entry["arguments"][1:]], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, f"{source}:\n{result.stderr}")
            objects.append(source + ".o")
        main = os.path.join(ws.root, "main.c")
        write(main, HOST64_MAIN)
        subprocess.run([cc, "-c", main, "-o", main + ".o"], check=True)
        program = os.path.join(ws.root, "host64_run")
        result = subprocess.run([cxx, "-o", program, main + ".o", *objects], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        # addr_print's and addr_class_print's %x print the low 32 bits first, as the original does.
        self.assertRegex(subprocess.run([program], capture_output=True, text=True).stdout,
                         r"\A[0-9a-f]{1,8}\n[0-9a-f]{1,8}\naddr 1 1 1 1\n\Z")

    def test_macro_and_override_reported(self):
        ws, out, commands, _ = self.prepared()
        ws.edit("override/addr_override.c", "    return p;", "    return (void *)(u32)p;")
        self.rewrite(ws, out, commands)
        report = read(os.path.join(out, "rewrite", "host64.txt")).decode()
        self.assertRegex(report, r"override/addr_override\.c:6: a pointer cast to an integer, in the port's own files")
        self.assertRegex(report, r"override/addr_override\.c:6: an integer cast to a pointer, in the port's own files")
        self.assertEqual(read(ws.path("override/addr_override.c")).decode().count("(u32)p"), 1)

    def test_cache(self):
        ws, out, commands, entries = self.prepared()
        units = len(entries)
        self.assertIn(f"parsed {units} of {units} units", self.rewrite(ws, out, commands).stdout)
        tree = os.path.join(out, "tree")
        before = {name: os.stat(os.path.join(tree, name)).st_mtime_ns
                  for name in ("src/main/addr.c", "src/main/calc.c", "include/game/addr.h")}
        self.assertIn(f"parsed 0 of {units} units", self.rewrite(ws, out, commands).stdout)
        for name, mtime in before.items():
            self.assertEqual(os.stat(os.path.join(tree, name)).st_mtime_ns, mtime, name)
        # An edit to a header parses again only the units that read it: addr.c and addr_use.c read addr.h.
        ws.edit("decomp/include/game/addr.h", "int addr_run(void *p);\n", "int addr_run(void *p);\nint addr_new;\n")
        self.assertIn(f"parsed 2 of {units} units", self.rewrite(ws, out, commands).stdout)
        self.assertIn("int addr_new;\n", read(os.path.join(tree, "include/game/addr.h")).decode())
        self.assertEqual(os.stat(os.path.join(tree, "src/main/calc.c")).st_mtime_ns, before["src/main/calc.c"])

    def test_pass_off_writes_the_overlays_as_before(self):
        ws = host64_workspace(self)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out)
        tree = os.path.join(out, "tree")

        def files():
            return {os.path.relpath(os.path.join(d, n), tree): read(os.path.join(d, n))
                    for d, _, names in os.walk(tree) for n in names}

        first, cmake = files(), read(os.path.join(out, "sl_port.cmake"))
        self.assertIn("src/main/addr.c", first)
        self.assertNotIn("src/main/addr_use.c", first)
        ws.ok(self, "configure", "--out", out, "--rewrite", "host64")
        commands, _ = compile_commands(ws, out)
        self.rewrite(ws, out, commands)
        self.assertGreater(len(files()), 1)
        ws.ok(self, "configure", "--out", out)
        self.assertEqual(files(), first)
        self.assertEqual(read(os.path.join(out, "sl_port.cmake")), cmake)
        self.assertFalse(os.path.exists(os.path.join(out, "rewrite", "host64.txt")))
        self.assertFalse(os.path.exists(os.path.join(out, "base")))

    def test_32_bit_target_finds_nothing(self):
        ws, out, commands, _ = self.prepared(("--target=i686-linux-gnu",))
        result = self.rewrite(ws, out, commands)
        self.assertIn("sl_port: rewrite host64: 0 edits in 0 files, 0 sites left", result.stdout)

    def test_check(self):
        ws, out, commands, _ = self.prepared()
        self.rewrite(ws, out, commands)
        result = self.rewrite(ws, out, commands, "--check")
        self.assertIn("sl_port: rewrite --check passed", result.stdout)
        # Without the pass, the units compile from the decompilation's files, and the check fails on them.
        ws.ok(self, "configure", "--out", out)
        commands, _ = compile_commands(ws, out)
        result = ws.sl("rewrite", "--out", out, "--pass", "host64", "--check", commands)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("rewrite --check failed", result.stderr)
        self.assertRegex(result.stdout, r"src/main/addr\.c:\d+: host64 would edit: 'uaddr'")
        self.assertRegex(result.stdout, r"src/main/addr\.c:\d+: .*\[-Wint-conversion\]")

    def test_a_parse_keeps_no_file_names(self):
        # libclang gives a later unit's files the handles of a unit it has freed, so a file's name kept from one
        # parse would put the next unit's declarations in another file. Handed names that are all wrong before each
        # parse, the walk finds the same edits and report.
        ws, out, commands, _ = self.prepared()
        self.rewrite(ws, out, commands, "--jobs", "1")
        tree = os.path.join(out, "tree")

        def files():
            return {os.path.relpath(os.path.join(d, n), tree): read(os.path.join(d, n))
                    for d, _, names in os.walk(tree) for n in names}

        clean, report = files(), read(os.path.join(out, "rewrite", "host64.txt"))
        shutil.rmtree(os.path.join(out, "rewrite", "cache"))
        shutil.rmtree(tree)
        stale_name = os.path.join(ws.port, "src", "main", "calc.c")

        class Stale(dict):
            def get(self, key, default=None):
                return stale_name

        parse = rewrite.Worker.parse

        def stale(worker, job):
            worker.names = Stale()
            return parse(worker, job)

        with mock.patch.object(rewrite.Worker, "parse", stale):
            rewrite.run(Port(ws.port), out, ["host64"], commands, jobs=1)
        self.assertEqual(files(), clean)
        self.assertEqual(read(os.path.join(out, "rewrite", "host64.txt")), report)


# The layout pass's fixture: one C++ unit reading classes at the console's raw offsets, and its program.
LAYOUT = os.path.join(FIXTURE, "layout")
LAYOUT_SPLITS = "\nmain/lay.cpp:\n\t.text       start:0x80003B00 end:0x80003C00\n"
LAYOUT_TABLE = '\n[rewrite.layout]\nallocators = ["lay_alloc"]\n'
LAYOUT_MAIN = """#include <stdio.h>

int lay_run(void);

int main(void)
{
    printf("layout %d\\n", lay_run());
    return 0;
}
"""


class Layout(unittest.TestCase):
    """The layout rewrite pass: the console's raw offsets and sizes named by the fields and records of its layout."""

    def prepared(self):
        ws = fixture_workspace(self, LAYOUT, LAYOUT_SPLITS, LAYOUT_TABLE)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out, "--rewrite", "layout")
        commands, entries = compile_commands(ws, out)
        return ws, out, commands, entries

    def test_edits_compile_and_run(self):
        ws, out, commands, entries = self.prepared()
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", commands)
        self.assertIn("sl_port: rewrite layout: 10 edits in 1 file, 8 sites left", result.stdout)
        # The pass edits at every build, so a check of its tree is refused by a line, not a traceback.
        result = ws.fails(self, "sl_port: rewrite: --check does not take layout: its edits are made at every build",
                          "rewrite", "--out", out, "--pass", "layout", "--check", commands)
        self.assertNotIn("Traceback", result.stderr)
        lay = read(os.path.join(out, "tree", "src/main/lay.cpp")).decode()
        # A base's field through the derived class, a field after the console's vtable pointer, an element of an
        # array, a field of an array's element by an index of the unit's own size, and a field after a vtable pointer
        # the console puts first.
        for text in ("    *(u16 *)((u8 *)&leaf + (__builtin_offsetof(LayLeaf, m_flags))) = 5;\n",
                     "    *(u32 *)((u8 *)&leaf + (__builtin_offsetof(LayLeaf, count))) = 7;\n",
                     "    *(LayBase **)((char *)&leaf + (__builtin_offsetof(LayLeaf, link))) = &leaf;\n",
                     "    ((u8 *)&leaf)[(__builtin_offsetof(LayLeaf, bytes[1]))] = 9;\n",
                     "    *(float *)((u8 *)&leaf + (__builtin_offsetof(LayLeaf, pos[2]))) = 2.5f;\n",
                     "    ((u32 *)&holder)[(__builtin_offsetof(LayHolder, pairs[1].b) / 4)] = 11;\n",
                     "    *(u32 *)((u8 *)&front + (__builtin_offsetof(LayFront, a))) = 13;\n",
                     "    LayLeaf *made = (LayLeaf *)::operator new(sizeof(LayLeaf));\n",
                     "    LayPair *pairs = (LayPair *)lay_alloc((2 * sizeof(LayPair)));\n",
                     "    LayPair *other = (LayPair *)lay_other(0x8);\n",
                     "    LayPair *others = (LayPair *)lay_other(0x18);\n",
                     "    return *(u32 *)((u8 *)p + 0xC) + (u32)n;\n", "    sum += *((u8 *)leaf + LAY_AT);\n",
                     # The key function defined inline outside its class, made ordinary: the unit emits the vtable.
                     "\nLayKeyed::~LayKeyed() {}\n"):
            self.assertIn(text, lay)
        report = read(os.path.join(out, "rewrite", "layout.txt")).decode()
        for reason in ("LayLeaf + 0x2: inside m_name, at 0x2", "LayLeaf + 0x8: the vtable pointer",
                       "LayLeaf + 0x24: the record's end", "LayLeaf + 0x30: beyond the record",
                       "LayBits + 0x1: a bit-field", "LayLeaf + 0xc: in a macro", "LayLeaf + 0xc: in a template",
                       "LayOpaque + 0x4: an incomplete record"):
            self.assertRegex(report, r"src/main/lay\.cpp:\d+: " + re.escape(reason) + "\n")
        self.assertRegex(report, r"raw offsets into a pointer of no type, [^\n]+: 1\n"
                                 r"  src/main/lay\.cpp:\d+: void \* \+ 0x14\n")
        self.assertRegex(report, r"src/main/lay\.cpp:\d+: LayPair: 0x8: lay_other\n")
        self.assertRegex(report, r"src/main/lay\.cpp:\d+: LayPair: 0x18, 3 records: lay_other\n")
        self.assertRegex(report, r"include/game/lay\.h:\d+: LayBase: vptr 0x8: size 0xc\n")
        self.assertRegex(report, r"include/game/lay\.h:\d+: LayLeaf: vptr 0x8: size 0x24\n")
        self.assertRegex(report, r"include/game/lay\.h:\d+: LayFront: vptr 0x0: size 0x8\n")
        self.assertRegex(report, r"src/main/lay\.cpp:\d+: LayKeyed::~LayKeyed\n")
        # Built by the host's compiler, each store at the console's offset lands in the field it names.
        cc, cxx = host_compiler(False), host_compiler(True)
        if not cc or not cxx or sys.platform == "win32":
            return
        entry = next(entry for entry in entries if entry["file"].endswith("/src/main/lay.cpp"))
        source = entry["file"]
        result = subprocess.run([cxx, "-Werror", "-Wno-invalid-offsetof", *entry["arguments"][1:]],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f"{source}:\n{result.stderr}")
        main = os.path.join(ws.root, "main.c")
        write(main, LAYOUT_MAIN)
        subprocess.run([cc, "-c", main, "-o", main + ".o"], check=True)
        program = os.path.join(ws.root, "layout_run")
        result = subprocess.run([cxx, "-o", program, main + ".o", source + ".o"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(subprocess.run([program], capture_output=True, text=True).stdout, "layout 1\n")

    def test_record_named_in_any_unit_order(self):
        # A C unit's facts name the record with its keyword, a C++ unit's without; whichever comes first, the record
        # keeps the first unit's facts and the C++ name, so port.toml's entries match in any order of the units.
        c = ("REC", "c:@S@Model@x.h:3", "struct Model", False, (), False, False, None, ("c",))
        cxx = ("REC", "c:@S@Model@x.h:3", "Model", False, (), False, False, None, ("cxx",))
        for facts in ((c, cxx), (cxx, c)):
            records = {}
            for fact in facts:
                layout._keep_record(records, fact)
            self.assertEqual(records["c:@S@Model@x.h:3"], facts[0][:2] + ("Model",) + facts[0][3:])
        records = {}
        layout._keep_record(records, c)
        self.assertEqual(records["c:@S@Model@x.h:3"][2], "struct Model")

    def test_header_override_keeps_inline(self):
        # An override (.cpp) spliced into a header (.h) belongs to that header: layout must not strip its inline
        # keyword as if the override were a source-file definition, while a source-spliced override still has inline
        # stripped into its .port copy, including when os.path.normcase folds case (as on Windows).
        symbols = (
            "inline_hdr__8LayKeyedFv = .text:0x80003B80; // type:function size:0x10 scope:weak\n"
            "__dt__8LayKeyedFv = .text:0x80003B90; // type:function size:0x10 scope:weak\n"
        )
        ws = fixture_workspace(self, LAYOUT, LAYOUT_SPLITS, LAYOUT_TABLE, symbols)
        lay_h = read(os.path.join(ws.origin, "include/game/lay.h")).decode()
        lay_h = lay_h.replace(
            "    virtual u32 get();\n};",
            "    virtual u32 get();\n    u32 inline_hdr();\n};\n\n"
            "inline u32 LayKeyed::inline_hdr()\n{\n    return value;\n}",
        )
        ws.commit("header inline", files={"include/game/lay.h": lay_h})
        git(ws.decomp, "fetch", "-q", "origin")
        git(ws.decomp, "checkout", "-q", "origin/main")
        write(ws.path("override/LayInlineHdr.cpp"),
              "// sonar-override: fixture .text:0x80003B80 portability\n"
              "inline u32 LayKeyed::inline_hdr()\n{\n    return *(u32 *)((u8 *)this + 0x4) + value;\n}\n")
        write(ws.path("override/LayInlineSrc.cpp"),
              "// sonar-override: fixture .text:0x80003B90 portability\n"
              "inline LayKeyed::~LayKeyed() {}\n")
        ws.ok(self, "lock", "--repin")
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out, "--rewrite", "layout")
        commands, _ = compile_commands(ws, out)
        normcase = os.path.normcase
        with mock.patch("os.path.normcase", side_effect=lambda p: normcase(p).lower()):
            rewrite.run(Port(ws.port), out, ["layout"], commands, jobs=1)
        lay_h_out = read(os.path.join(out, "tree", "include/game/lay.h")).decode()
        self.assertIn("LayInlineHdr.cpp", lay_h_out)
        self.assertFalse(os.path.exists(os.path.join(out, "tree", ".port", "override", "LayInlineHdr.cpp")))
        src_copy = os.path.join(out, "tree", ".port", "override", "LayInlineSrc.cpp")
        self.assertTrue(os.path.exists(src_copy))
        self.assertIn("\nLayKeyed::~LayKeyed() {}\n", read(src_copy).decode())
        lay_cpp_out = read(os.path.join(out, "tree", "src/main/lay.cpp")).decode()
        self.assertIn(f'\n#include "{src_copy.replace(os.sep, "/")}"\n#line ', lay_cpp_out)
        report = read(os.path.join(out, "rewrite", "layout.txt")).decode()
        self.assertIn("LayKeyed::~LayKeyed\n", report)
        self.assertNotIn("LayKeyed::inline_hdr\n", report)

    def test_unknown_key_refused(self):
        ws = fixture_workspace(self, LAYOUT, LAYOUT_SPLITS, LAYOUT_TABLE)
        ws.edit("port.toml", "allocators = ", "allocator = ")
        ws.fails(self, "port.toml: unknown key rewrite.layout.allocator", "check")
        ws.edit("port.toml", "allocator = ", "allocators = ")
        ws.edit("port.toml", '["lay_alloc"]', '"lay_alloc"')
        ws.fails(self, "port.toml: rewrite.layout.allocators", "check")


# The layout pass's alignment rule's fixture: a C++ unit and a C unit defining aggregates of static storage, and the
# program that checks each the rule aligns is at 32 bytes.
ALIGN = os.path.join(FIXTURE, "align")
ALIGN_SPLITS = ("\nmain/align.cpp:\n\t.text       start:0x80003C00 end:0x80003D00\n"
                "\nmain/align_c.c:\n\t.text       start:0x80003D00 end:0x80003E00\n")
ALIGN_MAIN = """#include <stdio.h>

int align_run(void);
int align_c_run(void);

int main(void)
{
    printf("align %d %d\\n", align_run(), align_c_run());
    return 0;
}
"""
ALIGNED = "__attribute__((aligned(32)))"


class Alignment(unittest.TestCase):
    """The layout pass's rule for static storage: an aggregate of 32 bytes or more aligned to 32, as GCC aligns it."""

    def prepared(self, table="\n[rewrite.layout]\n"):
        ws = fixture_workspace(self, ALIGN, ALIGN_SPLITS, table)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out, "--rewrite", "layout")
        commands, entries = compile_commands(ws, out)
        return ws, out, commands, entries

    def test_aggregates_aligned(self):
        ws, out, commands, entries = self.prepared()
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", commands)
        self.assertIn("sl_port: rewrite layout: 12 edits in 2 files, 0 sites left", result.stdout)
        unit = read(os.path.join(out, "tree", "src/main/align.cpp")).decode()
        # Just past each declarator: before its initializer, its arguments or its braces, and of a declaration's two
        # only the larger's.
        for text in (f"u8 align_buffer[0x40] {ALIGNED};\n", f"AlignRecord align_record {ALIGNED} = {{{{1}}}};\n",
                     f"u32 align_count, align_pair[0x10] {ALIGNED};\n",
                     f"void (*align_handlers[8])(u32, u32) {ALIGNED} = {{align_none}};\n",
                     f"u32 AlignTable::table[0x10] {ALIGNED} = {{2}};\n", f"AlignObject align_object {ALIGNED} (3);\n",
                     f"AlignRecord align_braced {ALIGNED} {{{{4}}}};\n", f"u8 inner[0x40] {ALIGNED};\n",
                     f"    static u8 local[0x40] {ALIGNED};\n",
                     f"template <class T> u8 AlignHeld<T>::bytes[0x40] {ALIGNED};\n", "u8 align_small[0x10];\n",
                     "u8 align_own[0x40] ATTRIBUTE_ALIGN(8);\n", "extern u8 align_extern[0x40];\n",
                     "ALIGN_DEFINE(align_macro);\n", "template <class T> T AlignHeld<T>::held[0x10];\n"):
            self.assertIn(text, unit)
        c_unit = read(os.path.join(out, "tree", "src/main/align_c.c")).decode()
        for text in (f"u8 align_c_buffer[0x40] {ALIGNED};\n", f"static u8 align_c_static[0x40] {ALIGNED} = {{1}};\n",
                     "extern u8 align_c_extern[0x40];\n"):
            self.assertIn(text, c_unit)
        report = read(os.path.join(out, "rewrite", "layout.txt")).decode()
        self.assertIn("  aggregates aligned: 12\n", report)
        self.assertIn("aggregates of static storage the alignment rule leaves as they are: 2\n", report)
        self.assertRegex(report, r"src/main/align\.cpp:\d+: align_macro: 0x40 bytes, in a macro\n")
        self.assertRegex(report, r"src/main/align\.cpp:\d+: held: 0x40 bytes, a template's, which each instantiation "
                                 r"sizes\n")
        # Built by the host's compiler, each is at 32 bytes, as GCC places them without the rule and Clang only with it.
        cc, cxx = host_compiler(False), host_compiler(True)
        if not cc or not cxx or sys.platform == "win32":
            return
        objects = []
        for entry in entries:
            source = entry["file"]
            if not source.endswith(("/src/main/align.cpp", "/src/main/align_c.c")):
                continue
            command = [cxx, "-Werror", "-Wno-invalid-offsetof"] if source.endswith(".cpp") else [cc, "-Werror"]
            result = subprocess.run([*command, *entry["arguments"][1:]], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, f"{source}:\n{result.stderr}")
            objects.append(source + ".o")
        self.assertEqual(len(objects), 2)
        main = os.path.join(ws.root, "main.c")
        write(main, ALIGN_MAIN)
        subprocess.run([cc, "-c", main, "-o", main + ".o"], check=True)
        program = os.path.join(ws.root, "align_run")
        result = subprocess.run([cxx, "-o", program, main + ".o", *objects], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(subprocess.run([program], capture_output=True, text=True).stdout, "align 1 1\n")

    def test_rule_off(self):
        ws, out, commands, _ = self.prepared("\n[rewrite.layout]\naggregate_alignment = 0\n")
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", commands)
        self.assertIn("sl_port: rewrite layout: 0 edits in 0 files, 0 sites left", result.stdout)
        self.assertNotIn("aligned(", read(os.path.join(out, "tree", "src/main/align.cpp")).decode())

    def test_alignment_a_power_of_two(self):
        ws = fixture_workspace(self, ALIGN, ALIGN_SPLITS, "\n[rewrite.layout]\naggregate_alignment = 32\n")
        ws.edit("port.toml", "aggregate_alignment = 32", "aggregate_alignment = 24")
        ws.fails(self, "port.toml: rewrite.layout.aggregate_alignment must be 0 or a power of two", "check")
        ws.edit("port.toml", "aggregate_alignment = 24", 'aggregate_alignment = "32"')
        ws.fails(self, "port.toml: rewrite.layout.aggregate_alignment must be 0 or a power of two", "check")


NEIGHBOR = os.path.join(FIXTURE, "neighbor")
NEIGHBOR_SPLITS = "\nmain/neighbor.cpp:\n\t.text       start:0x80003E00 end:0x80003F00\n"
NEIGHBOR_SYMBOLS = "neighbor_overridden = .text:0x80003E80; // type:function size:0x40 scope:global\n"
NEIGHBOR_TABLE = ('\n[rewrite.layout]\nin_bounds = ["src/main/neighbor.cpp neighbor_member word", '
                  '"src/main/neighbor.cpp neighbor_gone word"]\n')
# (variable, its bytes, the record it is read as, the function the cast is in) of each cast the census lists.
NEIGHBORS = (("first_half", "0x10", "NeighborPair", "neighbor_global"),
             ("first_half", "0x10", "NeighborPair", "neighbor_array"),
             ("date", "0x4", "NeighborDate", "neighbor_through"),
             ("local", "0x4", "NeighborPair", "NeighborBox::peek"))


class Neighbors(unittest.TestCase):
    """The layout pass's census of casts of a variable's address to a pointer to a larger type, which read past it,
    and rewrite --faults."""

    def test_census(self):
        ws = fixture_workspace(self, NEIGHBOR, NEIGHBOR_SPLITS, NEIGHBOR_TABLE, NEIGHBOR_SYMBOLS)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out, "--rewrite", "layout")
        commands, _ = compile_commands(ws, out)
        # --faults parses as the build does and writes neither the tree nor the reports.
        result = ws.fails(self, "rewrite --faults failed: 5 faults", "rewrite", "--out", out, "--pass", "layout",
                          "--faults", commands)
        self.assertFalse(os.path.exists(os.path.join(out, "tree", "src/main/neighbor.cpp")))
        self.assertFalse(os.path.exists(os.path.join(out, "rewrite", "layout.txt")))
        for name, own, record, function in NEIGHBORS:
            self.assertRegex(result.stdout, rf"src/main/neighbor\.cpp:\d+: layout: casts of a variable's address to a "
                                            rf"pointer to a larger type, which read past it: {name}: {own} bytes, read "
                                            rf"as {record} of 0x[0-9a-f]+: src/main/neighbor\.cpp {function} {name}\n")
        self.assertIn("port.toml: layout: [rewrite.layout] in_bounds entries that name no such cast: "
                      "src/main/neighbor.cpp neighbor_gone word\n", result.stdout)
        # The build lists them and goes on.
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", commands)
        self.assertIn("sl_port: rewrite: 5 faults, which --faults fails on, listed in ", result.stdout)
        report = read(os.path.join(out, "rewrite", "layout.txt")).decode()
        self.assertIn("casts of a variable's address to a pointer to a larger type, which read past it: 4\n", report)
        self.assertRegex(report, r"such casts \[rewrite.layout\] in_bounds names, which a review found stay in the "
                                 r"variable: 1\n  src/main/neighbor\.cpp:\d+: word: 0x4 bytes, read as NeighborBox of "
                                 r"0x8: src/main/neighbor\.cpp neighbor_member word\n")
        # Neither the cast to a smaller type, nor the pointer's value, nor the override's text.
        for left in ("neighbor_smaller", "neighbor_pointer", "neighbor_overridden", "second_half"):
            self.assertNotIn(left, report)
        # Reviewed, each passes; and a change to in_bounds alone parses nothing again.
        entries = ", ".join(f'"src/main/neighbor.cpp {function} {name}"' for name, _, _, function in NEIGHBORS)
        ws.edit("port.toml", '"src/main/neighbor.cpp neighbor_gone word"', entries)
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", "--faults", commands)
        self.assertRegex(result.stdout, r"parsed 0 of \d+ units")
        self.assertIn("sl_port: rewrite --faults passed", result.stdout)

    def test_entry_has_three_parts(self):
        ws = fixture_workspace(self, NEIGHBOR, NEIGHBOR_SPLITS, "\n[rewrite.layout]\n", NEIGHBOR_SYMBOLS)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out, "--rewrite", "layout")
        commands, _ = compile_commands(ws, out)
        write(ws.path("port.toml"), read(ws.path("port.toml")) + b'in_bounds = ["src/main/neighbor.cpp word"]\n')
        ws.fails(self, "rewrite.layout.in_bounds entry 'src/main/neighbor.cpp word' is not '<file> <function> "
                       "<variable>'", "rewrite", "--out", out, "--pass", "layout", commands)


# The layout pass's rule of counts of bytes' fixture: a unit whose calls count the console's bytes over pointers and
# records that hold them, and the program that runs it.
COUNTS = os.path.join(FIXTURE, "counts")
COUNTS_SPLITS = "\nmain/cnt.cpp:\n\t.text       start:0x80003B00 end:0x80003C00\n"
COUNTS_TABLE = ('\n[rewrite.layout]\nbyte_counts = ["cnt_copy(p, p, n)", "cnt_copy_rows(p, p, n)", '
                '"cnt_copy_nodes(p, p, n)"]\n')
COUNTS_MAIN = """#include <stdio.h>

int cnt_run(void);

int main(void)
{
    printf("counts %d\\n", cnt_run());
    return 0;
}
"""
# (the function called, the objects, the count, why it is not proven, the function the call is in) of each count the
# pass cannot prove counts whole objects.
COUNTS_FAULTS = (
    ("memset", "a run of members", "0x16", "0x16 bytes from CntState.head, which end inside CntState.kept",
     "cnt_left"),
    ("memset", "a run of members", "8", "0x8 bytes from item, an object of the console's 0x4", "cnt_left"),
    ("memcpy", "void *", "0x10", "0x20 bytes on the host, past the 0x10 of small", "cnt_left"),
    ("memcpy", "a run of members", "0x14", "a copy between a run of a record's members, which the host sizes "
     "otherwise, and other objects", "cnt_left"),
    ("memset", "void *", "0x1e", "0x1e is not a whole number of the console's 0x4 bytes of void *", "cnt_left"),
    ("memset", "void *", "CNT_BYTES", "0x20 in a macro", "cnt_left"),
    ("memset", "void *", "n", "n, the function's parameter", "cnt_left"),
    ("memcpy", "bytes", "8", "a copy between CntNode and objects that keep their size", "cnt_left"),
    ("memcpy", "bytes", "8", "a copy between CntNode and void *, which the host sizes apart", "cnt_left"),
    ("memcpy", "bytes", "0x20", "a copy between void * and objects that keep their size", "cnt_left"),
    ("memmove", "void *", "size", "size, a variable the function reads elsewhere too", "cnt_left"))


class Counts(unittest.TestCase):
    """The layout pass's rule of counts of bytes: a count of the console's bytes given to a function that takes one,
    over pointers or records the host sizes otherwise, named by sizeof where it counts whole objects, by offsetof
    where it counts a run of a record's members, and a fault where the pass cannot prove either."""

    def prepared(self, table=COUNTS_TABLE):
        ws = fixture_workspace(self, COUNTS, COUNTS_SPLITS, table)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out, "--rewrite", "layout")
        commands, entries = compile_commands(ws, out)
        return ws, out, commands, entries

    def test_edits_compile_and_run(self):
        ws, out, commands, entries = self.prepared()
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", commands)
        self.assertIn("sl_port: rewrite: 11 faults, which --faults fails on, listed in ", result.stdout)
        cnt = read(os.path.join(out, "tree", "src/main/cnt.cpp")).decode()
        for text in (
                # A count times the console's four bytes of a pointer, either way round, and shifted to bytes.
                "    memmove(&cnt_table[lo + 1], slot, (cnt_count - lo) * sizeof(void *));\n",
                "    memmove(slot, &cnt_table[lo + 1], sizeof(void *) * (cnt_count - (lo + 1)));\n",
                "    memcpy(copy, cnt_table, (n) * sizeof(void *));\n",
                # A whole number of them, and one of a condition's two values.
                "    memset(cnt_table, 0, (8 * sizeof(void *)));\n",
                "    memcpy(copy, cnt_table, n > 4 ? (5 * sizeof(void *)) : n * sizeof(void *));\n",
                # Through a variable set once, which two calls take and nothing else reads.
                "    u32 size = cnt_count * sizeof(void *);\n", "    memcpy(copy, cnt_table, size);\n",
                # A record that holds a pointer: one, three, and one through the game's own function.
                "    memset(&one, 0, sizeof(CntNode));\n", "    memset(nodes, 0, (3 * sizeof(CntNode)));\n",
                "    cnt_copy_nodes(&nodes[2], nodes, sizeof(CntNode));\n",
                "    cnt_copy(copy, cnt_table, 8 * sizeof(void *));\n",
                # Through a function whose count is its parameter by a variable of its own.
                "    cnt_copy_rows(&nodes[1], nodes, sizeof(CntNode));\n", "        memcpy(dst, src, sz);\n",
                # A run of a record's members: from one's address past it, to the record's end, and its first.
                "    memset(&state.head, 0, (__builtin_offsetof(CntState, kept) - __builtin_offsetof(CntState, "
                "head)));\n",
                "    memset(&state.mode, 0, (sizeof(CntState) - __builtin_offsetof(CntState, mode)));\n",
                "    memset(sp, 0, __builtin_offsetof(CntState, tail));\n",
                # Runs the host sizes as the console does stay.
                "    memset(&header.kind, 0, 8);\n", "    memset(hp, 0, 8);\n",
                # The other pointer's bytes have no type.
                "    memcpy(out, cnt_table, (8 * sizeof(void *)));\n",
                # Counts built on sizeof, counts of bytes and of records both size alike stay, and so does the count
                # a function that takes one gives on.
                "    memset(cnt_table, 0, sizeof(cnt_table));\n", "    memcpy(copy, cnt_table, sizeof(CntItem *) * 8);\n",
                "    memset(bytes, 1, 0x10);\n", "    memcpy(pairs_copy, pairs, 0x10);\n",
                "    memcpy(raw, pairs, 0x10);\n", "    memcpy(dst, src, bytes);\n",
                # The unproven stay as they are.
                "    u32 size = n * 4;\n", "    memset(cnt_table, 0, 0x1e);\n", "    memset(cnt_table, 0, CNT_BYTES);\n",
                "    memcpy(node, pair, 8);\n", "    memcpy(cnt_table, words, 0x20);\n",
                "    cnt_clear(cnt_table, 0x20);\n", "    memset(&state->head, 0, 0x16);\n",
                "    memset(&item, 0, 8);\n", "    memcpy(small, cnt_table, 0x10);\n",
                "    memcpy(big, &state->head, 0x14);\n"):
            self.assertIn(text, cnt)
        report = read(os.path.join(out, "rewrite", "layout.txt")).decode()
        for line in ("  byte counts built on sizeof already, or the function's own: 9\n",
                     "  byte counts named by sizeof: 13\n", "  byte counts not proven: 11\n",
                     "  byte counts over a run of members the host sizes alike: 2\n",
                     "  byte counts over a run of members, named by offsetof: 3\n",
                     "  byte counts over bytes of no type: 3\n",
                     "  byte counts over objects the host sizes alike: 2\n", "  byte counts, calls: 43\n",
                     "counts of bytes over objects the host sizes otherwise, which the pass names by sizeof, and a "
                     "run of a record's members by offsetof: 16\n",
                     "such counts the pass cannot prove count whole objects: 11\n"):
            self.assertIn(line, report)
        self.assertRegex(report, r"src/main/cnt\.cpp:\d+: memmove: void \*: \(cnt_count - lo\) \* 4\n")
        self.assertRegex(report, r"src/main/cnt\.cpp:\d+: memset: CntNode: 0x18\n")
        self.assertRegex(report, r"src/main/cnt\.cpp:\d+: memset: CntState\.head to kept: 0x14\n")
        self.assertRegex(report, r"src/main/cnt\.cpp:\d+: memset: CntState\.mode to its end: 0x14\n")
        self.assertRegex(report, r"src/main/cnt\.cpp:\d+: memset: CntState to tail: 0xC\n")
        self.assertRegex(report, r"src/main/cnt\.cpp:\d+: memcpy: void \*, the other pointer's bytes of no type: "
                                 r"0x20\n")
        for name, objects, count, why, function in COUNTS_FAULTS:
            self.assertRegex(report, rf"  src/main/cnt\.cpp:\d+: {name}: {re.escape(objects)}: {count}: "
                                     rf"{re.escape(why)}: src/main/cnt\.cpp {function} {name}: {count}\n")
        # The function that gives its own pointer and count to memset is one more to name.
        self.assertRegex(report, r"functions that give their own pointer and count to a function that takes a count "
                                 r"of bytes, which \[rewrite.layout\] byte_counts does not name: 1\n"
                                 r"  src/main/cnt\.cpp:\d+: cnt_clear\(p, n\): memset\n")
        # Built by the host's compiler and run, each count reaches every object it reached on the console.
        cc, cxx = host_compiler(False), host_compiler(True)
        if not cc or not cxx or sys.platform == "win32":
            return
        entry = next(entry for entry in entries if entry["file"].endswith("/src/main/cnt.cpp"))
        source = entry["file"]
        result = subprocess.run([cxx, "-Werror", *entry["arguments"][1:]], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f"{source}:\n{result.stderr}")
        main = os.path.join(ws.root, "main.c")
        write(main, COUNTS_MAIN)
        subprocess.run([cc, "-c", main, "-o", main + ".o"], check=True)
        program = os.path.join(ws.root, "counts_run")
        result = subprocess.run([cxx, "-o", program, main + ".o", source + ".o"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(subprocess.run([program], capture_output=True, text=True).stdout, "counts 1\n")

    def test_faults_and_review(self):
        ws, out, commands, _ = self.prepared()
        result = ws.fails(self, "rewrite --faults failed: 11 faults", "rewrite", "--out", out, "--pass", "layout",
                          "--faults", commands)
        for name, objects, count, why, function in COUNTS_FAULTS:
            self.assertRegex(result.stdout, rf"src/main/cnt\.cpp:\d+: layout: such counts the pass cannot prove count "
                                            rf"whole objects: {name}: {re.escape(objects)}: {count}: {re.escape(why)}: "
                                            rf"src/main/cnt\.cpp {function} {name}: {count}\n")
        # Named, the game's function that clears is one whose calls are judged: its count of 0x20 is named by sizeof.
        ws.edit("port.toml", '"cnt_copy_nodes(p, p, n)"', '"cnt_copy_nodes(p, p, n)", "cnt_clear(p, n)"')
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", commands)
        cnt = read(os.path.join(out, "tree", "src/main/cnt.cpp")).decode()
        self.assertIn("    cnt_clear(cnt_table, (8 * sizeof(void *)));\n", cnt)
        report = read(os.path.join(out, "rewrite", "layout.txt")).decode()
        self.assertIn("byte_counts does not name: 0\n", report)
        # A count a review found counts the console's bytes is named in bytes, and one that names no count is stale;
        # a change to bytes alone parses nothing again.
        entries = [f"src/main/cnt.cpp {function} {name}: {count}" for name, _, count, _, function in COUNTS_FAULTS]
        table = "bytes = [" + ", ".join(f'"{entry}"' for entry in [*entries, "src/main/cnt.cpp cnt_gone memset: 8"])
        write(ws.path("port.toml"), read(ws.path("port.toml")) + table.encode() + b"]\n")
        result = ws.fails(self, "rewrite --faults failed: 1 fault", "rewrite", "--out", out, "--pass", "layout",
                          "--faults", commands)
        self.assertRegex(result.stdout, r"parsed 0 of \d+ units")
        self.assertIn("port.toml: layout: [rewrite.layout] bytes entries that name no such count: "
                      "src/main/cnt.cpp cnt_gone memset: 8\n", result.stdout)
        ws.edit("port.toml", ', "src/main/cnt.cpp cnt_gone memset: 8"', "")
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", "--faults", commands)
        self.assertIn("sl_port: rewrite --faults passed", result.stdout)
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", commands)
        report = read(os.path.join(out, "rewrite", "layout.txt")).decode()
        self.assertIn("such counts [rewrite.layout] bytes names, which a review found count the console's bytes: 11\n",
                      report)
        self.assertIn("  byte counts reviewed: 11\n", report)

    def test_bad_entries(self):
        ws, out, commands, _ = self.prepared("\n[rewrite.layout]\n")
        write(ws.path("port.toml"), read(ws.path("port.toml")) + b'byte_counts = ["cnt_copy(p, p)"]\n')
        ws.fails(self, "rewrite.layout.byte_counts entry 'cnt_copy(p, p)' is not '<function>(<p, n or -> for each "
                       "argument)' with one n and a p", "rewrite", "--out", out, "--pass", "layout", commands)
        ws.edit("port.toml", 'byte_counts = ["cnt_copy(p, p)"]', 'bytes = ["src/main/cnt.cpp cnt_left"]')
        ws.fails(self, "rewrite.layout.bytes entry 'src/main/cnt.cpp cnt_left' is not '<file> <function> <call>: "
                       "<count>'", "rewrite", "--out", out, "--pass", "layout", commands)


# The layout pass's pools' fixture: a unit that allocates records from a pool by their operator new and by sizeof,
# and the port's pool, which counts the console's bytes the pass says, with sonarlib's calls standing in.
POOLS = os.path.join(FIXTURE, "pools")
POOLS_SPLITS = "\nmain/pool.cpp:\n\t.text       start:0x80003B00 end:0x80003C00\n"
POOLS_TABLE = '\n[rewrite.layout]\npools = ["PoolHeap::heap_alloc(n)"]\n'
POOLS_SYMBOLS = "pool_overridden__Fv = .text:0x80003BC0; // type:function size:0x40 scope:global\n"
POOLS_MEM_H = """#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
void sl_mem_console_size_next(size_t host_size, size_t console_size);
size_t sl_mem_console_size(size_t host_size, unsigned int scale);
void sl_mem_console_size_done(void);
#ifdef __cplusplus
}
#endif
"""
POOLS_MAIN = """#include <sonar/mem.h>
#include <stdio.h>
#include <stdlib.h>

#include "game/pool.h"

static size_t said_host, said_console;
static int said;

extern "C" void sl_mem_console_size_next(size_t host_size, size_t console_size)
{
    said_host = host_size;
    said_console = console_size;
    said = 1;
}

extern "C" size_t sl_mem_console_size(size_t host_size, unsigned int scale)
{
    (void)scale;
    if (!said || said_host != host_size) {
        said = 0;
        return host_size;
    }
    return said_console;
}

extern "C" void sl_mem_console_size_done(void) { said = 0; }

static PoolHeap the_pool;
PoolHeap *pool_heap = &the_pool;

void *PoolHeap::heap_alloc(size_t size)
{
    used += (u32)sl_mem_console_size(size, 2);
    sl_mem_console_size_done();
    return malloc(size);
}

int main(void)
{
    /* The console's bytes of each said, and of the one alike; the macro's whose uses differ, unsaid, count the
       host's, and so do the sizes that are not one record's. */
    u32 expected = 8 + 12 + 8 + 8 + 8 + 8 + 12 + 12 + 8 + 12 + 12 + (u32)sizeof(PoolObject) + (u32)sizeof(PoolChild) +
                   2 * (u32)sizeof(PoolRequest) + 0x40 + 3 * (u32)sizeof(PoolArray);
    printf("pools %d\\n", pool_run() == expected);
    return 0;
}
"""


class Pools(unittest.TestCase):
    """The layout pass's pools: before each allocation from a pool of a record the host sizes otherwise, by the
    record's operator new or by sizeof, the console's size said, which the pool reads and counts."""

    def prepared(self, table=POOLS_TABLE):
        ws = fixture_workspace(self, POOLS, POOLS_SPLITS, table, POOLS_SYMBOLS)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out, "--rewrite", "layout")
        stub = os.path.join(ws.root, "stub")
        write(os.path.join(stub, "sonar", "mem.h"), POOLS_MEM_H)
        commands, entries = compile_commands(ws, out, [f"-I{stub}"])
        return ws, out, commands, entries, stub

    def test_sizes_said_compile_and_run(self):
        ws, out, commands, entries, stub = self.prepared()
        ws.ok(self, "rewrite", "--out", out, "--pass", "layout", commands)
        unit = read(os.path.join(out, "tree", "src/main/pool.cpp")).decode()
        self.assertRegex(unit, r"^// sonar-rewrite [0-9a-f]+\n#include <sonar/mem\.h>\n#line 1 ")
        if struct.calcsize("P") == 8:
            for text in (
                    # By the record's operator new, its own and its base's, and by sizeof through a function that
                    # gives its own size to the pool.
                    "    PoolObject *object = (sl_mem_console_size_next(sizeof(PoolObject), 0x8), new PoolObject);\n",
                    "    PoolChild *child = (sl_mem_console_size_next(sizeof(PoolChild), 0xc), new PoolChild(3));\n",
                    "    PoolRequest *request = (PoolRequest *)(sl_mem_console_size_next(sizeof(PoolRequest), 0x8), "
                    "pool_alloc_from(sizeof(PoolRequest)));\n",
                    # In a macro's body, once for its uses, by the type as the body spells it, a parameter's too.
                    "#define POOL_MAKE() (sl_mem_console_size_next(sizeof(PoolObject), 0x8), new PoolObject)\n",
                    "#define POOL_PAIR(first, second, T) first = (sl_mem_console_size_next(sizeof(PoolObject), 0x8), "
                    "new PoolObject); second = (sl_mem_console_size_next(sizeof(T), 0xc), new T(4))\n",
                    # In a use's argument, which ends before the use's next one.
                    "    PoolChild *either = POOL_EITHER((sl_mem_console_size_next(sizeof(PoolChild), 0xc), "
                    "new PoolChild(6)), 1);\n"):
                self.assertIn(text, unit)
            header = read(os.path.join(out, "tree", "include/game/pool.h")).decode()
            for text in ("    (sl_mem_console_size_next(sizeof(PoolChild), 0xc), new PoolChild(/* its hp, (h) */ h))\n",
                         "#define POOL_REQUEST() (PoolRequest *)(sl_mem_console_size_next(sizeof(PoolRequest), 0x8), "
                         "pool_alloc_from(sizeof(PoolRequest)))\n"):
                self.assertIn(text, header)
            self.assertRegex(header, r"^#include <sonar/mem\.h>\n")
            # A macro's whose uses allocate records of two console sizes stays.
            self.assertIn("#define POOL_NEW(T, ...) new T(__VA_ARGS__)\n", header)
            # An override's, in the copy of it the tree holds; the override stays as its author wrote it.
            override = ws.path("override/pool_overridden.cpp")
            self.assertEqual(read(override), read(os.path.join(POOLS, "override", "pool_overridden.cpp")))
            copied = read(os.path.join(out, "tree", ".port", "override", "pool_overridden.cpp")).decode()
            self.assertIn("    return (sl_mem_console_size_next(sizeof(PoolChild), 0xc), new PoolChild(8));\n", copied)
        # A record both size alike, the uses of macros, the global operator new's, arrays and other sizes stay.
        for text in ("    PoolPlain *plain = new PoolPlain;\n", "    PoolObject *spelled = POOL_MAKE();\n",
                     "    PoolGlobal *global = new PoolGlobal;\n", "    PoolObject *global_object = ::new PoolObject;\n",
                     "    PoolObject *array = new PoolObject[2];\n",
                     "    PoolRequest *pair = (PoolRequest *)pool_alloc_from(2 * sizeof(PoolRequest));\n",
                     "    void *bytes = pool_heap->heap_alloc(0x40);\n", "    PoolArray *values = new PoolArray[3];\n",
                     "    POOL_PAIR(first, second, PoolChild);\n", "    PoolChild *spaced = POOL_CHILD(7);\n",
                     "    PoolChild *apart_child = POOL_NEW(PoolChild, 5);\n"):
            self.assertIn(text, unit)
        report = read(os.path.join(out, "rewrite", "layout.txt")).decode()
        self.assertRegex(report, r"functions that allocate from a pool \[rewrite.layout\] pools names, or give their "
                                 r"own size to one: 5\n  port\.toml: PoolHeap::heap_alloc: its size argument 1\n")
        for name in ("PoolObject::operator new", "PoolPlain::operator new", "PoolArray::operator new\\[\\]",
                     "pool_alloc_from"):
            self.assertRegex(report, rf"  src/main/pool\.cpp:\d+: {name}: its size argument 1\n")
        # Every allocation from a pool is counted: of a record each sizes alike, of one the host sizes otherwise, and
        # of a size that is not one record's, listed with its text.
        self.assertRegex(report, r"allocations from a pool of a size that is not one record's, an array's or one "
                                 r"computed, which the pool counts as the host's bytes: 3\n"
                                 r"  src/main/pool\.cpp:\d+: pool_alloc_from: 2 \* sizeof\(PoolRequest\)\n"
                                 r"  src/main/pool\.cpp:\d+: PoolHeap::heap_alloc: 0x40\n"
                                 r"  src/main/pool\.cpp:\d+: PoolArray::operator new\[\]: new PoolArray\[3\]\n")
        self.assertIn("  pool allocations of a size not one record's: 3\n", report)
        if struct.calcsize("P") == 8:
            self.assertIn("  pool allocations of a record sized alike: 1\n", report)
            self.assertIn("  pool allocations of a record the host sizes otherwise: 12\n", report)
            self.assertIn("  pool sizes said: 10\n", report)
            self.assertIn("allocations from a pool of a record the host sizes otherwise, before which the pass says "
                          "the console's size: 10\n", report)
            self.assertRegex(report, r"  override/pool_overridden\.cpp:5: PoolChild: 0xc bytes on the console, 0x10 "
                                     r"on the host: by PoolObject::operator new\n")
            # The two uses of the macro whose uses allocate records of two console sizes.
            left = re.search(r"such allocations the pass cannot say the size of: 2\n((?:  .*\n){2})", report)
            self.assertIsNotNone(left, report)
            self.assertEqual(sorted(re.sub(r":\d+:", ":", line) for line in left.group(1).splitlines()), [
                "  src/main/pool.cpp: PoolChild: 0xc bytes on the console, 0x10 on the host: in a macro whose uses "
                "allocate records of other console sizes",
                "  src/main/pool.cpp: PoolObject: 0x8 bytes on the console, 0x10 on the host: in a macro whose uses "
                "allocate records of other console sizes"])
        # Built by the host's compiler and run, the pool counts the console's bytes of each said.
        cc, cxx = host_compiler(False), host_compiler(True)
        if not cxx or sys.platform == "win32":
            return
        entry = next(entry for entry in entries if entry["file"].endswith("/src/main/pool.cpp"))
        source = entry["file"]
        result = subprocess.run([cxx, "-Werror", *entry["arguments"][1:]], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f"{source}:\n{result.stderr}")
        main = os.path.join(ws.root, "main.cpp")
        write(main, POOLS_MAIN)
        program = os.path.join(ws.root, "pools_run")
        result = subprocess.run([cxx, f"-I{os.path.join(ws.decomp, 'include')}", f"-I{stub}", "-o", program, main,
                                 source + ".o"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(subprocess.run([program], capture_output=True, text=True).stdout, "pools 1\n")

    def test_none_named(self):
        ws, out, commands, _, _ = self.prepared("\n[rewrite.layout]\n")
        ws.ok(self, "rewrite", "--out", out, "--pass", "layout", commands)
        unit = read(os.path.join(out, "tree", "src/main/pool.cpp")).decode()
        self.assertNotIn("sl_mem_console_size_next", unit)
        self.assertNotIn("sonar/mem.h", unit)
        report = read(os.path.join(out, "rewrite", "layout.txt")).decode()
        self.assertIn("functions that allocate from a pool [rewrite.layout] pools names, or give their own size to "
                      "one: 0\n", report)
        # Named, a change to pools alone parses nothing again.
        write(ws.path("port.toml"), read(ws.path("port.toml")) + b'pools = ["PoolHeap::heap_alloc(n)"]\n')
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", commands)
        self.assertRegex(result.stdout, r"parsed 0 of \d+ units")
        self.assertIn("sl_mem_console_size_next", read(os.path.join(out, "tree", "src/main/pool.cpp")).decode())

    def test_bad_entry(self):
        ws, out, commands, _, _ = self.prepared("\n[rewrite.layout]\n")
        write(ws.path("port.toml"), read(ws.path("port.toml")) + b'pools = ["PoolHeap::heap_alloc(-)"]\n')
        ws.fails(self, "rewrite.layout.pools entry 'PoolHeap::heap_alloc(-)' is not '<function>(<n or - for each "
                       "argument>)' with one n", "rewrite", "--out", out, "--pass", "layout", commands)


# A header with a count of the console's bytes over an object the host sizes otherwise, as a library's loads and
# stores of bytes have: the pass lists it, where the header is the port's text, as one it cannot prove.
FOLDERS_HEADER = """static inline unsigned long {name}(const void *p)
{{
    unsigned long v;
    memmove(&v, p, 8);
    return v;
}}
"""


class Folders(unittest.TestCase):
    """Whose text a file is, by the nearest of the folders that hold it (slport/folders.py): the library's files and
    those a build fetched are not the port's, also where the port's root holds them, as it does when the port's build
    fetches the library into its build directory."""

    def test_nearest_folder_and_a_builds_directories(self):
        nearest = folders.nearest
        named = [("/w/port", "port"), ("/w/port/build/_deps/library", "other"), ("/w/port/build/o/tree", "decomp")]
        self.assertEqual(nearest("/w/port/build/_deps/library/include/a.h", named)[1], "other")
        self.assertEqual(nearest("/w/port/build/o/tree/src/a.c", named)[1], "decomp")
        self.assertEqual(nearest("/w/port/override/a.c", named)[1], "port")
        self.assertEqual(nearest("/w/portable/a.c", named), (None, None))
        # Of two that are one folder, the first given: a port that is the library's own root stays the port.
        self.assertEqual(nearest("/w/port/a.c", [("/w/port", "port"), ("/w/port", "other")]), ("/w/port", "port"))
        # A build's directories are its commands', the outermost, under the port's root.
        self.assertEqual(folders.builds(["/w/port/build", "/w/port/build/_deps/x", "/w", "", "/w/port/b2/"],
                                        "/w/port"),
                         [os.path.abspath("/w/port/b2"), os.path.abspath("/w/port/build")])
        # A command that runs in the root itself is a build in the port's source folder, whose commands' other
        # directories are the port's own folders.
        self.assertEqual(folders.builds(["/w/port", "/w/port/seam"], "/w/port"), [])
        self.assertEqual(folders.library(), [SONARLIB])

    def test_a_library_and_a_build_under_the_ports_root(self):
        ws = fixture_workspace(self, COUNTS, COUNTS_SPLITS, COUNTS_TABLE)
        build = ws.path("build")
        # The library as the port's build fetched it, into the build's directory, with the tool that runs; another
        # dependency fetched beside it; and a header of the port's own. Each header holds the same count.
        library = os.path.join(build, "_deps", "sonarlib-src")
        shutil.copytree(os.path.join(SONARLIB, "tools", "port"), os.path.join(library, "tools", "port"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        script = os.path.join("cmake", "scripts", "decomp_units.py")
        write(os.path.join(library, script), read(os.path.join(SONARLIB, script)))
        headers = {"library": os.path.join(library, "src", "base", "include", "sonar", "fetched.h"),
                   "other": os.path.join(build, "_deps", "other-src", "include", "other.h"),
                   "own": ws.path("seam/own.h")}
        for name, path in headers.items():
            write(path, FOLDERS_HEADER.format(name=f"load_{name}"))
        tool = os.path.join(library, "tools", "port")
        out = os.path.join(build, "sl_port")
        # The headers a unit opens are listed with the host's compilers.
        hosts = sys.platform != "win32" and host_compiler(False) and host_compiler(True)

        def sl(code, *args):
            result = subprocess.run([sys.executable, os.path.join(tool, "sl_port.py"), "--port", ws.port, *args],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, code,
                             f"sl_port.py {' '.join(args)}:\n{result.stdout}\n{result.stderr}")
            return result

        def commands_in(directory):
            """The commands as a build that runs in directory writes them."""
            commands, entries = compile_commands(ws, out)
            for entry in entries:
                entry["directory"] = directory
                if hosts:
                    entry["arguments"][0] = host_compiler(entry["arguments"][0] == "c++")
            write(commands, json.dumps(entries, indent=2))
            return commands

        def faults(commands, count):
            result = sl(1, "rewrite", "--out", out, "--pass", "layout", "--faults", commands)
            self.assertIn(f"rewrite --faults failed: {count} faults", result.stderr)
            # The decompilation's counts, whose units the build compiles from the tree in its directory, and the
            # port's own are listed; the library's never are.
            for name, objects, value, why, function in COUNTS_FAULTS:
                self.assertRegex(result.stdout, rf"src/main/cnt\.cpp:\d+: layout: such counts the pass cannot prove "
                                                rf"count whole objects: {name}: {re.escape(objects)}: {value}: "
                                                rf"{re.escape(why)}: src/main/cnt\.cpp {function} {name}: {value}\n")
            self.assertRegex(result.stdout, r"seam/own\.h:4: layout: such counts the pass cannot prove count whole "
                                            r"objects: memmove: a run of members: 8: 0x8 bytes from v, an object of "
                                            r"the console's 0x4: \S*seam/own\.h load_own memmove: 8\n")
            self.assertNotIn("fetched.h", result.stdout)
            return result.stdout

        def opened(commands):
            """(the headers the units open in the decompilation, those in the port), once the step has written the
            tree the commands compile."""
            sl(0, "rewrite", "--out", out, "--pass", "layout", commands)
            found = re.search(r"^headers +(\d+) in the decompilation, (\d+) in the port$",
                              sl(0, "headers", "--out", out, commands).stdout, re.M)
            return int(found[1]), int(found[2])

        sl(0, "configure", "--out", out, "--rewrite", "layout")
        before = opened(commands_in(build)) if hosts else None
        # A unit of the decompilation opens the three.
        opens = "".join('#include "{}"\n'.format(path.replace(os.sep, "/")) for path in headers.values())
        repin(self, ws, "a unit opens the three headers",
              [("src/main/cnt.cpp", '#include "game/cnt.h"\n', '#include "game/cnt.h"\n' + opens)])
        # Commands that run outside the port's root name no directory of a build: what lies beside the library
        # under the root is the port's text.
        self.assertIn("other.h:4: layout: ", faults(commands_in(ws.root), 13))
        # As a build writes them, its commands run in its directory: what it fetched there is not the port's text,
        # and the facts kept of it from the last run are not read.
        commands = commands_in(build)
        self.assertNotIn("other.h", faults(commands, 12))
        # A list of declarations names the library's file as the library's, wherever its root lies.
        named = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); "
                                "from slport import declarations; print(declarations.port_path(*sys.argv[2:]))",
                                tool, headers["library"], ws.port, out], capture_output=True, text=True)
        self.assertEqual(named.stdout, "sonarlib/src/base/include/sonar/fetched.h\n", named.stderr)
        # Of the three headers the unit now opens, only the port's own is one more of the port's.
        if hosts:
            self.assertEqual(opened(commands), (before[0], before[1] + 1))


PUNNED = os.path.join(FIXTURE, "punned")
PUNNED_SPLITS = ("\nmain/punned.cpp:\n\t.text       start:0x80003B00 end:0x80003C00\n"
                 "\nmain/punned_window.cpp:\n\t.text       start:0x80003C00 end:0x80003D00\n")
PUNNED_SYMBOLS = "pun_overridden__FP12PunPlacement = .text:0x80003B80; // type:function size:0x40 scope:global\n"
# The data list: a read already of the type it names, one the decompilation no longer has, and the chunk's radius,
# which the test adds once the pass has listed it.
PUNNED_DATA = "src/main/punned.cpp pun_scene_center PunScene.center through model as PunScene"
PUNNED_DATA_GONE = "src/main/punned.cpp pun_gone PunChunk.r through chunk as PunScene"
PUNNED_TYPED = "src/main/punned.cpp pun_chunk_radius PunChunk.r through chunk as PunScene"
PUNNED_TABLE = ('\n[rewrite.layout]\npunned = ["src/main/punned.cpp pun_gone PunPlacement as PunDescriptor"]\n'
                f'data = ["{PUNNED_DATA}", "{PUNNED_DATA_GONE}"]\n')
# Each read the pass lists and fails on: (its function, what it reads, the rest of its line).
PUNNED_FAULTS = (("pun_open_counted", "PunPlacement as PunDescriptor",
                  "PunPlacement pun_counted read as PunDescriptor by pun_window_open: rows (const void *) at 0xc, 0x10 "
                  "on the host, is entry_count on the console and flags on the host: entry_count (int), 0x2, read as a "
                  "pointer"),
                 ("pun_chunk_radius", "PunChunk.r through chunk",
                  "PunChunk.r (float) through chunk, at 0x14 on the console and 0x1c on the host, is "
                  "PunScene.center[0] at 0x28 on the host: the object's type is the data's, which no declaration "
                  "shows"),
                 ("pun_small_flags", "u8[32] as PunDescriptor",
                  "u8[32] pun_small_buffer cast to PunDescriptor: storage of 0x20 bytes, read to 0x28 bytes on the "
                  "host: storage the host's layout of the type it holds outgrows"),
                 ("pun_badge_level", "PunBadge as s16",
                  "PunBadge read as s16 by pun_second_half at 0x2: level on the console, at 0xa on the host: records "
                  "that share no base at their start holding one member at the count"),
                 ("pun_entry_half", "PunEntry as s16",
                  "PunEntry read as s16 by pun_second_half at 0x2: client on the console, at 0xa on the host: records "
                  "that share no base at their start holding one member at the count"))
PUNNED_MAIN = """#include <stdio.h>

int pun_run(void);

int main(void)
{
    printf("punned %d\\n", pun_run());
    return 0;
}
"""


class Punned(unittest.TestCase):
    """The layout pass's objects read as a type the host lays out otherwise: an object of static storage declared as
    the one type it is read as, a step past a record named by sizeof, and the reads it cannot fix listed, rewrite
    --faults failing on each one no review names."""

    def test_found_and_fixed(self):
        ws = fixture_workspace(self, PUNNED, PUNNED_SPLITS, PUNNED_TABLE, PUNNED_SYMBOLS)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out, "--rewrite", "layout")
        commands, entries = compile_commands(ws, out)
        result = ws.fails(self, "rewrite --faults failed: 7 faults", "rewrite", "--out", out, "--pass", "layout",
                          "--faults", commands)
        found = "objects read as a type the host lays out otherwise, where the console's layouts agree"
        for function, what, text in PUNNED_FAULTS:
            self.assertRegex(result.stdout, rf"src/main/punned\.cpp:\d+: layout: {re.escape(found)}: "
                                            rf"{re.escape(text)}: src/main/punned\.cpp {function} {re.escape(what)}\n")
        self.assertIn("port.toml: layout: [rewrite.layout] punned entries that name no such read: "
                      "src/main/punned.cpp pun_gone PunPlacement as PunDescriptor\n", result.stdout)
        self.assertIn(f"port.toml: layout: [rewrite.layout] data entries that name no such read: {PUNNED_DATA_GONE}\n",
                      result.stdout)
        # A variable retyped is no longer read past; nor is a cursor of words a type's object.
        self.assertNotIn("read past it", result.stdout)
        self.assertNotIn("pun_sum_marks", result.stdout)
        # Nor a table of functions read as its entry, a union as its word, a chunk's pointer as a Ginja model, a
        # header a tool's method reads as itself, a walker's pointer read as a flyer, the override's text, nodes given
        # back as the cells of a union they are members of, a lobby's method called on a record's bytes, storage the
        # host's descriptor stays in, a read the data list types as it is, or an entry's start or client read by name.
        for function in ("pun_call_handler", "pun_value_word", "pun_claim", "pun_header_count", "header_count",
                         "pun_height", "pun_overridden", "pun_free_text", "pun_free_item", "PunLobby::row_count",
                         "pun_set_rows", "pun_work_open", "pun_scene_center", "pun_entry_hide", "pun_entry_client",
                         "pun_marked_client"):
            self.assertNotIn(f" {function} ", result.stdout)
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", commands)
        self.assertIn("sl_port: rewrite layout: 18 edits in 3 files, 0 sites left", result.stdout)
        punned = read(os.path.join(out, "tree", "src/main/punned.cpp")).decode()
        window = read(os.path.join(out, "tree", "src/main/punned_window.cpp")).decode()
        header = read(os.path.join(out, "tree", "include/game/punned.h")).decode()
        # Each declared as the type it is read as, its initializer converted; the counted one left. The words, an
        # array, declared as one descriptor where both declare them, each word's bits spelled as its member's.
        for text in ("PunDescriptor pun_placement = { { PUN_X, 2.5f }, 0.5f, 0, (unsigned int)(3) };\n",
                     "PunDescriptor pun_direct = { { 1.0f, 1.0f }, 0.25f, 0, (unsigned int)(4) };\n",
                     "PunDescriptor pun_method = { { 1.0f, 1.0f }, 0.25f, 0, (unsigned int)(8) };\n",
                     "PunPlacement pun_counted = {1.0f, 1.0f, 0.25f, 2, 1};\n",
                     "PunDescriptor PunStatus::layout[1] __attribute__((aligned(32))) = "
                     "{ { { 312.0f, 160.0f }, 50050.0f, 0, (unsigned int)0x3 } };\n"):
            self.assertIn(text, punned)
        self.assertIn("    static PunDescriptor layout[1];\n", header)
        # A value read at an entry's start, its flags on the console and its vtable pointer on the host, read by the
        # name of the member it is on the console.
        self.assertIn("    *(u16 *)((char *)(entry) + __builtin_offsetof(PunEntry, flags)) |= 2;\n", punned)
        # A count of bytes into an entry passed as bytes, its client on the console and in its vtable pointer on the
        # host, named by the member every call's entry holds there; the count no one name spells left.
        self.assertIn("    return *(s16 *)((char *)entry + (__builtin_offsetof(PunEntry, client)));\n", punned)
        self.assertIn("    return *(s16 *)((char *)p + 2);\n", punned)
        # The steps past a row named by its size; the step past a mark, the same on both, left.
        for text in ("        rows += sizeof(PunRow);\n", "            marks += (sizeof(PunRow) / 4);\n",
                     "            marks += 8 / 4;\n"):
            self.assertIn(text, window)
        report = read(os.path.join(out, "rewrite", "layout.txt")).decode()
        retyped = report.split("such objects of static storage the pass declares as the type they are read as: ")[1]
        self.assertEqual(re.sub(r":\d+:", ":N:", retyped.split("\n\n")[0]),
                         "4\n  src/main/punned.cpp:N: pun_direct: as PunDescriptor\n"
                         "  src/main/punned.cpp:N: layout: as PunDescriptor\n"
                         "  src/main/punned.cpp:N: pun_placement: as PunDescriptor\n"
                         "  src/main/punned.cpp:N: pun_method: as PunDescriptor")
        self.assertIn("  reads of byte storage the host's type fits: 1\n", report)
        self.assertIn("  starts named: 1\n", report)
        self.assertRegex(report, r"counts of bytes into a parameter's object that the host's layout moves, which the "
                                 r"pass names by the field each caller's object holds there on the console: 1\n"
                                 r"  src/main/punned\.cpp:\d+: 2 to __builtin_offsetof\(PunEntry, client\): 2 calls\n")
        # The override's read, its author's for the host, listed apart.
        self.assertRegex(report, r"such reads in the port's text, which its author writes for the host: 1\n"
                                 r"  override/pun_overridden\.cpp:\d+: PunPlacement cast to PunDescriptor: flags "
                                 r"\(unsigned int\) at 0x10, 0x18 on the host, is flags on the console and nothing of "
                                 r"it on the host\n")
        self.assertRegex(report, r"such reads \[rewrite.layout\] data types as the type they read, or as one with the "
                                 r"same scalar at the same bytes on both: 1\n"
                                 r"  src/main/punned\.cpp:\d+: PunScene\.center \(float\) through model, at 0x14 on "
                                 r"the console and 0x28 on the host, is PunChunk\.r at 0x1c on the host: "
                                 + re.escape(PUNNED_DATA) + "\n")
        self.assertRegex(report, r"steps past a record by the console's size of it, which the pass names by sizeof: 2\n"
                                 r"  src/main/punned_window\.cpp:\d+: 8 to sizeof\(PunRow\): PunRow\n"
                                 r"  src/main/punned_window\.cpp:\d+: 8 / 4 to \(sizeof\(PunRow\) / 4\): PunRow\n")
        # The data list says the chunk's model is a scene: its radius read as the scene's member at its bytes on the
        # console. The rest reviewed, each passes; and a change to the lists alone parses nothing again.
        reviews = ", ".join(f'"src/main/punned.cpp {function} {what}"' for function, what, _ in PUNNED_FAULTS
                            if function != "pun_chunk_radius")
        ws.edit("port.toml", '"src/main/punned.cpp pun_gone PunPlacement as PunDescriptor"', reviews)
        ws.edit("port.toml", PUNNED_DATA_GONE, PUNNED_TYPED)
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", "--faults", commands)
        self.assertRegex(result.stdout, r"parsed 0 of \d+ units")
        self.assertIn("sl_port: rewrite layout: 19 edits in 3 files, 0 sites left", result.stdout)
        self.assertIn("sl_port: rewrite --faults passed", result.stdout)
        # --faults writes nothing; the build's rewrite writes the typed read.
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "layout", commands)
        self.assertIn("sl_port: rewrite layout: 19 edits in 3 files, 0 sites left; parsed 0 of", result.stdout)
        punned = read(os.path.join(out, "tree", "src/main/punned.cpp")).decode()
        self.assertIn("    return ((PunScene *)(node->chunk))->center[0];\n", punned)
        report = read(os.path.join(out, "rewrite", "layout.txt")).decode()
        self.assertRegex(report, r"members read through another view of their object, which \[rewrite.layout\] data "
                                 r"types as the data's type: read as it: 1\n"
                                 r"  src/main/punned\.cpp:\d+: node->chunk->r to \(\(PunScene \*\)\(node->chunk\)\)"
                                 r"->center\[0\]: " + re.escape(PUNNED_TYPED) + "\n")
        self.assertIn("such reads [rewrite.layout] punned names, which a review found safe: 4\n", report)
        # Built by the host's compiler, the retyped objects read as the console reads them, the walk steps past each
        # row, and the radius is the scene's member the console reads.
        cc, cxx = host_compiler(False), host_compiler(True)
        if not cc or not cxx or sys.platform == "win32":
            return
        main = os.path.join(ws.root, "main.c")
        write(main, PUNNED_MAIN)
        subprocess.run([cc, "-c", main, "-o", main + ".o"], check=True)
        # The decompilation's own text, built as it is, reads the placement's flags as the rows.
        for tree, printed in ((True, "punned 1\n"), (False, "punned 0\n")):
            objects = []
            for entry in entries:
                source = entry["file"]
                if not source.endswith(("/src/main/punned.cpp", "/src/main/punned_window.cpp")):
                    continue
                if not tree:
                    source = os.path.join(ws.decomp, "src", "main", os.path.basename(source))
                # The decompilation's text reads its own headers, not the tree's that declare what it retypes.
                arguments = [source if a == entry["file"] else a for a in entry["arguments"][1:]
                             if tree or not a.startswith("-I" + os.path.join(out, "tree"))]
                arguments[arguments.index("-o") + 1] = source + ".o"
                result = subprocess.run([cxx, "-Werror", "-Wno-invalid-offsetof", *arguments], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, f"{source}:\n{result.stderr}")
                objects.append(source + ".o")
            program = os.path.join(ws.root, "punned_run")
            result = subprocess.run([cxx, "-o", program, main + ".o", *objects], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(subprocess.run([program], capture_output=True, text=True).stdout, printed)

    def test_entry_has_three_parts(self):
        ws = fixture_workspace(self, PUNNED, PUNNED_SPLITS, "\n[rewrite.layout]\n", PUNNED_SYMBOLS)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out, "--rewrite", "layout")
        commands, _ = compile_commands(ws, out)
        table = read(ws.path("port.toml"))
        write(ws.path("port.toml"), table + b'punned = ["src/main/punned.cpp pun_open"]\n')
        ws.fails(self, "rewrite.layout.punned entry 'src/main/punned.cpp pun_open' is not '<file> <function> "
                       "<what>'", "rewrite", "--out", out, "--pass", "layout", commands)
        # A data entry names the type after its read, as one name.
        write(ws.path("port.toml"), table + b'data = ["src/main/punned.cpp pun_chunk_radius PunChunk.r through chunk"]\n')
        ws.fails(self, "rewrite.layout.data entry 'src/main/punned.cpp pun_chunk_radius PunChunk.r through chunk' is "
                       "not '<file> <function> <what> as <type>'", "rewrite", "--out", out, "--pass", "layout", commands)


def ppc_object(path, functions=None):
    """A big-endian 32-bit PowerPC ELF object, as a decompilation's split writes the console's: functions,
    {symbol: [each symbol it calls, a call each, or FCTIWZ, a fctiwz instruction]}, in .text, each call an
    R_PPC_REL24 relocation. None, an object with no sections."""
    sections = []  # (name, type, link, info, entsize, data)
    if functions is not None:
        strings = bytearray(b"\0")

        def name(text):
            strings.extend(text.encode() + b"\0")
            return len(strings) - len(text) - 1

        text = bytearray()
        symbols = [bytes(16)]
        externs = {}
        calls = []
        for symbol, called in functions.items():
            start = len(text)
            for target in called:
                if target == FCTIWZ:
                    text += b"\xfc\x00\x00\x1e"  # fctiwz f0, f0
                    continue
                calls.append((len(text), target))
                text += b"\x48\x00\x00\x01"  # bl, its target the relocation's
            text += b"\x4e\x80\x00\x20"  # blr
            # A global function of .text, section 1.
            symbols.append(struct.pack(">IIIBBH", name(symbol), start, len(text) - start, 0x12, 0, 1))
        for _, target in calls:
            if target not in externs and target not in functions:
                externs[target] = len(symbols)
                symbols.append(struct.pack(">IIIBBH", name(target), 0, 0, 0x10, 0, 0))
        index = {symbol: 1 + position for position, symbol in enumerate(functions)} | externs
        relocations = b"".join(struct.pack(">IIi", at, index[target] << 8 | 10, 0) for at, target in calls)
        sections = [(".text", 1, 0, 0, 0, bytes(text)), (".symtab", 2, 3, 1, 16, b"".join(symbols)),
                    (".strtab", 3, 0, 0, 0, bytes(strings)), (".rela.text", 4, 2, 1, 12, relocations)]
    names = bytearray(b"\0")
    headers = [bytes(40)]
    body = bytearray()
    for section, kind, link, info, entsize, data in sections + [(".shstrtab", 3, 0, 0, 0, None)]:
        at = len(names)
        names += section.encode() + b"\0"
        data = bytes(names) if data is None else data
        headers.append(struct.pack(">10I", at, kind, 0, 0, 52 + len(body), len(data), link, info, 4, entsize))
        body += data
    if functions is None:
        headers, body = [], b""
    shoff = (52 + len(body) + 3) & ~3 if headers else 0
    header = (b"\x7fELF\x01\x02\x01" + bytes(9) +
              struct.pack(">HHIIIIIHHHHHH", 1, 20, 1, 0, 0, shoff, 0, 52, 0, 0, 40, len(headers),
                          len(headers) - 1 if headers else 0))
    write(path, header + bytes(body) + bytes(shoff - 52 - len(body) if headers else 0) + b"".join(headers))


# The convert pass's fixture: a C++ unit, a C unit, the header both read and an override; the console's objects of the
# two units, by the calls of each function; and the program that runs them, with the console's conversion.
CONVERT = os.path.join(FIXTURE, "convert")
CONVERT_SPLITS = ("\nmain/convert.cpp:\n\t.text       start:0x80003F00 end:0x80003F80\n"
                  "\nmain/convert_c.c:\n\t.text       start:0x80003F80 end:0x80004000\n")
CONVERT_SYMBOLS = "cvt_overridden__Ff = .text:0x80003F60; // type:function size:0x20 scope:global\n"
CVT = "__cvt_fp2unsigned"
FCTIWZ = "fctiwz"
CONVERT_CONSOLE = {
    "main/convert.o": {"cvt_return__Ff": [CVT], "cvt_casts__Fd": [CVT] * 3, "cvt_constant__Fv": [],
                       "cvt_macro__Ff": [CVT], "cvt_compound__FUlfPUl": [CVT] * 3, "add__9CvtHolderFf": [CVT],
                       "scaled__9CvtHolderCFf": [CVT], "cvt_by_name__Fd": [CVT], "cvt_inlined__Ff": [CVT] * 2,
                       "cvt_reviewed__Ff": [CVT] * 2, "cvt_overridden__Ff": [CVT], "cvt_gone__Ff": [CVT],
                       "cvt_signed__FfPl": [FCTIWZ] * 7, "cvt_abs__Ff": [FCTIWZ] * 3,
                       "cvt_braced__FfP8CvtColor": [FCTIWZ] * 3 + [CVT], "cvt_floor_reviewed__Ff": [FCTIWZ] * 2},
    "main/convert_c.o": {"cvt_c_return": [CVT], "cvt_c_long": [CVT], "cvt_c_signed": [FCTIWZ] * 2,
                         "cvt_c_compound": [CVT]}}
CONVERT_TABLE = ('\n[rewrite.convert]\nreviewed = ["src/main/convert.cpp cvt_reviewed__Ff 2", '
                 '"src/main/convert.cpp cvt_return__Ff 3"]\n'
                 'fctiwz_reviewed = ["src/main/convert.cpp cvt_floor_reviewed__Ff 2"]\n')
CONVERT_MAIN = """#include <stdio.h>

#include "game/convert.h"

struct CvtHolder {
    f32 scale;
    u32 total;
    u32 scaled(f32 value) const;
    void add(f32 value);
};

struct CvtColor {
    u8 r, g;
    s16 level;
    f32 scale;
    u32 count;
};

u32 cvt_return(f32 value);
u32 cvt_casts(f64 value);
u32 cvt_compound(u32 start, f32 value, u32 *out);
u32 cvt_by_name(f64 value);
u32 cvt_inlined(f32 value);
u32 cvt_reviewed(f32 value);
u32 cvt_overridden(f32 value);
void cvt_signed(f32 value, s32 *out);
s32 cvt_abs(f32 value);
void cvt_braced(f32 value, CvtColor *out);
s32 cvt_floor_reviewed(f32 value);
extern "C" u32 cvt_c_return(f32 value);
extern "C" unsigned long cvt_c_long(f64 value);
extern "C" int cvt_c_signed(f32 value);
extern "C" u32 cvt_c_compound(u32 n, f32 value);

// The console's runtime conversion: 0 below 0, all ones from 2^32 up and for a NaN.
extern "C" u32 __cvt_fp2unsigned(f64 value)
{
    if (value != value || value >= 4294967296.0) {
        return 0xFFFFFFFFu;
    }
    return value < 1.0 ? 0 : (u32)value;
}

int main()
{
    u32 out = 5;
    CvtHolder holder = {2.0f, 7};
    holder.add(-1.0f);
    // fctiwz saturates at 2^31, where x86-64 gives 0x80000000; a narrow integer keeps the low bits.
    s32 signs[7];
    cvt_signed(3e9f, signs);
    CvtColor color;
    cvt_braced(3e9f, &color);
    int fctiwz = signs[0] == -1 && signs[1] == 255 && signs[2] == -1 && signs[3] == 2147483647 &&
                 signs[4] == 2147483647 && signs[5] == 1 && signs[6] == 1500000000 && cvt_abs(3e9f) == 2147483647 &&
                 color.r == 255 && color.g == 255 && color.level == -1 && color.count == 3000000000u &&
                 cvt_floor_reviewed(3e9f) == 2147483647 && cvt_c_signed(3e9f) == 2147418112;
    int ok = cvt_return(-1.5f) == 0 && cvt_return(5e9f) == 0xFFFFFFFFu && cvt_casts(-1.0) == 0 &&
             cvt_compound(10, -20.0f, &out) == 10 && holder.total == 0 && holder.scaled(-3.0f) == 0 &&
             cvt_by_name(-2.0) == 0 && cvt_inlined(-1.0f) == 0 && cvt_reviewed(-1.0f) == 0 &&
             cvt_overridden(-1.0f) == 0 && cvt_c_return(-1.5f) == 0 && cvt_c_long(6e9) == 0xFFFFFFFFu &&
             cvt_c_compound(100, -2.0f) == 0 && fctiwz;
    // The override's own: 3e9 and, with it added, all ones, by the console's runtime, and fctiwz's low 16 bits, -1.
    ok = ok && cvt_overridden(3e9f) == 3000000000u + 0xFFFFFFFFu;
    printf("convert %d\\n", ok);
    return 0;
}
"""


class Convert(unittest.TestCase):
    """The convert rewrite pass: each conversion of a float to an unsigned 32-bit integer wrapped in the console's
    runtime conversion, and each to a signed or narrow integer in fctiwz's, each function's counts proven by the
    console's calls and fctiwz instructions in its unit's object."""

    def prepared(self, table=CONVERT_TABLE):
        ws = fixture_workspace(self, CONVERT, CONVERT_SPLITS, table, CONVERT_SYMBOLS)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out, "--rewrite", "convert")
        # The console's objects, which the decompilation's configure splits: those of the fixture's other units hold
        # no function.
        for unit in json.loads(read(os.path.join(ws.decomp, "objdiff.json")))["units"]:
            target = unit["target_path"]
            ppc_object(os.path.join(ws.decomp, target), CONVERT_CONSOLE.get(target.split("/obj/", 1)[1]))
        # A port's C++ narrows in braces, as the console's compiler allowed.
        commands, entries = compile_commands(ws, out, [f"-I{os.path.join(SONARLIB, 'src', 'base', 'include')}"],
                                             ["-Wno-narrowing"])
        return ws, out, commands, entries

    def test_edits_compile_and_run(self):
        ws, out, commands, entries = self.prepared()
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "convert", commands)
        # The fixture's three files and its override, and the shared fixture's Actor::scale(float), its object
        # holding no function.
        self.assertRegex(result.stdout, r"sl_port: rewrite convert: \d+ edits in 5 files, 2 sites left")
        self.assertIn("sl_port: rewrite: 2 faults, which --faults fails on, listed in ", result.stdout)
        unit = read(os.path.join(out, "tree", "src/main/convert.cpp")).decode()
        # Every unit holding a wrapped conversion, or reading a header that does, declares the conversions first.
        heads = (r"^// sonar-rewrite [0-9a-f]+\n#include <sonar/legacy/runtime\.h>\n#include <sonar/legacy/fp\.h>\n"
                 r"#line 1 ")
        self.assertRegex(unit, heads)
        for text in ("    return __cvt_fp2unsigned(value);\n",
                     "    return (u32)__cvt_fp2unsigned(value) + static_cast<u32>(__cvt_fp2unsigned(value * 2.0)) + "
                     "u32(__cvt_fp2unsigned(value * 3.0));\n",
                     "    return (u32)2.5f + (u32)(1.5 * 2);\n", "    return CVT_MACRO(value);\n",
                     "    n = __cvt_fp2unsigned(n + (value));\n", "    n = __cvt_fp2unsigned(n - (value * 0.5f));\n",
                     "    *out += value;\n", "    total = __cvt_fp2unsigned(total * (value));\n",
                     "    return __cvt_fp2unsigned(value * scale);\n",
                     "    return cvt_clip(__cvt_fp2unsigned(value * 2.0f));\n",
                     "    s16 half = sl_fp_fctiwz_i32(value * 2.0f);\n",
                     "    half = sl_fp_fctiwz_i32(half + (value));\n",
                     "    out[1] = (u8)sl_fp_fctiwz_i32(value);\n",
                     "    out[2] = static_cast<s8>(sl_fp_fctiwz_i32(value));\n",
                     "    long wide = sl_fp_fctiwz_i32(value);\n", "    out[3] = (s32)wide;\n",
                     "    out[4] = (s32)sl_fp_fctiwz_i32(value);\n", "    bool set = value;\n",
                     "    out[6] = sl_fp_fctiwz_i32(value * 0.5f);\n", "    return (s32)sl_fp_fctiwz_i32(value);\n",
                     # The macro's argument is edited once for its three conversions, which prove cvt_abs.
                     "    return CVT_ABS((s32)sl_fp_fctiwz_i32(value));\n",
                     "    const CvtColor color = {sl_fp_fctiwz_i32(value * 255.0f), sl_fp_fctiwz_i32(value), "
                     "(s16)sl_fp_fctiwz_i32(value), value, __cvt_fp2unsigned(value)};\n"):
            self.assertIn(text, unit)
        c_unit = read(os.path.join(out, "tree", "src/main/convert_c.c")).decode()
        self.assertRegex(c_unit, heads)
        for text in ("    return __cvt_fp2unsigned(value);\n", "    unsigned long n = __cvt_fp2unsigned(value);\n",
                     "    u16 narrow = sl_fp_fctiwz_i32(value);\n",
                     "    return (int)sl_fp_fctiwz_i32(value) - narrow;\n",
                     "    n = __cvt_fp2unsigned(n / (value));\n"):
            self.assertIn(text, c_unit)
        # Each file holding conversions reads the headers of their kinds alone: the header converts only to unsigned,
        # and actor.cpp only by fctiwz, so it never reads the runtime's declarations.
        header = read(os.path.join(out, "tree", "include/game/convert.h")).decode()
        self.assertTrue(header.startswith("#include <sonar/legacy/runtime.h>\n#line 1 "), header[:200])
        actor = read(os.path.join(out, "tree", "src/main/actor.cpp")).decode()
        self.assertRegex(actor, r"^// sonar-rewrite [0-9a-f]+\n#include <sonar/legacy/fp\.h>\n#line 1 ")
        self.assertIn("    return __cvt_fp2unsigned(value);\n", header)
        # An override's conversions are wrapped in a copy of it the tree holds, under a #line that names the override,
        # which the unit's file includes in the override's place; the override stays as its author wrote it.
        override = ws.path("override/cvt_overridden.cpp")
        copy = os.path.join(out, "tree", ".port", "override", "cvt_overridden.cpp")
        self.assertEqual(read(override), read(os.path.join(CONVERT, "override", "cvt_overridden.cpp")))
        self.assertIn(f'\n#include "{copy}"\n#line ', unit)
        self.assertNotIn(f'#include "{override}"', unit)
        copied = read(copy).decode()
        self.assertTrue(copied.startswith(f'#line 1 "{override}"\n// sonar-override: '), copied[:200])
        for text in ("    s16 narrow = sl_fp_fctiwz_i32(value);\n", "    u32 n = __cvt_fp2unsigned(value);\n",
                     "    n = __cvt_fp2unsigned(n + (value));\n",
                     "    return __cvt_fp2unsigned(value) + n + (u32)(narrow + 1);\n"):
            self.assertIn(text, copied)
        self.assertEqual(copied.count("\n"), read(override).count(b"\n") + 1)
        report = read(os.path.join(out, "rewrite", "convert.txt")).decode()
        for line in ("  __cvt_fp2unsigned: compound assignments written out: 5\n",
                     "  __cvt_fp2unsigned: conversions called by name: 2\n",
                     "  __cvt_fp2unsigned: conversions wrapped: 18\n", "  __cvt_fp2unsigned: functions proven: 12\n",
                     "  fctiwz: compound assignments written out: 1\n", "  fctiwz: conversions wrapped: 16\n",
                     "  fctiwz: functions proven: 4\n"):
            self.assertIn(line, report)
        self.assertRegex(report, r"conversions left as they are: 2\n  src/main/convert\.cpp:\d+: __cvt_fp2unsigned: in "
                                 r"a macro\n  src/main/convert\.cpp:\d+: __cvt_fp2unsigned: in a compound assignment\n")
        self.assertRegex(report, r"src/main/convert\.cpp:\d+: cvt_reviewed__Ff: __cvt_fp2unsigned: the console's 2, 1 "
                                 r"wrapped, 0 called by name: src/main/convert\.cpp cvt_reviewed__Ff 2\n")
        self.assertRegex(report, r"src/main/convert\.cpp:\d+: cvt_floor_reviewed__Ff: fctiwz: the console's 2, 1 "
                                 r"wrapped, 0 called by name: src/main/convert\.cpp cvt_floor_reviewed__Ff 2\n")
        self.assertIn("[rewrite.convert] reviewed and fctiwz_reviewed entries that match no function whose count "
                      "differs, by its name and the console's count: 1\n"
                      "  port.toml: reviewed: src/main/convert.cpp cvt_return__Ff 3\n", report)
        self.assertRegex(report, r"functions of the console that convert and match no definition: 1\n"
                                 r"  src/main/convert\.cpp:\d+: cvt_gone__Ff: __cvt_fp2unsigned: the console's 1; no "
                                 r"definition\n")
        self.assertRegex(report, r"functions the port overrides, by the console's count and the override's: 2\n"
                                 r"  override/cvt_overridden\.cpp:\d+: cvt_overridden__Ff: __cvt_fp2unsigned: the "
                                 r"console's 1, 2 wrapped, 1 called by name\n"
                                 r"  override/cvt_overridden\.cpp:\d+: cvt_overridden__Ff: fctiwz: the console's 0, 1 "
                                 r"wrapped, 0 called by name\n")
        self.assertRegex(report, r"functions with conversions found that no function of the console matches, nor "
                                 r"holds inlined: 2\n  src/main/actor\.cpp:\d+: Actor::scale: fctiwz: 1 wrapped, 0 "
                                 r"called by name\n  src/main/convert\.cpp:\d+: cvt_absent: __cvt_fp2unsigned: 1 "
                                 r"wrapped, 0 called by name\n")
        # --faults fails on the function no definition matches and the stale entry.
        result = ws.fails(self, "rewrite --faults failed: 2 faults", "rewrite", "--out", out, "--pass", "convert",
                          "--faults", commands)
        self.assertRegex(result.stdout, r"src/main/convert\.cpp:\d+: convert: functions of the console that convert "
                                        r"and match no definition: cvt_gone__Ff: __cvt_fp2unsigned")
        # A new object of the console's proves again without a parse: once it holds no cvt_gone, an entry that names
        # cvt_return's one call is stale still, as cvt_return's count is proven and needs no review.
        functions = dict(CONVERT_CONSOLE["main/convert.o"])
        del functions["cvt_gone__Ff"]
        ppc_object(os.path.join(ws.decomp, "build/GFXE01/obj/main/convert.o"), functions)
        ws.edit("port.toml", '"src/main/convert.cpp cvt_return__Ff 3"', '"src/main/convert.cpp cvt_return__Ff 1"')
        result = ws.fails(self, "rewrite --faults failed: 1 fault", "rewrite", "--out", out, "--pass", "convert",
                          "--faults", commands)
        self.assertRegex(result.stdout, r"parsed 0 of \d+ units")
        ws.edit("port.toml", ', "src/main/convert.cpp cvt_return__Ff 1"', "")
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "convert", "--faults", commands)
        self.assertIn("sl_port: rewrite --faults passed", result.stdout)
        # The tree holds nothing the pass would edit, the override's copy with it, until a conversion is left in one.
        result = ws.ok(self, "rewrite", "--out", out, "--pass", "convert", "--check", commands)
        self.assertIn("sl_port: rewrite --check passed", result.stdout)
        write(copy, copied.replace("u32 n = __cvt_fp2unsigned(value);", "u32 n = value;"))
        result = ws.sl("rewrite", "--out", out, "--pass", "convert", "--check", commands)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertRegex(result.stdout, r"tree/\.port/override/cvt_overridden\.cpp:8: convert would edit: ")
        write(copy, copied)
        # Built by the host's compiler and run with the console's conversion, each gives the console's value.
        cc, cxx = host_compiler(False), host_compiler(True)
        if not cc or not cxx or sys.platform == "win32":
            return
        objects = []
        for entry in entries:
            source = entry["file"]
            if not source.endswith(("/src/main/convert.cpp", "/src/main/convert_c.c")):
                continue
            command = [cxx if source.endswith(".cpp") else cc, "-Werror"]
            result = subprocess.run([*command, *entry["arguments"][1:]], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, f"{source}:\n{result.stderr}")
            objects.append(source + ".o")
        self.assertEqual(len(objects), 2)
        main = os.path.join(ws.root, "main.cpp")
        write(main, CONVERT_MAIN)
        program = os.path.join(ws.root, "convert_run")
        result = subprocess.run([cxx, f"-I{os.path.join(ws.decomp, 'include')}",
                                 f"-I{os.path.join(SONARLIB, 'src', 'base', 'include')}", "-o", program, main,
                                 *objects],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(subprocess.run([program], capture_output=True, text=True).stdout, "convert 1\n")

    def test_unproven_without_review(self):
        ws, out, commands, _ = self.prepared("\n[rewrite.convert]\n")
        result = ws.fails(self, "rewrite --faults failed: 3 faults", "rewrite", "--out", out, "--pass", "convert",
                          "--faults", commands)
        self.assertRegex(result.stdout, r"src/main/convert\.cpp:\d+: convert: functions whose conversions found are "
                                        r"not the console's: cvt_reviewed__Ff: __cvt_fp2unsigned: the console's 2, 1 "
                                        r"wrapped, 0 called by name\n")
        self.assertRegex(result.stdout, r"src/main/convert\.cpp:\d+: convert: functions whose conversions found are "
                                        r"not the console's: cvt_floor_reviewed__Ff: fctiwz: the console's 2, 1 "
                                        r"wrapped, 0 called by name\n")

    def test_fctiwz_left_out(self):
        # An empty fctiwz_function leaves the conversions to signed and narrow integers as they are, unproven.
        ws, out, commands, _ = self.prepared('\n[rewrite.convert]\nfctiwz_function = ""\n')
        ws.ok(self, "rewrite", "--out", out, "--pass", "convert", commands)
        result = ws.fails(self, "rewrite --faults failed: 2 faults", "rewrite", "--out", out, "--pass", "convert",
                          "--faults", commands)
        self.assertNotIn("fctiwz", result.stdout)
        c_unit = read(os.path.join(out, "tree", "src/main/convert_c.c")).decode()
        self.assertRegex(c_unit, r"^// sonar-rewrite [0-9a-f]+\n#include <sonar/legacy/runtime\.h>\n#line 1 ")
        self.assertIn("    u16 narrow = value;\n", c_unit)
        self.assertIn("    return (int)value - narrow;\n", c_unit)

    def test_override_edits_case_folding(self):
        # Override edits, their .port copies, and propagated includes match when os.path.normcase folds path case.
        ws, out, commands, _ = self.prepared()
        os.rename(ws.path("override/cvt_overridden.cpp"), ws.path("override/CvtOverridden.cpp"))
        ws.ok(self, "lock", "--repin")
        ws.ok(self, "configure", "--out", out, "--rewrite", "convert")
        commands, _ = compile_commands(ws, out, [f"-I{os.path.join(SONARLIB, 'src', 'base', 'include')}"],
                                       ["-Wno-narrowing"])
        normcase = os.path.normcase
        with mock.patch("os.path.normcase", side_effect=lambda p: normcase(p).lower()):
            rewrite.run(Port(ws.port), out, ["convert"], commands, jobs=1)
            check = rewrite.run(Port(ws.port), out, ["convert"], commands, jobs=1, check=True)
        self.assertEqual(check.results["convert"].edits, {})
        copy = os.path.join(out, "tree", ".port", "override", "CvtOverridden.cpp")
        self.assertTrue(os.path.exists(copy))
        unit = read(os.path.join(out, "tree", "src/main/convert.cpp")).decode()
        self.assertIn(f'\n#include "{copy.replace(os.sep, "/")}"\n#line ', unit)
        self.assertRegex(unit, r"^// sonar-rewrite [0-9a-f]+\n#include <sonar/legacy/runtime\.h>\n"
                               r"#include <sonar/legacy/fp\.h>\n#line 1 ")
        self.assertIn("    s16 narrow = sl_fp_fctiwz_i32(value);\n", read(copy).decode())

    def test_missing_object_and_bad_entry(self):
        ws, out, commands, _ = self.prepared("\n[rewrite.convert]\n")
        os.remove(os.path.join(ws.decomp, "build/GFXE01/obj/main/convert_c.o"))
        ws.fails(self, "the console's objects of 1 units are missing, build/GFXE01/obj/main/convert_c.o first",
                 "rewrite", "--out", out, "--pass", "convert", commands)
        write(ws.path("port.toml"), read(ws.path("port.toml")) + b'reviewed = ["src/main/convert.cpp cvt_return__Ff"]\n')
        ws.fails(self, "rewrite.convert.reviewed entry 'src/main/convert.cpp cvt_return__Ff' is not '<file> <function> "
                       "<calls>'", "rewrite", "--out", out, "--pass", "convert", commands)
        ws.edit("port.toml", 'reviewed = ["src/main/convert.cpp cvt_return__Ff"]', 'fctiwz_reviewed = ["a b c"]')
        ws.fails(self, "rewrite.convert.fctiwz_reviewed entry 'a b c' is not '<file> <function> <fctiwz>'", "rewrite",
                 "--out", out, "--pass", "convert", commands)


PUNS = os.path.join(FIXTURE, "puns")
PUNS_SPLITS = ("\nmain/puns.cpp:\n\t.text       start:0x80003700 end:0x80003800\n"
               "\nmain/puns_c.c:\n\t.text       start:0x80003800 end:0x80003900\n")
PUNS_SYMBOLS = ("pun_union__FUc = .text:0x80003720; // type:function size:0x20 scope:global\n"
                "pun_overridden__FUi = .text:0x80003740; // type:function size:0x20 scope:global\n"
                "pun_static = .text:0x80003800; // type:function size:0x20 scope:local\n"
                "pun_c_union = .text:0x80003820; // type:function size:0x20 scope:global\n")
PUNS_TABLE = ('\n[puns]\ncopies = ["pun_copy4"]\nhost_order = ["PunHostColor", "PunRgba"]\n'
              '\n[puns.macros]\nPUN_HI = "the fixture\'s: its word order is the host\'s"\n')
# Each pun of the fixture: its pattern, function, types, ordinal, place and unit with its address.
PUNS_CPP, PUNS_C = "decomp/src/main/puns.cpp", "decomp/src/main/puns_c.c"
PUNS_FOUND = (
    ("cast", "pun_cast(u8 *)", "u32 from u8", 1, f"{PUNS_CPP}:10", "fixture/main/puns no symbol"),
    ("cast", "pun_header(u8 *, u32 *)", "PunHeader from u8", 1, f"{PUNS_CPP}:16", "fixture/main/puns no symbol"),
    ("cast", "pun_header(u8 *, u32 *)", "u8 from u32", 1, f"{PUNS_CPP}:17", "fixture/main/puns no symbol"),
    ("cast", "pun_static(u32 *) [src/main/puns_c.c]", "u8 from u32", 1, f"{PUNS_C}:6",
     "fixture/main/puns_c fixture .text:0x80003800"),
    ("cast", "pun_overridden(u32)", "u16 from u32", 1, "override/pun_overridden.cpp:8",
     "fixture/main/puns fixture .text:0x80003740"),
    ("index", "pun_index(u32 *, u32)", "u8 from u32", 1, f"{PUNS_CPP}:24", "fixture/main/puns no symbol"),
    ("index", "pun_index(u32 *, u32)", "u8 from u32", 2, f"{PUNS_CPP}:25", "fixture/main/puns no symbol"),
    ("index", "pun_index(u32 *, u32)", "u8 from u32", 3, f"{PUNS_CPP}:26", "fixture/main/puns no symbol"),
    ("index", "pun_twice(u32 *)", "u8 from u32", 1, f"{PUNS_CPP}:73", "fixture/main/puns no symbol"),
    ("index", "pun_twice(u32 *)", "u8 from u32", 2, f"{PUNS_CPP}:73", "fixture/main/puns no symbol"),
    ("copy", "pun_copy(u8 *)", "u32 from u8 by memcpy", 1, f"{PUNS_CPP}:34", "fixture/main/puns no symbol"),
    ("copy", "pun_copy(u8 *)", "u32 from u8[4] by pun_copy4", 1, f"{PUNS_CPP}:35", "fixture/main/puns no symbol"),
    ("union", "pun_union(u8)", "PunColor.word u32 against c", 1, f"{PUNS_CPP}:43",
     "fixture/main/puns fixture .text:0x80003720"),
    ("union", "pun_union(u8)", "PunColor.c[3] u8 against word", 1, f"{PUNS_CPP}:44",
     "fixture/main/puns fixture .text:0x80003720"),
    ("union", "pun_union(u8)", "PunColor.word u32 against c", 2, f"{PUNS_CPP}:45",
     "fixture/main/puns fixture .text:0x80003720"),
    ("union", "pun_c_union()", "PunColor.word (initializer) u32 against c", 1, f"{PUNS_C}:12",
     "fixture/main/puns_c fixture .text:0x80003820"),
    ("union", "pun_c_union()", "PunColor.c[0] u8 against word", 1, f"{PUNS_C}:13",
     "fixture/main/puns_c fixture .text:0x80003820"),
    ("union", "pun_c_union()", "PunColor.word u32 against c", 1, f"{PUNS_C}:13",
     "fixture/main/puns_c fixture .text:0x80003820"),
    # A parameter followed into its function: a callee that reads its bytes at another width, at each call, and one
    # called with a pointer that shows no object, at its own cast.
    ("cast", "pun_word_any(u8 *) [src/main/puns.cpp]", "u32 from u8", 1, f"{PUNS_CPP}:89",
     "fixture/main/puns no symbol"),
    ("index", "pun_callers(u32, u8 *, f32)", "u8 from u32 through pun_byte_of", 1, f"{PUNS_CPP}:122",
     "fixture/main/puns no symbol"),
    ("cast", "pun_callers(u32, u8 *, f32)", "u32 from u16[4] through pun_forward", 1, f"{PUNS_CPP}:123",
     "fixture/main/puns no symbol"),
    ("copy", "pun_callers(u32, u8 *, f32)", "u32 from u16[4] by memcpy through pun_read_word", 1, f"{PUNS_CPP}:126",
     "fixture/main/puns no symbol"),
    # A callee not defined, and one that stores what it is given: the argument's conversion.
    ("cast", "pun_callers(u32, u8 *, f32)", "u8 from u32", 1, f"{PUNS_CPP}:127", "fixture/main/puns no symbol"),
    ("cast", "pun_callers(u32, u8 *, f32)", "u8 from u32", 2, f"{PUNS_CPP}:128", "fixture/main/puns no symbol"),
    # A macro [puns] macros does not name; the one it names is none.
    ("cast", "pun_macros(double)", "u32 from double", 1, f"{PUNS_CPP}:153", "fixture/main/puns no symbol"),
    # A byte parameter's own subscript, named by the callee's spelling; a class read back as itself or its base is none.
    ("index", "pun_shapes(PunShape *, u32)", "u8 from u32 through pun_byte_at", 1, f"{PUNS_CPP}:186",
     "fixture/main/puns no symbol"),
    # A seam: the port's own unit.
    ("index", "pun_seam(u32 *)", "u8 from u32", 1, "seam/pun_seam.cpp:6", "port no symbol"),
)


def puns_entry(function, pattern, types, ordinal):
    """A safe list's entry, as TOML."""
    return (f"function = {json.dumps(function)}\npattern = \"{pattern}\"\ntypes = {json.dumps(types)}\n"
            f"ordinal = {json.dumps(ordinal)}\nreason = \"the fixture's\"\n")


def puns_entries(found):
    return [puns_entry(function, pattern, types, ordinal) for pattern, function, types, ordinal, _, _ in found]


class Puns(unittest.TestCase):
    """sl_port.py puns: each byte-order pun of the code the build compiles, by its pattern, against the safe list."""

    def prepared(self):
        ws = fixture_workspace(self, PUNS, PUNS_SPLITS, PUNS_TABLE, PUNS_SYMBOLS)
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out)
        commands, entries = compile_commands(ws, out)
        # The port's own units: a seam, which the check walks, and a test, which it does not.
        model = next(entry for entry in entries if entry["file"].endswith(".cpp"))
        for name in ("seam/pun_seam.cpp", "tests/pun_test.cpp"):
            source = ws.path(name)
            arguments = [source if arg == model["file"] else source + ".o" if arg == model["file"] + ".o" else arg
                         for arg in model["arguments"]]
            entries.append({"directory": ws.root, "file": source, "arguments": arguments})
        write(commands, json.dumps(entries, indent=2))
        return ws, out, commands

    def check(self, ws, out, commands, entries):
        safe = ws.path("tests/puns.toml")
        write(safe, "".join(f"[[safe]]\n{entry}\n" for entry in entries))
        return ("puns", "--safe", safe, "--out", out, commands)

    def test_patterns_found(self):
        ws, out, commands = self.prepared()
        result = ws.fails(self, f"puns failed: {len(PUNS_FOUND)} findings not in the safe list, 0 stale entries",
                          *self.check(ws, out, commands, []))
        for pattern, function, types, ordinal, where, unit in PUNS_FOUND:
            self.assertIn(f"{where}: {pattern} in {function} ({unit}): {types}, neither fixed nor in the safe list",
                          result.stdout)
        self.assertEqual(result.stdout.count("neither fixed nor in the safe list"), len(PUNS_FOUND))
        self.assertIn('the entry: [[safe]] function = "pun_twice(u32 *)", pattern = "index", types = "u8 from u32", '
                      'ordinal = 2, reason = "..."', result.stdout)
        report = read(os.path.join(out, "rewrite", "puns.txt")).decode()
        self.assertIn("decomp/src/main/puns.cpp:44", report)

    def test_host_order_not_found(self):
        ws, out, commands = self.prepared()
        result = ws.fails(self, "puns failed", *self.check(ws, out, commands, []))
        for name in ("pun_none", "PunFloat", "PunHostColor", "PunPixel", "PunRgba", "pun_copy4(void *"):
            self.assertNotIn(name, result.stdout)

    def test_host_order_member_in_non_uniform_union(self):
        # A host_order struct member inside a union that also has non-uniform byte/halfword members: accesses to its
        # fields keep the struct's whole-record span, so they align with a word of the same size while still
        # conflicting with non-host-order byte members.
        ws = fixture_workspace(self, PUNS, PUNS_SPLITS, PUNS_TABLE, PUNS_SYMBOLS)
        puns_h = read(os.path.join(ws.origin, "include/game/puns.h")).decode()
        puns_h = puns_h.replace(
            "#endif",
            "typedef union PunMixed {\n    u32 word;\n    u8 bytes[4];\n    PunRgba rgba;\n} PunMixed;\n\n"
            "typedef union PunMixedPun {\n    u32 word;\n    u8 bytes[4];\n    PunRgba rgba;\n} PunMixedPun;\n\n#endif",
        )
        puns_cpp = read(os.path.join(ws.origin, "src/main/puns.cpp")).decode() + (
            "\nu32 pun_mixed_ok(u32 word, u8 alpha)\n{\n"
            "    PunMixed m;\n    m.word = word;\n    m.rgba.a = alpha;\n    return m.word;\n}\n"
            "\nu8 pun_mixed_bad(u8 alpha)\n{\n"
            "    PunMixedPun m;\n    m.rgba.a = alpha;\n    return m.bytes[0];\n}\n"
        )
        ws.commit("mixed union", files={"include/game/puns.h": puns_h, "src/main/puns.cpp": puns_cpp})
        git(ws.decomp, "fetch", "-q", "origin")
        git(ws.decomp, "checkout", "-q", "origin/main")
        ws.ok(self, "lock", "--repin")
        out = os.path.join(ws.root, "out")
        ws.ok(self, "configure", "--out", out)
        commands, _ = compile_commands(ws, out)
        result = ws.fails(self, "puns failed", *self.check(ws, out, commands, []))
        self.assertNotIn("pun_mixed_ok", result.stdout)
        self.assertNotIn("PunMixed.", result.stdout)
        self.assertIn("union in pun_mixed_bad(u8)", result.stdout)
        self.assertIn("PunMixedPun.rgba.a u8 against bytes", result.stdout)
        self.assertIn("PunMixedPun.bytes[0] u8 against rgba", result.stdout)

    def test_parameters_followed(self):
        ws, out, commands = self.prepared()
        result = ws.fails(self, "puns failed", *self.check(ws, out, commands, []))
        # Callees whose calls all show the object they read back at its own type, or pass on to one; a write of 0 and
        # of 0xFFFFFFFF to a union; a macro [puns] macros names; and the port's tests.
        for name in ("pun_word_of", "pun_byte_of(", "pun_forward(", "pun_read_word(", "pun_keep(", "pun_copy4(void",
                     "PunMask", "pun_test", "pun_shape_tag", "pun_shape_word", "PunShape from", "PunBase from"):
            self.assertNotIn(name, result.stdout)
        self.assertNotIn(f"{PUNS_CPP}:124", result.stdout)
        self.assertNotIn(f"{PUNS_CPP}:125", result.stdout)
        report = read(os.path.join(out, "rewrite", "puns.txt")).decode()
        self.assertIn("exempt, by [puns] macros: PUN_HI 1\n", report)

    def test_units_named(self):
        ws, out, commands = self.prepared()
        write(ws.path("port.toml"), read(ws.path("port.toml")).decode().replace(
            '[puns.macros]', 'units = []\n\n[puns.macros]').encode())
        result = ws.fails(self, f"puns failed: {len(PUNS_FOUND) - 1} findings", *self.check(ws, out, commands, []))
        self.assertNotIn("pun_seam", result.stdout)
        write(ws.path("port.toml"), read(ws.path("port.toml")).decode().replace(
            'PUN_HI = "the fixture\'s: its word order is the host\'s"', 'PUN_HI = " "').encode())
        ws.fails(self, "port.toml: puns.macros must be a table of names, each with its reason",
                 *self.check(ws, out, commands, []))

    def test_override_walked(self):
        ws, out, commands = self.prepared()
        result = ws.fails(self, "puns failed", *self.check(ws, out, commands, []))
        self.assertIn("override/pun_overridden.cpp:8: cast in pun_overridden(u32) (fixture/main/puns fixture "
                      ".text:0x80003740): u16 from u32", result.stdout)
        self.assertNotIn("index in pun_overridden", result.stdout)
        self.assertNotIn("decomp/src/main/puns.cpp:67", result.stdout)

    def test_listed_passes(self):
        ws, out, commands = self.prepared()
        result = ws.ok(self, *self.check(ws, out, commands, puns_entries(PUNS_FOUND)))
        self.assertEqual(result.stdout, "sl_port: puns passed, 27 findings (cast 10, index 8, copy 3, union 6), each in "
                                        f"the safe list; parsed 6 of 6 units; the report: "
                                        f"{os.path.relpath(os.path.join(out, 'rewrite', 'puns.txt'))}\n")
        again = ws.ok(self, *self.check(ws, out, commands, puns_entries(PUNS_FOUND)))
        self.assertIn("parsed 0 of 6 units", again.stdout)

    def test_stale_fails(self):
        ws, out, commands = self.prepared()
        entries = puns_entries(PUNS_FOUND)
        entries.append(puns_entry("pun_cast(u8 *)", "cast", "u16 from u8", 1))
        entries[entries.index(puns_entry("pun_twice(u32 *)", "index", "u8 from u32", 2))] = puns_entry(
            "pun_twice(u32 *)", "index", "u8 from u32", [2, 3])
        result = ws.fails(self, "puns failed: 0 findings not in the safe list, 2 stale entries",
                          *self.check(ws, out, commands, entries))
        self.assertIn(": pun_cast(u8 *) cast u16 from u8 #1: no finding is this entry's; remove it", result.stdout)
        self.assertIn(": pun_twice(u32 *) index u8 from u32 #3: no finding is this entry's; remove it", result.stdout)

    def test_entries_checked(self):
        ws, out, commands = self.prepared()
        unreasoned = 'function = "pun_cast(u8 *)"\npattern = "cast"\ntypes = "u32 from u8"\n'
        ws.fails(self, "safe entry 1 (pun_cast(u8 *)): a reason is required",
                 *self.check(ws, out, commands, [unreasoned]))
        ws.fails(self, "safe entry 1 (f): pattern must be one of cast, index, copy, union",
                 *self.check(ws, out, commands, ['function = "f"\npattern = "swap"\ntypes = "t"\nreason = "r"\n']))
        ws.fails(self, "safe entry 1 has keys no entry takes: line",
                 *self.check(ws, out, commands, [puns_entry("f", "cast", "t", 1) + "line = 3\n"]))
        ws.fails(self, "f cast t #2 is listed twice",
                 *self.check(ws, out, commands, [puns_entry("f", "cast", "t", [1, 2]),
                                                 puns_entry("f", "cast", "t", 2)]))

    def test_external_member_typedef_resolved(self):
        # Member typedefs inside external/stdlib classes (such as libc++'s std::vector<T>::value_type returned by
        # data(), or libstdc++'s __alloc_traits::value_type from &v[0]) resolve to their canonical type so findings
        # key identically across standard libraries; top-level external typedefs (like uint8_t) and port-local
        # member typedefs keep their written names.
        ws, out, commands = self.prepared()
        ext_dir = os.path.join(ws.root, "ext_sys")
        write(os.path.join(ext_dir, "ext_vec.h"),
              "typedef unsigned char ext_u8;\n"
              "template <class T> struct ExtVec { using value_type = T; value_type *data(); };\n")
        seam_path = ws.path("seam/pun_seam.cpp")
        write(seam_path, read(seam_path).decode() + (
            '\n#include <ext_vec.h>\n'
            'extern "C" void *memcpy(void *, const void *, __SIZE_TYPE__);\n'
            'struct LocalVec { using value_type = u8; value_type *data(); };\n'
            'void pun_seam_typedefs(ExtVec<ext_u8> &ev, const ext_u8 *eb, LocalVec &lv)\n'
            '{\n'
            '    PunHeader hdr;\n'
            '    memcpy(&hdr, ev.data(), sizeof(hdr));\n'
            '    memcpy(&hdr, eb, sizeof(hdr));\n'
            '    memcpy(&hdr, lv.data(), sizeof(hdr));\n'
            '}\n'
        ))
        entries = json.loads(read(commands).decode())
        for entry in entries:
            if entry["file"] == seam_path:
                entry["arguments"] = entry["arguments"] + ["-isystem", ext_dir]
        write(commands, json.dumps(entries, indent=2))
        result = ws.fails(self, "puns failed", *self.check(ws, out, commands, puns_entries(PUNS_FOUND)))
        self.assertIn("copy in pun_seam_typedefs(ExtVec<ext_u8> &, ext_u8 *, LocalVec &) (port no symbol): "
                      "PunHeader from unsigned char by memcpy", result.stdout)
        self.assertIn("copy in pun_seam_typedefs(ExtVec<ext_u8> &, ext_u8 *, LocalVec &) (port no symbol): "
                      "PunHeader from ext_u8 by memcpy", result.stdout)
        self.assertIn("copy in pun_seam_typedefs(ExtVec<ext_u8> &, ext_u8 *, LocalVec &) (port no symbol): "
                      "PunHeader from value_type by memcpy", result.stdout)

    def test_skipped_without_commands(self):
        ws = workspace(self)
        missing = ws.path("build/compile_commands.json")
        write(ws.path("tests/puns.toml"), "")
        result = ws.ok(self, "puns", "--safe", ws.path("tests/puns.toml"), "--out", ws.path("build/sl_port"),
                       "--skip-missing", "mg_puns", missing)
        self.assertEqual(result.stdout, f"mg_puns: skipped, no {missing}\n")
        ws.fails(self, "compile_commands.json", "puns", "--safe", ws.path("tests/puns.toml"), "--out",
                 ws.path("build/sl_port"), missing)


def gcc_lto(cxx):
    """The host's C or C++ compiler when it is GCC 15 or later, whose LTO link writes SARIF; else None."""
    found = host_compiler(cxx)
    if not found:
        return None
    result = subprocess.run([found, "-dumpfullversion"], capture_output=True, text=True)
    banner = subprocess.run([found, "--version"], capture_output=True, text=True).stdout
    if result.returncode != 0 or "clang" in banner.lower() or "Free Software Foundation" not in banner:
        return None
    major = result.stdout.strip().split(".")[0]
    return found if major.isdigit() and int(major) >= 15 else None


# A SARIF file as GCC 16's LTO link writes it: -Wodr's notes as the warning's related locations, -Wlto-type-mismatch's
# as results of their own, and a warning of another kind, which the check leaves alone.
def sarif_location(path, line, text=None):
    found = {"physicalLocation": {"artifactLocation": {"uri": path}, "region": {"startLine": line}}}
    if text is not None:
        found["message"] = {"text": text}
    return found


def sarif(port, out):
    tree = os.path.join(out, "tree", "src", "main", "calc.c")
    actor = os.path.join(port, "decomp", "src", "main", "actor.cpp")
    obj = os.path.join(port, "decomp", "src", "r_obj", "r_obj.cpp")
    results = [
        {"ruleId": "-Wodr", "level": "warning", "message": {"text": "type \u2018struct Twin\u2019 violates the C++ One "
                                                                     "Definition Rule"},
         "locations": [sarif_location(actor, 3)],
         "relatedLocations": [sarif_location(obj, 5, "a different type is defined in another translation unit"),
                              sarif_location(actor, 3, "the first difference of corresponding definitions is field "
                                                       "\u2018a\u2019")]},
        {"ruleId": "note", "level": "note", "message": {"text": "type \u2018int\u2019 should match type \u2018long "
                                                                "int\u2019"},
         "locations": [sarif_location(actor, 3)]},
        {"ruleId": "-Wlto-type-mismatch", "level": "warning",
         "message": {"text": "type of \u2018calc_add\u2019 does not match original declaration"},
         "locations": [sarif_location(actor, 9)]},
        {"ruleId": "note", "level": "note", "message": {"text": "type mismatch in parameter 2"},
         "locations": [sarif_location(tree, 4)]},
        {"ruleId": "note", "level": "note", "message": {"text": "\u2018calc_add\u2019 was previously declared here"},
         "locations": [sarif_location(tree, 4)]},
        {"ruleId": "-Wunused-variable", "level": "warning", "message": {"text": "unused variable \u2018x\u2019"},
         "locations": [sarif_location(obj, 2)]},
        {"ruleId": "note", "level": "note", "message": {"text": "declared here"},
         "locations": [sarif_location(os.path.join(port, "override", "calc_value.c"), 2)]},
    ]
    return json.dumps({"version": "2.1.0", "runs": [{"tool": {"driver": {"name": "GNU GIMPLE"}},
                                                     "results": results}]})


TWIN = ('warning = "odr"\nname = "struct Twin"\n'
        'files = ["decomp/src/main/actor.cpp", "decomp/src/r_obj/r_obj.cpp"]\n')
CALC_ADD = ('warning = "lto-type-mismatch"\nname = "calc_add"\n'
            'files = ["decomp/src/main/calc.c", "decomp/src/main/actor.cpp"]\n')


class Declarations(unittest.TestCase):
    """sl_port.py declarations on the SARIF of GCC's LTO link: each warning keyed by its kind, name and files as the
    port names them, against the reviewed list."""

    def setUp(self):
        self.ws = workspace(self)
        self.out = self.ws.path("build/sl_port")
        self.sarif = self.ws.path("build/declarations.sarif")
        write(self.sarif, sarif(self.ws.port, self.out))
        self.reviewed = self.ws.path("tests/declarations.toml")

    def check(self, entries):
        write(self.reviewed, "".join(f"[[reviewed]]\n{entry}\n" for entry in entries))
        return ("declarations", "--reviewed", self.reviewed, "--out", self.out, self.sarif)

    def test_listed_passes(self):
        result = self.ws.ok(self, *self.check([TWIN + 'reason = "dead"\n',
                                               CALC_ADD + 'reason = "fixed"\nfixed_by = ["override/calc_value.c"]\n']))
        self.assertEqual(result.stdout, "sl_port: declarations passed, 2 warnings of GCC's LTO (lto-type-mismatch 1, "
                                        "odr 1), each in the reviewed list's 2 entries, 1 of them fixed by the port\n")

    def test_not_listed_fails(self):
        result = self.ws.fails(self, "1 warning of GCC's LTO not in", *self.check([TWIN + 'reason = "dead"\n']))
        self.assertIn("  decomp/src/main/actor.cpp:9: type of \u2018calc_add\u2019 does not match original "
                      "declaration [lto-type-mismatch]\n    decomp/src/main/calc.c:4: type mismatch in parameter 2\n",
                      result.stderr)
        self.assertIn('    the entry: warning = "lto-type-mismatch", name = "calc_add", files = '
                      '["decomp/src/main/actor.cpp", "decomp/src/main/calc.c"]', result.stderr)
        self.assertIn("and 0 entries stale", result.stderr)

    def test_stale_fails(self):
        other = TWIN.replace("r_obj/r_obj.cpp", "main/calc.c")
        result = self.ws.fails(self, "and 1 entry stale", *self.check([
            TWIN + 'reason = "dead"\n', CALC_ADD + 'reason = "fixed"\n', other + 'reason = "moved"\n']))
        self.assertIn("  stale: odr struct Twin in decomp/src/main/actor.cpp, decomp/src/main/calc.c, which no warning "
                      "matches", result.stderr)

    def test_entries_checked(self):
        self.ws.fails(self, "reviewed entry 1 (struct Twin): a reason is required", *self.check([TWIN]))
        self.ws.fails(self, "fixed_by names override/none.c, which the port does not have",
                      *self.check([TWIN + 'reason = "r"\nfixed_by = ["override/none.c"]\n']))
        self.ws.fails(self, "warning must be one of lto-type-mismatch, odr",
                      *self.check([TWIN.replace('"odr"', '"lto"') + 'reason = "r"\n']))
        self.ws.fails(self, "has keys no entry takes: line", *self.check([TWIN + 'reason = "r"\nline = 3\n']))
        self.ws.fails(self, "is listed twice", *self.check([TWIN + 'reason = "r"\n', TWIN + 'reason = "s"\n']))
        self.ws.fails(self, "count must be the number of warnings", *self.check([TWIN + 'reason = "r"\ncount = 1\n']))

    def test_count(self):
        # Two warnings with one key, as GCC gives one for each of a template's specializations: the entry's count says
        # how many, and one more or one fewer fails.
        with open(self.sarif, encoding="utf-8") as file:
            data = json.load(file)
        results = data["runs"][0]["results"]
        results.extend(results[:2])  # struct Twin's warning and its note
        write(self.sarif, json.dumps(data))
        add = CALC_ADD + 'reason = "r"\n'
        self.ws.ok(self, *self.check([TWIN + 'reason = "r"\ncount = 2\n', add]))
        self.ws.fails(self, "1 warning of GCC's LTO not in", *self.check([TWIN + 'reason = "r"\n', add]))
        result = self.ws.fails(self, "and 1 entry stale", *self.check([TWIN + 'reason = "r"\ncount = 3\n', add]))
        self.assertIn("which 2 of its 3 warnings match", result.stderr)

    def test_gcc_link(self):
        # GCC's own link of three units that disagree, in the SARIF it writes, read as the check reads it.
        cc, cxx = gcc_lto(False), gcc_lto(True)
        if not cc or not cxx:
            self.skipTest("GCC 15 or later is not the host's compiler")
        folder = os.path.join(self.ws.root, "lto")
        sources = {"a.c": "void reset(int *p);\nint table[4];\nint use_a(void) { reset(0); return table[0]; }\n",
                   "b.c": "extern short table[8];\nvoid reset(void) {}\nshort use_b(void) { return table[1]; }\n",
                   "c.cpp": "struct Twin { int a; virtual int get(); };\nint Twin::get() { return a; }\n",
                   "d.cpp": "struct Twin { long a; virtual int get(); };\nint twin(Twin *t) { return t->get(); }\n"}
        objects = []
        for name, text in sources.items():
            write(os.path.join(folder, name), text)
            objects.append(os.path.join(folder, name + ".o"))
            subprocess.run([cxx if name.endswith(".cpp") else cc, "-O2", "-flto", "-ffat-lto-objects", "-c", "-o",
                            objects[-1], os.path.join(folder, name)], check=True)
        out = os.path.join(folder, "found.sarif")
        subprocess.run([cxx, "-r", "-flinker-output=rel", "-nostdlib", "-flto=1", "-Wlto-type-mismatch", "-Wodr",
                        f"-fdiagnostics-add-output=sarif:file={out}", *objects, "-o",
                        os.path.join(folder, "joined.o")], check=True, capture_output=True)
        from slport.declarations import read_sarif
        found = sorted((item.kind, item.name, tuple(os.path.basename(f) for f in item.files))
                       for item in read_sarif(out, self.ws.port, self.out))
        self.assertEqual(found, [("lto-type-mismatch", "reset", ("a.c", "b.c")),
                                 ("lto-type-mismatch", "table", ("a.c", "b.c")),
                                 ("odr", "struct Twin", ("c.cpp", "d.cpp"))])


@unittest.skipUnless(os.environ.get("SL_TEST_CMAKE"), "SL_TEST_CMAKE and the compilers are given by ctest")
class Build(unittest.TestCase):
    def run_ok(self, *args):
        result = subprocess.run(args, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f"{' '.join(args)}:\n{result.stdout}\n{result.stderr}")
        return result.stdout

    def configure(self, ws):
        build = os.path.join(ws.root, "build")
        command = [os.environ["SL_TEST_CMAKE"], "-S", ws.port, "-B", build, f"-DSONARLIB_DIR={SONARLIB}",
                   "-DCMAKE_BUILD_TYPE=Debug"]
        for variable, key in (("SL_TEST_GENERATOR", "-G"), ("SL_TEST_C_COMPILER", "-DCMAKE_C_COMPILER="),
                              ("SL_TEST_CXX_COMPILER", "-DCMAKE_CXX_COMPILER="),
                              ("SL_TEST_MAKE_PROGRAM", "-DCMAKE_MAKE_PROGRAM=")):
            if os.environ.get(variable):
                command += [key, os.environ[variable]] if key == "-G" else [key + os.environ[variable]]
        self.run_ok(*command)
        return build

    def test_fixture_port_builds_and_runs(self):
        ws = workspace(self)
        build = self.configure(ws)
        run = self.run_ok
        run(os.environ["SL_TEST_CMAKE"], "--build", build, "--config", "Debug")
        names = ("fixture_port", "fixture_port.exe")
        programs = [os.path.join(build, *d, n) for d in ((), ("Debug",)) for n in names
                    if os.path.isfile(os.path.join(build, *d, n))]
        self.assertTrue(programs, f"no fixture_port in {build}")
        program = programs[0]
        self.assertEqual(run(program), "calc_value 222\nactor_total 1212\nobj_value 7\n")
        # An override's change rebuilds its unit through the overlay's #include.
        ws.edit("override/calc_value.c", "helper(20)", "helper(30)")
        run(os.environ["SL_TEST_CMAKE"], "--build", build, "--config", "Debug")
        self.assertEqual(run(program), "calc_value 232\nactor_total 1212\nobj_value 7\n")

    def test_rewrite_in_the_build(self):
        # The fixture with fixture/host64's units, its pass switched by an option as a port does: built, every slot
        # carries an address above 4 GiB; a second build does nothing, with a unit that reads the host's C++ library,
        # whose headers libclang may name through a symbolic link; after a configure, which writes the same
        # compile_commands.json again, a build neither runs the pass nor compiles; an edit to one unit compiles that
        # unit alone.
        if os.environ.get("SL_TEST_GENERATOR", "Ninja") != "Ninja" or sys.maxsize <= 2 ** 32 or \
                sys.platform == "win32":
            self.skipTest("the pass's build is checked with Ninja on 64-bit hosts")
        ws = host64_workspace(self)
        ws.edit("CMakeLists.txt", 'sonar_port_read(PREFIX FX PORT "${CMAKE_CURRENT_SOURCE_DIR}")',
                'option(FX_HOST64 "Rewrite address slots to the host\'s width" ON)\nset(passes "")\n'
                'if(FX_HOST64)\n    list(APPEND passes host64)\nendif()\n'
                'sonar_port_read(PREFIX FX PORT "${CMAKE_CURRENT_SOURCE_DIR}" REWRITE ${passes})')
        ws.edit("seam/boot.cpp", "int obj_value();\n",
                'int obj_value();\nextern "C" int addr_run(void *p);\nextern "C" int addr_class(void *p);\n'
                'extern "C" void *addr_raw(void *p);\n')
        ws.edit("seam/boot.cpp", "    return 0;\n",
                "    char local[16];\n    void *p = local + 1;\n"
                '    std::printf("addr %d %d %d\\n", addr_run(p), addr_class(p), addr_raw(p) == p);\n'
                "    return 0;\n")
        build = self.configure(ws)
        cmake = os.environ["SL_TEST_CMAKE"]
        self.run_ok(cmake, "--build", build)
        with open(os.path.join(build, "sl_port", "rewrite", "rewrite.d"), encoding="utf-8") as file:
            reads = [line.strip(" \\\n") for line in file.read().split(":", 1)[1].splitlines()]
        self.assertIn("cstdio", [os.path.basename(path) for path in reads])
        self.assertEqual([path for path in reads if path and not os.path.exists(path)], [])
        self.assertRegex(self.run_ok(os.path.join(build, "fixture_port")),
                         r"\Acalc_value 222\nactor_total 1212\nobj_value 7\n[0-9a-f]{1,8}\n[0-9a-f]{1,8}\naddr 1 1 1\n"
                         r"\Z")
        self.assertIn("ninja: no work to do", self.run_ok(cmake, "--build", build))
        self.configure(ws)
        again = self.run_ok(cmake, "--build", build)
        self.assertNotIn("sl_port: rewrite", again)
        self.assertNotIn("Building", again)
        ws.edit("decomp/src/main/addr_use.c", "addr_load(", "addr_load( ")
        compiled = re.findall(r"Building \S+ object (\S+)", self.run_ok(cmake, "--build", build))
        self.assertEqual([os.path.basename(name) for name in compiled], ["addr_use.c.o"], compiled)

    def test_census(self):
        # calc.c fails with two errors, from its override, so calc_value, which the seam calls, is missing too;
        # census_missing is used by actor.cpp, through value.h's override, and by the seam, and nothing defines it.
        ws = workspace(self)
        build = self.configure(ws)
        if os.environ.get("SL_TEST_GENERATOR", "Ninja") not in ("Ninja", "Unix Makefiles") or \
                not sys.platform.startswith("linux"):
            ws.fails(self, "census reads", "census", "--target", "fixture_port", build)
            return
        ws.edit("override/calc_value.c", "helper(20) + BONUS_VALUE", "helper(20) + no_such_a + no_such_b")
        ws.edit("include/game/bonus.h", "#define BONUS_STEP 1\n",
                '#define BONUS_STEP 1\n\n#ifdef __cplusplus\nextern "C"\n#endif\nint census_missing(void);\n')
        ws.edit("override/game_Value_value.cpp", "+ 1000;", "+ 1000 + census_missing();")
        ws.edit("seam/boot.cpp", "int main()\n{\n",
                'extern "C" int census_missing(void);\n\nint main()\n{\n    census_missing();\n')
        # The console ran actor.cpp's initializer, which the host has none of; r_obj.cpp has one on the host only, and
        # the seam's is not the decompilation's.
        repin(self, ws, "B", [
            ("config/GFXE01/splits.txt", "\t.text       start:0x80003200 end:0x80003600\n",
             "\t.text       start:0x80003200 end:0x80003600\n\t.ctors      start:0x80005000 end:0x80005004\n"),
            ("src/r_obj/r_obj.cpp", "int obj_value()\n",
             "static int obj_seed()\n{\n    return 3;\n}\n\nint obj_seeded = obj_seed();\n\nint obj_value()\n")])
        # A static object with a destructor uses __dso_handle, which the start files define, not a library.
        ws.edit("seam/boot.cpp", "int main()\n", "static int boot_seed = std::printf(\"\");\n\nstruct boot_end {\n"
                "    ~boot_end() { std::printf(\"\"); }\n} static boot_ender;\n\nint main()\n")
        out = os.path.join(ws.root, "census.json")
        result = ws.ok(self, "census", "--target", "fixture_port", "--json", out, build)
        self.assertEqual(result.stdout, "compiling 3\nfailing 1\nmissing 2\nuninitialized 1\nhost-initialized 1\n"
                                        "failed sl_port/tree/src/main/calc.c 2\n"
                                        "missing census_missing 2\nmissing calc_value 1\n"
                                        "uninitialized decomp/src/main/actor.cpp\n"
                                        "host-initialized decomp/src/r_obj/r_obj.cpp\n")
        with open(out, encoding="utf-8") as file:
            self.assertEqual(json.load(file), {
                "target": "fixture_port",
                "compiling": ["decomp/src/main/actor.cpp", "decomp/src/r_obj/r_obj.cpp", "seam/boot.cpp"],
                "failing": [["sl_port/tree/src/main/calc.c", 2]],
                "missing": [["census_missing", 2], ["calc_value", 1]],
                "uninitialized": ["decomp/src/main/actor.cpp"],
                "host_initialized": ["decomp/src/r_obj/r_obj.cpp"]})
        ws.fails(self, "the build of fixture_game failed", "census", build)
        ws.fails(self, "no CMakeCache.txt", "census", "--target", "fixture_port", ws.root)


class ToolchainArgs(unittest.TestCase):
    def test_windows_toolchain_args(self):
        with tempfile.TemporaryDirectory() as root:
            inc_cxx = os.path.join(root, "include", "c++", "v1")
            inc_res = os.path.join(root, "lib", "clang", "20", "include")
            inc_sys = os.path.join(root, "include")
            for folder in (inc_cxx, inc_res, inc_sys):
                os.makedirs(folder, exist_ok=True)
            stderr = (f"#include <...> search starts here:\n {inc_cxx}\n {inc_res}\n {inc_sys}\nEnd of search list.\n")

            def fake_run(cmd, **kwargs):
                if "-dumpmachine" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="x86_64-w64-windows-gnu\n", stderr="")
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="#define __SIZEOF_POINTER__ 8\n", stderr=stderr)

            rewrite._cross_cache.clear()
            with mock.patch.object(rewrite.os, "name", "nt"), \
                    mock.patch.object(rewrite.subprocess, "run", side_effect=fake_run):
                args = rewrite._cross_args("clang++.exe", "c++", os.path.join(root, "lib", "clang", "20"))
            rewrite._cross_cache.clear()
            self.assertEqual(args, (
                "-target", "x86_64-w64-windows-gnu", "-nostdinc", "-nostdinc++",
                "-isystem", inc_cxx, "-isystem", inc_res, "-isystem", inc_sys,
            ))

    def test_darwin_toolchain_args(self):
        with tempfile.TemporaryDirectory() as root:
            sdk = os.path.join(root, "MacOSX15.sdk")
            inc_cxx = os.path.join(sdk, "usr", "include", "c++", "v1")
            inc_apple_res = os.path.join(root, "Xcode.app", "usr", "lib", "clang", "16", "include")
            inc_brew_res = os.path.join(root, "homebrew", "lib", "clang", "20", "include")
            inc_sys = os.path.join(sdk, "usr", "include")
            fw_sys = os.path.join(sdk, "System", "Library", "Frameworks")
            for folder in (inc_cxx, inc_apple_res, inc_brew_res, inc_sys, fw_sys):
                os.makedirs(folder, exist_ok=True)
            stderr = (f"#include <...> search starts here:\n {inc_cxx}\n {inc_apple_res}\n {inc_sys}\n"
                      f" {fw_sys} (framework directory)\nEnd of search list.\n")
            seen = []

            def fake_run(cmd, **kwargs):
                seen.append(cmd)
                if "-dumpmachine" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="arm64-apple-darwin24.2.0\n", stderr="")
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="#define __SIZEOF_POINTER__ 8\n", stderr=stderr)

            rewrite._cross_cache.clear()
            with mock.patch.object(rewrite.os, "name", "posix"), \
                    mock.patch.object(rewrite.sys, "platform", "darwin"), \
                    mock.patch.object(rewrite.subprocess, "run", side_effect=fake_run):
                args = rewrite._cross_args("/usr/bin/c++", "c++",
                                           os.path.join(root, "homebrew", "lib", "clang", "20"), sdk)
            rewrite._cross_cache.clear()
            self.assertIn("-isysroot", seen[0])
            self.assertIn(sdk, seen[0])
            self.assertEqual(args, (
                "-target", "arm64-apple-darwin24.2.0", "-nostdinc", "-nostdinc++",
                "-isystem", inc_cxx, "-isystem", inc_brew_res, "-isystem", inc_apple_res, "-isystem", inc_sys,
                "-iframework", fw_sys,
            ))


if __name__ == "__main__":
    unittest.main(verbosity=2)
