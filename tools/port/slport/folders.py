# SPDX-License-Identifier: GPL-3.0-or-later
"""Whose a file is, by the folders that hold it. A pass, a check and a list each class a file as the decompilation's,
the port's or neither's by the folders it names; this module is the one place that says which of several folders
holding a file decides, and which folders under a port's root are not the port's own.

The nearest folder decides: the longest that holds the file. So the library a port's build fetched into the port's own
folder is the library's and not the port's, a port that lies inside the library's tree, as the tests' ports do, is the
port's, and the tree a rewrite writes under a build's directory is what its step says it is.

Two kinds of folder are neither the decompilation's nor the port's wherever they lie. The library's root, which the
tool that runs knows by its own place in it. And a build's directories, where the build fetches its dependencies and
writes what it generates: the directories its commands run in, under the port's root. A build in the port's own
source folder, which a command that runs in the root itself shows, has no directory apart from the port's folders:
there only the library is told apart, and what else the build fetched or generated counts as the port's."""

import os

# The library whose tool this is: the folder that holds tools/port/slport.
_LIBRARY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def library():
    """The library's root by the running tool's place in it, and by the file system's name for that place where a
    symbolic link on the way makes it another."""
    real = os.path.realpath(_LIBRARY)
    return [_LIBRARY] if real == _LIBRARY else [_LIBRARY, real]


def _starts_under(path, folder):
    return os.path.normcase(path).startswith(os.path.normcase(folder) + os.sep)


def builds(directories, port_root):
    """The outermost of directories, those a compile_commands.json's commands run in, that lie under the port's
    root; none where a command runs in the root itself, a build in the port's source folder (the module's
    docstring)."""
    root = os.path.abspath(port_root)
    found = {os.path.abspath(directory) for directory in directories if directory}
    if any(os.path.normcase(d) == os.path.normcase(root) for d in found):
        return []
    under = sorted(folder for folder in found if _starts_under(folder, root))
    return [folder for folder in under if not any(_starts_under(folder, other) for other in under)]


def foreign(directories, port_root):
    """The folders that are neither the decompilation's nor the port's although the port's root may hold them: the
    library's, and the build's by its commands' directories."""
    return library() + builds(directories, port_root)


def nearest(path, folders):
    """(folder, kind) of the folder nearest to a file among folders, each (folder, kind): the longest that holds it,
    and the first given of two that are one folder; (None, None) where none holds it."""
    best, kind = None, None
    norm = os.path.normcase(path)
    for folder, found in folders:
        if (best is None or len(folder) > len(best)) and norm.startswith(os.path.normcase(folder) + os.sep):
            best, kind = folder, found
    return best, kind
