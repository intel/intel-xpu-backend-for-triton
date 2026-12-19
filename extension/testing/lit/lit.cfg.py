# lit configuration of the backend's lit tests: the repository's Intel tests (linked from its test/ tree by
# scripts/sources.py lit-tree), run with this package's tools in place of the in-tree ones
# (triton-opt -> triton-intel-opt, ...).
import os
import shutil
import sys

import lit.formats
from lit.llvm import llvm_config
from lit.llvm.subst import ToolSubst

config.name = 'TRITON_INTEL'
config.test_format = lit.formats.ShTest()
config.suffixes = ['.mlir', '.ll']
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = config.triton_intel_obj_root
config.excludes = ['Inputs', 'Examples', 'CMakeLists.txt', 'README.txt', 'LICENSE.txt', 'lit.cfg.py']
config.environment["FILECHECK_OPTS"] = "--enable-var-scope"
llvm_config.with_system_environment(['HOME', 'INCLUDE', 'LIB', 'TMP', 'TEMP'])
# core is built with TRITON_EXT_ENABLED (the wheels are)
config.available_features.add("triton-ext-enabled")

exe = config.llvm_exe_ext
tools_dir = os.path.normpath(config.triton_intel_tools_dir)
llvm_tools_dir = os.path.normpath(config.llvm_tools_dir)
# FileCheck, not, split-file: from the LLVM build, as the fork's config puts them on PATH.
# On Windows, libtriton.pyd and python3XX.dll have no rpath and resolve via PATH; Git's usr/bin supplies sed.
path_dirs = [tools_dir, llvm_tools_dir]
if sys.platform == 'win32':
    win_dll_dirs = [
        os.path.normpath(d)
        for d in (getattr(config, 'triton_lib_dir', ''), getattr(config, 'python_runtime_dir', ''))
        if d
    ]
    path_dirs.extend(win_dll_dirs)
    # Also update the lit process's PATH so lit.local.cfg probes (subprocess.run without env=config.environment)
    # can resolve libtriton.pyd and python3XX.dll.
    os.environ['PATH'] = os.pathsep.join(win_dll_dirs + [os.environ.get('PATH', '')])
    if not shutil.which('sed'):
        git = shutil.which('git')
        if git:
            git_usr_bin = os.path.normpath(os.path.join(os.path.dirname(git), '..', 'usr', 'bin'))
            if os.path.isdir(git_usr_bin):
                path_dirs.append(git_usr_bin)
for d in path_dirs:
    llvm_config.with_environment('PATH', d, append_path=True)
tools = [
    ToolSubst('triton-opt', os.path.join(tools_dir, 'triton-intel-opt' + exe)),
    ToolSubst('triton-llvm-opt', os.path.join(tools_dir, 'triton-intel-llvm-opt' + exe)),
    ToolSubst('triton-translate', os.path.join(tools_dir, 'triton-intel-translate' + exe)),
    'mlir-translate',
    'llc',
    ToolSubst('%PYTHON', config.python_executable, unresolved='ignore'),
]
llvm_config.add_tool_substitutions(tools, [tools_dir, llvm_tools_dir])

# The repository's lit configs may look the tools up by their in-tree names (e.g. a lit.local.cfg probing triton-opt
# on PATH), so this package's tools are also on PATH, first, under those names.
alias_dir = os.path.normpath(os.path.join(config.triton_intel_obj_root, 'in-tree-names'))
os.makedirs(alias_dir, exist_ok=True)
for name, target in (('triton-opt', 'triton-intel-opt'), ('triton-llvm-opt', 'triton-intel-llvm-opt'),
                     ('triton-translate', 'triton-intel-translate')):
    src = os.path.join(tools_dir, target + exe)
    link = os.path.join(alias_dir, name + exe)
    if not os.path.lexists(link):
        try:
            os.symlink(src, link)
        except OSError:
            shutil.copy2(src, link)
config.environment['PATH'] = os.pathsep.join([alias_dir, config.environment['PATH']])
