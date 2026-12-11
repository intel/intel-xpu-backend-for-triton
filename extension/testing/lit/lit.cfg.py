# lit configuration of the backend's lit tests: the repository's Intel tests (linked from its test/ tree by
# scripts/sources.py lit-tree), run with this package's tools in place of the in-tree ones
# (triton-opt -> triton-intel-opt, ...).
import os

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

tools_dir = config.triton_intel_tools_dir
# FileCheck, not, split-file: from the LLVM build, as the fork's config puts them on PATH
for d in (tools_dir, config.llvm_tools_dir):
    llvm_config.with_environment('PATH', d, append_path=True)
tools = [
    ToolSubst('triton-opt', os.path.join(tools_dir, 'triton-intel-opt')),
    ToolSubst('triton-llvm-opt', os.path.join(tools_dir, 'triton-intel-llvm-opt')),
    ToolSubst('triton-translate', os.path.join(tools_dir, 'triton-intel-translate')),
    'mlir-translate',
    'llc',
    ToolSubst('%PYTHON', config.python_executable, unresolved='ignore'),
]
llvm_config.add_tool_substitutions(tools, [tools_dir, config.llvm_tools_dir])

# The repository's lit configs may look the tools up by their in-tree names (e.g. a lit.local.cfg probing triton-opt
# on PATH), so this package's tools are also on PATH, first, under those names.
alias_dir = os.path.join(config.triton_intel_obj_root, 'in-tree-names')
os.makedirs(alias_dir, exist_ok=True)
for name, target in (('triton-opt', 'triton-intel-opt'), ('triton-llvm-opt', 'triton-intel-llvm-opt'),
                     ('triton-translate', 'triton-intel-translate')):
    link = os.path.join(alias_dir, name)
    if not os.path.lexists(link):
        os.symlink(os.path.join(tools_dir, target), link)
config.environment['PATH'] = os.pathsep.join([alias_dir, config.environment['PATH']])
