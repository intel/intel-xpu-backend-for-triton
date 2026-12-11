#!/usr/bin/env python3
"""Print the targets the backend's CMake files depend on or link (semicolon list for CMake).

Used by cmake/TritonIntelCoreTargets.cmake to find the names that are core's in-tree targets.
"""
import pathlib
import re
import sys

KEYWORDS = {
    "PUBLIC", "PRIVATE", "INTERFACE", "DEPENDS", "LINK_LIBS", "LINK_COMPONENTS", "ADDITIONAL_HEADER_DIRS", "SHARED",
    "STATIC", "OBJECT", "EXCLUDE_FROM_LIBMLIR", "PARTIAL_SOURCES_INTENDED", "DISABLE_INSTALL", "SUPPORT_PLUGINS"
}
SECTION = re.compile(r"\b(DEPENDS|LINK_LIBS)\b")
CALL = re.compile(r"\b(\w+)\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)", re.S)
NAME = re.compile(r"^[A-Za-z_][\w:.\-]*$")
STOP = {
    "DEPENDS", "LINK_LIBS", "LINK_COMPONENTS", "ADDITIONAL_HEADER_DIRS", "SOURCES", "EXCLUDE_FROM_LIBMLIR",
    "PARTIAL_SOURCES_INTENDED", "DISABLE_INSTALL", "SUPPORT_PLUGINS"
}


def names(root):
    out = set()
    for f in pathlib.Path(root).rglob("CMakeLists.txt"):
        if "_deps" in f.parts or "build" in f.parts:
            continue
        text = re.sub(r"#[^\n]*", "", f.read_text())
        for fn, args in CALL.findall(text):
            toks = args.split()
            if fn in ("target_link_libraries", "add_dependencies"):
                out.update(t for t in toks[1:] if NAME.match(t) and t not in KEYWORDS)
                continue
            section = None
            for t in toks:
                if t in STOP:
                    section = t if t in ("DEPENDS", "LINK_LIBS") else None
                    continue
                if section and NAME.match(t) and t not in KEYWORDS:
                    out.add(t)
    return sorted(out)


if __name__ == "__main__":
    print(";".join(names(sys.argv[1])))
