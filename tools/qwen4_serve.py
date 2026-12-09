#!/usr/bin/env python3
"""Start the Shifter server from a source-tree ``build-sm75`` CUDA build.

``shifter serve`` normally imports an installed ``shifter._cuda`` extension.
This wrapper injects the local build before handing the usual CLI flags to the
real server parser. All arguments after the script name are passed to
``shifter serve``.
"""
from __future__ import annotations

import glob
import importlib.util
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get("SHIFTER_CUDA_BUILD", REPO / "build-sm75"))
for prefix in (BUILD, REPO / "components/shifter-runtime/src",
               REPO / "components/shifter-quant/python"):
    sys.path.insert(0, str(prefix))

import shifter  # noqa: E402

if not hasattr(shifter, "_cuda"):
    candidates = sorted(glob.glob(str(BUILD / "_cuda*.so")))
    if not candidates:
        raise SystemExit(f"no CUDA extension under {BUILD}; set SHIFTER_CUDA_BUILD")
    spec = importlib.util.spec_from_file_location("shifter._cuda", candidates[0])
    module = importlib.util.module_from_spec(spec)
    sys.modules["shifter._cuda"] = module
    spec.loader.exec_module(module)
    shifter._cuda = module

from shifter.cli import main  # noqa: E402

raise SystemExit(main(["serve", *sys.argv[1:]]))
