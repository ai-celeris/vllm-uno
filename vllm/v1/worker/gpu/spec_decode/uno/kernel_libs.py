# SPDX-License-Identifier: Apache-2.0
"""Where the Uno kernel libraries are found.

tools/build_uno_kernels.py builds them from csrc/uno/ into the kernels/ folder next to
this file, one folder per library: kernels/<name>/<file>.so. VLLM_UNO_KERNEL_DIR, if
set, replaces that folder. A library that is not there raises when it is needed; nothing
falls back to other kernels.
"""

import os

# The libraries tools/build_uno_kernels.py builds: name -> file.
LIBRARIES = {
    "uno_gdn_draft": "uno_gdn_draft.so",
    "uno_gdn_draft_b": "uno_gdn_draft_b.so",
    "uno_tree": "uno_tree.so",
    "uno_sf_verify": "uno_sf_verify.so",
    "uno_marlin": "uno_marlin.so",
    "uno_convm": "uno_convm.so",
    "uno_fusedm": "uno_fusedm.so",
    "uno_fused": "uno_fused.so",
    "uno_fusedn": "uno_fusedn.so",
    "uno_conv": "uno_conv.so",
}


def kernel_dir() -> str:
    return os.environ.get("VLLM_UNO_KERNEL_DIR") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "kernels"
    )


def kernel_path(name: str) -> str:
    """The path of library `name`. Raises if the library is not built."""
    path = os.path.join(kernel_dir(), name, LIBRARIES[name])
    if not os.path.isfile(path):
        where = (
            "VLLM_UNO_KERNEL_DIR"
            if os.environ.get("VLLM_UNO_KERNEL_DIR")
            else "the package's kernels/ folder"
        )
        raise FileNotFoundError(
            f"Uno kernel library {name} not found at {path} ({where}). Build the Uno "
            "kernels with "
            "`python tools/build_uno_kernels.py` (CUDA 13.0), or set "
            "VLLM_UNO_KERNEL_DIR to a "
            "folder that holds <name>/<file>.so."
        )
    return path
