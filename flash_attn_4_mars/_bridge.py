"""_bridge — re-export the vendored DSL backend/runtime layer.

`flash_attn_4_mars` is standalone: the small DSL backend/runtime layer it
needs (backend trait, dtype, htcc compile + ctypes launch runtime) is vendored
under ``flash_attn_4_mars/_dsl/`` so the package has no dependency on the
separate ``mars-hctlass-dsl`` repository.
"""
from __future__ import annotations

from ._dsl.backend import (Backend, BackendFeatureError, MarsBackend)
from ._dsl.dsl import DType
from ._dsl.runtime import (CompileError, LocalMarsRuntime,
                           MarsCompileConfig, load_launcher)

__all__ = [
    "Backend", "BackendFeatureError", "MarsBackend", "DType",
    "CompileError", "LocalMarsRuntime", "MarsCompileConfig", "load_launcher",
]
