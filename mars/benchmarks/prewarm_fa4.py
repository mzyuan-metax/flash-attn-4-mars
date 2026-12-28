#!/usr/bin/env python
"""Pre-warm the FA4 htcc compile cache for a sweep config table (CPU-only).

Builds (no launch) every (config, head_dim, causal) kernel the sweep will
need, so GPU rounds only measure. Compile is CPU work; run under nice.
"""
import os, sys, time

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
os.environ.setdefault("FA4_MARS_CACHE", os.path.expanduser("~/fa4-mars/cache"))

from flash_attn_4_mars._bridge import Backend, DType
from flash_attn_4_mars.fa4_kernel import Fa4Forward

CONFIGS = [
    ("base", "all", {}),
    ("m128n64w8", "64", {"tile_m": 128, "num_warps": 8}),
    ("m64n32", "64", {"tile_n": 32}),
    ("m128n32w8", "128", {"tile_m": 128, "num_warps": 8, "tile_n": 32}),
    ("m64n128s1", "64", {"tile_n": 128, "stages": 1}),
    ("m128n128w8s1", "64", {"tile_m": 128, "num_warps": 8, "tile_n": 128,
                            "stages": 1}),
    ("m32n64w2", "64", {"tile_m": 32, "num_warps": 2}),
    ("vrm", "all", {"v_store": "rm"}),
    ("m128vrm", "all", {"tile_m": 128, "num_warps": 8, "v_store": "rm"}),
    ("mf", "all", {"mask_fast": True}),
    ("vrm_mf", "all", {"v_store": "rm", "mask_fast": True}),
    ("d128_m128n64s1", "128", {"tile_m": 128, "num_warps": 8, "tile_n": 64,
                               "stages": 1}),
    ("d128_n64s1", "128", {"tile_n": 64, "stages": 1}),
    ("d128_m32w2", "128", {"tile_m": 32, "num_warps": 2}),
]

backend = Backend.mars("htcore1000")
t0 = time.time()
for name, dspec, kw in CONFIGS:
    ds = [64, 128] if dspec == "all" else [int(dspec)]
    for D in ds:
        base = {"head_dim": D}
        if "tile_n" not in kw and D >= 128:
            base["tile_n"] = 32  # match interface default for D>=128
        for causal in (False, True):
            spec_kw = dict(base)
            spec_kw.update(kw)
            spec_kw.update(is_causal=causal)
            try:
                spec = Fa4Forward(backend, dtype=DType.Float16, **spec_kw)
                spec.build(cache_dir=os.environ["FA4_MARS_CACHE"])
                print(f"built {name} D{D} causal={int(causal)} "
                      f"smem={spec.smem_bytes}B", flush=True)
            except Exception as e:
                print(f"SKIP {name} D{D} causal={int(causal)}: {e}",
                      flush=True)
print(f"prewarm done in {time.time()-t0:.0f}s", flush=True)
