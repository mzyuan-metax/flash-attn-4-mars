"""FA4 A/B benchmark harness: fixed shape grid, env-tagged config, jsonl out.

Run on a Mars GPU (queue via the machine's GPU discipline first). The kernel
config is selected entirely by env (FA4_TILE_M/N, FA4_NUM_WARPS, FA4_STAGES,
plus any codegen variant flags), so an A/B round alternates separate process
runs of this script with different env and collects one jsonl per run.

Grid (matches the FA4 family comparison grid, S<=8192 => 20 points):
  D in {64,128} x S in {512,1024,2048,4096,8192} x causal {0,1},
  B = 16384//S, H = 2048//D, fp16.
Plus the two headline benchmark shapes (B1 H8 S4096, D64/D128, dense+causal).

Each jsonl line: {"tag", "cfg", "shape", "D", "causal", "B", "S", "H",
"tf", "ms"}. "tag" defaults to $FA4_AB_TAG.
"""
import argparse, json, math, os, statistics, sys, time

import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO)
os.environ.setdefault("FA4_MARS_CACHE", os.path.expanduser("~/fa4-mars/cache"))

from flash_attn_4_mars import flash_attn_func  # noqa: E402


def bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=os.environ.get("FA4_AB_TAG", "run"))
    ap.add_argument("--check", action="store_true",
                    help="also verify vs torch sdpa on two small shapes")
    ap.add_argument("--skip-headline", action="store_true")
    ap.add_argument("--d", default="64,128",
                    help="comma-separated head_dims to run (default 64,128)")
    a = ap.parse_args()
    ds = [int(x) for x in a.d.split(",") if x.strip()]

    torch.manual_seed(0)
    cfg = {k: os.environ.get(k) for k in
           ("FA4_TILE_M", "FA4_TILE_N", "FA4_NUM_WARPS", "FA4_STAGES",
            "FA4_V_STORE")}
    rows = []

    def run_one(name, B, H, S, D, causal):
        q = torch.randn(B, S, H, D, device="cuda", dtype=torch.float16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        sc = 1.0 / math.sqrt(D)
        call = lambda: flash_attn_func(q, k, v, softmax_scale=sc, causal=causal)
        call()
        torch.cuda.synchronize()
        t = bench(call)
        fl = (2.0 if causal else 4.0) * B * H * S * S * D
        tf = round(fl / t / 1e12, 3)
        rows.append({"tag": a.tag, "cfg": cfg, "shape": name, "D": D,
                     "causal": int(causal), "B": B, "S": S, "H": H,
                     "tf": tf, "ms": round(t * 1e3, 3)})
        print(f"{a.tag} {name}: {tf:.2f} TFLOPS ({t*1e3:.2f} ms)", flush=True)
        del q, k, v
        torch.cuda.empty_cache()

    # family grid (filtered by --d)
    for D in ds:
        H = 2048 // D
        for S in (512, 1024, 2048, 4096, 8192):
            B = 16384 // S
            for c in (False, True):
                run_one(f"D{D}_S{S}_c{int(c)}", B, H, S, D, c)

    # headline benchmark shapes (B1 H8 S4096, per selected head_dim)
    if not a.skip_headline:
        for D in ds:
            for c in (False, True):
                run_one(f"head_D{D}_c{int(c)}", 1, 8, 4096, D, c)

    if a.check:
        # quick correctness gate vs torch sdpa (fp32 reference)
        for D in ds:
            for c in (False, True):
                S = 256
                q = torch.randn(1, S, 2, D, device="cuda", dtype=torch.float16)
                k = torch.randn_like(q); v = torch.randn_like(q)
                sc = 1.0 / math.sqrt(D)
                o = flash_attn_func(q, k, v, softmax_scale=sc, causal=c)
                ref = torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2).float(), k.transpose(1, 2).float(),
                    v.transpose(1, 2).float(), is_causal=c, scale=sc
                ).transpose(1, 2)
                err = (o.float() - ref).abs().max().item()
                ok = err < 2e-2
                print(f"check D{D} causal={int(c)}: max_err={err:.2e} "
                      f"{'OK' if ok else 'FAIL'}", flush=True)
                if not ok:
                    sys.exit(3)
                del q, k, v, o, ref
        torch.cuda.empty_cache()

    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    grid = [r["tf"] for r in rows if not r["shape"].startswith("head")]
    print(f"wrote {a.out}: {len(rows)} rows; grid mean {statistics.mean(grid):.2f} "
          f"TFLOPS, best {max(grid):.2f}", flush=True)


if __name__ == "__main__":
    main()
