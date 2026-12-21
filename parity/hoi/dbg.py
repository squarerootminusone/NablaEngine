"""Debug-only build hooks, off unless $HOI_DBG_NOINLINE is set (a diagnostic, never in results):

  HOI_DBG_PRINT=1     (alone or with the next) a device-side check before the contact VJP's call, see below
  HOI_DBG_INJECT=sync|barrier  __syncwarp(__activemask()) or asm volatile("" ::: "memory") before that call
  HOI_DBG_NOINLINE=1  the contact adjoint's adj_pair_geom and adj_pair_geom_aux built __noinline__, so that
                      compute-sanitizer's line numbers name the line inside them instead of their call site; every
                      compiled unit (after the float64 rewrite) is written to $HOI_DBG_SRC (default ../out/san/src2) so
                      the reported lines can be read."""
import os


def install():
    if not (os.environ.get("HOI_DBG_NOINLINE") or os.environ.get("HOI_DBG_PRINT") or os.environ.get("HOI_DBG_INJECT")):
        return
    import nablaengine.jax_ffi as jf
    from nablaengine.forest_engine.features import fp64
    orig = jf._build
    out = os.environ.get("HOI_DBG_SRC", "../out/san/src2")

    def build(units, *a, **k):
        if os.environ.get("HOI_DBG_NOINLINE"):
            units = {n: t.replace("__device__ __forceinline__ int adj_pair_geom(", "__device__ __noinline__ int adj_pair_geom(")
                          .replace("__device__ __forceinline__ int adj_pair_geom_aux(",
                                   "__device__ __noinline__ int adj_pair_geom_aux(") for n, t in units.items()}
        if os.environ.get("HOI_DBG_PRINT"):   # a device-side check before the contact VJP's call: the read of s.taux[c]
            # against the block's dynamic shared memory (%dynamic_smem_size), printed where it falls outside
            call = "    adj_pair_geom_aux(pair, slot, s.taux[c], s.gx, s.gq, &d2,"
            chk = ("    { unsigned dsz; asm volatile(\"mov.u32 %0, %%dynamic_smem_size;\" : \"=r\"(dsz));\n"
                   "      const unsigned long long off = (unsigned long long)((const char*)&s.taux[c] - (const char*)&s);\n"
                   "      const unsigned long long base = (unsigned long long)__cvta_generic_to_shared((const void*)&s);\n"
                   "      if (off + 4 > dsz) printf(\"hoi.dbg block %d lane %d c %d pair %d slot %d sizeof(Adj) %llu "
                   "taux off %llu dyn smem %u s base %llu\\n\", (int)blockIdx.x, (int)threadIdx.x, c, pair, slot, "
                   "(unsigned long long)sizeof(Adj), off, dsz, base); }\n")
            units = {n: ("#include <cstdio>\n" + t.replace(call, chk + call)) if call in t else t for n, t in units.items()}
        inj = {"sync": "    __syncwarp(__activemask());\n", "barrier": "    asm volatile(\"\" ::: \"memory\");\n"}.get(
            os.environ.get("HOI_DBG_INJECT", ""))
        if inj:   # (one statement before the same call: a warp sync of the active lanes, or a compiler memory barrier)
            call = "    adj_pair_geom_aux(pair, slot, s.taux[c], s.gx, s.gq, &d2,"
            units = {n: t.replace(call, inj + call) for n, t in units.items()}
        os.makedirs(out, exist_ok=True)
        for n, t in units.items():
            try:
                open(os.path.join(out, n), "w").write(fp64.transform(t, n) if os.environ.get("DK_FP64") == "1" else t)
            except Exception as e:   # (the dump is a convenience; the build goes on)
                print("hoi.dbg: no dump of", n, e)
        return orig(units, *a, **k)
    jf._build = build
    print("hoi.dbg: noinline", bool(os.environ.get("HOI_DBG_NOINLINE")), "print", bool(os.environ.get("HOI_DBG_PRINT")),
          "; sources in", out)
