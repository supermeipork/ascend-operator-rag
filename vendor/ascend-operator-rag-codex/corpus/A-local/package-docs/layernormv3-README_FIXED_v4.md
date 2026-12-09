# LayerNormV3 — Fixed v4 (2026-11-13; includes all of v2 + v3, host sources merged into one file)

## v4 — "put them together" (user: 方向错了，帮我集合在一起，2026-11-13)

v3's direction (inline the op_util.h helpers into infershape.cpp, delete the
header) was the wrong direction. v4 does what the user asked instead: the
three op_host sources are merged into ONE file,
`code/op_host/layer_norm_v3_host.cpp` — OpDef, then InferShape (with the
Ops::Nn helpers), then Tiling — code verbatim, in that order, with the union
of the three files' includes at the top. The three separate files are gone,
and both CMake files that listed them now point at the single file
(`op_host/CMakeLists.txt`, `tests/ut/op_host/CMakeLists.txt`). Nothing else
changed: op_kernel, samples, examples, tests and the top-level build files
are byte-identical to v3, so the v3 CPU check (19/19) and all v2/v3 fixes
carry over untouched.

Why this fixes the opbuild failure a different way: opbuild stages each host
source separately and compiles it standalone with only CANN include paths —
that is what killed v2 on `op_util.h`. With one host TU there is no
cross-file include and no staging split left to trip over. The sections live
in separate namespaces (`ops` / `Ops::Nn` + `ops` / `optiling`) with no name
collisions, so merging changes no behaviour.

Verified without CANN: the merged file's three sections are verbatim suffixes
of the v3 sources (checked by script, not retyped); it has exactly one copy
of each registration (`OP_ADD`, `IMPL_OP_INFERSHAPE`, `IMPL_OP_OPTILING`),
balanced braces, and no `#include "op_util.h"`. It passes a syntax check
with the judge's flags (`g++ -std=c++11 -fPIC -D_GLIBCXX_USE_CXX11_ABI=0
-fsyntax-only`) against minimal CANN stub headers — the same stubs also pass
the three separate v3 files, so the check is comparative, not vacuous.

One thing still NOT verified (needs the judge / CANN): `npu_op_code_gen` is
assumed to accept a single host source containing def + infershape + tiling,
since it compiles each listed source and the three registrations are static
initialisers in one TU. If the judge's codegen instead keys on the
`*_def / *_infershape / *_tiling` filenames, v4 will fail at a different
stage — then fall back to Fixed v3 (three files, unchanged in its own
package) and send the new log. Please confirm this merged direction is the
"together" you meant before submitting v4; if you meant something else
(e.g. merging the kernel in too, or keeping three files but one folder),
say which and I will rebuild it that way.

---

# LayerNormV3 — Fixed v3 (2026-11-13; includes all of v2, plus the opbuild fix)

## v3 — the opbuild failure (the original "problem F"), fixed

Judge result for v2 (2026-11-13): opbuild failed with
`layer_norm_v3_infershape.cpp:18:10: fatal error: op_util.h: No such file or directory`.

Root cause: `npu_op_code_gen` (opbuild) copies the `*_def / *_infershape /
*_tiling` sources into a staging directory and compiles them standalone with
only CANN include paths (see the judge compile line). A project-local header
in `op_host/` is not staged, so `#include "op_util.h"` cannot resolve there —
even though in-tree builds find it next to the source. Fixed v2 missed this:
it is exactly the defect the package name (`..._opbuild_fix`) pointed at.

Fix (behaviour and performance unchanged — infershape runs on the host at
graph-compile time, never in the kernel):
- The only two helpers infershape used from `op_util.h` (`Ops::Nn::IsDimValid`,
  `Ops::Nn::GenInvalidDimMsg`, with their `ConcatString` / `GetAttrValueErrMsg`
  dependencies) are inlined verbatim into `layer_norm_v3_infershape.cpp`.
- `op_host/op_util.h` is deleted (infershape was its only user; the passing
  reference packages keep no local header in `op_host/`).
- Belt and braces: `op_host/CMakeLists.txt` now also passes
  `-I${CMAKE_CURRENT_SOURCE_DIR}` in the `npu_op_code_gen` COMPILE_OPTIONS.

Verified without CANN: the judge error was reproduced exactly (same file,
line and message) by preprocessing the v2 infershape in an isolated staging
dir; after the fix, all three opbuild sources preprocess cleanly in the same
isolation. The inlined helpers were compiled with the judge's flags
(`-std=c++11 -fPIC -D_GLIBCXX_USE_CXX11_ABI=0`) and produce output identical
to the original `op_util.h` versions. Kernel and tiling sources are
byte-identical to v2; CPU reference check still 19/19.

---

# LayerNormV3 — Fixed v2 (2026-11-12)

Goal: a package that can be submitted and aimed at TBest, learning from the
passing MultilabelMarginLoss package (same build scaffolding — verified by
diff: build.sh / CMakeLists differ only in operator name).

## Defects found in the submitted package and fixed here

1. **Stale host UT (would fail if run).** `tests/ut/op_host/test_layer_norm_v3_tiling.cpp`
   expected the OLD tiling: 16 tiling-data slots, `tileLen = floorPow2` (32),
   and a BF16 tiling key `MODE_2 = 2`. The shipped tiling produces 24 slots
   (192B ABI), resident `tileLen = Align(reduce, 64)`, and only two keys
   (fp32=1, everything else=0). The executor compares the full raw tiling
   string, so every case mismatched. All 7 expectations were recomputed from
   the tiling source (including the streaming case: tile 6464, ubBytes 260000)
   and the BF16 key corrected to 0.
2. **Kernel UT used uninitialized tiling fields.** `test_layer_norm_v3.cpp`
   filled only the first 16 fields; `rowBatch, rowPitch, paramCapacity,
   cacheParams, resident, reduceTmpBytes, auxStrideBytes, ubBytes, statScale,
   statCorrection` were whatever GmAlloc returned — yet the kernel sizes its
   UB buffers and scales its statistics from exactly those fields. Now all
   fields are set, consistent with the host plan for [4,6,8] fp32
   (tileLen 64, resident, rowBatch 4, statScale 1/64, statCorrection 64/48).
3. **Submission junk removed.** `op_host/cmake-build-debug/` (560KB of CLion
   output: a Windows CMakeCache with absolute paths, .exe compiler probes)
   and `op_host/.idea/` were inside the package. They are not part of the
   operator and risk confusing the platform build; the passing packages
   contain nothing like them. The clean tree is what gets zipped now.

## Performance change (toward TBest)

4. **Resident row batch cap 32 → 128** (`layer_norm_v3_tiling.cpp`).
   For many-row cases, each x/y DMA now carries up to 4× more rows, cutting
   per-row DMA setup cost. The existing `Fits()` check still stops at the
   first batch size whose exact UB budget does not fit, and cases with
   `blockRows + tail <= 32` (including all UT cases) are bit-identical
   plans to before. Kernel code is otherwise untouched — its resident /
   streaming structure and numerics (statScale power-of-two scaling,
   mean-correction pass, aux rounding) are already carefully tuned.

## Verified here (no NPU in this environment)
- CPU: `samples/sample.py generate` runs; all 19 generated scenario cases
  in `samples/gen/` were recomputed with `samples/reference.py` and match
  their stored golden files within the package's own tolerance rule.
- Structure: after cleanup the tree matches the passing packages' layout.
- Tiling expectations: derived by an exact port of the tiling code; the
  epsilon slot reproduces the known 1e-5f bit pattern, as a cross-check.

## Must still be done on a 910B before submitting
1. `bash build.sh -j8` (opbuild + package) — not runnable here, no CANN.
2. `bash build.sh -u` — confirm the recomputed UT expectations pass against
   the real tiling (the port is careful, but the device run is the proof).
3. `bash build.sh -e` and the platform cases; A/B the batch-cap change on a
   many-rows case (old cap 32 vs new 128) and keep it only if it wins.
