# Gather GEMM runners

This directory contains standalone benchmark runners for QuACK's grouped GEMM.
Most Hopper runners target SM90; `blackwell_gather_gemm.py` targets B200/B300
(SM10x). The indexed-gather runners use uniform Mixture-of-Experts (MoE) routing;
the Hopper table-scheduled runner also supports uneven expert lengths.

## Scripts

### `hopper_gemm_communication_bench.py`

Matched feature-cost comparisons for H100/H200 (SM90), sharing the workloads,
numerical references and timing implementation with
`blackwell_gemm_communication_bench.py`. The default compares `indexed baseline`,
`single table` (control: indexed baseline), and `multi table` (control: single table).
The indexed baseline already gathers tokens; its comparison with a single table
measures the additional table path. All variants use the same BF16 source data,
expert weights, tile, cluster, static persistence and SM cap. Multi-buffer sources
are views of the same physical allocation to control data-placement effects.

| Flag | Additional comparison |
| --- | --- |
| `--packed-baseline` | Prepacked grouped GEMM versus indexed gather; packing excluded. |
| `--inline-indices` | Four-column table traversal order, then embedded indices versus separate indices at the same order. |
| `--reordered-tables` | Single/multi-buffer tables in the same expert/M/N order, alongside the original N-group-first paths. |
| `--single-source-fast-path` | Experimental Hopper-only single-source CTA specialization versus the matching reordered multi-buffer path; implies reordered tables. |
| `--hoist-gather-addresses` | Experimental Hopper-only address hoisting for all multi-buffer CTA types versus the same reordered control; implies reordered tables. |
| `--guard-gather-copies` | Original per-row copy guards plus hoisted addresses versus address hoisting alone; implies address hoisting and reordered tables. |
| `--explicit-gather-copy` | Experimental explicit guarded `cp.async` versus the guarded hoisted control; implies guards, address hoisting and reordered tables. |
| `--pack-gather-validity` | Packed per-thread row-validity mask versus the explicit-copy control; implies explicit copies, guards, address hoisting and reordered tables. |
| `--early-gather-addresses` | Source-address preparation before pipeline acquire versus the packed-validity control; implies packed validity and its prerequisite flags. |
| `--readiness` | Already-ready single/multi-table acquire checks versus unchecked paths, including any enabled reordered tables. |
| `--stores` | TMA output, bulk rows, row scatter, unique/duplicate reductions, multiple destinations and compact N-tile-major output. |
| `--waves` | Completion barrier and GPU ready-prefix publication; implies stores. |
| `--host-ready` | Mapped-host publication versus GPU publication; implies waves. |
| `--weighted-contributions` | FP32 per-route scaling versus matching unweighted scatter/completion paths; implies stores. |
| `--swiglu` | Indexed/single-table/multi-table fused SwiGLU, without preactivation stores. |

Activate the Hopper environment and run from the repository root. First check all
variants on a small, ragged workload (these timings are not throughput results):

```bash
CUDA_VISIBLE_DEVICES=0 python run/hopper_gemm_communication_bench.py \
  --k 64 --n 272 --buffers 3 --experts 2 \
  --routes-per-buffer 129 --tokens-per-buffer 257 \
  --tile-m 128 --tile-n 128 --cluster-m 2 --sm-count 8 \
  --packed-baseline --inline-indices --single-source-fast-path --readiness --host-ready \
  --early-gather-addresses --weighted-contributions --swiglu \
  --warmup 1 --rounds 1 --repetitions 1
```

Measure gather-table and readiness overhead at a larger size:

```bash
CUDA_VISIBLE_DEVICES=0 python run/hopper_gemm_communication_bench.py \
  --k 4096 --n 1024 --buffers 16 \
  --tile-m 128 --tile-n 128 --cluster-m 2 \
  --packed-baseline --inline-indices --readiness
```

`--inline-indices` adds two steps to separate traversal order from index storage:

| Variant | Traversal | `vs control` measures |
| --- | --- | --- |
| `single table` | N group → expert → M range | Table path versus `indexed baseline`. |
| `single table reordered` | Expert → M range → N group | Order change versus `single table`, retaining four-column descriptors and separate indices. |
| `inline-index table` | Expert → M range → N group | Embedded indices versus `single table reordered`, with the same work-item order. |

Both added tables are built from the same sorted rows; source data, output row
mapping, tile geometry and launch settings are identical. Table construction is
excluded from timing. Previously, the inline row used `single table` as its control
and combined both effects; its old `vs control` percentages are not directly
comparable to the new column.

For the H200 workload with K=7168 and N=2048, run this focused comparison:

```bash
CUDA_VISIBLE_DEVICES=0 python run/hopper_gemm_communication_bench.py \
  --k 7168 --n 2048 --buffers 16 \
  --tile-m 128 --tile-n 128 --cluster-m 2 --inline-indices \
  --variants "indexed baseline" "single table" \
             "single table reordered" "inline-index table"
```

To measure only index embedding, select
`--variants "single table reordered" "inline-index table"`; the first selected
variant becomes the overall baseline. This control is also enabled by
`--inline-indices` in the Blackwell runner.

To isolate multi-buffer handling and readiness at a fixed expert/M/N order,
enable `--reordered-tables --readiness`:

| Variant | Control | `vs control` measures |
| --- | --- | --- |
| `multi table reordered` | `single table reordered` | Multi-buffer handling at the same logical work order. |
| `single reordered ready` | `single table reordered` | Single-buffer ready acquire checks at that fixed order. |
| `multi reordered ready` | `multi table reordered` | Multi-buffer ready acquire checks at that fixed order. |

```bash
CUDA_VISIBLE_DEVICES=0 python run/hopper_gemm_communication_bench.py \
  --k 7168 --n 2048 --buffers 16 \
  --tile-m 128 --tile-n 128 --cluster-m 2 --reordered-tables --readiness \
  --variants "single table reordered" "multi table reordered" \
             "single reordered ready" "multi reordered ready"
```

Omit `--variants` to include the indexed baseline and original N-group-first
single/multi tables and their ready checks. Comparing the `multi table` and
`multi table reordered` latencies then shows the multi-buffer ordering effect;
the reordered row's `vs control` remains the comparison with reordered **single**.
`--inline-indices --readiness` also enables `single reordered ready` without
requiring the multi-buffer order comparison. Both architecture entry points
support these options.

The multi-buffer sort uses the packed output M range (sums of source ranges),
so it matches single-buffer work even when tiles cross source boundaries.
Ready counters contain the full table length for both orders; these are acquire
costs with no producer delay. This experiment does not change the streaming or
completion variants, whose N-group-first order supports early column publication.

Before timing the experimental single-source optimization, run its numerical
regressions on H200. The GPU cases exercise independent source allocations,
single-source and mixed-source CTAs, empty sources/CTAs and partial tiles:

```bash
CUDA_VISIBLE_DEVICES=0 python -m unittest discover \
  -s tests -p test_hopper_single_source_fast_path.py -v
```

Then start with readiness disabled and compare the same reordered tables:

```bash
CUDA_VISIBLE_DEVICES=0 python run/hopper_gemm_communication_bench.py \
  --k 7168 --n 2048 --buffers 16 \
  --tile-m 128 --tile-n 128 --cluster-m 2 --single-source-fast-path \
  --variants "single table reordered" "multi table reordered" "multi single-source fast"
```

`--single-source-fast-path` is opt-in and implies `--reordered-tables`. The new
`multi single-source fast` variant uses `multi table reordered` as its control:
source allocations, indices, table contents, traversal, tile geometry and launch
settings are identical. Only that new variant passes
`gather_single_source_fast_path=True` to GEMM; existing variants retain the
original implementation.

For a CTA whose valid rows all come from one source buffer, the experimental
loader resolves that source once per loader warp. It then reads the source's
indices directly, bypassing the per-row source scan and shared row-pointer
exchange with its two barriers. Mixed-source and empty CTAs use the original
path. Partial CTAs can use the optimization when all their valid rows share a
source. The runner prints table-derived counts of eligible, mixed and empty CTA
work tiles, including N-group expansion, before numerical validation and timing.

The optimized variant and its control have readiness checks disabled, including
when `--readiness` enables separate ready-check variants. The specialization applies
only to this plain Hopper GEMM variant; `--swiglu` can still add the independent,
unmodified activation variants. The CLI rejects Blackwell and `--baseline-only`
combinations. It does not change streamed table publication. No speedup is assumed:
use the new row's `vs control` result after numerical checks pass on H200.

The separate `--hoist-gather-addresses` experiment targets address calculations
inside the gather loader's K loop. It precomputes each lane's row base outside
that loop and computes a common K offset before the per-row copy predicates.
Source selection, shared row-pointer exchange and validity predicates are
preserved, including mixed-source CTAs and partial M/K tiles. This experiment
does not enable the single-source optimization.

Run the numerical regressions on H200 before the address-hoisting comparison:

```bash
CUDA_VISIBLE_DEVICES=0 python -m unittest discover \
  -s tests -p test_hopper_single_source_fast_path.py -v

CUDA_VISIBLE_DEVICES=0 python run/hopper_gemm_communication_bench.py \
  --k 7168 --n 2048 --buffers 16 \
  --tile-m 128 --tile-n 128 --cluster-m 2 --hoist-gather-addresses \
  --variants "single table reordered" "multi table reordered" "multi hoisted addresses"
```

The `multi hoisted addresses` variant passes `gather_hoist_addresses=True`; its control
is `multi table reordered`, using identical source allocations, indices, table
contents, traversal and launch settings. Both have readiness disabled. The
flag implies `--reordered-tables`, rejects Blackwell and `--baseline-only`, and
can coexist with `--single-source-fast-path` to add separate experimental rows.
SwiGLU and ready-check variants remain independent and unmodified. This is an
opt-in code-generation experiment, with no speedup claim: validate values, read
its `vs control` latency, and inspect generated instructions on the target GPU.

`--guard-gather-copies` adds `multi hoisted guarded`, controlled by
`multi hoisted addresses`. Both use the same hoisted row bases and K offset;
the new variant retains the original per-row validity guard around each copy.
It passes `gather_hoist_addresses=True` and `gather_guarded_copies=True`, with
single-source specialization and readiness checks disabled. Inputs, table order,
geometry and all other launch settings match. Mixed-source and partial-tile
handling remain supported. This is an experimental code-generation comparison,
with no speedup claim.

`--explicit-gather-copy` adds `multi explicit copy`, controlled by
`multi hoisted guarded`. It uses explicit guarded `cp.async` operations with
the same hoisted source-address formula, source selection, row validity and
K-tail checks. The change aims to share the destination-stage address calculation
across row copies; whether that becomes one calculation in SASS must be checked
on H200. Mixed-source and partial tiles remain supported. This variant
passes `gather_explicit_copy=True`, together with `gather_hoist_addresses=True`
and `gather_guarded_copies=True`; single-source specialization and readiness stay
disabled. This is opt-in and makes no speedup claim.

`--pack-gather-validity` adds `multi packed validity`, controlled by
`multi explicit copy`. During setup for each CTA work tile, it packs each
thread's row validity into a mask before adding lane offsets to the row pointers.
The K-loop copy guards read those bits. The goal is to retain only adjusted row
pointers and the mask across K iterations, so raw pointers need not remain live
solely for validity checks. This is a representation experiment, not a register
budget change; the compiler's resulting liveness and SASS must be checked on H200.

This variant passes `gather_packed_validity=True`, together with the
three explicit/guarded/hoisted copy flags. It uses the same inputs, table order,
geometry, source-address formula and mixed/partial-tile checks as its control.
Single-source specialization and readiness checks remain disabled. Existing
variants keep their previous implementations, and no speedup is assumed.

`--early-gather-addresses` adds `multi early addresses`, controlled by
`multi packed validity`. It uses the existing `prefetch_A` hook to prepare source
addresses before `producer_acquire`; all actual copies remain after acquire.
This tests whether earlier address calculation can hide address latency while
preserving the same source formula, packed validity, mixed/partial-tile checks,
copy order, inputs, table order and launch settings. The new variant passes
`gather_early_addresses=True` with the four packed/explicit/guarded/hoisted flags.
Single-source specialization and readiness checks remain disabled, and register
budgets are unchanged. The compiler may sink the calculations back or introduce
spills as pointer lifetimes grow. Inspect SASS and resource usage to confirm the
scheduling change before interpreting timing; no speedup is assumed.

Run the numerical suite first, then compare 8 and 16 input buffers with 32768
total routes and 32768 source tokens across all seven variants in each invocation:

```bash
CUDA_VISIBLE_DEVICES=0 python -m unittest discover \
  -s tests -p test_hopper_single_source_fast_path.py -v

for input_buffers in 8 16; do
  CUDA_VISIBLE_DEVICES=0 python run/hopper_gemm_communication_bench.py \
    --k 7168 --n 2048 --experts 8 --buffers "$input_buffers" \
    --routes-per-buffer "$((32768 / input_buffers))" \
    --tokens-per-buffer "$((32768 / input_buffers))" \
    --tile-m 128 --tile-n 128 --cluster-m 2 --early-gather-addresses \
    --variants "single table reordered" "multi table reordered" \
               "multi hoisted addresses" "multi hoisted guarded" \
               "multi explicit copy" "multi packed validity" "multi early addresses" || break
done
```

`--guard-gather-copies` implies `--hoist-gather-addresses` and `--reordered-tables`;
`--explicit-gather-copy` additionally implies `--guard-gather-copies`;
`--pack-gather-validity` implies `--explicit-gather-copy`; and
`--early-gather-addresses` implies `--pack-gather-validity`. These options reject
Blackwell and `--baseline-only`, and can coexist with other feature flags without
changing their variants. Read each row's `vs control` against its named control
within the same invocation. The loop fixes total workload size across buffer
counts but constructs routing separately for each.

For focused instruction profiling on H200, collect the checked, warmed call in
the `quack_profile` NVTX range and export both details and SASS:

```bash
for input_buffers in 8 16; do
  CUDA_VISIBLE_DEVICES=0 ncu --nvtx --nvtx-include "quack_profile/" \
    --set full \
    -o "run/hopper_early_b${input_buffers}" \
    python run/hopper_gemm_communication_bench.py \
    --k 7168 --n 2048 --experts 8 --buffers "$input_buffers" \
    --routes-per-buffer "$((32768 / input_buffers))" \
    --tokens-per-buffer "$((32768 / input_buffers))" \
    --tile-m 128 --tile-n 128 --cluster-m 2 --early-gather-addresses \
    --profile-variant "multi early addresses" || break

  ncu --import "run/hopper_early_b${input_buffers}.ncu-rep" \
    --page details --print-details all \
    > "run/hopper_early_b${input_buffers}_details.txt"
  ncu --import "run/hopper_early_b${input_buffers}.ncu-rep" \
    --page source --print-source sass \
    > "run/hopper_early_b${input_buffers}_sass.txt"
done
```

The report exports use the [Nsight Compute CLI output pages](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#console-output).
Use the interleaved graph comparison above for latency measurements. Compare the
new SASS with the packed-validity control, checking address placement relative to
acquire, copy order, register usage and spills; instruction counts alone do not
establish an improvement.

Measure down-like stores, completion and weighting:

```bash
CUDA_VISIBLE_DEVICES=0 python run/hopper_gemm_communication_bench.py \
  --k 512 --n 4096 --buffers 16 \
  --tile-m 128 --tile-n 128 --cluster-m 2 \
  --packed-baseline --host-ready --weighted-contributions
```

Hopper defaults to `--pingpong` for **every** variant, including controls. Use
`--no-pingpong` to compare cooperative kernels in a separate invocation; wave
barriers and ready publication require pingpong. `--tile-k` optionally pins the
K tile. Hopper's `tile-m` is the per-CTA row count; table spans and inline index
slots use `tile_m * cluster_m`. Blackwell's two-CTA geometry is different, so do
not copy its wide tile settings. Blackwell-only bulk-SMEM and trace overrides
are not accepted by the Hopper entry point. No cache override is needed here.

`--sm-count` caps all variants equally, including SwiGLU. Wave group size must
divide the actual resident cluster count. `--n` is the full projection width;
SwiGLU writes `N/2` columns, so plain-versus-SwiGLU timing includes both activation
and the changed output-store volume. Fused table variants have fused controls.

Each variant checks numerical values against an FP32 PyTorch reference on repeated
eager calls and after CUDA graph replay. Launches are interleaved individually,
with rotated order and GPU backlog. Output reports median microseconds, useful
GEMM TFLOPS, baseline drift, `time/base`, and
`vs control = 100 * (variant_us / control_us - 1)`.
For a focused table comparison, append
`--variants "indexed baseline" "single table" "multi table"`.
`--profile-variant "single table"` exposes one checked, warmed eager call inside
the `quack_profile` NVTX range for profiling.

Packing, metadata/weight preparation, output zeroing and mapped-host resets are
excluded. Mandatory wave-counter reset remains timed. Ready checks have all rows
available; producer stalls, CPU polling, communication and concurrent combine
are not measured. Use the streaming/proxy runners for those costs.

Host numerical regressions and Hopper-only GPU checks can also be run with:

```bash
python -m unittest discover -s tests -p test_hopper_communication_bench.py -v
```

The GPU cases skip on machines without SM90. H200 compilation, correctness and
throughput must be verified on the remote GPU; local CPU checks do not establish
GPU correctness or performance.

### `blackwell_gather_gemm.py`

The Blackwell counterpart of the indexed Hopper gather runner. It shares input
preparation, per-expert FP32 numerical references, and CUDA-graph timing with
`hopper_gather_gemm.py`. It uses `A_idx` and `cu_seqlens_m`, with `cluster_n=1`
and no A/B swapping. The runner constructs routing metadata automatically;
there is no need to pass `--varlen_m` or `--gather_A`.

```bash
CUDA_VISIBLE_DEVICES=0 python run/blackwell_gather_gemm.py \
    --tokens 8192 --hidden 2048 --output-dim 7168 \
    --experts 1 --routes 8192 \
    --tile-m 256 --tile-n 256 --cluster-m 2 \
    --warmup 20 --iterations 100 --timing-samples 5
```

The default gather loader uses `cp.async`. Add `--use-tma-gather` (alias
`--use_tma_gather`) to use Blackwell TMA gather4 with the same routing and math.
Dynamic persistent scheduling is enabled by default; use
`--no-dynamic-persistent` to compare static scheduling. Both modes use the
SM100-family kernel, including on B300 devices reporting compute capability 10.3.

Fused activations and an optional expert down projection are also available:

```bash
CUDA_VISIBLE_DEVICES=0 python run/blackwell_gather_gemm.py \
    --tokens 4096 --hidden 2048 --output-dim 4096 \
    --experts 8 --routes 8192 --activation swiglu --down-projection \
    --use-tma-gather --warmup 20 --iterations 100 --timing-samples 5
```

For SwiGLU, the up weights have shape `[E, K, 2N]`; the activation output is
`[R, N]`, and the down projection produces `[R, K]`. The down GEMM reads the
expert-contiguous up output without gathering again. Output is not scattered
or combined back into token order. Reported effective TFLOPS counts the up GEMM
(including both gated projections) and, when enabled, the down GEMM; elapsed
time also includes the fused activation. `--iterations` counts launches here,
not milliseconds. Graph timing reuses the same buffers and excludes routing,
compilation, warmup, and numerical validation.

Hopper-only `--pingpong`, bulk-row stores, gather/scatter work tables, and
streamed table readiness are not exposed by this runner. Numerical GPU coverage:

```bash
CUDA_VISIBLE_DEVICES=0 python -m pytest tests/test_blackwell_gather_runner.py -q
```

### `hopper_gather_gemm.py`

Benchmarks the fused gather-A path. The GEMM receives the original token tensor
`X` and the routing indices `A_idx`, then gathers rows of `X` while executing the
GEMM through QuACK's `cp.async` gather path.

Tensor shapes are:

- `X`: `[T, K]`
- `W`: `[E, K, N]`
- `A_idx`: `[R]`
- `cu_seqlens_m`: `[E + 1]`
- output: `[R, N]`

### `hopper_pregather_gemm.py`

Benchmarks the non-fused counterpart. Before timing begins, it materializes
`A = X[A_idx]` as a contiguous `[R, K]` tensor. The timed grouped GEMM reads
this tensor through the ordinary TMA A-load path.

The reported time **does not include** the pre-gather operation. Consequently,
this runner measures the GEMM after pre-gathering, not the full pre-gather plus
GEMM pipeline. Keep this distinction in mind when comparing the two scripts.

This runner and its `prepare_grouped_inputs` / `make_launch` helpers also support
SM100/B300, including the RDMA proxy down projection. Device capability selects
the per-CTA row geometry; Blackwell requires `pingpong=False`. Wave barriers use
the same device-specific resident cluster count and optional `--sm-count` as the
kernel. On Blackwell, the optional `--bulk-smem-padding 16 --bulk-smem-cols 128
--bulk-smem-buffers 1 --bulk-store-warps 4` selects a cached, per-call specialization.
These values are candidates to benchmark, not new defaults. Do not use the
process-global benchmark override contexts in embedded workers.

Run `python -m pytest -q run/test_proxy_gemm_integration.py -x` on B300 to check
the actual shared-helper up/down composition with numerical references, repeated
iterations, compact scatter reductions, mapped-host readiness and a concurrent
GPU consumer. See the repository README for configuration/cache details and the
RDMA_CPU_Proxy README for the two-node launch protocol.

`prepare_grouped_inputs(..., identity_row_indices=indices[:routes])` borrows a
contiguous int32 vector on the input device. Its values must be the packed row
numbers from zero through `routes - 1`. The caller orders the fill before the
GEMM and keeps the values immutable through the last reader. Several launches
can share prefixes of the same reserve. Omitting the argument creates the
identity vector during input preparation.

`prepare_grouped_inputs(..., route_weights=weights)` accepts an optional contiguous
FP32 `[routes]` tensor for the non-streaming four-column down gather table. Its
entries follow logical routed input rows, before scatter; `make_launch` retains
the tensor and passes it to the fused epilogue. Each FP32 down accumulator is
multiplied by its row weight before output conversion and `bulk_rows_reduce`.
Weights are applied once; ready-gated consumers continue adding partial results.
Omitting the tensor retains the existing unweighted specialization. Keep the
tensor alive and update packed values when the upstream row order changes.

With external output buffers, a producer can pass `scatter_row_addresses=` to
`prepare_grouped_inputs` in place of `scatter_mapping=`. Use contiguous CUDA
int64 storage on the input device, shaped `[routes, 2]` for N-tile-major output
(address and tile stride in bytes) or `[routes]` for row-major output. The
producer must validate the destinations, retain the output buffers and order
its address upload before GEMM reads the table. This path leaves the logical
reference mapping with the producer.

The proxy integration test includes distinct weights, all-zero completion and
all-one equivalence to the unweighted reference with repeated launches and
per-call bulk store settings. On each Hopper and Blackwell machine also run the
RDMA worker composition suite, which exercises streamed multi-source SwiGLU,
changed arrival order, GPU mapping and CPU-style metadata publication, an empty
source, compact scatter reduction, and concurrent combine:

```bash
cd "$PROXY_ROOT"
QUACK_ROOT="$QUACK_ROOT" CUDA_VISIBLE_DEVICES=0 timeout 3600 python -m unittest discover \
  -s tests -p test_worker_composition.py -v
```

That suite's independent full-composition reference starts from original source
token/expert/weight assignments and both GEMM matrices, not from packed mapping.
`test_cpu_scatter_cuda` in the native proxy separately checks the actual CPU
publisher and metadata copy ordering. Two-node execution remains necessary to
validate GPUDirect visibility and communication/combine overlap.

### Weighted epilogue overhead on Blackwell

Add `--weighted-contributions` to `blackwell_gemm_communication_bench.py` to
compare fused FP32 route scaling against the matching unweighted paths. It
implies `--stores`; `--waves` and `--host-ready` enable additional weighted
completion/publication pairs. Existing variants and defaults are unchanged.

| Weighted variant | Unweighted control |
| --- | --- |
| `weighted scatter add` | `scatter add` |
| `weighted compact scatter` | `compact scatter add` |
| `weighted wave barrier` | `wave barrier` |
| `weighted GPU ready` | `GPU ready prefix` |
| `weighted host ready` | `host ready prefix` |

The `vs control` column is the added route-scaling latency:
`100 * (weighted_us / unweighted_us - 1)`. Both variants use identical input
data, expert matrices, gather table, destination mapping, geometry, bulk store
settings, and completion protocol. Outputs and ready counters are independent.
The reference multiplies the FP32 GEMM result before BF16 conversion, then sums
the converted contributions. Numerical and completion checks run before timing
and after graph replay.

The benchmark's existing synthetic routing pairs rows into duplicate output
destinations. A private seed (`5678`) generates fixed positive FP32 route weights,
normalized over each destination's complete route group before output-buffer
partitioning. This is synthetic two-contribution data, not the proxy's top-k
router. The same packed vector is reused by every weighted variant and iteration.
Generation, normalization, route packing, output zeroing, and mapped-host flag
resets are excluded from timing. Wave variants include their mandatory GPU
counter reset in both calls. Graphs interleave launches and rotate variant order;
check the reported baseline drift and repeat on an idle GPU.

First exercise partial M/N tiles and a singleton destination on the remote GPU:

```bash
QUACK_CACHE_ENABLED=0 CUDA_VISIBLE_DEVICES=0 \
python run/blackwell_gemm_communication_bench.py \
  --k 64 --n 520 --buffers 3 --experts 2 \
  --routes-per-buffer 129 --tokens-per-buffer 257 \
  --tile-m 256 --tile-n 512 --cluster-m 2 \
  --host-ready --weighted-contributions \
  --bulk-smem-padding 16 --bulk-smem-cols 128 \
  --bulk-smem-buffers 1 --bulk-store-warps 4 \
  --warmup 1 --rounds 1 --repetitions 1
```

Then run the full comparison with the requested workload:

```bash
QUACK_CACHE_ENABLED=0 CUDA_VISIBLE_DEVICES=0 \
python run/blackwell_gemm_communication_bench.py \
  --k 1024 --n 7168 --buffers 16 \
  --tile-m 256 --tile-n 512 --cluster-m 2 \
  --packed-baseline --host-ready --weighted-contributions \
  --bulk-smem-padding 16 --bulk-smem-cols 128 \
  --bulk-smem-buffers 1 --bulk-store-warps 4
```

For a focused comparison of just the two host-ready paths, append
`--variants "host ready prefix" "weighted host ready"` to that command.
To isolate scaling without completion/publication, instead append
`--variants "compact scatter add" "weighted compact scatter"`.
For the proxy's model-shaped down projection, change `--k 1024` to `--k 2048`;
keep all other settings identical within the comparison. An optional
`--sm-count 128` caps both paths equally.

`QUACK_CACHE_ENABLED=0` is still required by this standalone benchmark's existing
bulk override context managers. Route weighting itself supports normal caching;
the production per-call bulk configuration is unchanged. These measurements
exclude weight preparation, communication, and concurrent combine. They measure
the GEMM path, not full proxy overhead.

CPU reference/argument regression checks (PyTorch required; no CUDA/CuTe):

```bash
python -m unittest discover -s tests -p test_blackwell_weighted_bench.py -v
```

### `hopper_gather_table_gemm.py`

Benchmarks the new Hopper table-scheduled gather-A path. It passes no
`cu_seqlens_m`; instead, a GPU-resident contiguous int32 `[Q, 4]` table stores
`(expert_id, route_start, route_end, cid_n_base)`. Each row expands to
`x = min(max_swizzle_size, ceil(N / tile_N))` consecutive AlongN work IDs.
The runner distributes routes near-evenly across experts, including true
varlen-M when `R` is not divisible by `E`.

It also has an opt-in multi-buffer mode. Each `X_j` and `A_idx_j` is a
separate CUDA allocation, and the kernel gathers from them directly without
materializing `torch.cat(X_j)`:

```bash
python run/hopper_gather_table_gemm.py --multi-buffer-gather \
    --num-input-buffers 3 --tokens-per-buffer 4096 \
    --routes-per-buffer 8195 --hidden 4096 --output-dim 4096 --experts 8
```

The multi-buffer work table has shape `[Q, 2 + 2*b]`, with rows
`(expert_id, cid_n_base, start_0, end_0, ..., start_b-1, end_b-1)`. Output is
expert-major, with routes ordered by input-buffer index inside each expert.
`--round-robin-m-clusters` changes only the scheduling order: all N-group rows
for an expert/M-cluster stay consecutive, and those bundles are interleaved
across experts. It can be combined independently with
`--balanced-multi-buffer-gather`, which controls route allocation within each
M-cluster rather than bundle ordering.

All runners exclude kernel compilation, warmup, CUDA graph capture, and the
correctness check from the reported kernel time.

### `hopper_pooled_gather_table_gemm.py`

Run `python run/hopper_pooled_gather_table_gemm.py` on Hopper to time the
single-buffer kernel with eight logical sources in one X allocation. The
defaults match the multi-buffer run with 2,048 tokens and 4,096 routes per
source, 16 experts, K = 7,168, N = 2,048 and a cooperative 128×256 tile.
It uses the same per-source sampling and tile order. Before timing, it rebases
each source's token IDs into X and builds the four-column work table. The
reference checks the result using the original local IDs and logical X slices.

### `hopper_stream_gather_table_gemm.py`

Runs the single- or multi-buffer table kernel while `run/cpu_proxy/stream_gather_proxy`
streams the gather table from CUDA-pinned CPU memory into a poisoned HBM table
allocation. The proxy publishes the number of ready table rows after
every copy batch. Before reading row `i`, lane 0 of the scheduler warp waits for
`ready_rows[0] >= i + 1`; it then broadcasts the row through the existing
scheduler path. All GEMM, gather, and epilogue behavior is otherwise unchanged.

To run an independent copy on each of eight local GPUs, use `torchrun`:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=8 \
    --log-dir logs/stream_gather --tee 3 \
    run/hopper_stream_gather_table_gemm.py --proxy-mode thread \
    --multi-buffer-gather --balanced-multi-buffer-gather --round-robin-m-clusters \
    --num-input-buffers 16 --tokens-per-buffer 2048 --routes-per-buffer 4096 \
    --hidden 4096 --output-dim 1024 --tile-m 128 --tile-n 128 --experts 8 \
    --warmup 5 --iterations 10 --timing-samples 5 --pingpong --activation swiglu \
    --flush-entries 1000 --flush-interval-us 5 --flag-update-mode memcpy \
    --down-projection2 --down-combine-in-place --down-n-tile-major-output \
    --down-tile-m 128 --down-tile-n 128 --down-pingpong \
    --down-gather-table --down-gather-table-expert-waves --down-max-swizzle-size 1 \
    --down-gather-table-wave-barrier --down-gather-table-publish-ready --trace-down-ready
```

The launcher's `LOCAL_RANK` selects the CUDA device for both the kernel and its
proxy, overriding `--device`. Plain `python` launches still use `--device` (default
0). Device indices refer to the `CUDA_VISIBLE_DEVICES` ordering; set that variable
and reduce `--nproc-per-node` to run on a subset. `--tee 3` labels console output
by worker and saves each worker's stdout/stderr under the log directory.

With `--proxy-mode thread`, this creates eight Python worker processes, each with
its own CPU proxy thread, GPU buffers, correctness checks, and timing results.
All dimensions and the expert count apply **per GPU**. No process group, inter-GPU
data exchange, or iteration barriers are used; workers progress independently,
so the results are not a synchronized eight-GPU throughput measurement.

Build the C++ proxy first:

```bash
cmake -S run/cpu_proxy -B run/cpu_proxy/build
cmake --build run/cpu_proxy/build -j
```

Single-buffer gather is the default and uses `--tokens` and `--routes`:

```bash
python run/hopper_stream_gather_table_gemm.py --proxy-mode thread \
    --tokens 4096 --routes 8195 --hidden 4096 --output-dim 4096 --experts 8 \
    --flush-entries 2 --flush-interval-us 10
```

Both proxy modes also support `--activation` and `--down-projection` in single-buffer
mode. Rebuild both proxy artifacts after updating from a multi-buffer-only version.
The `--num-input-buffers`, `--tokens-per-buffer`, and `--routes-per-buffer` options
apply only with `--multi-buffer-gather`.

For multiple buffers:

```bash
python run/hopper_stream_gather_table_gemm.py --multi-buffer-gather \
    --num-input-buffers 3 --tokens-per-buffer 4096 \
    --routes-per-buffer 8195 --hidden 4096 --output-dim 4096 --experts 8 \
    --flush-entries 2 --flush-interval-us 10 --flag-update-mode memcpy
```

For single-buffer indexed gather, add `--indexed-gather`:

```bash
python run/hopper_stream_gather_table_gemm.py --indexed-gather --proxy-mode thread \
    --tokens 4096 --routes 8195 --hidden 4096 --output-dim 8192 \
    --tile-m 128 --tile-n 128 --pingpong \
    --flush-entries 50 --flush-interval-us 5
```

Indexed mode works with both proxy modes and with activation/down projection.
It streams `[expert, n_base, output_start, output_end, token_0, ...]` rows with
`tile_m * cluster_m` token slots and `-1` tail padding. Output uses the explicit
packed ranges, with no padding between experts. It cannot be combined with
`--multi-buffer-gather`, balanced allocation, or round-robin scheduling.
Rebuild the proxy executable and shared library after updating the sources.

To run the C++ producer on a worker thread in the Python process, add:

```bash
python run/hopper_stream_gather_table_gemm.py --multi-buffer-gather \
    --proxy-mode thread --flush-entries 2 --flush-interval-us 20
```

Thread mode loads `run/cpu_proxy/build/libstream_gather_proxy_thread.so`, uses
the PyTorch table and readiness pointers directly, and creates its private CUDA
stream in PyTorch's primary CUDA context. It therefore needs neither CUDA IPC,
MPS, nor `--dma-kick-bytes` to avoid cross-context scheduling. The shared
library owns one persistent native C++ worker thread, so Python can wait for
the QuACK kernel concurrently.

Use `--flag-update-mode stream-write` to publish the flag with
`cuStreamWriteValue32` instead. The default `memcpy` mode uses
`cudaMemcpyAsync`. In both modes, row copies and flag writes share the proxy's
nonblocking CUDA stream, so observing a prefix also orders the corresponding
table data before the scheduler's system-scope acquire load.

The proxy prepares its pinned table once and stays alive across warmup and
timed launches. Before each launch, Python poisons the old HBM rows, resets the
ready count, and launches the persistent kernel while the proxy is idle. Timing
starts immediately before `GO` (when the proxy is about to issue its first
batch) and ends when the GroupedGEMM finishes. Proxy startup and table
construction are excluded; table transfer, configured inter-batch delays,
scheduler polling, and GEMM are included. CUDA graphs are not used for this
external-producer protocol.

In the default process mode, the proxy is a separate CUDA process. On systems
without CUDA MPS, sufficiently small HtoD copies can take CUDA's front-end
inline path and wait behind the persistent kernel's CUDA context. Use thread
mode or run process mode under MPS for true overlap. As a diagnostic or
fallback, pass `--dma-kick-bytes 65536`; the proxy then issues one 64 KiB scratch
HtoD transfer before each flush sequence. The scratch copy is timed but does
not alter the ready-row prefix.

## Requirements

- Hopper scripts: an NVIDIA GPU with compute capability 9.x (for example, H100);
  `hopper_pregather_gemm.py` and its shared helpers also accept 10.x (B200/B300)
- `blackwell_gather_gemm.py`: an NVIDIA B200/B300 GPU with compute capability 10.x
- A working CUDA-enabled PyTorch installation
- QuACK installed from this repository

From the repository root, a development installation can be created with:

```bash
pip install -e '.[dev]'
```

Run the scripts from the repository root so the commands and imports below
resolve consistently.

## Running the benchmarks

Run the fused gather benchmark with its default settings:

```bash
python run/hopper_gather_gemm.py
```

Run the pre-gathered benchmark with the same settings:

```bash
python run/hopper_pregather_gemm.py
```

To use global serpentine column-group traversal with expert work waves:

```bash
python run/hopper_pregather_gemm.py --gather-table --gather-table-expert-waves \
    --tile-m 128 --tile-n 128 --cluster-m 2 --max-swizzle-size 1
```

This mode fills each logical wave with the current expert, borrowing from its
later column groups as necessary. Only after exhausting all of that expert's
work may the next expert share the wave. Already assigned work is skipped on
subsequent serpentine passes. The wave size is the launched persistent-cluster
count, which must be divisible by the effective swizzle size; otherwise the
runner raises an error. Logical waves do not synchronize clusters on the GPU.
The flag takes precedence over `--gather-table-n-group-major` if both are set.
Without the new flag, existing table orderings are unchanged.

To order the output stores of successive waves, add `--gather-table-wave-barrier`:

```bash
python run/hopper_pregather_gemm.py --gather-table --gather-table-expert-waves \
    --gather-table-wave-barrier --pingpong --epilogue-store bulk_rows \
    --tile-m 128 --tile-n 128 --cluster-m 2 --max-swizzle-size 1
```

This requires expert-wave scheduling, `bulk_rows` or `bulk_rows_reduce`, and
pingpong on Hopper (disable pingpong on Blackwell). Each store-warp lane waits for its tile's global writes to
complete. After a warp synchronization, one lane increments a GPU-scope release
counter once per CTA tile, even for an entirely predicated tile. Before the next
wave enters its epilogue, it acquire-waits for all preceding-wave CTA tiles.
Operand loading and MMA may still overlap across waves. Global-memory completion
does not mean a physical flush past L2 or establish an RDMA notification protocol.

The barrier path uses a cooperative CUDA launch with PDL disabled, ensuring that
waiting CTAs do not prevent other participants from running. CUDA rejects a grid
that cannot meet cooperative-launch residency requirements; there is no fallback
to an ordinary spinning launch. The counter is private to the runner's launch
closure and reset on the same stream before **every** GEMM, including each
invocation inside CUDA Graph capture/replay. Counter reset and barrier overhead
are included in the reported time. Output zeroing for `bulk_rows_reduce` remains
excluded as before. Expect reduced overlap and sensitivity to the slowest CTA.

The low-level `quack.gemm.gemm` API enables this behavior with
`wave_store_counter=counter`, where `counter` is a separate contiguous CUDA
`torch.int32` tensor of shape `[1]`. The API resets it on every launch and leaves
the completed CTA-tile count there afterward. Do not share the workspace between
concurrent invocations. This initial implementation accepts only static,
single-buffer, non-streaming four-column gather tables with bulk stores (pingpong on SM90).
At this level the barrier works for any table order, not only expert-wave order.

Hopper numerical regression checks (including partial waves and graph replay):

```bash
pytest tests/test_gemm_wave_store_barrier.py -x
```

Run the table-scheduled fused gather benchmark:

```bash
python run/hopper_gather_table_gemm.py
python run/hopper_gather_table_gemm.py --pingpong --tile-m 64 --tile-n 256
python run/hopper_stream_gather_table_gemm.py --multi-buffer-gather
```

An explicit example suitable for comparing their reported GEMM times is:

```bash
python run/hopper_gather_gemm.py \
    --tokens 4096 --hidden 4096 --output-dim 4096 \
    --experts 8 --routes 8192 \
    --warmup 5 --iterations 100 --timing-samples 5

python run/hopper_pregather_gemm.py \
    --tokens 4096 --hidden 4096 --output-dim 4096 \
    --experts 8 --routes 8192 \
    --warmup 5 --iterations 100 --timing-samples 5

python run/hopper_gather_table_gemm.py \
    --tokens 4096 --hidden 4096 --output-dim 4096 \
    --experts 8 --routes 8195 \
    --warmup 5 --iterations 100 --timing-samples 5
```

The first run of a new configuration may pause while QuACK compiles a
specialized kernel. Each script prints the median per-kernel time, all timing
samples, effective throughput, and correctness-check result.

Use `--help` to see the command-line interface directly:

```bash
python run/hopper_gather_gemm.py --help
python run/hopper_pregather_gemm.py --help
python run/hopper_gather_table_gemm.py --help
python run/hopper_stream_gather_table_gemm.py --help
```

## Runtime parameters

The original fused and pre-gathered scripts accept the same parameters. The
table runner accepts the applicable static-persistent subset and permits
`--routes` values not divisible by the expert count. Its ping-pong mode uses
the SM90 ping-pong tile limits: tile M must be 64, 128, or 192, and the maximum
tile N is respectively 256, 208, or 128.

| Parameter | Default | Description |
| --- | ---: | --- |
| `--tokens`, `-T` | `4096` | Number of rows in the source token tensor (`T`). |
| `--hidden`, `-K` | `4096` | Input/hidden dimension (`K`). |
| `--output-dim`, `-N` | `4096` | GEMM output dimension (`N`). |
| `--experts`, `-E` | `8` | Number of experts (`E`). |
| `--routes`, `-R` | `8192` | Total routed token assignments (`R`). Must be divisible by `--experts`. |
| `--multi-buffer-gather` | off | Read separate `X_j`/`A_idx_j` allocations through the wider gather table. |
| `--num-input-buffers` | `2` | Number of input buffers in multi-buffer mode. |
| `--tokens-per-buffer` | `--tokens` | Number of rows in each `X_j`. |
| `--routes-per-buffer` | `--routes` | Number of entries in each `A_idx_j`. |
| `--dtype` | `bf16` | Input/output dtype: `bf16` or `fp16`. |
| `--device` | `0` | CUDA device index. |
| `--seed` | `0` | Random seed used to create inputs and routing. |
| `--tile-m` | `256` | GEMM M tile size. |
| `--tile-n` | `256` | GEMM N tile size. |
| `--tile-k` | automatic | GEMM K tile size; QuACK selects it when omitted. |
| `--cluster-m` | `2` | Thread-block cluster extent along M. N and K cluster extents are fixed at 1. |
| `--max-swizzle-size` | `8` | Maximum persistent tile-scheduler swizzle size. |
| `--pingpong` | off | Enable the ping-pong kernel schedule. |
| `--routing-with-replacement` | off | Permit a token to be selected multiple times for one expert. |
| `--warmup` | `5` | Number of untimed warmup launches. |
| `--iterations` | `100` | Number of GEMM launches in each timing sample. |
| `--timing-samples` | `5` | Number of timing samples used to calculate the median. |
| `--no-cuda-graph` | off | Use ordinary batched launches instead of CUDA graph replay. This is less reliable for short kernels. |
| `--skip-check` | off | Skip comparison against the float32 PyTorch reference. |
| `--atol` | `0.03` | Absolute tolerance for the correctness check. |
| `--rtol` | `0.001` | Relative tolerance for the correctness check. |

The streaming runner accepts the table runner's parameters and additionally
accepts `--flush-entries` (default `1`), `--flush-interval-us` (default `10`),
`--flag-update-mode {memcpy,stream-write}`, `--dma-kick-bytes` (default `0`),
`--proxy-mode {process,thread}` (default `process`), `--proxy-binary`, and
`--thread-proxy-library`. It requires `--multi-buffer-gather`.

Routing is uniform: every expert receives `R / E` assignments. Without
`--routing-with-replacement`, `R / E` cannot exceed `T`. A token is still
allowed to appear under different experts, as in top-k MoE routing.

For more stable timing of short kernels, CUDA graphs are enabled by default.
Use identical shapes, dtypes, kernel settings, and timing settings when
comparing the two runners.

### Direct token indices in the Hopper gather table

`hopper_gather_table_gemm.py --indexed-gather` enables a single-buffer table of
shape `int32[Q, 4 + tile_m * cluster_m]`. Each row is
`(expert_id, cid_n_base, output_start, output_end, token_idx_0, ..., token_idx_{C-1})`, where
`C = tile_m * cluster_m`. Token indices directly address `X[T, K]` and may be
nonconsecutive or repeated. With the same `--seed` and other input options,
both modes generate identical X, weights, and per-expert routing. Each indexed
entry embeds exactly `A_idx[route_start:route_end]` from its corresponding legacy
entry; enabling the flag does not resample tokens. Table ordering differs between modes; both have packed output. Valid indices must be in `[0, T)`; partial tiles
have a valid prefix followed by `-1` padding.

All N groups for an M-cluster must appear consecutively, in increasing
`cid_n_base` order (`0, x, 2*x, ...`), where
`x = min(max_swizzle_size, ceil(gemm_N / tile_n))`. These rows must carry the
same expert, output range, and token indices. Each bundle writes only
`[output_start, output_end)`. Experts remain consecutive with no output padding,
including for the optional down projection.
For gated activations, `gemm_N` is the preactivation width, twice `output_dim`.

The Python GEMM APIs select this format by its table width. They still require
an `A_idx` vector with the actual output length for sizing, but the kernel does
not read its values. The runner keeps it for reference checks.
`--indexed-gather` cannot be combined with `--multi-buffer-gather`. Without
this flag, the existing four-column table and packed output behavior remain.

```bash
python run/hopper_gather_table_gemm.py --indexed-gather \
    --tokens 257 --routes 421 --experts 3 --hidden 80 --output-dim 768 \
    --tile-m 64 --tile-n 128 --cluster-m 2 --max-swizzle-size 2 --pingpong

python run/hopper_gather_table_gemm.py --indexed-gather \
    --tokens 257 --routes 421 --experts 3 --hidden 80 --output-dim 768 \
    --tile-m 64 --tile-n 128 --cluster-m 2 --max-swizzle-size 2 --pingpong \
    --activation swiglu --down-projection

pytest tests/test_gemm_gather_table.py -k indexed_gather -x
```

### Gather/activation followed by configurable down projection

`hopper_gather_table_gemm.py --down-projection2` reuses the plain grouped GEMM
setup and launch from `hopper_pregather_gemm.py`. It consumes the contiguous
activated intermediate directly, preserving the actual (possibly unequal)
expert row counts. It is mutually exclusive with `--down-projection` and
requires `--activation`.

All plain-GEMM kernel options from the pregather runner are available with a
`--down-` prefix and independent defaults. For example:

```bash
python run/hopper_gather_table_gemm.py \
    --tokens 4096 --hidden 4096 --output-dim 14336 \
    --experts 8 --routes 8195 --activation swiglu --down-projection2 \
    --down-tile-m 128 --down-tile-n 128 --down-pingpong \
    --down-scatter-table --down-n-tile-major-output \
    --down-gather-table --down-gather-table-expert-waves \
    --down-max-swizzle-size 1 --down-gather-table-wave-barrier \
    --down-epilogue-store bulk_rows
```

Down options include tile/cluster sizes, swizzle, pingpong, both table traversal
orders, wave barriers, all epilogue store modes, single/multiple scatter buffers,
N-tile-major output, used/capacity rows, and scatter with replacement. Existing
compatibility constraints still apply. The down table uses identity input
indices and the final hidden width; it is independent of the up table, including
when up uses indexed or multi-buffer gather.

The scatter destinations are benchmark-generated permutations, or random
indices with `--down-scatter-table-with-replacement`; they do not automatically
implement the original MoE routing or routing weights. Duplicate destinations
require `--down-epilogue-store bulk_rows_reduce`. Reduction outputs are zeroed
on every pipeline invocation, including CUDA graph replay, and this reset is
included in the reported pipeline time. N-tile-major outputs are converted to
logical rows only for correctness checking. Up and down execute sequentially
on the same stream; wave barriers order the down kernel's stores.

Hopper numerical regression coverage (including repeated CUDA graph replay):

```bash
pytest tests/test_gemm_gather_table.py -k down_projection2 -x
```

### In-place original-token local combine

Add `--down-combine-in-place` to a `--multi-buffer-gather --down-projection2`
run to write results back into the **original input allocations**. The mode
selects multi-buffer scatter and `bulk_rows_reduce` automatically; its mapping
comes from original buffer IDs and token indices in packed intermediate order,
including balanced gathering and round-robin scheduling. Repeated routes sum
at the original token destination. Tokens without local routes become zero.
This is an **unweighted** local combine (routing probabilities are not applied).

For example, retain your up-projection arguments and add:

```bash
--down-projection2 --down-combine-in-place \
--down-tile-m 128 --down-tile-n 128 --down-pingpong \
--down-n-tile-major-output \
--down-gather-table --down-gather-table-expert-waves \
--down-max-swizzle-size 1 --down-gather-table-wave-barrier
```

Output buffer count and token-row counts come from the inputs. Do not supply
random-destination or output-row/capacity options. The mode overrides the
ordinary down scatter-buffer count and epilogue-store selections.
N-tile-major output reinterprets the same memory: downstream consumers must
use that layout. It requires `hidden % down_tile_n == 0` to avoid padding beyond
the original allocation. Without that flag, outputs retain row-major layout.

Each invocation restores a saved copy of the original inputs, runs the up
projection, zeros the destination allocations, then runs down projection and
reduction on the same stream. **Reported pipeline timing includes restoration
and zeroing**, including on CUDA graph replay. Saved copies also preserve the
original inputs for reference checking; they require additional GPU memory.
The final contents of the input allocations are the combined outputs.

```bash
pytest tests/test_gemm_gather_table.py -k down_combine_in_place_original_tokens -x
```

### One-time input token exchange (single-node Hopper stream runner)

`hopper_stream_gather_table_gemm.py` optionally fills its multi-buffer inputs using
host-issued CUDA memcpy calls before warmup. Enable it with
`--initial-token-exchange --source-tokens Y`. Without this flag, input generation
and execution are unchanged.

For `N` torchrun workers, require `Y > 0`, `Y % N == 0`,
`--num-input-buffers N`, and `--tokens-per-buffer Y/N`. For example, add these
options to your existing four-GPU command, replacing its input-buffer count:

```bash
--initial-token-exchange --source-tokens 8192 \
--multi-buffer-gather --num-input-buffers 4 --tokens-per-buffer 2048
```

Each GPU generates a rank-specific source tensor `[Y, hidden]`. Source rank `i`
sends chunk `k` to rank `(i+k+1)%N`, into destination input buffer `i`. Each rank
issues `N-1` `cudaMemcpyPeerAsync` calls and one local device-to-device
`cudaMemcpyAsync`, then synchronizes its copy stream before entering a
shared-memory completion barrier. No custom communication kernel is used.
The original source tensors are temporary setup buffers; all subsequent warmup
and measured launches use the received inputs without additional peer transfers.

This requires single-node torchrun with at least two GPUs, identical GPU
visibility on all workers, Linux `/dev/shm`, and direct CUDA peer access for every
GPU pair. The runner exchanges CUDA IPC allocation handles and offsets through
locked shared memory. CUDA IPC-compatible PyTorch allocations are required;
disable `expandable_segments` if enabled. Each shared-memory barrier has a
120-second timeout, adjustable with `--token-exchange-timeout`.

With `--down-combine-in-place`, the restore snapshots are refreshed after the
exchange, so every invocation restores the received tokens. Unless `--skip-check`
is specified, received inputs are checked exactly against independently
regenerated source chunks before warmup; the normal GEMM numerical checks still
run afterward. One-time transfer/barrier latency is printed separately and is
excluded from the existing GEMM benchmark timings. This feature does not send
combined outputs back to source GPUs.

A focused numerical exchange/restore check (no GEMM compilation) is available:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=4 run/test_initial_token_exchange.py
```

### Return down-projection results to the original source GPUs

Add `--return-token-results` to the initial-exchange command to return results
**after every warmup and measured launch**. This requires
`--initial-token-exchange --down-projection2 --down-combine-in-place`,
`--proxy-mode thread`, `--down-gather-table-publish-ready`, and
`--trace-down-ready` (and the normal prerequisites for ready publication).
Without the new flag, the existing execution and timing path is unchanged.

Rebuild the thread proxy after updating this checkout:

```bash
cmake -S run/cpu_proxy -B run/cpu_proxy/build
cmake --build run/cpu_proxy/build -j
```

Each GPU allocates N receive buffers once. Computing GPU `d` returns its output
buffer `i` to original source GPU `i`, receive buffer `d`. Thus receive buffer `d`
on GPU `i` corresponds to original source chunk `(d-i-1)%N`. Each proxy submits
N-1 peer memcpy calls and one local memcpy after observing the full ready prefix.
A CUDA event orders the return stream after down-GEMM completion. The worker waits
for its copies and an all-rank shared-memory generation barrier before reporting
completion, protecting in-place outputs from the next launch's input restoration.
The barrier timeout uses `--token-exchange-timeout`.

Whole contiguous physical buffers are copied. `--down-n-tile-major-output` remains
N-tile-major in the receive buffers; no transpose, concatenation, or additional
reduction is performed. IPC mappings and receive allocations persist across
iterations and are closed after the proxy stops.

With this flag, reported pipeline time and effective TFLOP/s **exclude return
copies and the all-rank completion barrier**. The timing endpoint waits only for
the CUDA event recorded after down GEMM, rather than synchronizing the entire
device (which could also wait for return DMA). Return completion is still awaited
before the next iteration. Reset-excluded timing additionally subtracts only
down-output zeroing. Initial token exchange remains outside measured time.
Unless `--skip-check` is set, final returned buffers are compared byte-for-byte
against the corresponding peer outputs, alongside the existing PyTorch numerical
GEMM reference checks. Run a small regression covering repeated iterations and
both output layouts with:

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=4 run/test_return_token_results.py
```

### Stream returned column groups while down GEMM is still running

Add `--return-token-results-per-group` together with `--return-token-results` and
`--down-n-tile-major-output` to enable this mode. It is disabled by default;
without it, return copies still wait for the complete down GEMM. Rebuild
`run/cpu_proxy` using the commands above after updating the code.

The proxy submits N copies for each newly completed column group (N-1 peer copies
and one local copy). If the observed ready prefix jumps over several groups, it
submits every group in that interval exactly once. Each transfer uses the same
byte offset in its source output and destination receive buffer, preserving the
N-tile-major physical layout. Group width is the scheduler's swizzle group size
multiplied by `--down-tile-n`; with swizzle size 1, each group is one N tile.

The system-release ready publication, which follows completion of all output
writes/reductions for that prefix, orders these copies. This mode does not wait
on the whole-GEMM event before copying. Copies use the existing nonblocking stream
and there is no per-group synchronization. After all groups are submitted, the
proxy waits for the copy stream and the existing all-rank completion barrier
before buffers can be reused. Receive buffers are available to consumers only
after that final completion barrier.

Throughput timing still ends at down-GEMM completion and excludes the subsequent
return-completion wait. Concurrent DMA can affect GEMM execution time through
memory-bandwidth contention; this effect remains reflected in measured throughput.
The original input exchange remains a one-time operation before warmup.

`run/test_return_token_results.py` also exercises this mode with one and two N
tiles per group, repeated iterations, exact returned-buffer comparisons, and the
runner's PyTorch numerical GEMM references.
