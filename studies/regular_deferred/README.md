# Experimental RegularArray guarded validation boundary

AI-assisted implementation/tests/diagnostics developed with OpenAI Codex.

Prerequisites: #4485 at `e26bb410c676c17eb24e028d8d88196c72800d74`
(RegularArray migration) and #4588 at `42883d752a2cc36f2c67c658bff199eb31725c41`
(persistent guard and completion infrastructure). Native versions and canonical kernel signatures
are unchanged. This is an experimental branch, not a performance-ready PR.

## Consumer audit and implementation

The public advanced-indexing path invokes regularize, immediately consumes its
normalized indices in next_array/next_array_advanced, then consumes the carry
in content._carry. NumpyArray._carry indexes content directly with that carry.
Unlike IndexedArray simplification's metadata-only construction, this path
cannot return its normal concrete result without consuming indices.

Simply removing regularize's status.get() would permit invalid/uninitialized
suffix indices to reach downstream gathers. This prototype registers status
with the current invocation and publishes only a guarded normalized index.
The first consumer materializes that guard before kernel dispatch, retaining
the required host validation barrier. It does NOT make downstream gather
asynchronous or device-predicated. Moving the status read alone is not expected
to establish a performance gain; the measurements below are an acceptance gate.

Direct kernel calls remain synchronous and retain exact error/prefix/tail
contracts. Only the exact public output object opts into registration, so
reentrant materialization cannot defer an unrelated direct call. Per-invocation
status, inputs, output and reduction workspace remain alive through draining.
Canonical IndexError construction runs only on failure after completion.
Persistent completion records reject repeated consumption after external drains.
CPU/JAX/typetracer callers keep their existing path.

## Local validation

398 focused host tests passed; two skips (no CuPy/GPU and no host Numba).
This includes the existing 332-case RegularArray contract file, shared status
and index guard tests, and new emulated public boundary tests. Ruff and shell
syntax checks pass. No GPU result or speedup is claimed.

## Della

Create a separate checkout from an existing Awkward repository, not from the
awkward-matrix harness. On the login node:

```bash
cd /home/iosborne/Projects/CUDA_BENCH
git -C listarray fetch https://github.com/ianna/awkward.git \
  ianna/cuda-regulararray-deferred
git -C listarray worktree add --detach ../regular-deferred FETCH_HEAD
PY=/home/iosborne/.conda/envs/awkward-cuda-validation/bin/python
"$PY" regular-deferred/dev/generate-kernel-signatures.py
"$PY" -m pip install --no-deps --no-build-isolation -e regular-deferred
cd regular-deferred
sbatch --export=NONE studies/regular_deferred/run-della.sbatch "$PY"
```

The editable build generates _version.py; no native rebuild is introduced by
this patch. Use a native library compatible with the combined prerequisite
source. The job does not download packages or specify a partition.

The job runs focused host/GPU parity before timing. It then compares the
experimental boundary with the restored #4485 eager public caller in the SAME
checkout. All other algorithms and shared dependencies are identical. This is
not a full-checkout #4485 comparison and not a comparison against main.
Three fresh-process pairs alternate order. Twenty-four cases vary rows, row
size, index count (3 versus 65, exercising small/reduction paths), bounds errors
and result consumption/CPU transport. Inputs, JIT and every-sample CPU/error
checks are excluded; completed time includes producer completion/error draining.

A separate diagnostic pass retains .pstats, exclusive self time and instrumented
aggregate hooks for setup lookup, regularize submission/wrapper, status.get,
guard validation, carry consumers and stream draining. Nested hook times
include internal waits and overlap; do not sum them or interpret them as pure
GPU times. Use them to identify where the unavoidable read moved and whether
extra guard/drain/context work outweighs any benefit. Logs/environment/raw
samples and error stages are retained under results/JOBID/regular-deferred.

Do not merge based on wrapper-only submission gains. Require completed public
parity and latency evidence first. True elimination of this barrier would need
safe device predicates plus guarded propagation across every downstream carry
and gather consumer; this prototype intentionally does not claim that work.

## Della test wiring correction

Run 18751172 stopped after 408 passing tests because the new public slicing
regression passed a NumPy selector to a CUDA array. Dispatch correctly rejected
mixed backends before entering regularization. The test now prepares its CUDA
selector outside the operation. The comparison worker already uses a CUDA
selector, so it needs no change. This correction changes no runtime code.
No complete GPU validation or timings are claimed from the interrupted run.
