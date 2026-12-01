# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE
"""Measure the experimental RegularArray guard and its immediate consumer."""

import argparse
import cProfile
import importlib.util
import json
import os
import pstats
import statistics
import subprocess
import sys
import time
from pathlib import Path


def worker(args):
    import awkward as ak
    import awkward._connect.cuda as cuda
    from awkward._connect.cuda import _compute, _regulararray
    from awkward._nplikes.cupy import Cupy
    from awkward._nplikes.numpy import Numpy

    cp = Cupy.instance()._module
    np = Numpy.instance()._module

    assert Path(ak.__file__).resolve().is_relative_to(args.source.resolve() / "src")
    if args.variant == "eager":
        # Keep all other dependencies/algorithms identical; restore just the
        # public eager normalization boundary used by #4485.
        from awkward._connect.cuda import _regular_boundary

        def eager(owner, slicer, result, source, size):
            error = owner.backend[
                "awkward_RegularArray_getitem_next_array_regularize",
                result.dtype.type,
                source.dtype.type,
            ](result.data, source, source.shape[0], size)
            owner._maybe_index_error(error, slicer)
            return result

        _regular_boundary.regularized_index = eager
    reports = {}
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        for rows, width in ((32, 8), (4096, 8), (32, 4096)):
            for count in (3, 65):
                for invalid in (False, True):
                    indices = np.arange(count, dtype=np.int64) % width
                    indices[::3] = -1
                    if invalid:
                        indices[count // 2] = width
                    cpu = ak.Array(
                        ak.contents.RegularArray(
                            ak.contents.NumpyArray(np.arange(rows * width)), width
                        )
                    )
                    gpu = ak.to_backend(cpu, "cuda")
                    selector = ak.Array(cp.asarray(indices))
                    cuda.synchronize_cuda(stream)
                    expected = None if invalid else ak.to_list(cpu[:, indices])
                    for consume in (False, True):
                        key = f"regular:{rows}:{width}:{count}:{'bounds' if invalid else 'valid'}:{'to_cpu' if consume else 'slice'}"

                        def sample(gpu=gpu, selector=selector, consume=consume):
                            errors, result = [], None
                            start = time.perf_counter_ns()
                            try:
                                result = gpu[:, selector]
                                if consume:
                                    result = ak.to_backend(result, "cpu")
                            except Exception as error:
                                errors.append(("call", error))
                            host = time.perf_counter_ns()
                            try:
                                cuda.synchronize_cuda(stream)
                            except Exception as error:
                                errors.append(("finish", error))
                            end = time.perf_counter_ns()
                            return (
                                result,
                                errors,
                                (host - start) / 1000,
                                (end - start) / 1000,
                            )

                        def check(
                            result, errors, *_, invalid=invalid, expected=expected
                        ):
                            if invalid:
                                assert errors and all(
                                    isinstance(e, IndexError)
                                    and "index out of range" in str(e)
                                    for _, e in errors
                                ), errors
                            else:
                                assert not errors, errors
                                assert ak.to_list(result) == expected
                            cuda.synchronize_cuda(stream)

                        for _ in range(args.warmup):
                            check(*sample())
                        if args.diagnostics:
                            path = (
                                Path(__file__).resolve().parents[1]
                                / "indexed_deferred/profiles.py"
                            )
                            spec = importlib.util.spec_from_file_location(
                                "regular_profiles", path
                            )
                            profiles = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(profiles)
                            targets = [
                                (_regulararray, "_regularize_setup", "prepare.lookup"),
                                (
                                    _regulararray._Regularize,
                                    "__call__",
                                    "regularize.gpu_submit",
                                ),
                                (_regulararray, "regularize", "regularize.wrapper"),
                                (
                                    _compute,
                                    "awkward_RegularArray_getitem_next_array",
                                    "consumer.carry",
                                ),
                                (
                                    _compute,
                                    "awkward_RegularArray_getitem_next_array_advanced",
                                    "consumer.advanced_carry",
                                ),
                                (cuda, "synchronize_cuda", "drain"),
                                (cuda.CompletionRecord, "check", "guard.validation"),
                            ]
                            with profiles.Trace(targets, cp) as trace:
                                for _ in range(args.samples):
                                    with trace.capture():
                                        result = sample()
                                    check(*result)
                            profile = cProfile.Profile()
                            for _ in range(args.samples):
                                profile.enable()
                                result = sample()
                                profile.disable()
                                check(*result)
                            pfile = args.output.parent / (
                                args.output.stem
                                + "-"
                                + key.replace(":", "-")
                                + ".pstats"
                            )
                            profile.dump_stats(pfile)
                            reports[key] = {
                                "diagnostics": dict(trace.events),
                                "exclusive_host": [
                                    {
                                        "function": f"{f}:{line}:{name}",
                                        "self_us_per_op": v[2] * 1e6 / args.samples,
                                    }
                                    for (f, line, name), v in sorted(
                                        pstats.Stats(profile).stats.items(),
                                        key=lambda x: x[1][2],
                                        reverse=True,
                                    )[:30]
                                ],
                            }
                        else:
                            samples = []
                            for _ in range(args.samples):
                                result = sample()
                                check(*result)
                                samples.append(
                                    {
                                        "host_us": result[2],
                                        "completed_us": result[3],
                                        "error_stages": [s for s, _ in result[1]],
                                    }
                                )
                            reports[key] = {
                                "median_completed_us": statistics.median(
                                    s["completed_us"] for s in samples
                                ),
                                "samples": samples,
                                "parity": True,
                            }
    args.output.write_text(
        json.dumps(
            {
                "variant": args.variant,
                "sha": subprocess.check_output(
                    ["git", "-C", str(args.source), "rev-parse", "HEAD"], text=True
                ).strip(),
                "cases": reports,
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--variant", choices=("eager", "guarded"))
    args = parser.parse_args()
    if min(args.pairs, args.samples, args.warmup) < 1:
        parser.error("counts must be positive")
    if args.worker:
        worker(args)
        return
    if args.diagnostics and args.pairs != 1:
        parser.error("use --pairs 1 for separate diagnostic passes")
    args.output.mkdir(parents=True, exist_ok=True)
    runs = {"eager": [], "guarded": []}
    for pair in range(args.pairs):
        for variant in ("eager", "guarded") if pair % 2 == 0 else ("guarded", "eager"):
            output = (args.output / f"{pair}-{variant}.json").resolve()
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--worker",
                    "--variant",
                    variant,
                    "--source",
                    str(args.source.resolve()),
                    "--samples",
                    str(args.samples),
                    "--warmup",
                    str(args.warmup),
                    "--output",
                    str(output),
                    *(["--diagnostics"] if args.diagnostics else []),
                ],
                env=dict(os.environ, PYTHONPATH=str(args.source.resolve() / "src")),
                check=True,
            )
            runs[variant].append(json.loads(output.read_text()))
    assert len({r["sha"] for rr in runs.values() for r in rr}) == 1, "checkout changed"
    if args.diagnostics:
        return
    lines = [
        "# Experimental RegularArray guarded boundary",
        "",
        "Same-checkout comparison against the restored #4485 eager caller; not main or a full-checkout comparison. Alternating fresh processes. JIT, inputs and CPU checks excluded; completion/error draining included. No profiling.",
        "",
        "| Case | Eager completed us | Guarded completed us | Ratio |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in runs["eager"][0]["cases"]:
        a, b = [
            statistics.median(r["cases"][key]["median_completed_us"] for r in runs[v])
            for v in ("eager", "guarded")
        ]
        lines.append(f"| {key} | {a:.3f} | {b:.3f} | {b / a:.3f} |")
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n")
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
