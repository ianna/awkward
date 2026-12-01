# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
from awkward._nplikes.array_like import maybe_materialize

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")


@pytest.mark.parametrize("length", [3, 65, 4097])
@pytest.mark.parametrize("bad", [None, 0, -1])
def test_guarded_regularize_external_drain_and_repeated_consumption(length, bad):
    from awkward._connect.cuda import synchronize_cuda
    from awkward._connect.cuda._regular_boundary import regularized_index

    with cp.cuda.Stream(non_blocking=True) as stream:
        owner = ak.contents.RegularArray(ak.contents.NumpyArray(cp.arange(16)), 8)
        source = np.arange(length, dtype=np.int64) % 8
        source[::3] = -1
        if bad is not None:
            source[bad] = -9
        selector = ak.index.Index64(cp.asarray(source))
        output = ak.index.Index64(cp.full(length, 123, dtype=cp.int64))
        result = regularized_index(owner, selector, output, selector.data, 8)
        assert result.length == length
        if bad is not None:
            for consume in (
                lambda: synchronize_cuda(stream),
                lambda: maybe_materialize(result.data),
                lambda: result.raw(owner.backend.nplike),
            ):
                with pytest.raises(IndexError, match="attempting to get index -9"):
                    consume()
        else:
            synchronize_cuda(stream)
            (data,) = maybe_materialize(result.data)
            np.testing.assert_array_equal(
                data.get(), np.where(source < 0, source + 8, source)
            )


@pytest.mark.parametrize("invalid", [False, True])
def test_public_regular_slicing_cpu_parity(invalid):
    cpu = ak.Array(ak.contents.RegularArray(ak.contents.NumpyArray(np.arange(32)), 8))
    indices = np.array([0, -1, 8 if invalid else 2], dtype=np.int64)
    with cp.cuda.Stream(non_blocking=True):
        gpu = ak.to_backend(cpu, "cuda")
        gpu_indices = ak.to_backend(ak.Array(indices), "cuda")
        if invalid:
            with pytest.raises(IndexError, match="index out of range"):
                gpu[:, gpu_indices]
        else:
            assert ak.to_list(gpu[:, gpu_indices]) == ak.to_list(cpu[:, indices])
