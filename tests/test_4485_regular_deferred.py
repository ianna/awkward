# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "regular_contract", Path(__file__).with_name("test_4485_regulararray_compute.py")
)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)
implementation = contract.implementation


@pytest.mark.parametrize("length", [0, 3, 65, 4097])
@pytest.mark.parametrize("invalid", [False, True])
def test_guard_boundary_defers_read_until_consumer(
    implementation, monkeypatch, length, invalid
):
    import awkward as ak
    import awkward._connect.cuda as cuda
    from awkward._connect.cuda._regular_boundary import (
        _regularize_boundary,
        regularized_index,
    )
    from awkward._nplikes.array_like import maybe_materialize

    events = []
    source = np.arange(length, dtype=np.int64) % 8
    if invalid and length:
        source[length // 2] = 8
    source = source.view(contract._DeviceArray)
    result = ak.index.Index64(
        np.full(length, 123, dtype=np.int64).view(contract._DeviceArray)
    )

    class Outcome(cuda.CompletionRecord):
        def __init__(self, status, decode):
            super().__init__()
            self.status, self.decode = status, decode

        def check(self):
            if not self._resolved:
                events.append("get")
                decoded = self.decode(self.status.get().tolist())
                self._resolve(None if decoded is None else decoded.error)
                self.status = self.decode = None
            if self._error is not None:
                raise self._error

    def defer(status, decode, *, stream, keepalive):
        events.append("register")
        assert keepalive[0] is result.data
        return Outcome(status, decode)

    monkeypatch.setattr(cuda, "defer_status", defer)
    monkeypatch.setitem(
        sys.modules,
        "awkward._connect.cuda._regulararray",
        SimpleNamespace(_regular_error=implementation["_regular_error"]),
    )

    class Backend:
        def __getitem__(self, key):
            assert key[0] == "awkward_RegularArray_getitem_next_array_regularize"
            return implementation["regularize"]

        def format_kernel_error(self, error):
            assert error.attempt == 8
            return "index out of range while attempting to get index 8"

    class Owner:
        backend = Backend()
        length = 2

        def _maybe_index_error(self, error, slicer):
            assert error is None

    guarded = regularized_index(Owner(), ak.index.Index64(source), result, source, 8)
    assert _regularize_boundary.get() is None
    assert events == (["register"] if length else [])
    if invalid and length:
        for _ in range(2):
            with pytest.raises(IndexError, match="index out of range"):
                maybe_materialize(guarded.data)
    else:
        (actual,) = maybe_materialize(guarded.data)
        np.testing.assert_array_equal(actual, source)
    assert events == (["register", "get"] if length else [])


def test_regular_scope_restores_after_launch_error(implementation, monkeypatch):
    import awkward as ak
    from awkward._connect.cuda._regular_boundary import (
        _regularize_boundary,
        regularized_index,
    )

    monkeypatch.setitem(
        sys.modules,
        "awkward._connect.cuda._regulararray",
        SimpleNamespace(_regular_error=implementation["_regular_error"]),
    )

    class Backend:
        def __getitem__(self, key):
            def fail(*args):
                raise RuntimeError("launch failed")

            return fail

    result = ak.index.Index64(np.zeros(1, dtype=np.int64))
    outer = object()
    token = _regularize_boundary.set(outer)
    try:
        with pytest.raises(RuntimeError, match="launch failed"):
            regularized_index(
                SimpleNamespace(backend=Backend()), result, result, result.data, 8
            )
        assert _regularize_boundary.get() is outer
    finally:
        _regularize_boundary.reset(token)
