# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Experimental public RegularArray validation boundary; direct kernels stay eager."""

from contextvars import ContextVar

from awkward._connect.cuda._index_guard import guard_index

_regularize_boundary = ContextVar("awkward_cuda_regularize_boundary", default=None)


def regularized_index(owner, slicer, result, source, size):
    """Publish normalized indices only behind the producer completion record.

    The next carry kernel immediately consumes this index. This preserves a
    host validation barrier; it is not an asynchronous gather implementation.
    """
    from awkward._connect.cuda import CompletionRecord, _OwnedError
    from awkward._connect.cuda._regulararray import _regular_error
    from awkward._errors import index_error

    length = source.shape[0]

    def decode(host):
        error = _regular_error(host, length)
        if error is None:
            return None
        # The decoder runs after completion. Match the existing eager error
        # construction without retaining a raised traceback or partial output.
        return _OwnedError(
            index_error(owner, slicer, owner.backend.format_kernel_error(error))
        )

    output = result.data
    token = _regularize_boundary.set((output, decode))
    try:
        error = owner.backend[
            "awkward_RegularArray_getitem_next_array_regularize",
            result.dtype.type,
            source.dtype.type,
        ](output, source, length, size)
    finally:
        _regularize_boundary.reset(token)
    if isinstance(error, CompletionRecord):
        return guard_index(result, error)
    owner._maybe_index_error(error, slicer)
    return result
