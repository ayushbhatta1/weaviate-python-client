import struct
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import polars as pl
import pytest

from weaviate.collections.grpc.shared import _is_1d_vector, _is_2d_vector, _Pack
from weaviate.util import _get_vector_v4, get_vector

# Don't need to test `tf` or `torch` tensors since `_get_vector_v4`` converts them to `np` first


@pytest.mark.parametrize(
    "vector",
    [
        [0.5],
        np.array([0.5], dtype=np.float32),
        np.array([0.5], dtype=np.float64),
        pd.Series([0.5]),
        pl.Series([0.5]),
    ],
    ids=["list", "numpy-float32", "numpy-float64", "pandas", "polars"],
)
def test_single_component_vector_stays_a_list_and_can_be_packed(vector: Any) -> None:
    assert _get_vector_v4(vector) == [0.5]
    assert _Pack.single(vector) == struct.pack("f", 0.5)


@pytest.mark.parametrize("values", [[0.5], [0.5, 0.25], []])
def test_get_vector_with_numpy_fallback_preserves_list_shape(values: list[float]) -> None:
    vector = Mock(spec=["numpy"])
    vector.numpy.return_value = np.array(values)

    assert get_vector(vector) == values


def test_get_vector_v4_with_np_array_and_np_float() -> None:
    # Assert that np.array[np.float32] -> list[float]
    vec = _get_vector_v4(np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32))
    assert isinstance(vec, list)
    assert all(isinstance(e, float) for e in vec)


def test_get_vector_v4_with_list_and_np_float() -> None:
    # Assert that list[np.float32] -> list[np.float32]
    vec = _get_vector_v4(list(np.array([0.12345] * 1536, dtype=np.float32)))
    assert isinstance(vec, list)
    assert all(isinstance(e, np.float32) for e in vec)


def test_get_vector_v4_with_list() -> None:
    # Assert that list[float] -> list[float]
    vec = _get_vector_v4([1.0, 2.0, 3.0, 4.0, 5.0])
    assert isinstance(vec, list)
    assert all(isinstance(e, float) for e in vec)


def test_get_vector_v4_with_pd() -> None:
    # Assert that pd.Series[pd.Float32Dtype] -> list[float]
    vec = _get_vector_v4(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], dtype="Float32"))
    assert isinstance(vec, list)
    assert all(isinstance(e, float) for e in vec)


def test_get_vector_v4_with_pl() -> None:
    # Assert that pl.Series[pl.Float32] -> list[float]
    vec = _get_vector_v4(pl.Series("a", [1.0, 2.0, 3.0, 4.0, 5.0], pl.Float32))
    assert isinstance(vec, list)
    assert all(isinstance(e, float) for e in vec)


def test_get_vector_with_tuple() -> None:
    assert get_vector((1.0, 2.0, 3.0)) == [1.0, 2.0, 3.0]
    assert _get_vector_v4((0.5,)) == [0.5]
    assert _Pack.single((0.5,)) == struct.pack("f", 0.5)
    assert _Pack.multi(((0.5, 0.25), (1.0, 2.0))) == _Pack.multi([[0.5, 0.25], [1.0, 2.0]])


def test_tuple_vectors_are_detected_and_packed() -> None:
    assert _is_1d_vector((1.0,))
    assert _is_2d_vector(((1.0,), (2.0,)))
    multi = _Pack.parse_single_or_multi_vec(((0.5, 0.25), (1.0, 2.0)))
    assert multi == _Pack.parse_single_or_multi_vec([[0.5, 0.25], [1.0, 2.0]])
    single = _Pack.parse_single_or_multi_vec((0.5, 0.25))
    assert single == _Pack.parse_single_or_multi_vec([0.5, 0.25])
