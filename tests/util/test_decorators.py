from functools import cached_property
from inspect import isclass
from sys import modules
from weakref import ref

import numpy as np
import pytest

from komm._util.decorators import blockwise, cache, chunkwise, vectorize


class Base:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    @cache
    def scaled(self, factor=1):
        self.calls += 1
        return factor * self.value


class Derived(Base):
    @cache
    def scaled(self, factor=1):
        return -super().scaled(factor)


def test_cache():
    x, y = Base(2), Base(3)
    for _ in range(2):
        assert x.scaled() == 2
        assert x.scaled(5) == 10
        assert y.scaled() == 3
    assert (x.calls, y.calls) == (2, 1)


def test_cache_overridden_method():
    obj = Derived(2)
    for _ in range(2):
        assert obj.scaled() == -2
        assert Base.scaled(obj) == 2


def test_cache_releases_instance():
    obj = Base(2)
    obj.scaled()
    obj_ref = ref(obj)
    del obj
    assert obj_ref() is None


def functools_caches():
    for module in [m for name, m in modules.items() if name.startswith("komm.")]:
        for cls in filter(isclass, vars(module).values()):
            for name, member in vars(cls).items():
                member = getattr(member, "fget", member)
                if isinstance(member, cached_property) or hasattr(member, "cache_info"):
                    yield f"{cls.__name__}.{name}"


def test_no_functools_caches():
    # cached_property is assignable; functools.cache leaks instances
    assert set(functools_caches()) == set()


def test_vectorize():
    @vectorize("Testing")
    def func(row):
        assert row.ndim == 1
        return row[::2]

    arr = np.arange(40).reshape(2, 5, 4)
    np.testing.assert_equal(func(arr), arr[..., ::2])
    np.testing.assert_equal(func(arr[0, 0]), arr[0, 0, ::2])


def test_blockwise():
    @blockwise(3)
    def func(blocks):
        assert blocks.shape[-1] == 3
        return blocks.sum(axis=-1, keepdims=True)

    np.testing.assert_equal(func([1, 2, 3, 4, 5, 6]), [6, 15])
    arr = np.arange(24).reshape(2, 2, 6)
    np.testing.assert_equal(func(arr), arr.reshape(2, 2, 2, 3).sum(axis=-1))
    with pytest.raises(ValueError, match="last dimension of array must be a multiple"):
        func([1, 2, 3, 4])


def test_chunkwise():
    sizes = []

    @chunkwise(3, "Testing")
    def func(rows):
        sizes.append(rows.shape[0])
        return rows[:, ::2]

    arr = np.arange(40).reshape(2, 5, 4)
    np.testing.assert_equal(func(arr), arr[..., ::2])
    assert sizes == [3, 3, 3, 1]
