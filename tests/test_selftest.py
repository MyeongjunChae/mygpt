"""Run the built-in self-test suite under pytest.

Keeping one implementation means ``mygpt selftest`` and ``pytest`` can never
drift apart: both execute the same functions.
"""

import pytest

from mygpt import _selftest

CASES = _selftest.TESTS


@pytest.mark.parametrize("case", CASES, ids=[case.__name__ for case in CASES])
def test_selftest_case(case):
    case()


def test_suite_is_not_empty():
    assert len(CASES) >= 30
