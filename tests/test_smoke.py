"""Smoke test: 패키지가 import 되는지 확인."""

from bean_sorter import __version__


def test_version():
    assert __version__
