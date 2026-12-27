"""Adapters turn one subnet's public record into a ledger.

An adapter is any object with ``summary``, ``options`` and ``load(**options) -> Ledger``. Third-party packages register theirs under the
``paytruth.adapters`` entry point group and they show up in ``paytruth adapters``.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import entry_points
from typing import Any, Protocol

from ..ledger import Ledger, LedgerError


class Adapter(Protocol):
    summary: str
    options: dict[str, str]

    def load(self, **options: Any) -> Ledger: ...


BUILT_IN = {"sn50": "paytruth.adapters.sn50", "sn18": "paytruth.adapters.sn18"}


def names() -> list[str]:
    return sorted({*BUILT_IN, *(e.name for e in entry_points(group="paytruth.adapters"))})


def get(name: str) -> Adapter:
    if name in BUILT_IN:
        return import_module(BUILT_IN[name]).ADAPTER
    for e in entry_points(group="paytruth.adapters"):
        if e.name == name:
            obj = e.load()
            return obj() if isinstance(obj, type) else obj
    raise LedgerError(f"no adapter called {name!r}; available: {', '.join(names())}")
