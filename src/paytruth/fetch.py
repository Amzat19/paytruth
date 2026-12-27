"""Polite, cached downloads of public files."""

from __future__ import annotations

import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


class FetchError(RuntimeError):
    """A public file could not be downloaded."""


class NotPublished(FetchError):
    """The server says the file does not exist (yet)."""


def cache_dir(*parts: str) -> Path:
    root = os.environ.get("PAYTRUTH_CACHE") or Path.home() / ".cache" / "paytruth"
    p = Path(root, *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def get(url: str, *, headers: dict[str, str] | None = None, retries: int = 3, timeout: float = 60) -> bytes:
    if not url.startswith("https://"):
        raise FetchError(f"refusing a non-https address: {url}")
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "paytruth", **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise NotPublished(f"not published: {url}") from None
            last = e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
        if attempt < retries:
            time.sleep(1.5**attempt)
    raise FetchError(f"could not download {url}: {last}")


def cached(url: str, path: Path, *, max_age: float | None = None) -> Path:
    """Download once. ``max_age`` (seconds) refreshes files that change."""
    if path.exists() and (max_age is None or time.time() - path.stat().st_mtime < max_age):
        return path
    data = get(url)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def many(fn: Callable[[T], R], items: Iterable[T], workers: int = 12) -> list[R]:
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))
