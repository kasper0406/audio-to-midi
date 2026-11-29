"""Pytest configuration: preload the compiled Rust ``modelutil`` extension when available.

Several test modules install a lightweight ``modelutil`` stub if ``"modelutil" not in sys.modules``
so pure-Python environments can still run unit tests. Importing ``modelutil`` here first ensures
that when the Rust extension *is* built (via ``maturin develop``), tests exercise the real extension.
"""

try:
    import modelutil  # noqa: F401
except ImportError:
    pass
