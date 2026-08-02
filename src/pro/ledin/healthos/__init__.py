"""pro.ledin.healthos — recognize family medical documents into tracked Markdown.

Delegates recognition to the installed `pro-ledin-ocr` package. CLI entry point:
the ``healthos`` console script (``healthos doctor`` / ``index`` / ``check`` / ``prune``).
"""

from __future__ import annotations

from .core import (
    VERSION,
    Config,
    RecognitionError,
    SourceDocument,
    load_config,
    main,
    process,
    run_preflight,
    run_ocr,
)

__version__ = VERSION

__all__ = [
    "VERSION",
    "__version__",
    "Config",
    "RecognitionError",
    "SourceDocument",
    "load_config",
    "main",
    "process",
    "run_preflight",
    "run_ocr",
]
