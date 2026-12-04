#!/usr/bin/env python3
"""Recognize external family medical documents into tracked Markdown.

Recognition itself is delegated to the `pro-ledin-ocr` package, imported and
called as a library (not spawned as a subprocess). This module owns only the
deterministic wrapper: scanning the read-only source tree, caching recognized
Markdown, and writing tracked Markdown that mirrors the source tree under the
target directory.

The installed `pro.ledin.ocr` package is used directly.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import socket
import sys
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse


VERSION = "0.7.7"
OCR_OUTPUT_SCHEMA_VERSION = 3
CACHE_RESPONSE_VERSION = 2
# Manifest v2 adds the exact rendered frontmatter so a historical result can be
# reproduced byte for byte without re-running OCR or borrowing today's profile.
MANIFEST_VERSION = 2
MANIFEST_SUPPORTED_VERSIONS = frozenset({1, 2})
SUPPORTED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}
SUPPORTED_OCR_ENGINES = {
    "tesseract", "easyocr", "paddleocr", "paddleocr-vl-mlx", "vision"
}
VISION_ENGINE = "vision"
PADDLE_VL_ENGINE = "paddleocr-vl-mlx"
# Minimum pro-ledin-ocr API HealthOS depends on. Checked at runtime because an
# install-time pin cannot catch a stale package in the active environment.
REQUIRED_OCR_ATTRIBUTES = (
    "RecognizeOptions",
    "recognize",
    "to_markdown",
    "OcrError",
    "OcrRequirementError",
    "probe_engine_requirements",
    "probe_pdf_requirements",
)
# pro-ledin-ocr extras that HealthOS re-exports. Extras without a HealthOS
# counterpart fall back to the pro-ledin-ocr name so guidance stays installable.
HEALTHOS_EXTRAS = {
    "vision": "pro-ledin-healthos[vision]",
    "easyocr": "pro-ledin-healthos[easyocr]",
    "paddle": "pro-ledin-healthos[paddle]",
    "paddle-vl": "pro-ledin-healthos[paddle-vl]",
    "pdf": "pro-ledin-ocr[pdf]",
    "cv": "pro-ledin-ocr[cv]",
}
# OCR configuration components mapped back to the variable HealthOS owns.
CONFIG_COMPONENT_ENV = {
    "vision_api_key": "AGENT_HEALTH_VISION_API_KEY",
    "vision_model": "AGENT_HEALTH_VISION_MODEL",
    "paddle_vl_server_url": "AGENT_HEALTH_PADDLE_VL_SERVER_URL",
    "paddle_vl_model": "AGENT_HEALTH_PADDLE_VL_MODEL",
}
BANNED_OPENERS = (
    "вот распознанный текст",
    "вот транскрипция",
    "here is the recognized text",
    "here is the transcription",
    "i cannot",
    "i can't",
    "я не могу",
    "summary:",
)


class RecognitionError(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    sources: tuple[Path, ...]
    target: Path
    cache: Path
    engine: str
    vision_api_url: str | None
    vision_api_key: str | None
    vision_model: str | None
    paddle_vl_server_url: str | None
    paddle_vl_model: str | None
    timeout: int
    profile: dict[str, Any]
    profile_ignored: tuple[str, ...]
    profile_hash: str
    # Live OCR progress logging. Not part of the cache profile.
    verbose: bool = True


@dataclass(frozen=True)
class PreflightDiagnostic:
    category: str
    code: str
    message: str
    engine: str | None = None
    missing_component: str | None = None
    missing_components: tuple[str, ...] = ()
    components_relation: str = "all"
    healthos_extra: str | None = None
    component_type: str | None = None
    first_run_note: str | None = None


@dataclass(frozen=True)
class PreflightResult:
    config: Config | None
    diagnostics: tuple[PreflightDiagnostic, ...]
    ocr_version: str | None = None
    ocr_first_run_note: str | None = None

    @property
    def ok(self) -> bool:
        return self.config is not None and not self.diagnostics


@dataclass(frozen=True)
class SourceDocument:
    path: Path
    relative: str
    sha256: str
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class RecognitionResult:
    markdown: str
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class ManifestEntry:
    """One recognized result, published or superseded.

    ``rendered_frontmatter`` stores the exact frontmatter block (including the
    ``---`` fences) that was published for this result. It is what makes a
    historical restore byte-faithful without borrowing the current profile.
    Records written by manifest v1 have no stored value and fall back to the
    frontmatter of the published Markdown.
    """

    source_sha256: str
    profile_hash: str
    recognized_at: str
    source_path: str
    output_path: str
    output_sha256: str
    cache_path: str
    rendered_frontmatter: str | None = None


@dataclass(frozen=True)
class InspectionItem:
    document: SourceDocument
    cache_path: Path
    output_path: Path
    manifest_entry: ManifestEntry | None
    cached_markdown: str | None
    cached_issues: tuple[str, ...]
    recognized_at: str | None
    rendered_cache: str | None
    cache_error: str | None
    output_exists: bool
    output_modified: bool
    # Historical provenance problems that must be reported, never silently
    # repaired by re-running OCR with today's model.
    provenance_error: str | None = None


@dataclass(frozen=True)
class Inspection:
    documents: tuple[InspectionItem, ...]
    manifest: dict[str, ManifestEntry]
    source_missing: tuple[ManifestEntry, ...]
    source_changed: tuple[ManifestEntry, ...]
    cache_absent_from_manifest: tuple[Path, ...]
    manual_outputs: tuple[Path, ...]
    manifest_errors: tuple[str, ...]
    # Provenance problems found while inspecting; reported, never auto-repaired.
    provenance_errors: tuple[str, ...] = ()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def expanded_path(value: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(value))).resolve()


def is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def validate_roots(sources: Iterable[Path], target: Path, cache: Path) -> None:
    # Sources are read-only inputs and must never overlap each other, the
    # target, or the cache — otherwise a scan could pick up generated output.
    named_sources = [(f"source[{i}]", src) for i, src in enumerate(sources)]
    strict = named_sources + [("target", target), ("cache", cache)]
    for index, (left_name, left) in enumerate(strict):
        for right_name, right in strict[index + 1 :]:
            # target/cache may be nested (cache inside target); handle separately.
            if {left_name, right_name} == {"target", "cache"}:
                continue
            if left == right or is_within(left, right) or is_within(right, left):
                raise RecognitionError(
                    f"{left_name} and {right_name} must be separate, non-nested paths: "
                    f"{left} / {right}"
                )
    # The cache may live inside the target (the user is responsible for keeping
    # it out of version control). The reverse would bury tracked output inside
    # the cache, so it stays forbidden, as does using one path for both.
    if target == cache:
        raise RecognitionError(
            f"target and cache must not be the same path: {target}"
        )
    if is_within(target, cache):
        raise RecognitionError(
            f"target must not be nested inside cache: {target} / {cache}"
        )


def parse_source_dirs(value: str) -> tuple[Path, ...]:
    parts = [part.strip() for part in value.split(":")]
    parts = [part for part in parts if part]
    if not parts:
        raise RecognitionError("AGENT_HEALTH_SOURCE_DIR is empty")
    paths: list[Path] = []
    seen: set[Path] = set()
    for part in parts:
        path = expanded_path(part)
        if not path.is_dir():
            raise RecognitionError(f"Source directory does not exist: {path}")
        if path in seen:
            raise RecognitionError(f"Duplicate source directory: {path}")
        seen.add(path)
        paths.append(path)
    if len(paths) > 1:
        names = [path.name for path in paths]
        if len(set(names)) != len(names):
            raise RecognitionError(
                "Source directories must have unique names when multiple are given"
            )
    return tuple(paths)


def required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RecognitionError(f"Missing required environment variable: {name}")
    return value


def parse_ignored_profile_fields(value: str, profile: dict[str, Any]) -> tuple[str, ...]:
    fields = tuple(sorted({field.strip() for field in value.split(",") if field.strip()}))
    unknown = sorted(set(fields) - set(profile))
    if unknown:
        raise RecognitionError(
            "Unknown profile fields in cache ignore list: " + ", ".join(unknown)
        )
    return fields


def load_config(ignore_profile: str | None = None, verbose: bool = True) -> Config:
    sources = parse_source_dirs(required_env("AGENT_HEALTH_SOURCE_DIR"))
    target = expanded_path(required_env("AGENT_HEALTH_TARGET_DIR"))
    cache = expanded_path(required_env("AGENT_HEALTH_CACHE_DIR"))
    validate_roots(sources, target, cache)

    engine = required_env("AGENT_HEALTH_OCR_ENGINE")
    if engine not in SUPPORTED_OCR_ENGINES:
        supported = ", ".join(sorted(SUPPORTED_OCR_ENGINES))
        raise RecognitionError(
            f"AGENT_HEALTH_OCR_ENGINE must be one of: {supported}"
        )

    vision_api_url: str | None = None
    vision_api_key: str | None = None
    vision_model: str | None = None
    paddle_vl_server_url: str | None = None
    paddle_vl_model: str | None = None
    if engine == VISION_ENGINE:
        vision_api_url = os.environ.get("AGENT_HEALTH_VISION_API_URL", "").strip() or None
        vision_api_key = required_env("AGENT_HEALTH_VISION_API_KEY")
        vision_model = required_env("AGENT_HEALTH_VISION_MODEL")
    elif engine == PADDLE_VL_ENGINE:
        paddle_vl_server_url = required_env("AGENT_HEALTH_PADDLE_VL_SERVER_URL")
        paddle_vl_model = required_env("AGENT_HEALTH_PADDLE_VL_MODEL")

    try:
        timeout = int(os.environ.get("AGENT_HEALTH_OCR_TIMEOUT_SECONDS", "600"))
    except ValueError as exc:
        raise RecognitionError("AGENT_HEALTH_OCR_TIMEOUT_SECONDS must be an integer") from exc
    if timeout <= 0:
        raise RecognitionError("AGENT_HEALTH_OCR_TIMEOUT_SECONDS must be positive")

    profile = {
        "engine": engine,
        "vision_api_url": vision_api_url,
        "vision_model": vision_model,
        "paddle_vl_server_url": paddle_vl_server_url,
        "paddle_vl_model": paddle_vl_model,
        "ocr_output_schema": OCR_OUTPUT_SCHEMA_VERSION,
        "healthos_version": VERSION,
    }
    ignored_value = (
        ignore_profile
        if ignore_profile is not None
        else os.environ.get("AGENT_HEALTH_CACHE_IGNORE_PROFILE", "healthos_version")
    )
    profile_ignored = parse_ignored_profile_fields(ignored_value, profile)
    profile_for_hash = {
        key: value for key, value in profile.items() if key not in profile_ignored
    }
    return Config(
        sources=sources,
        target=target,
        cache=cache,
        engine=engine,
        vision_api_url=vision_api_url,
        vision_api_key=vision_api_key,
        vision_model=vision_model,
        paddle_vl_server_url=paddle_vl_server_url,
        paddle_vl_model=paddle_vl_model,
        timeout=timeout,
        profile=profile,
        profile_ignored=profile_ignored,
        profile_hash=sha256_bytes(canonical_json(profile_for_hash).encode("utf-8")),
        verbose=verbose,
    )


def requirement_diagnostic(result: Any) -> PreflightDiagnostic:
    components = getattr(result, "missing_components", ()) or (
        (result.missing_component,) if result.missing_component else ()
    )
    component_type = result.component_type
    # Only Python-package failures are fixed by installing a HealthOS extra.
    # Configuration failures need an environment variable, and binaries need a
    # platform package, so they must not be rendered as an extra to install.
    installable = component_type in {
        "python-package",
        "python-runtime",
        "binary-or-python-package",
    }
    extra = HEALTHOS_EXTRAS.get(result.ocr_extra) if installable else None
    if component_type == "configuration":
        category = "environment"
    elif component_type == "binary":
        category = "binary"
    elif component_type == "engine":
        category = "environment"
    else:
        category = "package"
    return PreflightDiagnostic(
        category=category,
        code=result.code,
        message=str(result.code).replace("_", " ").capitalize(),
        engine=result.engine,
        missing_component=result.missing_component,
        missing_components=components,
        components_relation=getattr(result, "components_relation", "all"),
        healthos_extra=extra,
        component_type=component_type,
        first_run_note=result.first_run_note,
    )


def probe_paddle_vl_service(server_url: str) -> PreflightDiagnostic | None:
    parsed = urlparse(server_url)
    host = parsed.hostname
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if not host:
        return PreflightDiagnostic(
            category="service",
            code="PADDLE_VL_SERVER_UNAVAILABLE",
            message=f"Invalid PaddleOCR-VL server URL: {server_url}",
            engine=PADDLE_VL_ENGINE,
            missing_component="paddle_vl_server_url",
            component_type="service",
        )
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return None
    except OSError as exc:
        return PreflightDiagnostic(
            category="service",
            code="PADDLE_VL_SERVER_UNAVAILABLE",
            message=f"PaddleOCR-VL service is not reachable at {server_url}: {exc}",
            engine=PADDLE_VL_ENGINE,
            missing_component="paddle_vl_server_url",
            component_type="service",
        )


def run_preflight(
    ignore_profile: str | None = None, verbose: bool = True
) -> PreflightResult:
    required = [
        "AGENT_HEALTH_SOURCE_DIR",
        "AGENT_HEALTH_TARGET_DIR",
        "AGENT_HEALTH_CACHE_DIR",
        "AGENT_HEALTH_OCR_ENGINE",
    ]
    engine = os.environ.get("AGENT_HEALTH_OCR_ENGINE", "").strip()
    if engine == VISION_ENGINE:
        required.extend(["AGENT_HEALTH_VISION_API_KEY", "AGENT_HEALTH_VISION_MODEL"])
    elif engine == PADDLE_VL_ENGINE:
        required.extend([
            "AGENT_HEALTH_PADDLE_VL_SERVER_URL",
            "AGENT_HEALTH_PADDLE_VL_MODEL",
        ])
    missing = [name for name in required if not os.environ.get(name, "").strip()]
    if missing:
        return PreflightResult(
            config=None,
            diagnostics=tuple(
                PreflightDiagnostic(
                    category="environment",
                    code="MISSING_ENVIRONMENT_VARIABLE",
                    message=f"Missing required environment variable: {name}",
                    missing_component=name,
                    component_type="configuration",
                )
                for name in missing
            ),
        )

    try:
        config = load_config(ignore_profile=ignore_profile, verbose=verbose)
    except RecognitionError as exc:
        message = str(exc)
        category = "path" if "path" in message.lower() or "director" in message.lower() else "environment"
        return PreflightResult(
            config=None,
            diagnostics=(
                PreflightDiagnostic(
                    category=category,
                    code="INVALID_CONFIGURATION",
                    message=message,
                    engine=engine or None,
                    component_type="configuration",
                ),
            ),
        )

    try:
        import pro.ledin.ocr as ocr
    except (ImportError, OSError) as exc:
        return PreflightResult(
            config=None,
            diagnostics=(
                PreflightDiagnostic(
                    category="package",
                    code="OCR_PACKAGE_MISSING",
                    message=f"Installed pro-ledin-ocr package could not be imported: {exc}",
                    engine=config.engine,
                    missing_component="pro-ledin-ocr",
                    component_type="python-package",
                ),
            ),
        )

    ocr_version = getattr(ocr, "__version__", "unknown")
    stale = [name for name in REQUIRED_OCR_ATTRIBUTES if not hasattr(ocr, name)]
    if stale:
        return PreflightResult(
            config=None,
            diagnostics=(
                PreflightDiagnostic(
                    category="package",
                    code="OCR_PACKAGE_TOO_OLD",
                    message=(
                        f"Installed pro-ledin-ocr {ocr_version} is missing required API: "
                        + ", ".join(stale)
                    ),
                    engine=config.engine,
                    missing_component="pro-ledin-ocr>=0.7.0",
                    missing_components=("pro-ledin-ocr>=0.7.0",),
                    healthos_extra="pro-ledin-healthos",
                    component_type="python-package",
                ),
            ),
            ocr_version=ocr_version,
        )

    diagnostics: list[PreflightDiagnostic] = []
    try:
        engine_result = ocr.probe_engine_requirements(
            config.engine,
            vision_api_key=config.vision_api_key or "",
            vision_model=config.vision_model or "",
            paddle_vl_server_url=config.paddle_vl_server_url or "",
            paddle_vl_model=config.paddle_vl_model or "",
        )
        pdf_result = ocr.probe_pdf_requirements()
    except Exception as exc:
        return PreflightResult(
            config=None,
            diagnostics=(
                PreflightDiagnostic(
                    category="package",
                    code="OCR_PREFLIGHT_FAILED",
                    message=f"OCR requirement probe failed: {exc}",
                    engine=config.engine,
                    missing_component="pro-ledin-ocr",
                    healthos_extra="pro-ledin-healthos",
                    component_type="python-package",
                ),
            ),
            ocr_version=ocr_version,
        )
    if not engine_result.available:
        diagnostics.append(requirement_diagnostic(engine_result))
    elif config.engine == PADDLE_VL_ENGINE and config.paddle_vl_server_url:
        service_diagnostic = probe_paddle_vl_service(config.paddle_vl_server_url)
        if service_diagnostic is not None:
            diagnostics.append(service_diagnostic)
    # HealthOS always accepts PDF sources, so PDF render/text backends are a
    # hard requirement regardless of the selected engine.
    if not pdf_result.available:
        diagnostics.append(requirement_diagnostic(pdf_result))
    if diagnostics:
        return PreflightResult(
            config=None,
            diagnostics=tuple(diagnostics),
            ocr_version=ocr_version,
            ocr_first_run_note=engine_result.first_run_note,
        )
    return PreflightResult(
        config=config,
        diagnostics=(),
        ocr_version=ocr_version,
        ocr_first_run_note=engine_result.first_run_note,
    )


def print_preflight_failure(result: PreflightResult) -> None:
    print("HealthOS preflight failed:", file=sys.stderr)
    for diagnostic in result.diagnostics:
        print(f"  [{diagnostic.category}/{diagnostic.code}] {diagnostic.message}", file=sys.stderr)
        if diagnostic.engine:
            print(f"    Engine: {diagnostic.engine}", file=sys.stderr)
        components = diagnostic.missing_components or (
            (diagnostic.missing_component,) if diagnostic.missing_component else ()
        )
        if components:
            separator = " or " if diagnostic.components_relation == "any" else ", "
            label = "Missing (any one)" if diagnostic.components_relation == "any" else "Missing"
            print(f"    {label}: {separator.join(components)}", file=sys.stderr)
        if diagnostic.component_type == "configuration":
            variables = [
                CONFIG_COMPONENT_ENV.get(component, component) for component in components
            ]
            print(f"    Set environment variable: {', '.join(variables)}", file=sys.stderr)
        elif diagnostic.component_type == "service":
            print(
                "    Start local service: mlx_vlm.server --host 127.0.0.1 --port 8111",
                file=sys.stderr,
            )
        elif diagnostic.healthos_extra:
            print(f"    Install extra: {diagnostic.healthos_extra}", file=sys.stderr)
            if diagnostic.component_type == "binary-or-python-package":
                print(
                    "    Or install the equivalent platform system package.",
                    file=sys.stderr,
                )
        elif diagnostic.component_type == "binary":
            print("    Install as a platform system package.", file=sys.stderr)
        elif diagnostic.component_type == "engine":
            print(
                "    Set AGENT_HEALTH_OCR_ENGINE to a supported engine: "
                + ", ".join(sorted(SUPPORTED_OCR_ENGINES)),
                file=sys.stderr,
            )
        if diagnostic.first_run_note:
            print(f"    Note: {diagnostic.first_run_note}", file=sys.stderr)
    print(f"  Python: {sys.executable}", file=sys.stderr)
    print(
        "  Next: resolve the listed requirements in this environment, then "
        "rerun the original healthos command.",
        file=sys.stderr,
    )


def print_doctor(result: PreflightResult) -> None:
    config = result.config
    if config is None:
        raise RecognitionError("doctor called without a validated configuration")
    print("HealthOS doctor: ready")
    print(f"  source directories: {len(config.sources)}")
    for source in config.sources:
        print(f"  source: {source}")
    print(f"  target: {config.target}")
    print(f"  cache: {config.cache}")
    print(f"  OCR engine: {config.engine}")
    if config.engine == PADDLE_VL_ENGINE:
        print(f"  PaddleOCR-VL server: {config.paddle_vl_server_url}")
        print(f"  PaddleOCR-VL model: {config.paddle_vl_model}")
    print(f"  OCR package: pro-ledin-ocr {result.ocr_version}")
    if result.ocr_first_run_note:
        print(f"  Note: {result.ocr_first_run_note}")
    print(f"  Python: {sys.executable}")


def ensure_write_path(path: Path, roots: Iterable[Path]) -> None:
    resolved = path.resolve()
    if not any(is_within(resolved, root.resolve()) for root in roots):
        raise RecognitionError(f"Refusing write outside target/cache: {resolved}")


def atomic_write(path: Path, content: str | bytes, roots: Iterable[Path]) -> bool:
    ensure_write_path(path, roots)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode("utf-8") if isinstance(content, str) else content
    if path.exists() and path.read_bytes() == data:
        return False
    temporary = path.with_name(f".{path.name}.tmp")
    ensure_write_path(temporary, roots)
    temporary.write_bytes(data)
    temporary.replace(path)
    return True


def scan_source(source: Path, prefix: str = "") -> list[SourceDocument]:
    documents: list[SourceDocument] = []
    for path in sorted(source.rglob("*"), key=lambda item: item.as_posix().casefold()):
        if not path.is_file() or path.name.startswith(".") or path.name.startswith("~$"):
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        stat = path.stat()
        documents.append(
            SourceDocument(
                path=path,
                relative=prefix + path.relative_to(source).as_posix(),
                sha256=sha256_file(path),
                size=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
            )
        )
    return documents


def scan_sources(sources: Iterable[Path]) -> list[SourceDocument]:
    sources = tuple(sources)
    documents: list[SourceDocument] = []
    for source in sources:
        # Mirror only the contents of each source directory. The source
        # directory name is never prepended, so a single source and multiple
        # sources both map their inner tree flat onto the target root.
        documents.extend(scan_source(source))
    documents.sort(key=lambda doc: doc.relative.casefold())
    return documents


def source_manifest(documents: list[SourceDocument]) -> dict[str, dict[str, Any]]:
    return {
        doc.relative: {
            "sha256": doc.sha256,
            "size": doc.size,
            "mtime_ns": doc.mtime_ns,
        }
        for doc in documents
    }


def resolve_ocr_module() -> Any:
    """Return the installed OCR package."""
    import pro.ledin.ocr as ocr

    stale = [name for name in REQUIRED_OCR_ATTRIBUTES if not hasattr(ocr, name)]
    if stale:
        raise RecognitionError(
            "Installed pro-ledin-ocr is missing required API: " + ", ".join(stale)
        )
    return ocr


# Issues that are recorded for transparency but do not, by themselves, mean the
# recognition needs human review. `text_layer_rejected` means HealthOS correctly
# bypassed an unreadable embedded text layer and ran OCR instead.
INFORMATIONAL_ISSUES = frozenset({"text_layer_rejected"})


def blocking_issues(issues: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Issues that should flip recognition status to ``failed``."""
    return tuple(issue for issue in issues if issue not in INFORMATIONAL_ISSUES)


def normalized_ocr_issues(pages: list[dict[str, Any]]) -> tuple[str, ...]:
    issues: list[str] = []
    for page in pages:
        page_issues = page.get("issues")
        if isinstance(page_issues, (list, tuple)):
            issues.extend(str(issue) for issue in page_issues if str(issue).strip())
        if page.get("flag") and not page_issues:
            issues.append("ocr_review_recommended")
    return tuple(dict.fromkeys(issues))


def run_ocr(config: Config, document: SourceDocument) -> RecognitionResult:
    ocr_module = resolve_ocr_module()
    options = ocr_module.RecognizeOptions(
        engine=config.engine,
        vision_api_url=config.vision_api_url or "",
        vision_api_key=config.vision_api_key or "",
        vision_model=config.vision_model or "",
        paddle_vl_server_url=config.paddle_vl_server_url or "",
        paddle_vl_model=config.paddle_vl_model or "",
        # Bounds the vision HTTP request via the openai SDK's own client
        # timeout. Local engines run in-process with no external kill switch
        # now that recognition is a library call rather than a subprocess.
        timeout=float(config.timeout),
        # Progress logging only. The OCR capability dump is opt-in via
        # Caps(report=True) and is never emitted per document.
        verbose=config.verbose,
    )
    try:
        pages = ocr_module.recognize(document.path, options)
    except ocr_module.OcrRequirementError as exc:
        diagnostic = requirement_diagnostic(exc.result)
        extra = f" Install extra: {diagnostic.healthos_extra}." if diagnostic.healthos_extra else ""
        note = f" Note: {diagnostic.first_run_note}" if diagnostic.first_run_note else ""
        missing = ", ".join(diagnostic.missing_components) or str(
            diagnostic.missing_component
        )
        raise RecognitionError(
            f"ocr requirement failed [{diagnostic.code}]: missing "
            f"{missing}.{extra}{note}"
        ) from exc
    except Exception as exc:
        raise RecognitionError(f"ocr recognition failed: {exc}") from exc
    markdown = ocr_module.to_markdown(pages, document.path.name)
    if not markdown.strip():
        raise RecognitionError("ocr recognition produced empty output")
    issues = list(normalized_ocr_issues(pages))
    issues.extend(validate_markdown(markdown))
    return RecognitionResult(markdown, tuple(dict.fromkeys(issues)))


def cache_path_for(config: Config, document: SourceDocument) -> Path:
    return config.cache / "responses" / document.sha256 / f"{config.profile_hash}.json"


def cache_path_for_source(
    config: Config, document: SourceDocument, profile_hash: str
) -> Path:
    """Cache location for a specific profile, used to stage a new result.

    The published record keeps pointing at the cache entry that produced it, so
    a re-recognition never overwrites a file another record still references.
    """
    return config.cache / "responses" / document.sha256 / f"{profile_hash}.json"


def read_cached_response(path: Path) -> tuple[RecognitionResult, str]:
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(cached, dict):
            raise TypeError("cache response must be an object")
        version = cached.get("version", 1)
        markdown = cached["markdown"]
        raw_issues = cached.get("issues", [])
        recognized_at = cached["recognized_at"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise RecognitionError(f"invalid cache response at {path}: {exc}") from exc
    if version not in {1, CACHE_RESPONSE_VERSION}:
        raise RecognitionError(f"invalid cache response at {path}: unsupported version {version}")
    if (not isinstance(markdown, str) or not isinstance(recognized_at, str)
            or not isinstance(raw_issues, list)
            or not all(isinstance(issue, str) for issue in raw_issues)):
        raise RecognitionError(f"invalid cache response at {path}: wrong value types")
    issues = tuple(dict.fromkeys([*raw_issues, *validate_markdown(markdown)]))
    return RecognitionResult(markdown, issues), recognized_at


def recognize_document(
    config: Config, document: SourceDocument, force_ocr: bool = False
) -> tuple[RecognitionResult, bool, str]:
    cache_path = cache_path_for(config, document)
    if cache_path.exists() and not force_ocr:
        result, recognized_at = read_cached_response(cache_path)
        return result, True, recognized_at
    result = run_ocr(config, document)
    recognized_at = dt.datetime.now(dt.timezone.utc).date().isoformat()
    return result, False, recognized_at


def write_cached_response(
    config: Config, cache_path: Path, result: RecognitionResult, recognized_at: str
) -> None:
    cached = {
        "version": CACHE_RESPONSE_VERSION,
        "markdown": result.markdown,
        "issues": list(result.issues),
        "recognized_at": recognized_at,
    }
    atomic_write(
        cache_path,
        json.dumps(cached, ensure_ascii=False, indent=2) + "\n",
        [config.cache],
    )


def validate_markdown(markdown: str) -> list[str]:
    issues: list[str] = []
    stripped = markdown.strip()
    if not stripped:
        issues.append("empty_markdown")
        return issues
    opener = stripped.casefold()[:240]
    if any(opener.startswith(value) for value in BANNED_OPENERS):
        issues.append("model_preamble_or_refusal")
    return issues


def sanitize_scalar(value: str) -> str:
    collapsed = re.sub(r"[\x00-\x1f\x7f]+", " ", value).strip()
    return collapsed[:500]


def yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    return json.dumps(sanitize_scalar(str(value)), ensure_ascii=False)


def markdown_frontmatter(metadata: dict[str, Any]) -> str:
    lines = ["---"]
    for key, value in metadata.items():
        if isinstance(value, list):
            lines.append(f"{key}:")
            lines.extend(f"  - {yaml_scalar(item)}" for item in value)
        else:
            lines.append(f"{key}: {yaml_scalar(value)}")
    lines.append("---")
    return "\n".join(lines)


def safe_source_name(path: Path) -> str:
    stem = unicodedata.normalize("NFC", path.stem).strip().replace("/", "-").replace("\\", "-")
    stem = re.sub(r"[\x00-\x1f:]", "-", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" .-")
    return stem or "document"


def strip_leading_h1(markdown: str) -> str:
    lines = markdown.splitlines()
    index = 0
    while index < len(lines) and not lines[index].strip():
        index += 1
    if index < len(lines) and lines[index].lstrip().startswith("# "):
        index += 1
        while index < len(lines) and not lines[index].strip():
            index += 1
        return "\n".join(lines[index:]).strip()
    return markdown.strip()


def read_frontmatter_field(path: Path, field: str) -> str | None:
    if not path.is_file():
        return None
    content = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(rf'^{field}:\s*"(.*)"\s*$', content, re.MULTILINE)
    return json.loads(f'"{match.group(1)}"') if match else None


def output_path_for(config: Config, document: SourceDocument) -> Path:
    """Mirror the source tree one-to-one under target.

    The recognized Markdown lands at the same relative path as its source
    document (subfolders preserved), with the source filename stem sanitized
    and a `.md` suffix.

    Because source directory names are not prepended, two distinct documents
    from different source roots can share the same relative path. To avoid
    silent overwrites, when the candidate file already belongs to a different
    source document (different content hash) the filename is prefixed with a
    short content hash.
    """
    parent = config.target / Path(document.relative).parent
    candidate = parent / f"{safe_source_name(document.path)}.md"
    existing_sha = read_frontmatter_field(candidate, "source_sha256")
    if existing_sha is not None and existing_sha != document.sha256:
        candidate = parent / f"{document.sha256[:8]}-{safe_source_name(document.path)}.md"
    return candidate


def build_markdown(
    config: Config,
    document: SourceDocument,
    markdown: str,
    status: str,
    issues: list[str],
    recognized_at: str,
) -> str:
    """Render a document using the *current* profile.

    Only new documents and explicit ``--force-ocr`` runs use this. Historical
    restores go through :func:`compose_markdown` with recorded metadata.
    """
    metadata = {
        "type": "medical-document",
        "source_path": document.relative,
        "source_sha256": document.sha256,
        "source_type": document.path.suffix.lower().lstrip("."),
        "engine": config.engine,
        "vision_model": config.vision_model,
        "paddle_vl_model": config.paddle_vl_model,
        "healthos_version": VERSION,
        "profile_ignored": list(config.profile_ignored),
        "profile_sha256": config.profile_hash,
        "recognized_at": recognized_at,
        "status": status,
        "issues": issues,
    }
    return compose_markdown(markdown_frontmatter(metadata), markdown)


FRONTMATTER_PATTERN = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)


def split_frontmatter(text: str) -> tuple[str, str] | None:
    """Split a rendered document into its fenced frontmatter and body."""
    match = FRONTMATTER_PATTERN.match(text)
    if match is None:
        return None
    return f"---\n{match.group(1)}\n---", text[match.end():]


def compose_markdown(frontmatter: str, markdown: str) -> str:
    """Join a fenced frontmatter block and an OCR body byte-faithfully."""
    return f"{frontmatter}\n\n{strip_leading_h1(markdown)}\n".rstrip() + "\n"


def manifest_path(config: Config) -> Path:
    return config.cache / "manifest.json"


def manifest_entry_key(entry: ManifestEntry) -> str:
    return f"{entry.source_path}\0{entry.source_sha256}\0{entry.profile_hash}"


def manifest_entry_for(
    config: Config,
    document: SourceDocument,
    output_path: Path,
    output_sha256: str,
    recognized_at: str,
    rendered_frontmatter: str | None = None,
    cache_path: Path | None = None,
) -> ManifestEntry:
    return ManifestEntry(
        source_sha256=document.sha256,
        profile_hash=config.profile_hash,
        recognized_at=recognized_at,
        source_path=str(document.path),
        output_path=str(output_path),
        output_sha256=output_sha256,
        cache_path=str(cache_path or cache_path_for(config, document)),
        rendered_frontmatter=rendered_frontmatter,
    )


MANIFEST_V1_FIELDS = {
    "source_sha256",
    "profile_hash",
    "recognized_at",
    "source_path",
    "output_path",
    "output_sha256",
    "cache_path",
}
MANIFEST_V2_FIELDS = MANIFEST_V1_FIELDS | {"rendered_frontmatter"}


def load_manifest(config: Config) -> tuple[dict[str, ManifestEntry], list[str]]:
    path = manifest_path(config)
    if not path.exists():
        return {}, []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_entries = payload["entries"]
        version = payload.get("version")
        if version not in MANIFEST_SUPPORTED_VERSIONS or not isinstance(raw_entries, list):
            raise ValueError("unsupported manifest schema")
        entries: dict[str, ManifestEntry] = {}
        errors: list[str] = []
        for raw in raw_entries:
            if not isinstance(raw, dict) or not MANIFEST_V1_FIELDS <= set(raw) <= MANIFEST_V2_FIELDS:
                raise ValueError("invalid manifest entry fields")
            if not all(isinstance(raw[name], str) for name in MANIFEST_V1_FIELDS):
                raise ValueError("manifest entry values must be strings")
            rendered = raw.get("rendered_frontmatter")
            if rendered is not None and not isinstance(rendered, str):
                raise ValueError("manifest entry values must be strings")
            entry = ManifestEntry(**{**raw, "rendered_frontmatter": rendered})
            key = manifest_entry_key(entry)
            if key in entries:
                errors.append(f"duplicate manifest entry: {entry.source_path}")
            entries[key] = entry
        return entries, errors
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return {}, [f"invalid manifest at {path}: {exc}"]


def write_manifest(config: Config, entries: dict[str, ManifestEntry]) -> None:
    payload = {
        "version": MANIFEST_VERSION,
        "entries": [
            {
                "source_sha256": entry.source_sha256,
                "profile_hash": entry.profile_hash,
                "recognized_at": entry.recognized_at,
                "source_path": entry.source_path,
                "output_path": entry.output_path,
                "output_sha256": entry.output_sha256,
                "cache_path": entry.cache_path,
                "rendered_frontmatter": entry.rendered_frontmatter,
            }
            for entry in sorted(
                entries.values(),
                key=lambda value: (value.source_path.casefold(), value.source_sha256),
            )
        ],
    }
    atomic_write(
        manifest_path(config),
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        [config.cache],
    )


def entry_matches_output(entry: ManifestEntry, output_path: Path) -> bool:
    if not output_path.is_file():
        return False
    try:
        return sha256_file(output_path) == entry.output_sha256
    except OSError:
        return False


class Provenance:
    """What HealthOS knows about the Markdown published for one source path.

    ``entry`` is the active record: the result the tracked Markdown currently
    represents. It is chosen from the last successfully published output, never
    from "the most recent OCR run". ``error`` explains why no single record can
    be trusted; callers report it instead of guessing or re-running OCR.
    """

    __slots__ = ("entry", "output_path", "error")

    def __init__(
        self,
        entry: ManifestEntry | None,
        output_path: Path,
        error: str | None = None,
    ) -> None:
        self.entry = entry
        self.output_path = output_path
        self.error = error


def resolve_provenance(
    entries: Iterable[ManifestEntry], fallback_output: Path
) -> Provenance:
    candidates = list(entries)
    if not candidates:
        return Provenance(None, fallback_output)

    groups: dict[str, list[ManifestEntry]] = {}
    for entry in candidates:
        groups.setdefault(entry.output_path, []).append(entry)

    published: list[ManifestEntry] = []
    for output_path, group in groups.items():
        digest_matches = [
            entry for entry in group if entry_matches_output(entry, Path(output_path))
        ]
        if len(digest_matches) == 1:
            published.append(digest_matches[0])
        elif len(digest_matches) > 1:
            digests = {entry.output_sha256 for entry in digest_matches}
            if len(digests) == 1:
                # Identical results published twice (for example a re-render
                # under another profile): any one reproduces the same bytes.
                published.extend(digest_matches)
            else:
                return Provenance(
                    None,
                    Path(output_path),
                    f"ambiguous published provenance for {output_path}: "
                    f"{len(digest_matches)} records match the live output digest",
                )
        elif len(group) == 1:
            # The tracked Markdown is missing or hand-edited, but only one
            # record exists, so it is unambiguously the intended result.
            published.append(group[0])

    if len(published) == 1:
        entry = published[0]
        return Provenance(entry, Path(entry.output_path))
    if not published:
        return Provenance(
            None,
            fallback_output,
            f"unknown published provenance for {fallback_output}: the tracked "
            "Markdown matches no manifest record and no single record identifies it",
        )
    outputs = {entry.output_path for entry in published}
    if len(outputs) > 1:
        return Provenance(
            None,
            fallback_output,
            "ambiguous published provenance: several outputs still match their "
            "recorded digests for one source document: " + ", ".join(sorted(outputs)),
        )
    return Provenance(
        None,
        Path(published[0].output_path),
        "ambiguous published provenance for one source document: several records "
        "share the live output digest",
    )


def read_entry_rendering(
    entry: ManifestEntry,
) -> tuple[str | None, tuple[str, ...], str | None, str | None]:
    """Read the body/issues/date that belong to a manifest record.

    Returns ``(markdown, issues, recognized_at, cache_error)``. A missing or
    corrupt cache is reported, never repaired by re-running OCR on the spot.
    """
    try:
        result, recognized_at = read_cached_response(Path(entry.cache_path))
    except RecognitionError as exc:
        return None, (), None, str(exc)
    return result.markdown, result.issues, recognized_at, None


def recorded_frontmatter(entry: ManifestEntry, output_path: Path) -> str | None:
    """Frontmatter published with this record, if provenance is available.

    Manifest v2 stores it verbatim, so restores no longer depend on the live
    file. A legacy v1 record falls back to the frontmatter of its published
    output, which is the only surviving copy of that historical metadata.

    Two deliberate choices for the fallback:

    * The profile digest is not compared. An archive that was already re-keyed
      keeps its original profile digests inside the Markdown, and those are
      exactly the historical metadata a restore must reproduce.
    * The output digest is not compared. A manual edit changes the body while
      leaving frontmatter intact; refusing to read it would turn a routine edit
      into "unknown provenance". The source digest still proves the file
      belongs to this record.

    Anything that cannot be tied to this record returns ``None``, so the caller
    reports unknown provenance instead of borrowing the current profile.
    """
    if entry.rendered_frontmatter is not None:
        return entry.rendered_frontmatter
    if not output_path.is_file():
        return None
    try:
        text = output_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    parts = split_frontmatter(text)
    if parts is None:
        return None
    if read_frontmatter_field(output_path, "source_sha256") != entry.source_sha256:
        return None
    return parts[0]


def inspect_state(config: Config, documents: list[SourceDocument]) -> Inspection:
    manifest, manifest_errors = load_manifest(config)
    current_by_path = {str(document.path): document for document in documents}
    by_source_path: dict[str, list[ManifestEntry]] = {}
    for entry in manifest.values():
        by_source_path.setdefault(entry.source_path, []).append(entry)

    source_missing: list[ManifestEntry] = []
    source_changed: list[ManifestEntry] = []
    for entry in manifest.values():
        current = current_by_path.get(entry.source_path)
        if current is None:
            source_missing.append(entry)
        elif current.sha256 != entry.source_sha256:
            source_changed.append(entry)

    items: list[InspectionItem] = []
    provenance_errors: list[str] = []
    expected_cache_paths: set[Path] = set()
    claimed_outputs: dict[str, str] = {}
    for document in documents:
        provenance = resolve_provenance(
            by_source_path.get(str(document.path), []),
            output_path_for(config, document),
        )
        entry = provenance.entry
        output_path = provenance.output_path
        output_key = str(output_path).casefold()
        claimed_sha = claimed_outputs.get(output_key)
        hash_length = 8
        collision_index = 0
        while claimed_sha is not None and claimed_sha != document.sha256:
            if hash_length <= len(document.sha256):
                prefix = document.sha256[:hash_length]
                output_path = output_path.with_name(
                    f"{prefix}-{safe_source_name(document.path)}.md"
                )
                hash_length += 4
            else:
                collision_index += 1
                output_path = output_path.with_name(
                    f"{document.sha256}-{collision_index}-{safe_source_name(document.path)}.md"
                )
            output_key = str(output_path).casefold()
            claimed_sha = claimed_outputs.get(output_key)
        claimed_outputs[output_key] = document.sha256

        cache_path = Path(entry.cache_path) if entry is not None else cache_path_for(
            config, document
        )
        expected_cache_paths.add(cache_path)
        cached_markdown: str | None = None
        cached_issues: tuple[str, ...] = ()
        recognized_at: str | None = None
        rendered_cache: str | None = None
        cache_error: str | None = None
        if entry is not None:
            cached_markdown, cached_issues, recognized_at, cache_error = (
                read_entry_rendering(entry)
            )
            if cache_error is None and cached_markdown is not None:
                frontmatter = recorded_frontmatter(entry, output_path)
                if frontmatter is None:
                    cache_error = (
                        f"unknown historical metadata for {document.relative}: no "
                        "rendered frontmatter was recorded and the published output "
                        f"at {output_path} no longer matches its digest"
                    )
                else:
                    rendered_cache = compose_markdown(frontmatter, cached_markdown)
        else:
            # No trusted published record for this path. A cache entry for the
            # current profile may exist from an interrupted run; it is a
            # pending result, so it is rendered with today's profile and still
            # may not silently overwrite an existing file.
            staged_path = cache_path_for(config, document)
            if staged_path.exists():
                try:
                    cached_result, recognized_at = read_cached_response(staged_path)
                    cached_markdown = cached_result.markdown
                    cached_issues = cached_result.issues
                    rendered_cache = build_markdown(
                        config,
                        document,
                        cached_markdown,
                        "failed" if blocking_issues(cached_issues) else "recognized",
                        list(cached_issues),
                        recognized_at,
                    )
                except RecognitionError as exc:
                    cache_error = str(exc)

        output_exists = output_path.is_file()
        output_modified = bool(
            output_exists
            and rendered_cache is not None
            and output_path.read_text(encoding="utf-8", errors="replace") != rendered_cache
        )
        if provenance.error:
            provenance_errors.append(provenance.error)
        items.append(
            InspectionItem(
                document=document,
                cache_path=cache_path,
                output_path=output_path,
                manifest_entry=entry,
                cached_markdown=cached_markdown,
                cached_issues=cached_issues,
                recognized_at=recognized_at,
                rendered_cache=rendered_cache,
                cache_error=cache_error,
                output_exists=output_exists,
                output_modified=output_modified,
                provenance_error=provenance.error,
            )
        )

    manifest_cache_paths = {Path(entry.cache_path) for entry in manifest.values()}
    cache_absent_from_manifest: list[Path] = []
    responses = config.cache / "responses"
    if responses.is_dir():
        for path in sorted(responses.glob("*/*.json")):
            if path not in manifest_cache_paths and path not in expected_cache_paths:
                cache_absent_from_manifest.append(path)

    manifest_outputs = {Path(entry.output_path) for entry in manifest.values()}
    manual_outputs = tuple(
        path
        for path in sorted(config.target.rglob("*.md"))
        if path not in manifest_outputs
    ) if config.target.is_dir() else ()

    return Inspection(
        documents=tuple(items),
        manifest=manifest,
        source_missing=tuple(source_missing),
        source_changed=tuple(source_changed),
        cache_absent_from_manifest=tuple(cache_absent_from_manifest),
        manual_outputs=manual_outputs,
        manifest_errors=tuple(manifest_errors),
        provenance_errors=tuple(dict.fromkeys(provenance_errors)),
    )


def planned_action(
    item: InspectionItem, force_ocr: bool, force_overwrite: bool
) -> str:
    """Decide what to do from the *published* record, not the newest OCR.

    Permission model:

    * ``--force-overwrite`` restores from a matching historical cache; it never
      runs OCR on its own.
    * ``--force-ocr`` refreshes a result HealthOS still owns; it never replaces
      Markdown a person edited, and never replaces a published result whose
      source has since changed without ``--force-overwrite``.
    * An unchanged, owned output is a silent skip and never triggers OCR.
    """
    entry = item.manifest_entry
    owned = entry is not None and entry_matches_output(entry, item.output_path)
    cache_hit = item.cached_markdown is not None

    if item.provenance_error:
        # Ambiguous provenance is reported, never silently re-OCR'd. An
        # explicit OCR request (plus permission to replace the file) may
        # publish a fresh, unambiguous result.
        if force_ocr and (force_overwrite or not item.output_exists):
            return "ocr"
        return "invalid-provenance"

    if item.cache_error:
        # The historical cache or its rendered metadata is broken. Only an
        # explicit OCR run may repair it, and only when the published Markdown
        # may be replaced.
        if force_ocr and (not item.output_exists or owned or force_overwrite):
            return "ocr"
        return "invalid-cache"

    if not item.output_exists:
        # A missing Markdown is restored from the recorded result; OCR is never
        # used to regenerate text that is already known.
        return "restore-from-cache" if cache_hit else "ocr"

    if entry is not None and entry.source_sha256 != item.document.sha256:
        # The source changed after it was published. Refreshing the tracked
        # Markdown is an explicit, two-part decision.
        return "re-ocr" if (force_ocr and force_overwrite) else "conflict"

    if item.output_modified:
        if force_ocr and force_overwrite:
            return "re-ocr" if cache_hit else "ocr"
        if force_ocr:
            return "conflict"
        if force_overwrite:
            return "overwrite-from-cache" if cache_hit else "skip"
        return "conflict"

    if entry is None:
        # Nothing published for this source yet.
        if cache_hit:
            if item.output_modified or not item.output_exists:
                if force_ocr and force_overwrite:
                    return "re-ocr"
                if force_ocr:
                    return "conflict"
                if force_overwrite:
                    return "overwrite-from-cache"
                return "conflict"
            if force_ocr:
                return "re-ocr"
            if force_overwrite:
                return "overwrite-from-cache"
            return "skip"
        if item.output_exists and not force_overwrite:
            return "conflict"
        return "ocr"

    if force_ocr:
        return "re-ocr" if cache_hit else "ocr"
    if force_overwrite and cache_hit:
        return "overwrite-from-cache"
    return "skip"


def select_single_file(
    items: tuple[InspectionItem, ...], value: str
) -> tuple[InspectionItem, ...]:
    requested = Path(value).expanduser()
    absolute = requested.resolve() if requested.is_absolute() else None
    matches = tuple(
        item
        for item in items
        if (absolute is not None and item.document.path == absolute)
        or item.document.relative == value
    )
    if not matches:
        raise RecognitionError(f"Single source file not found: {value}")
    if len(matches) > 1:
        raise RecognitionError(f"Single source file is ambiguous: {value}")
    return matches


def print_index_stats(stats: dict[str, int], dry_run: bool) -> None:
    print("Index plan (dry-run):" if dry_run else "Index complete:")
    labels = (
        ("sources", "sources scanned"),
        ("skip", "skipped"),
        ("restore-from-cache", "restored from cache"),
        ("ocr", "OCR processed"),
        ("re-ocr", "re-OCR processed"),
        ("overwrite-from-cache", "outputs overwritten"),
        ("conflict", "conflicts preserved"),
        ("invalid-cache", "invalid cache entries"),
        ("failures", "failures"),
    )
    for key, label in labels:
        value = stats.get(key, 0)
        prefix = "would " if dry_run and key in {"restore-from-cache", "ocr", "re-ocr", "overwrite-from-cache"} else ""
        print(f"  {prefix}{label}: {value}")


def staging_cache_path(
    config: Config,
    entries: dict[str, ManifestEntry],
    document: SourceDocument,
    replacing: ManifestEntry | None,
) -> Path:
    """Choose a cache file that no retained record depends on.

    Identical source bytes share one cache directory, so two documents can
    reference the same cache file. A new result is never written over a file
    another retained record still points at.
    """
    canonical = cache_path_for_source(config, document, config.profile_hash)
    replacing_key = manifest_entry_key(replacing) if replacing is not None else None
    referenced = {
        Path(entry.cache_path)
        for key, entry in entries.items()
        if key != replacing_key
    }
    if canonical not in referenced:
        return canonical
    index = 1
    while True:
        candidate = canonical.with_name(
            f"{canonical.stem}.{index}{canonical.suffix}"
        )
        if candidate not in referenced:
            return candidate
        index += 1


def publish_result(
    config: Config,
    entries: dict[str, ManifestEntry],
    item: InspectionItem,
    result: RecognitionResult,
    recognized_at: str,
) -> ManifestEntry:
    """Publish a freshly recognized result.

    The result is written to a cache path no retained record references, and
    the manifest record only changes after both the Markdown and the cache are
    written, so a failed OCR run can never replace the published result or
    clobber a cache entry another record depends on.
    """
    status = "failed" if blocking_issues(result.issues) else "recognized"
    frontmatter = markdown_frontmatter(
        {
            "type": "medical-document",
            "source_path": item.document.relative,
            "source_sha256": item.document.sha256,
            "source_type": item.document.path.suffix.lower().lstrip("."),
            "engine": config.engine,
            "vision_model": config.vision_model,
            "paddle_vl_model": config.paddle_vl_model,
            "healthos_version": VERSION,
            "profile_ignored": list(config.profile_ignored),
            "profile_sha256": config.profile_hash,
            "recognized_at": recognized_at,
            "status": status,
            "issues": list(result.issues),
        }
    )
    cache_path = staging_cache_path(config, entries, item.document, item.manifest_entry)
    rendered = compose_markdown(frontmatter, result.markdown)
    # Cache first: if anything after this fails, the published Markdown and its
    # manifest record are untouched and the extra cache file is inert.
    write_cached_response(config, cache_path, result, recognized_at)
    atomic_write(item.output_path, rendered, [config.target])
    return manifest_entry_for(
        config,
        item.document,
        item.output_path,
        sha256_file(item.output_path),
        recognized_at,
        rendered_frontmatter=frontmatter,
        cache_path=cache_path,
    )


def supersede_records(
    entries: dict[str, ManifestEntry], entry: ManifestEntry
) -> list[Path]:
    """Drop older records for the same source path, keeping their cache files.

    Superseded cache files are returned so the caller can decide (after the
    whole run succeeds) whether they are still referenced by any retained
    record before deleting them.
    """
    removable: list[Path] = []
    for key, old in list(entries.items()):
        if old.source_path != entry.source_path or key == manifest_entry_key(entry):
            continue
        old_cache = Path(old.cache_path)
        if old_cache != Path(entry.cache_path) and old_cache not in removable:
            removable.append(old_cache)
        entries.pop(key, None)
    entries[manifest_entry_key(entry)] = entry
    return removable


def process(
    config: Config,
    check: bool = False,
    force_ocr: bool = False,
    force_overwrite: bool = False,
    dry_run: bool = False,
    single_file: str | None = None,
) -> int:
    if not check and not dry_run:
        config.target.mkdir(parents=True, exist_ok=True)
        config.cache.mkdir(parents=True, exist_ok=True)
    before_documents = scan_sources(config.sources)
    before_source_manifest = source_manifest(before_documents)
    inspection = inspect_state(config, before_documents)
    if inspection.manifest_errors:
        raise RecognitionError("; ".join(inspection.manifest_errors))
    items = inspection.documents
    if single_file is not None:
        items = select_single_file(items, single_file)

    if check:
        return run_check(config, inspection)

    entries = dict(inspection.manifest)
    superseded_cache_paths: set[Path] = set()
    stats = {"sources": len(items), "failures": 0}
    for index, item in enumerate(items, 1):
        local_force_ocr = force_ocr
        local_force_overwrite = force_overwrite
        if (
            single_file is not None
            and item.cached_markdown is not None
            and not force_ocr
            and not dry_run
        ):
            answer = "n"
            if sys.stdin.isatty():
                answer = input(
                    f"Re-OCR {item.document.relative} (recognized {item.recognized_at})? [y/N] "
                ).strip().casefold()
            else:
                print(f"{item.document.relative}: non-interactive input; keeping cache")
            if answer in {"y", "yes"}:
                local_force_ocr = True
                local_force_overwrite = True

        action = planned_action(item, local_force_ocr, local_force_overwrite)
        stats[action] = stats.get(action, 0) + 1
        # Keep lifecycle progress on the same flushed stream as OCR logs so a
        # piped agent run sees the file header before model/page progress.
        print(
            f"[{index}/{len(items)}] {item.document.relative}: {action}",
            file=sys.stderr,
            flush=True,
        )
        if dry_run:
            if action in {"invalid-cache", "invalid-provenance"}:
                stats["failures"] += 1
            continue
        if action == "invalid-provenance":
            print(
                f"Error: {item.document.relative}: {item.provenance_error}",
                file=sys.stderr,
            )
            stats["failures"] += 1
            continue
        if action == "invalid-cache":
            print(f"Error: {item.document.relative}: {item.cache_error}", file=sys.stderr)
            stats["failures"] += 1
            continue
        if action == "conflict":
            print(
                f"Conflict: preserving existing output at {item.output_path}; "
                "use --force-overwrite (with --force-ocr for a changed source) "
                "to replace it",
                file=sys.stderr,
            )
            continue
        try:
            if action in {"ocr", "re-ocr"}:
                result, _, recognized_at = recognize_document(
                    config, item.document, force_ocr=True
                )
                if not result.markdown.strip():
                    raise RecognitionError("ocr recognition produced empty output")
                if blocking_issues(result.issues) and item.manifest_entry is not None:
                    # A failed recognition never replaces the published result.
                    # The active Markdown and its cache stay exactly as they are.
                    raise RecognitionError(
                        "recognition reported blocking issues; preserving the "
                        "published result: " + ", ".join(blocking_issues(result.issues))
                    )
                entry = publish_result(config, entries, item, result, recognized_at)
                superseded_cache_paths.update(supersede_records(entries, entry))
            elif action in {"restore-from-cache", "overwrite-from-cache"}:
                if item.rendered_cache is None or item.recognized_at is None:
                    raise RecognitionError(item.cache_error or "cache_missing")
                atomic_write(item.output_path, item.rendered_cache, [config.target])
                if item.manifest_entry is not None:
                    # The published result is unchanged; rewrite the file from
                    # it and only backfill provenance a legacy record lacked.
                    entry = item.manifest_entry
                    if entry.rendered_frontmatter is None:
                        parts = split_frontmatter(item.rendered_cache)
                        if parts is not None:
                            entry = replace(entry, rendered_frontmatter=parts[0])
                            entries[manifest_entry_key(item.manifest_entry)] = entry
                else:
                    # A staged result with no published record yet becomes the
                    # record for this source document.
                    entry = manifest_entry_for(
                        config,
                        item.document,
                        item.output_path,
                        sha256_file(item.output_path),
                        item.recognized_at,
                        cache_path=item.cache_path,
                    )
                    superseded_cache_paths.update(supersede_records(entries, entry))
            else:
                # A skip leaves the published record untouched. It only fills
                # in missing rendered metadata for a legacy record so the next
                # restore is byte-faithful even after the file is edited.
                if (
                    item.manifest_entry is not None
                    and item.manifest_entry.rendered_frontmatter is None
                    and item.rendered_cache is not None
                ):
                    parts = split_frontmatter(item.rendered_cache)
                    if parts is not None:
                        entry = replace(
                            item.manifest_entry, rendered_frontmatter=parts[0]
                        )
                        entries[manifest_entry_key(item.manifest_entry)] = entry
        except Exception as exc:
            print(f"Error: {item.document.relative}: {exc}", file=sys.stderr)
            stats["failures"] += 1
            continue

    after_source_manifest = source_manifest(scan_sources(config.sources))
    if before_source_manifest != after_source_manifest:
        raise RecognitionError("Source manifest changed during processing")
    if not dry_run:
        write_manifest(config, entries)
        if stats["failures"] == 0:
            retained_cache_paths = {Path(entry.cache_path) for entry in entries.values()}
            for path in superseded_cache_paths:
                if path in retained_cache_paths:
                    continue
                ensure_write_path(path, [config.cache])
                path.unlink(missing_ok=True)
    print_index_stats(stats, dry_run)
    print(f"Profile: {config.profile_hash}")
    return 1 if stats["failures"] or (stats.get("conflict", 0) and not dry_run) else 0


def run_check(config: Config, inspection: Inspection) -> int:
    errors: list[str] = list(inspection.manifest_errors)
    warnings: list[str] = []
    if not manifest_path(config).is_file() and (
        inspection.documents
        or (config.cache / "responses").is_dir()
        or inspection.manual_outputs
    ):
        errors.append(f"manifest missing: {manifest_path(config)}")

    # Historical profiles are expected: the archive may have been recognized by
    # another engine/model. A profile difference is not an error and is not
    # reported; only provenance and byte-level integrity are checked.
    output_owners: dict[str, list[ManifestEntry]] = {}
    cache_owners: dict[str, list[ManifestEntry]] = {}
    for entry in inspection.manifest.values():
        output_owners.setdefault(entry.output_path, []).append(entry)
        cache_owners.setdefault(entry.cache_path, []).append(entry)
    for path, owners in output_owners.items():
        hashes = {entry.source_sha256 for entry in owners}
        if len(hashes) > 1:
            errors.append(f"duplicate output ownership: {path}")
    for path, owners in cache_owners.items():
        hashes = {entry.source_sha256 for entry in owners}
        if len(hashes) > 1:
            errors.append(f"duplicate cache ownership: {path}")

    for message in inspection.provenance_errors:
        errors.append(message)
    for entry in inspection.source_missing:
        errors.append(f"source missing: {entry.source_path}")
    for entry in inspection.source_changed:
        current_hash = sha256_file(Path(entry.source_path))
        errors.append(
            f"source hash changed: {entry.source_path}: "
            f"{entry.source_sha256[:12]} -> {current_hash[:12]}"
        )
    for path in inspection.cache_absent_from_manifest:
        errors.append(f"cache absent from manifest: {path}")

    for item in inspection.documents:
        if item.cache_error:
            errors.append(item.cache_error)
            continue
        entry = item.manifest_entry
        if entry is None:
            errors.append(f"manifest entry missing: {item.document.relative}")
            continue
        if Path(entry.output_path) != item.output_path:
            errors.append(f"output path mismatch: {item.document.relative}")
        if Path(entry.cache_path) != item.cache_path:
            errors.append(f"cache path mismatch: {item.document.relative}")
        if not item.output_exists:
            errors.append(f"output missing: {item.document.relative}: {item.output_path}")
            continue
        if item.output_modified:
            # A hand-edited Markdown is preserved, never re-recognized over.
            warnings.append(
                f"output modified: {item.document.relative}: {item.output_path}"
            )
        elif item.rendered_cache is not None:
            actual = sha256_file(item.output_path)
            if actual != entry.output_sha256:
                warnings.append(
                    f"output digest changed: {item.document.relative}: {item.output_path}"
                )
    for path in inspection.manual_outputs:
        warnings.append(f"manual target file: {path}")

    if errors:
        print("Check failed:")
        for message in errors:
            print(f"- {message}")
    else:
        print("Check passed.")
    if warnings:
        print("Warnings:")
        for message in warnings:
            print(f"- {message}")
    print("Check stats:")
    print(f"  current sources: {len(inspection.documents)}")
    print(f"  errors: {len(errors)}")
    print(f"  warnings: {len(warnings)}")
    print(f"  manifest entries: {len(inspection.manifest)}")
    return 1 if errors else 0


def prune_cache(config: Config, dry_run: bool = False) -> int:
    if not manifest_path(config).is_file():
        raise RecognitionError(
            f"Cache manifest not found: {manifest_path(config)}; run healthos index first"
        )
    documents = scan_sources(config.sources)
    inspection = inspect_state(config, documents)
    if inspection.manifest_errors:
        raise RecognitionError("; ".join(inspection.manifest_errors))

    # Only a source that no longer exists is an orphan. A changed source keeps
    # its published Markdown and cache until an explicit re-recognition
    # replaces them; deleting the last published result is never a cleanup.
    orphan_entries = {
        manifest_entry_key(entry): entry for entry in inspection.source_missing
    }
    retained = {
        key: entry
        for key, entry in inspection.manifest.items()
        if key not in orphan_entries
    }
    retained_cache_paths = {Path(entry.cache_path) for entry in retained.values()}
    retained_outputs = {Path(entry.output_path) for entry in retained.values()}

    stale_outputs: list[Path] = []
    preserved_outputs: list[Path] = []
    for entry in orphan_entries.values():
        path = Path(entry.output_path)
        if not path.is_file() or path in retained_outputs:
            continue
        owned = (
            is_within(path.resolve(), config.target.resolve())
            and read_frontmatter_field(path, "source_sha256") == entry.source_sha256
            and sha256_file(path) == entry.output_sha256
        )
        if owned:
            stale_outputs.append(path)
        else:
            preserved_outputs.append(path)
    stale_outputs.sort()
    preserved_outputs.sort()

    # A cache file shared with any retained record is never removed, even when
    # an orphan record also points at it.
    orphan_cache_paths: list[Path] = []
    shared_cache_paths: list[Path] = []
    for entry in orphan_entries.values():
        cache_path = Path(entry.cache_path)
        if not cache_path.is_file():
            continue
        if cache_path in retained_cache_paths:
            if cache_path not in shared_cache_paths:
                shared_cache_paths.append(cache_path)
        elif cache_path not in orphan_cache_paths:
            orphan_cache_paths.append(cache_path)
    for path in inspection.cache_absent_from_manifest:
        if path not in orphan_cache_paths and path not in retained_cache_paths:
            orphan_cache_paths.append(path)
    orphan_cache_paths.sort()
    shared_cache_paths.sort()

    # Ambiguous or broken provenance is reported and preserved; prune never
    # repairs it by deleting evidence.
    protected_paths: set[Path] = set()
    for message in inspection.provenance_errors:
        print(f"Provenance: preserving {message}")
    for item in inspection.documents:
        if item.cache_error:
            print(
                f"Broken cache preserved: {item.document.relative}: {item.cache_error}"
            )
            protected_paths.add(item.cache_path)
    orphan_cache_paths = [path for path in orphan_cache_paths if path not in protected_paths]

    heading = "Prune report (dry-run):" if dry_run else "Prune complete:"
    print(heading)
    for path in orphan_cache_paths:
        print(f"  {'would delete' if dry_run else 'deleting'} cache: {path}")
    for path in shared_cache_paths:
        print(f"  preserving shared cache: {path}")
    for path in stale_outputs:
        print(f"  {'would delete' if dry_run else 'deleting'} output: {path}")
    for path in inspection.manual_outputs:
        print(f"  preserving manual output: {path}")
    for path in preserved_outputs:
        print(f"  preserving modified orphan output: {path}")
    if not dry_run:
        for path in orphan_cache_paths:
            ensure_write_path(path, [config.cache])
            path.unlink(missing_ok=True)
        for path in stale_outputs:
            ensure_write_path(path, [config.target])
            path.unlink(missing_ok=True)
        write_manifest(config, retained)
    print(f"  orphaned cache entries: {len(orphan_cache_paths)}")
    print(f"  stale generated outputs: {len(stale_outputs)}")
    print(
        "  manual additions preserved: "
        f"{len(inspection.manual_outputs) + len(preserved_outputs)}"
    )
    print(f"  manifest entries retained: {len(retained)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Recognize external family medical documents into Markdown via the ocr skill"
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="index",
        choices=["index", "check", "prune", "doctor"],
        help="Command to run (default: index — mirror recognized documents into target)",
    )
    parser.add_argument("--force-ocr", action="store_true", help="Run OCR even when a cache response exists")
    parser.add_argument("--force-overwrite", action="store_true", help="Allow replacement of existing output files")
    parser.add_argument("--dry-run", action="store_true", help="Report planned actions without writes or OCR")
    parser.add_argument("--single-file", help="Process one absolute or source-relative file")
    parser.add_argument("--ignore-profile", help="Comma-separated profile fields excluded from cache hashing")
    parser.add_argument("--quiet", action="store_true", help="Suppress live OCR progress logging")
    args = parser.parse_args(argv)
    try:
        preflight = run_preflight(
            ignore_profile=args.ignore_profile, verbose=not args.quiet
        )
        if not preflight.ok:
            print_preflight_failure(preflight)
            return 2
        config = preflight.config
        if config is None:
            raise RecognitionError("preflight returned no configuration")
        if args.command == "doctor":
            if args.force_ocr or args.force_overwrite or args.dry_run or args.single_file:
                raise RecognitionError("doctor accepts only --ignore-profile")
            print_doctor(preflight)
            return 0
        if args.command == "check":
            if args.force_ocr or args.force_overwrite or args.dry_run or args.single_file:
                raise RecognitionError("check does not accept index/prune options")
            return process(config, check=True)
        if args.command == "prune":
            if args.force_ocr or args.force_overwrite or args.single_file:
                raise RecognitionError("prune accepts only --dry-run and --ignore-profile")
            return prune_cache(config, dry_run=args.dry_run)
        return process(
            config,
            force_ocr=args.force_ocr,
            force_overwrite=args.force_overwrite,
            dry_run=args.dry_run,
            single_file=args.single_file,
        )
    except RecognitionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
