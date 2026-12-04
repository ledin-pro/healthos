"""Primary agreed regression: the historical OCR lifecycle end to end.

This is the first regression written for the historical-archive work, kept
separate because it walks the whole agreed lifecycle in one place:

1. OCR a source under profile A and publish it.
2. Change the source and re-recognize under profile B. A changed source may
   only replace published Markdown with both ``--force-ocr`` and
   ``--force-overwrite``.
3. ``check`` is clean and says nothing about the historical profile.
4. A plain ``index`` is a skip: no OCR, no rewrite.
5. Delete the Markdown; it is restored byte-for-byte from the recorded
   historical metadata under a *different* currently configured profile,
   without running OCR.

The detailed per-decision coverage lives in ``test_historical_provenance.py``.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

from pro.ledin.healthos import core as MODULE


PNG_1X1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360000000020001e221bc330000000049454e44ae426082"
)


@dataclass
class FakeRecognizeOptions:
    engine: str = "tesseract"
    vision_api_url: str = ""
    vision_api_key: str = ""
    vision_model: str = ""
    paddle_vl_server_url: str = ""
    paddle_vl_model: str = ""
    timeout: float | None = None
    verbose: bool = False


def fake_recognize(path, options=None):
    options = options or FakeRecognizeOptions()
    log = os.environ.get("FAKE_OCR_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(
                "|".join([str(path), options.engine, options.vision_api_url, options.vision_model])
                + "\n"
            )
    name = os.path.basename(str(path)).lower()
    suffix = Path(path).read_bytes()[-8:].hex()
    text = f"text for {name} run {suffix}"
    return [{"n": 1, "source": "fake", "mean_conf": 100.0, "flag": None, "text": text, "words": []}]


def fake_to_markdown(pages, filename):
    parts = [f"# {filename}", ""]
    for page in pages:
        body = page.get("markdown") or page.get("text", "")
        parts.extend(["## Page " + str(page.get("n")), "", body.strip(), ""])
    return "\n".join(parts)


@pytest.fixture(autouse=True)
def fake_installed_ocr(monkeypatch: pytest.MonkeyPatch):
    import pro.ledin.ocr as ocr

    monkeypatch.setattr(ocr, "RecognizeOptions", FakeRecognizeOptions)
    monkeypatch.setattr(ocr, "recognize", fake_recognize)
    monkeypatch.setattr(ocr, "to_markdown", fake_to_markdown)
    monkeypatch.setattr(
        ocr,
        "probe_engine_requirements",
        lambda engine, **kwargs: ocr.RequirementResult(
            engine=engine, available=True, code="ok"
        ),
    )
    monkeypatch.setattr(
        ocr,
        "probe_pdf_requirements",
        lambda **kwargs: ocr.RequirementResult(engine="pdf", available=True, code="ok"),
    )


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    cache = tmp_path / "cache"
    source.mkdir()
    target.mkdir()
    ocr_log = tmp_path / "ocr_calls.log"

    env = {
        "AGENT_HEALTH_SOURCE_DIR": str(source),
        "AGENT_HEALTH_TARGET_DIR": str(target),
        "AGENT_HEALTH_CACHE_DIR": str(cache),
        "AGENT_HEALTH_OCR_ENGINE": "tesseract",
        "AGENT_HEALTH_OCR_TIMEOUT_SECONDS": "30",
        "FAKE_OCR_LOG": str(ocr_log),
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return source, target, cache, ocr_log


def ocr_calls(log: Path) -> list[str]:
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def manifest_payload(cache: Path) -> dict:
    return json.loads((cache / "manifest.json").read_text(encoding="utf-8"))


def test_source_change_lifecycle_restores_historical_metadata_without_ocr(
    workspace, monkeypatch, capsys
):
    """OCR A -> B, check clean, index skip, missing Markdown restored byte-faithfully."""
    source, target, cache, log = workspace
    source_file = source / "child.png"
    source_file.write_bytes(PNG_1X1)

    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    first = output.read_bytes()
    assert b'engine: "tesseract"' in first

    # The source changes and the operator re-recognizes it under a new engine.
    # Replacing the published Markdown needs both permissions.
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "easyocr")
    source_file.write_bytes(PNG_1X1 + b"second-version")
    assert MODULE.main(["index", "--force-ocr"]) == 1
    assert output.read_bytes() == first
    assert len(ocr_calls(log)) == 1

    assert MODULE.main(["index", "--force-ocr", "--force-overwrite"]) == 0
    second = output.read_bytes()
    assert second != first
    assert b'engine: "easyocr"' in second
    assert len(ocr_calls(log)) == 2
    assert MODULE.main(["check"]) == 0

    # A plain index is a skip: it neither rewrites the Markdown nor re-runs OCR.
    assert MODULE.main(["index"]) == 0
    assert output.read_bytes() == second
    assert len(ocr_calls(log)) == 2

    # The current configuration is back to tesseract. Restoring the missing
    # Markdown must reproduce the published easyocr rendering byte for byte.
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "tesseract")
    output.unlink()
    assert MODULE.main(["index"]) == 0
    assert output.read_bytes() == second
    assert len(ocr_calls(log)) == 2
    assert MODULE.main(["check"]) == 0
    capsys.readouterr()
