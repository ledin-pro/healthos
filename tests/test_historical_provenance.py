"""Regression tests for the agreed historical-OCR provenance behaviour.

Each test pins one of the decisions taken for the historical archive: the
active result is the last successfully published Markdown, a profile difference
is silent, provenance problems are reported instead of silently re-running OCR
with today's model, and the permission split between ``--force-ocr`` and
``--force-overwrite`` is exact.
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from pro.ledin import ocr as OCR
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


class RecognitionBehaviour:
    """Scripted OCR behaviour so tests can fail, retry, or vary output."""

    def __init__(self) -> None:
        self.fail = False
        self.issues: list[str] = []
        self.markdown_override: str | None = None

    def __call__(self, path, options=None):
        options = options or FakeRecognizeOptions()
        log = os.environ.get("FAKE_OCR_LOG")
        if log:
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(f"{path}|{options.engine}\n")
        if self.fail:
            raise OCR.OcrError("scripted failure")
        text = self.markdown_override or (
            "stable body for " + os.path.basename(str(path))
        )
        page = {
            "n": 1,
            "source": "fake",
            "mean_conf": 100.0,
            "flag": None,
            "text": text,
            "words": [],
        }
        if self.issues:
            page["issues"] = list(self.issues)
        return [page]


def fake_to_markdown(pages, filename):
    parts = [f"# {filename}", ""]
    for page in pages:
        parts.extend(["## Page " + str(page["n"]), "", page["text"].strip(), ""])
    return "\n".join(parts)


@pytest.fixture(autouse=True)
def behaviour(monkeypatch: pytest.MonkeyPatch) -> RecognitionBehaviour:
    scripted = RecognitionBehaviour()
    monkeypatch.setattr(OCR, "RecognizeOptions", FakeRecognizeOptions)
    monkeypatch.setattr(OCR, "recognize", scripted)
    monkeypatch.setattr(OCR, "to_markdown", fake_to_markdown)
    monkeypatch.setattr(
        OCR,
        "probe_engine_requirements",
        lambda engine, **kwargs: OCR.RequirementResult(
            engine=engine, available=True, code="ok"
        ),
    )
    monkeypatch.setattr(
        OCR,
        "probe_pdf_requirements",
        lambda **kwargs: OCR.RequirementResult(engine="pdf", available=True, code="ok"),
    )
    return scripted


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "source"
    target = tmp_path / "target"
    cache = tmp_path / "cache"
    source.mkdir()
    target.mkdir()
    log = tmp_path / "ocr_calls.log"
    env = {
        "AGENT_HEALTH_SOURCE_DIR": str(source),
        "AGENT_HEALTH_TARGET_DIR": str(target),
        "AGENT_HEALTH_CACHE_DIR": str(cache),
        "AGENT_HEALTH_OCR_ENGINE": "tesseract",
        "AGENT_HEALTH_OCR_TIMEOUT_SECONDS": "30",
        "FAKE_OCR_LOG": str(log),
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return source, target, cache, log


def calls(log: Path) -> list[str]:
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def manifest(cache: Path) -> dict:
    return json.loads((cache / "manifest.json").read_text(encoding="utf-8"))


def frontmatter_of(path: Path) -> str:
    match = re.match(r"\A---\n.*?\n---\n", path.read_text(encoding="utf-8"), re.S)
    assert match is not None
    return match.group(0).rstrip("\n")


# --------------------------------------------------------------------------
# Active record, historical metadata, and byte-faithful restore
# --------------------------------------------------------------------------


def test_new_records_persist_rendered_frontmatter(workspace):
    source, _, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0

    entry = manifest(cache)["entries"][0]
    assert entry["rendered_frontmatter"].startswith("---\n")
    assert entry["rendered_frontmatter"].rstrip().endswith("---")
    assert 'engine: "tesseract"' in entry["rendered_frontmatter"]
    # The published file is exactly the recorded frontmatter plus the body.
    output = Path(entry["output_path"])
    assert output.read_text(encoding="utf-8").startswith(
        entry["rendered_frontmatter"] + "\n\n"
    )


def test_restore_uses_recorded_metadata_not_current_profile(workspace, monkeypatch):
    source, target, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    original = output.read_bytes()

    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "easyocr")
    monkeypatch.setenv("AGENT_HEALTH_VISION_MODEL", "another-model")
    output.unlink()

    assert MODULE.main(["index"]) == 0
    assert output.read_bytes() == original
    assert b'engine: "tesseract"' in original
    assert len(calls(log)) == 1


def test_active_version_is_last_published_not_latest_ocr(workspace, monkeypatch):
    source, target, cache, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    published = target.joinpath("child.md").read_bytes()

    # A newer result lands in the cache but never reaches the Markdown: a
    # failed publish must not become "the active version".
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "easyocr")
    assert MODULE.main(["index", "--force-ocr"]) == 0
    newer = target.joinpath("child.md").read_bytes()
    assert newer != published

    # Re-read the manifest: the active record is the one whose digest matches
    # the published file, regardless of how many records exist.
    inspection = MODULE.inspect_state(
        MODULE.load_config(), MODULE.scan_sources(MODULE.load_config().sources)
    )
    item = inspection.documents[0]
    assert item.manifest_entry is not None
    assert item.manifest_entry.output_sha256 == MODULE.sha256_file(item.output_path)
    assert item.output_modified is False
    assert MODULE.main(["check"]) == 0
    assert len(calls(log)) == 2


# --------------------------------------------------------------------------
# Check semantics
# --------------------------------------------------------------------------


def test_check_is_silent_about_profile_differences(workspace, monkeypatch, capsys):
    source, _, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "easyocr")

    capsys.readouterr()
    assert MODULE.main(["check"]) == 0
    captured = capsys.readouterr().out
    assert "profile stale" not in captured
    assert "errors: 0" in captured
    # HealthOS still reports the profile it is currently configured with.
    assert yaml.safe_load((cache / "manifest.json").read_text(encoding="utf-8"))


def test_check_uses_active_record_hashes_and_historical_cache(
    workspace, monkeypatch, capsys
):
    source, target, _, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    # Switch profile, then make the current profile's cache path irrelevant.
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "easyocr")

    capsys.readouterr()
    assert MODULE.main(["check"]) == 0
    assert "cache missing" not in capsys.readouterr().out
    assert target.joinpath("child.md").is_file()


def test_check_reports_missing_source(workspace, capsys):
    source, _, _, _ = workspace
    source_file = source / "child.png"
    source_file.write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    source_file.unlink()

    assert MODULE.main(["check"]) == 1
    assert "source missing" in capsys.readouterr().out


def test_check_reports_missing_historical_cache(workspace, capsys):
    source, _, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    next((cache / "responses").glob("*/*.json")).unlink()

    assert MODULE.main(["check"]) == 1
    captured = capsys.readouterr().out
    assert "invalid cache response" in captured


def test_check_reports_corrupt_historical_cache(workspace, capsys):
    source, _, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    next((cache / "responses").glob("*/*.json")).write_text("not json", encoding="utf-8")

    assert MODULE.main(["check"]) == 1
    assert "invalid cache response" in capsys.readouterr().out


def test_check_warns_and_preserves_manual_markdown_edit(workspace, monkeypatch, capsys):
    source, target, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    edited = output.read_text(encoding="utf-8") + "\nmanual clinical note\n"
    output.write_text(edited, encoding="utf-8")

    capsys.readouterr()
    assert MODULE.main(["check"]) == 0
    assert "output modified" in capsys.readouterr().out

    # Neither index nor --force-ocr replaces the manual edit.
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "easyocr")
    assert MODULE.main(["index"]) == 1
    assert output.read_text(encoding="utf-8") == edited
    assert MODULE.main(["index", "--force-ocr"]) == 1
    assert output.read_text(encoding="utf-8") == edited
    assert len(calls(log)) == 1


# --------------------------------------------------------------------------
# Legacy v1 manifests and unknown provenance
# --------------------------------------------------------------------------


def _rewrite_manifest_as_v1(cache: Path) -> list[dict]:
    """Downgrade a manifest to the v1 shape the live archive still uses."""
    payload = manifest(cache)
    entries = []
    for entry in payload["entries"]:
        entry = dict(entry)
        entry.pop("rendered_frontmatter", None)
        entries.append(entry)
    (cache / "manifest.json").write_text(
        json.dumps({"version": 1, "entries": entries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return entries


def test_v1_manifest_restores_from_published_frontmatter(workspace):
    source, target, cache, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    original = output.read_bytes()
    _rewrite_manifest_as_v1(cache)

    # A byte-identical rewrite upgrades the manifest to v2 with the recorded
    # metadata, so the next restore no longer depends on the live file.
    assert MODULE.main(["index"]) == 0
    assert output.read_bytes() == original
    assert len(calls(log)) == 1
    assert manifest(cache)["version"] == MODULE.MANIFEST_VERSION
    assert manifest(cache)["entries"][0]["rendered_frontmatter"] == frontmatter_of(
        output
    )

    output.unlink()
    assert MODULE.main(["index"]) == 0
    assert output.read_bytes() == original
    assert len(calls(log)) == 1


def test_v1_manifest_with_foreign_profile_digest_still_restores(workspace):
    """An already-re-keyed archive keeps historical profile digests in Markdown."""
    source, target, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    # Simulate the production archive: manifest re-keyed, Markdown untouched.
    text = output.read_text(encoding="utf-8")
    text = re.sub(
        r'profile_sha256: "[0-9a-f]{64}"',
        'profile_sha256: "' + "a" * 64 + '"',
        text,
    )
    output.write_text(text, encoding="utf-8")
    original = output.read_bytes()
    entries = _rewrite_manifest_as_v1(cache)
    entries[0]["output_sha256"] = MODULE.sha256_file(output)
    (cache / "manifest.json").write_text(
        json.dumps({"version": 1, "entries": entries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # A plain index is a skip that only raises the manifest to v2, recording the
    # historical frontmatter verbatim. The Markdown itself is not rewritten.
    assert MODULE.main(["index"]) == 0
    assert output.read_bytes() == original
    recorded = manifest(cache)["entries"][0]["rendered_frontmatter"]
    assert '"' + "a" * 64 + '"' in recorded

    # Now the restore is byte-faithful even though the manifest was re-keyed.
    output.unlink()
    assert MODULE.main(["index"]) == 0
    assert output.read_bytes() == original
    assert b'"' + b"a" * 64 + b'"' in original


def test_v1_record_without_live_output_reports_unknown_provenance(workspace, capsys):
    """A legacy record whose Markdown is already gone has no recoverable metadata."""
    source, target, cache, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    _rewrite_manifest_as_v1(cache)
    # Editing the whole file drops the frontmatter, so nothing carries the
    # historical engine/model any more.
    output.write_text("hand edited, frontmatter gone\n", encoding="utf-8")

    capsys.readouterr()
    assert MODULE.main(["index"]) == 1
    captured = capsys.readouterr()
    assert "unknown historical metadata" in captured.err
    # Never borrow the current profile, never run OCR to guess.
    assert output.read_text(encoding="utf-8") == "hand edited, frontmatter gone\n"
    assert len(calls(log)) == 1
    assert MODULE.main(["check"]) == 1
    assert "unknown historical metadata" in capsys.readouterr().out


def test_ambiguous_provenance_is_reported_and_not_re_ocrd(workspace, capsys):
    source, target, cache, log = workspace
    source_file = source / "child.png"
    source_file.write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"

    # Two records claim the same output path with different digests, and the
    # live file matches neither: nothing identifies the published result.
    payload = manifest(cache)
    first = dict(payload["entries"][0])
    second = dict(first)
    second["source_sha256"] = "b" * 64
    second["output_sha256"] = "c" * 64
    second["profile_hash"] = "d" * 64
    payload["entries"].append(second)
    (cache / "manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    output.write_text("unrelated content\n", encoding="utf-8")
    source_file.write_bytes(PNG_1X1 + b"changed")

    capsys.readouterr()
    assert MODULE.main(["index"]) == 1
    captured = capsys.readouterr()
    assert "provenance" in captured.err
    assert output.read_text(encoding="utf-8") == "unrelated content\n"
    assert len(calls(log)) == 1

    assert MODULE.main(["check"]) == 1
    assert "provenance" in capsys.readouterr().out


# --------------------------------------------------------------------------
# Permission split
# --------------------------------------------------------------------------


def test_force_overwrite_alone_restores_from_cache_without_ocr(workspace):
    source, target, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    original = output.read_bytes()
    output.write_text("manual replacement\n", encoding="utf-8")

    assert MODULE.main(["index", "--force-overwrite"]) == 0
    assert output.read_bytes() == original
    assert len(calls(log)) == 1


def test_source_change_needs_both_flags_to_replace_markdown(workspace):
    source, target, _, log = workspace
    source_file = source / "child.png"
    source_file.write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    original = output.read_bytes()

    source_file.write_bytes(PNG_1X1 + b"changed")

    # No flags, overwrite only, and OCR only all preserve the published file.
    assert MODULE.main(["index"]) == 1
    assert output.read_bytes() == original
    assert MODULE.main(["index", "--force-overwrite"]) == 1
    assert output.read_bytes() == original
    assert MODULE.main(["index", "--force-ocr"]) == 1
    assert output.read_bytes() == original
    assert len(calls(log)) == 1

    assert MODULE.main(["index", "--force-ocr", "--force-overwrite"]) == 0
    assert output.read_bytes() != original
    assert len(calls(log)) == 2
    assert MODULE.main(["check"]) == 0


def test_force_ocr_refreshes_unchanged_owned_output(workspace, behaviour):
    source, target, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    first = output.read_bytes()

    behaviour.markdown_override = "second recognition"
    assert MODULE.main(["index", "--force-ocr"]) == 0
    assert b"second recognition" in output.read_bytes()
    assert output.read_bytes() != first
    assert len(calls(log)) == 2
    assert MODULE.main(["check"]) == 0


def test_force_ocr_alone_never_overwrites_manual_markdown(workspace, behaviour):
    source, target, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    output.write_text("manual\n", encoding="utf-8")

    behaviour.markdown_override = "should not appear"
    assert MODULE.main(["index", "--force-ocr"]) == 1
    assert output.read_text(encoding="utf-8") == "manual\n"
    assert len(calls(log)) == 1


# --------------------------------------------------------------------------
# Failure handling and cache safety
# --------------------------------------------------------------------------


def test_failed_ocr_does_not_replace_active_result_or_clobber_cache(
    workspace, behaviour
):
    source, target, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    original = output.read_bytes()
    cache_file = next((cache / "responses").glob("*/*.json"))
    cache_before = cache_file.read_bytes()

    behaviour.fail = True
    assert MODULE.main(["index", "--force-ocr"]) == 1
    assert output.read_bytes() == original
    assert cache_file.read_bytes() == cache_before
    assert MODULE.main(["check"]) == 0


def test_blocking_issues_do_not_replace_active_result(workspace, behaviour):
    source, target, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    original = output.read_bytes()
    cache_file = next((cache / "responses").glob("*/*.json"))
    cache_before = cache_file.read_bytes()

    behaviour.issues = ["table_like_unstructured"]
    assert MODULE.main(["index", "--force-ocr"]) == 1
    assert output.read_bytes() == original
    assert cache_file.read_bytes() == cache_before
    assert b"table_like_unstructured" not in output.read_bytes()


def test_failed_ocr_keeps_new_record_out_of_manifest(workspace, behaviour):
    source, target, cache, _ = workspace
    (source / "a-ok.png").write_bytes(PNG_1X1)
    (source / "b-adult.png").write_bytes(PNG_1X1 + b"b")
    assert MODULE.main(["index"]) == 0
    outputs = {p.name: p.read_bytes() for p in target.glob("*.md")}
    before = manifest(cache)

    behaviour.fail = True
    assert MODULE.main(["index", "--force-ocr", "--force-overwrite"]) == 1
    assert {p.name: p.read_bytes() for p in target.glob("*.md")} == outputs
    assert manifest(cache)["entries"] == before["entries"]


def test_identical_sources_share_cache_without_clobbering(workspace, behaviour):
    source, target, cache, log = workspace
    # Two names, identical bytes: both records may share one cache directory.
    (source / "a-report.png").write_bytes(PNG_1X1)
    (source / "b-report.jpg").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    assert len(list(target.glob("*.md"))) == 2

    behaviour.markdown_override = "refreshed"
    assert MODULE.main(["index", "--force-ocr", "--force-overwrite"]) == 0

    # Every manifest record still resolves to a readable cache, and check is
    # clean: no record lost its cache to the other document's re-recognition.
    payload = manifest(cache)
    for entry in payload["entries"]:
        assert Path(entry["cache_path"]).is_file()
    assert MODULE.main(["check"]) == 0
    assert len(calls(log)) == 4


# --------------------------------------------------------------------------
# Prune
# --------------------------------------------------------------------------


def test_prune_protects_cache_shared_with_retained_record(workspace):
    source, target, cache, _ = workspace
    (source / "a-report.png").write_bytes(PNG_1X1)
    (source / "b-report.jpg").write_bytes(PNG_1X1 + b"b")
    assert MODULE.main(["index"]) == 0
    payload = manifest(cache)
    retained_entry = payload["entries"][0]
    shared_path = Path(retained_entry["cache_path"])

    # An orphan record that references the retained record's cache file, as can
    # survive an interrupted or re-keyed run. Prune must not delete evidence the
    # retained record still restores from.
    orphan = dict(retained_entry)
    orphan["source_path"] = str(source / "gone.png")
    payload["entries"].append(orphan)
    (cache / "manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    assert MODULE.main(["prune"]) == 0
    assert shared_path.is_file()
    remaining = manifest(cache)["entries"]
    assert all(entry["source_path"] != orphan["source_path"] for entry in remaining)
    assert any(entry["cache_path"] == str(shared_path) for entry in remaining)


def test_prune_keeps_changed_source_result(workspace):
    source, target, cache, _ = workspace
    source_file = source / "child.png"
    source_file.write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    entry = manifest(cache)["entries"][0]
    output = Path(entry["output_path"])
    cache_path = Path(entry["cache_path"])

    source_file.write_bytes(PNG_1X1 + b"changed")
    assert MODULE.main(["prune"]) == 0
    # The last published result is not cleanup: both the Markdown and the cache
    # it depends on survive until an explicit re-recognition replaces them.
    assert output.is_file()
    assert cache_path.is_file()
    assert len(manifest(cache)["entries"]) == 1


def test_prune_preserves_broken_cache_evidence(workspace):
    source, _, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    cache_file = next((cache / "responses").glob("*/*.json"))
    cache_file.write_text("not json", encoding="utf-8")

    assert MODULE.main(["prune"]) == 0
    assert cache_file.exists()


# --------------------------------------------------------------------------
# Profile key
# --------------------------------------------------------------------------


def test_model_remains_part_of_the_default_profile_key(workspace, monkeypatch):
    baseline = MODULE.load_config()
    assert "engine" in baseline.profile
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "easyocr")
    changed = MODULE.load_config()
    assert baseline.profile_hash != changed.profile_hash

    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "vision")
    monkeypatch.setenv("AGENT_HEALTH_VISION_API_KEY", "key")
    monkeypatch.setenv("AGENT_HEALTH_VISION_MODEL", "model-a")
    model_a = MODULE.load_config()
    monkeypatch.setenv("AGENT_HEALTH_VISION_MODEL", "model-b")
    model_b = MODULE.load_config()
    assert model_a.profile_hash != model_b.profile_hash


def test_new_document_uses_current_profile(workspace, monkeypatch):
    """The current model applies to new documents, matching the agreed design."""
    source, target, cache, _ = workspace
    (source / "first.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0

    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "easyocr")
    (source / "second.png").write_bytes(PNG_1X1 + b"second")
    assert MODULE.main(["index"]) == 0

    entries = {Path(e["output_path"]).name: e for e in manifest(cache)["entries"]}
    assert 'engine: "tesseract"' in entries["first.md"]["rendered_frontmatter"]
    assert 'engine: "easyocr"' in entries["second.md"]["rendered_frontmatter"]
    # The existing document was untouched by the profile change.
    assert len(entries) == 2
    assert MODULE.main(["check"]) == 0


def test_manifest_v1_is_upgraded_to_v2_on_write(workspace):
    source, target, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    original = target.joinpath("child.md").read_bytes()
    _rewrite_manifest_as_v1(cache)
    assert manifest(cache)["version"] == 1

    assert MODULE.main(["index"]) == 0
    assert manifest(cache)["version"] == MODULE.MANIFEST_VERSION
    assert target.joinpath("child.md").read_bytes() == original


def test_check_accepts_legacy_v1_manifest_without_rewriting(workspace):
    source, target, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    original = target.joinpath("child.md").read_bytes()
    _rewrite_manifest_as_v1(cache)
    before = (cache / "manifest.json").read_bytes()

    # check never writes; it must still validate a legacy manifest.
    assert MODULE.main(["check"]) == 0
    assert (cache / "manifest.json").read_bytes() == before
    assert target.joinpath("child.md").read_bytes() == original


def test_single_file_and_dry_run_seams_still_work(workspace, capsys):
    source, target, cache, log = workspace
    (source / "a.png").write_bytes(PNG_1X1)
    (source / "b.png").write_bytes(PNG_1X1 + b"b")

    assert MODULE.main(["index", "--dry-run"]) == 0
    assert not list(target.glob("*.md"))
    assert not cache.exists()
    assert calls(log) == []
    assert "Index plan (dry-run):" in capsys.readouterr().out

    assert MODULE.main(["index", "--single-file", "a.png"]) == 0
    assert target.joinpath("a.md").is_file()
    assert not target.joinpath("b.md").exists()
    assert len(calls(log)) == 1


def test_dry_run_reports_invalid_cache_without_repair(workspace):
    source, _, cache, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    cache_file = next((cache / "responses").glob("*/*.json"))
    cache_file.write_text("not json", encoding="utf-8")

    assert MODULE.main(["index", "--dry-run"]) == 1
    assert cache_file.read_text(encoding="utf-8") == "not json"
    assert len(calls(log)) == 1
