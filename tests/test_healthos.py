import json
import os
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from pro.ledin import ocr as OCR

from pro.ledin.healthos import core as MODULE


REAL_PROBE_ENGINE_REQUIREMENTS = OCR.probe_engine_requirements
REAL_PROBE_PDF_REQUIREMENTS = OCR.probe_pdf_requirements
REAL_TO_MARKDOWN = OCR.to_markdown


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
    if "child" in name:
        text = "ALEX EXAMPLE 02.03.2020\n\n| Test | Result |\n| --- | --- |\n| HGB | 120 |"
    elif "adult" in name:
        text = "MORGAN EXAMPLE 01.01.1990"
    elif "stranger" in name:
        text = "UNLISTED PERSON 05.05.1980"
    else:
        text = "text without a name"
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
    # Stub the probes so the suite does not depend on locally installed OCR
    # engines or Poppler, but keep the real `ok` code from the OCR contract.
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


def test_mirrors_source_and_reuses_cache(workspace):
    source, target, _, log = workspace
    (source / "child-scan.png").write_bytes(PNG_1X1)

    assert MODULE.main([]) == 0
    output = target / "child-scan.md"
    assert output.is_file()
    content = output.read_text(encoding="utf-8")
    assert "person:" not in content
    assert "assignment_reason:" not in content
    assert 'status: "recognized"' in content
    assert "| HGB | 120 |" in content
    assert "# scan" not in content
    assert len(ocr_calls(log)) == 1

    before = output.read_bytes()
    assert MODULE.main([]) == 0
    assert output.read_bytes() == before
    assert len(ocr_calls(log)) == 1
    assert MODULE.main(["check"]) == 0


def test_mirrors_nested_source_structure(workspace):
    source, target, _, _ = workspace
    (source / "2023").mkdir()
    (source / "2023" / "child-visit.png").write_bytes(PNG_1X1)
    assert MODULE.main([]) == 0
    assert (target / "2023" / "child-visit.md").is_file()
    assert not (target / "people").exists()
    assert not (target / "_unassigned").exists()


def test_mirror_no_family_yaml_required(workspace):
    source, target, _, _ = workspace
    assert not (target / "family.yaml").exists()
    (source / "stranger-doc.png").write_bytes(PNG_1X1)
    assert MODULE.main([]) == 0
    assert (target / "stranger-doc.md").is_file()


def test_name_collision_gets_sha_prefix(workspace):
    source, target, _, _ = workspace
    # Two different source files with the same stem in the same folder.
    (source / "report.png").write_bytes(PNG_1X1)
    (source / "report.jpg").write_bytes(PNG_1X1 + b"\x00")
    assert MODULE.main([]) == 0
    outputs = sorted(p.name for p in target.glob("*.md"))
    assert "report.md" in outputs
    assert any(name != "report.md" and name.endswith("report.md") for name in outputs)
    assert len(outputs) == 2


def test_run_ocr_passes_engine_to_recognize_options(workspace):
    source, _, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    config = MODULE.load_config()
    document = MODULE.scan_sources(config.sources)[0]
    result = MODULE.run_ocr(config, document)
    assert "| HGB | 120 |" in result.markdown
    path, engine, vision_url, vision_model = ocr_calls(log)[0].split("|")
    assert engine == "tesseract"
    assert vision_url == ""
    assert vision_model == ""


def test_run_ocr_enables_live_verbose_output(workspace, monkeypatch):
    source, _, _, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    import pro.ledin.ocr as ocr

    captured = {}

    def recognize(path, options):
        captured["verbose"] = options.verbose
        return fake_recognize(path, options)

    monkeypatch.setattr(ocr, "recognize", recognize)
    config = MODULE.load_config()
    MODULE.run_ocr(config, MODULE.scan_sources(config.sources)[0])
    assert captured["verbose"] is True


def test_quiet_suppresses_ocr_verbose_output(workspace, monkeypatch):
    source, _, _, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    import pro.ledin.ocr as ocr

    captured = {}

    def recognize(path, options):
        captured["verbose"] = options.verbose
        return fake_recognize(path, options)

    monkeypatch.setattr(ocr, "recognize", recognize)
    assert MODULE.main(["index", "--quiet"]) == 0
    assert captured["verbose"] is False


def test_default_uses_installed_ocr_package(workspace, monkeypatch):
    config = MODULE.load_config()
    import pro.ledin.ocr as ocr

    assert config.profile["healthos_version"] == MODULE.VERSION
    assert "ocr" not in config.profile
    assert "script_version" not in config.profile
    assert MODULE.resolve_ocr_module() is ocr


def test_doctor_reports_ready_configuration(workspace, capsys):
    assert MODULE.main(["doctor"]) == 0
    captured = capsys.readouterr()
    assert "HealthOS doctor: ready" in captured.out
    assert "OCR engine: tesseract" in captured.out
    assert "OCR package: pro-ledin-ocr" in captured.out
    assert "Python:" in captured.out


def test_doctor_reports_all_missing_environment_variables(workspace, monkeypatch, capsys):
    names = [
        "AGENT_HEALTH_SOURCE_DIR",
        "AGENT_HEALTH_TARGET_DIR",
        "AGENT_HEALTH_CACHE_DIR",
        "AGENT_HEALTH_OCR_ENGINE",
    ]
    for name in names:
        monkeypatch.delenv(name)

    assert MODULE.main(["doctor"]) == 2
    captured = capsys.readouterr()
    for name in names:
        assert name in captured.err


def test_doctor_reports_all_missing_vision_environment(workspace, monkeypatch, capsys):
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "vision")
    monkeypatch.delenv("AGENT_HEALTH_VISION_API_KEY", raising=False)
    monkeypatch.delenv("AGENT_HEALTH_VISION_MODEL", raising=False)

    assert MODULE.main(["doctor"]) == 2
    captured = capsys.readouterr()
    assert "AGENT_HEALTH_VISION_API_KEY" in captured.err
    assert "AGENT_HEALTH_VISION_MODEL" in captured.err


def test_doctor_maps_missing_paddle_dependency(workspace, monkeypatch, capsys):
    import pro.ledin.ocr as ocr

    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "paddleocr")
    monkeypatch.setattr(
        ocr,
        "probe_engine_requirements",
        lambda engine, **kwargs: ocr.RequirementResult(
            engine=engine,
            available=False,
            code="missing_paddleocr_package",
            missing_components=("paddleocr", "paddle"),
            ocr_extra="paddle",
            component_type="python-package",
            first_run_note="First use downloads OCR models and may take several minutes.",
        ),
    )

    assert MODULE.main(["doctor"]) == 2
    captured = capsys.readouterr()
    assert "missing_paddleocr_package" in captured.err
    assert "Missing: paddleocr, paddle" in captured.err
    assert "Install extra: pro-ledin-healthos[paddle]" in captured.err
    assert "Python:" in captured.err
    assert "rerun the original healthos command" in captured.err
    assert "ocr.py" not in captured.err


def test_doctor_maps_missing_binary_to_system_package(workspace, monkeypatch, capsys):
    import pro.ledin.ocr as ocr

    monkeypatch.setattr(
        ocr,
        "probe_engine_requirements",
        lambda engine, **kwargs: ocr.RequirementResult(
            engine=engine,
            available=False,
            code="missing_tesseract_binary",
            missing_component="tesseract",
            component_type="binary",
        ),
    )

    assert MODULE.main(["doctor"]) == 2
    assert "Install as a platform system package" in capsys.readouterr().err


def test_healthos_consumes_real_ocr_requirement_contract():
    result = REAL_PROBE_ENGINE_REQUIREMENTS(
        "paddleocr", caps={"has_paddleocr": False, "has_paddle": False}
    )
    diagnostic = MODULE.requirement_diagnostic(result)
    assert diagnostic.code == "missing_paddleocr_package"
    assert diagnostic.missing_components == ("paddleocr", "paddle")
    assert diagnostic.healthos_extra == "pro-ledin-healthos[paddle]"


def test_doctor_reports_pdf_backend_alternatives(workspace, monkeypatch, capsys):
    import pro.ledin.ocr as ocr

    monkeypatch.setattr(
        ocr,
        "probe_pdf_requirements",
        lambda **kwargs: ocr.RequirementResult(
            engine="pdf",
            available=False,
            code="missing_pdf_render_backend",
            missing_components=("pdftoppm", "pymupdf"),
            components_relation="any",
            ocr_extra="pdf",
            component_type="binary-or-python-package",
        ),
    )

    assert MODULE.main(["doctor"]) == 2
    captured = capsys.readouterr().err
    assert "Missing (any one): pdftoppm or pymupdf" in captured
    assert "Install extra: pro-ledin-ocr[pdf]" in captured
    assert "Or install the equivalent platform system package" in captured


def test_configuration_failure_does_not_recommend_package_install(workspace, monkeypatch, capsys):
    import pro.ledin.ocr as ocr

    monkeypatch.setattr(
        ocr,
        "probe_engine_requirements",
        lambda engine, **kwargs: ocr.RequirementResult(
            engine=engine,
            available=False,
            code="missing_vision_api_key",
            missing_component="vision_api_key",
            ocr_extra="vision",
            component_type="configuration",
        ),
    )

    assert MODULE.main(["doctor"]) == 2
    captured = capsys.readouterr().err
    assert "Set environment variable: AGENT_HEALTH_VISION_API_KEY" in captured
    assert "Install extra" not in captured


def test_preflight_reports_stale_ocr_api(workspace, monkeypatch, capsys):
    monkeypatch.delattr(OCR, "probe_pdf_requirements")

    assert MODULE.main(["doctor"]) == 2
    captured = capsys.readouterr().err
    assert "OCR_PACKAGE_TOO_OLD" in captured
    assert "probe_pdf_requirements" in captured
    assert "pro-ledin-ocr>=0.7.0" in captured


@pytest.mark.parametrize("command", ["index", "check", "prune"])
def test_commands_stop_at_shared_preflight(workspace, monkeypatch, command):
    source, target, cache, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    import pro.ledin.ocr as ocr

    monkeypatch.setattr(
        ocr,
        "probe_engine_requirements",
        lambda engine, **kwargs: ocr.RequirementResult(
            engine=engine,
            available=False,
            code="missing_tesseract_binary",
            missing_component="tesseract",
            component_type="binary",
        ),
    )

    assert MODULE.main([command]) == 2
    assert not any(target.iterdir())
    assert not cache.exists()
    assert ocr_calls(log) == []


def test_run_ocr_uses_installed_ocr_05_api(workspace, monkeypatch):
    source, _, _, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    import pro.ledin.ocr as ocr

    captured = {}

    def recognize(path, options):
        captured["path"] = path
        captured["options"] = options
        return [{
            "n": 1,
            "source": "tesseract",
            "mean_conf": 90.0,
            "flag": None,
            "text": "recognized",
            "words": [],
        }]

    monkeypatch.setattr(ocr, "recognize", recognize)
    config = MODULE.load_config()
    document = MODULE.scan_sources(config.sources)[0]
    result = MODULE.run_ocr(config, document)

    assert isinstance(captured["options"], ocr.RecognizeOptions)
    assert captured["options"].engine == "tesseract"
    assert "recognized" in result.markdown


def test_run_ocr_wraps_ocr_module_errors(workspace, monkeypatch):
    source, _, _, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    import pro.ledin.ocr as ocr

    def fail(path, options=None):
        raise ocr.OcrError("boom")

    monkeypatch.setattr(ocr, "recognize", fail)
    config = MODULE.load_config()
    document = MODULE.scan_sources(config.sources)[0]
    with pytest.raises(MODULE.RecognitionError, match="boom"):
        MODULE.run_ocr(config, document)


def test_main_continues_and_reports_stderr_on_recognition_error(
    workspace, monkeypatch, capsys
):
    source, target, _, _ = workspace
    (source / "a-child.png").write_bytes(PNG_1X1)
    (source / "b-adult.png").write_bytes(PNG_1X1 + b"b")
    import pro.ledin.ocr as ocr

    def fail_first(path, options=None):
        if Path(path).name == "a-child.png":
            raise ocr.OcrError("boom")
        return fake_recognize(path, options)

    monkeypatch.setattr(ocr, "recognize", fail_first)

    assert MODULE.main([]) == 1

    captured = capsys.readouterr()
    assert "Error: a-child.png: ocr recognition failed: boom" in captured.err
    assert not (target / "a-child.md").exists()
    assert (target / "b-adult.md").exists()


def test_ocr_timeout_is_optional_and_defaults(workspace, monkeypatch):
    monkeypatch.delenv("AGENT_HEALTH_OCR_TIMEOUT_SECONDS", raising=False)
    assert MODULE.load_config().timeout == 600


def test_ocr_timeout_override_and_validation(workspace, monkeypatch):
    monkeypatch.setenv("AGENT_HEALTH_OCR_TIMEOUT_SECONDS", "45")
    assert MODULE.load_config().timeout == 45
    monkeypatch.setenv("AGENT_HEALTH_OCR_TIMEOUT_SECONDS", "0")
    with pytest.raises(MODULE.RecognitionError, match="positive"):
        MODULE.load_config()


def test_run_ocr_passes_vision_fields(workspace, monkeypatch):
    source, _, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "vision")
    monkeypatch.setenv("AGENT_HEALTH_VISION_API_URL", "http://vision.test/v1")
    monkeypatch.setenv("AGENT_HEALTH_VISION_API_KEY", "secret-token")
    monkeypatch.setenv("AGENT_HEALTH_VISION_MODEL", "vision-model")
    config = MODULE.load_config()
    document = MODULE.scan_sources(config.sources)[0]
    MODULE.run_ocr(config, document)
    path, engine, vision_url, vision_model = ocr_calls(log)[0].split("|")
    assert engine == "vision"
    assert vision_url == "http://vision.test/v1"
    assert vision_model == "vision-model"
    assert "secret-token" not in config.profile_hash


@pytest.mark.parametrize(
    "missing",
    [
        "AGENT_HEALTH_VISION_API_KEY",
        "AGENT_HEALTH_VISION_MODEL",
    ],
)
def test_vision_requires_all_config(workspace, monkeypatch, missing):
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "vision")
    monkeypatch.setenv("AGENT_HEALTH_VISION_API_URL", "http://vision.test/v1")
    monkeypatch.setenv("AGENT_HEALTH_VISION_API_KEY", "secret-token")
    monkeypatch.setenv("AGENT_HEALTH_VISION_MODEL", "vision-model")
    monkeypatch.delenv(missing)
    with pytest.raises(MODULE.RecognitionError, match=missing):
        MODULE.load_config()


def test_vision_api_url_is_optional(workspace, monkeypatch):
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "vision")
    monkeypatch.setenv("AGENT_HEALTH_VISION_API_KEY", "secret-token")
    monkeypatch.setenv("AGENT_HEALTH_VISION_MODEL", "vision-model")
    monkeypatch.delenv("AGENT_HEALTH_VISION_API_URL", raising=False)
    assert MODULE.load_config().vision_api_url is None


def test_paddle_vl_config_reaches_ocr_and_profile(workspace, monkeypatch):
    source, _, _, _ = workspace
    (source / "table.png").write_bytes(PNG_1X1)
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "paddleocr-vl-mlx")
    monkeypatch.setenv(
        "AGENT_HEALTH_PADDLE_VL_SERVER_URL", "http://127.0.0.1:8111/"
    )
    monkeypatch.setenv(
        "AGENT_HEALTH_PADDLE_VL_MODEL", "PaddlePaddle/PaddleOCR-VL-1.6"
    )
    captured = {}
    import pro.ledin.ocr as ocr

    def recognize(path, options):
        captured["options"] = options
        return fake_recognize(path, options)

    monkeypatch.setattr(ocr, "recognize", recognize)
    config = MODULE.load_config()
    MODULE.run_ocr(config, MODULE.scan_sources(config.sources)[0])
    options = captured["options"]
    assert options.paddle_vl_server_url == "http://127.0.0.1:8111/"
    assert options.paddle_vl_model == "PaddlePaddle/PaddleOCR-VL-1.6"
    assert config.profile["ocr_output_schema"] == MODULE.OCR_OUTPUT_SCHEMA_VERSION
    assert config.profile["paddle_vl_model"] == options.paddle_vl_model


def test_doctor_reports_missing_paddle_vl_environment(workspace, monkeypatch, capsys):
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "paddleocr-vl-mlx")
    monkeypatch.delenv("AGENT_HEALTH_PADDLE_VL_SERVER_URL", raising=False)
    monkeypatch.delenv("AGENT_HEALTH_PADDLE_VL_MODEL", raising=False)
    assert MODULE.main(["doctor"]) == 2
    captured = capsys.readouterr().err
    assert "AGENT_HEALTH_PADDLE_VL_SERVER_URL" in captured
    assert "AGENT_HEALTH_PADDLE_VL_MODEL" in captured


def test_doctor_reports_stopped_paddle_vl_service(workspace, monkeypatch, capsys):
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "paddleocr-vl-mlx")
    monkeypatch.setenv(
        "AGENT_HEALTH_PADDLE_VL_SERVER_URL", "http://127.0.0.1:8111/"
    )
    monkeypatch.setenv("AGENT_HEALTH_PADDLE_VL_MODEL", "model")

    def unavailable(*args, **kwargs):
        raise ConnectionRefusedError("stopped")

    monkeypatch.setattr(MODULE.socket, "create_connection", unavailable)
    assert MODULE.main(["doctor"]) == 2
    captured = capsys.readouterr().err
    assert "PADDLE_VL_SERVER_UNAVAILABLE" in captured
    assert "mlx_vlm.server --host 127.0.0.1 --port 8111" in captured


def test_native_markdown_and_issues_survive_cache_and_output(
    workspace, monkeypatch
):
    source, target, cache, _ = workspace
    (source / "table.png").write_bytes(PNG_1X1)
    import pro.ledin.ocr as ocr

    def recognize(path, options):
        return [{
            "n": 1,
            "source": "paddleocr-vl-mlx",
            "mean_conf": None,
            "flag": None,
            "text": "Eye\tSPH\nOD\t+2.50",
            "markdown": "| Eye | SPH |\n| --- | --- |\n| OD | +2.50 |",
            "issues": [],
            "words": [],
        }]

    monkeypatch.setattr(ocr, "recognize", recognize)
    monkeypatch.setattr(ocr, "to_markdown", REAL_TO_MARKDOWN)
    assert MODULE.main(["index"]) == 0
    output = (target / "table.md").read_text(encoding="utf-8")
    assert "| --- | --- |" in output
    assert 'status: "recognized"' in output
    response_path = next((cache / "responses").glob("*/*.json"))
    response = json.loads(response_path.read_text(encoding="utf-8"))
    assert response["version"] == MODULE.CACHE_RESPONSE_VERSION
    assert response["issues"] == []
    assert "| --- | --- |" in response["markdown"]


def test_unstructured_table_issue_is_not_silently_clean(workspace, monkeypatch):
    source, target, _, _ = workspace
    (source / "table.png").write_bytes(PNG_1X1)
    import pro.ledin.ocr as ocr

    def recognize(path, options):
        return [{
            "n": 1,
            "source": "paddleocr",
            "mean_conf": 90.0,
            "flag": "review-vision",
            "text": "SPH\nCYL\nOD\n+2.50\n0.00",
            "issues": ["table_like_unstructured"],
            "words": [],
        }]

    monkeypatch.setattr(ocr, "recognize", recognize)
    assert MODULE.main(["index"]) == 0
    output = (target / "table.md").read_text(encoding="utf-8")
    assert 'status: "failed"' in output
    assert '"table_like_unstructured"' in output


def test_text_layer_rejected_issue_surfaces_without_failure(workspace, monkeypatch):
    source, target, cache, _ = workspace
    (source / "labs.png").write_bytes(PNG_1X1)
    import pro.ledin.ocr as ocr

    def recognize(path, options):
        return [{
            "n": 1,
            "source": "vision",
            "mean_conf": None,
            "flag": None,
            "text": "Гемоглобин 124 г/л",
            "markdown": "Гемоглобин 124 г/л",
            "issues": ["text_layer_rejected"],
            "words": [],
        }]

    monkeypatch.setattr(ocr, "recognize", recognize)
    monkeypatch.setattr(ocr, "to_markdown", REAL_TO_MARKDOWN)
    assert MODULE.main(["index"]) == 0
    output = (target / "labs.md").read_text(encoding="utf-8")
    assert 'status: "recognized"' in output
    assert '"text_layer_rejected"' in output
    response_path = next((cache / "responses").glob("*/*.json"))
    response = json.loads(response_path.read_text(encoding="utf-8"))
    assert "text_layer_rejected" in response["issues"]


def test_obsolete_vision_api_engine_is_rejected(workspace, monkeypatch):
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "vision-api")
    with pytest.raises(MODULE.RecognitionError, match="must be one of"):
        MODULE.load_config()


def test_rejects_nested_roots():
    source = Path("/tmp/source")
    with pytest.raises(MODULE.RecognitionError):
        MODULE.validate_roots([source], source / "target", Path("/tmp/cache"))


def test_cache_may_live_inside_target():
    source = Path("/tmp/source")
    target = Path("/tmp/target")
    MODULE.validate_roots([source], target, target / ".cache")


def test_target_inside_cache_is_rejected():
    source = Path("/tmp/source")
    cache = Path("/tmp/cache")
    with pytest.raises(MODULE.RecognitionError, match="nested inside cache"):
        MODULE.validate_roots([source], cache / "target", cache)


def test_target_equals_cache_is_rejected():
    source = Path("/tmp/source")
    shared = Path("/tmp/shared")
    with pytest.raises(MODULE.RecognitionError, match="same path"):
        MODULE.validate_roots([source], shared, shared)


def test_cache_inside_source_is_rejected():
    source = Path("/tmp/source")
    with pytest.raises(MODULE.RecognitionError):
        MODULE.validate_roots([source], Path("/tmp/target"), source / ".cache")


def test_yaml_scalar_sanitizes_control_chars():
    scalar = MODULE.yaml_scalar('line1\nline2\ttab "quote"')
    parsed = yaml.safe_load(f"value: {scalar}")
    assert "\n" not in parsed["value"]
    assert "\t" not in parsed["value"]


def test_strip_leading_h1():
    assert MODULE.strip_leading_h1("# Title\n\nbody") == "body"
    assert MODULE.strip_leading_h1("no heading\n\nmore") == "no heading\n\nmore"


def test_index_command_matches_default(workspace):
    source, target, _, _ = workspace
    (source / "child-scan.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    assert (target / "child-scan.md").is_file()
    assert not (target / "recognition-index.md").exists()


def test_parse_source_dirs_splits_on_colon(tmp_path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    assert MODULE.parse_source_dirs(f"{first}:{second}") == (
        first.resolve(),
        second.resolve(),
    )


def test_parse_source_dirs_rejects_duplicate_names(tmp_path):
    first = tmp_path / "a" / "docs"
    second = tmp_path / "b" / "docs"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    with pytest.raises(MODULE.RecognitionError, match="unique names"):
        MODULE.parse_source_dirs(f"{first}:{second}")


def test_multiple_source_dirs_mirror_contents_flat(tmp_path, monkeypatch):
    src_child = tmp_path / "child"
    src_adult = tmp_path / "adult"
    target = tmp_path / "target"
    cache = tmp_path / "cache"
    for directory in (src_child, src_adult, target):
        directory.mkdir()
    # Multiple source dirs mirror only their contents, flat, with no source
    # directory name prepended. Distinct documents that collide on the same
    # relative path are disambiguated by a content-hash filename prefix.
    (src_child / "report.png").write_bytes(PNG_1X1)
    (src_adult / "report.png").write_bytes(PNG_1X1 + b"\x00")

    env = {
        "AGENT_HEALTH_SOURCE_DIR": f"{src_child}:{src_adult}",
        "AGENT_HEALTH_TARGET_DIR": str(target),
        "AGENT_HEALTH_CACHE_DIR": str(cache),
        "AGENT_HEALTH_OCR_ENGINE": "tesseract",
        "AGENT_HEALTH_OCR_TIMEOUT_SECONDS": "30",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    assert MODULE.main(["index"]) == 0
    assert not (target / "child").exists()
    assert not (target / "adult").exists()
    outputs = sorted(p.name for p in target.glob("*.md"))
    assert "report.md" in outputs
    assert any(name != "report.md" and name.endswith("report.md") for name in outputs)
    assert len(outputs) == 2
    assert MODULE.main(["check"]) == 0


def test_multiple_source_dirs_dedupe_identical_content(tmp_path, monkeypatch):
    src_child = tmp_path / "child"
    src_adult = tmp_path / "adult"
    target = tmp_path / "target"
    cache = tmp_path / "cache"
    for directory in (src_child, src_adult, target):
        directory.mkdir()
    # Identical content at the same relative path is the same document; it
    # must collapse to a single output, not produce a spurious hash prefix.
    (src_child / "report.png").write_bytes(PNG_1X1)
    (src_adult / "report.png").write_bytes(PNG_1X1)

    env = {
        "AGENT_HEALTH_SOURCE_DIR": f"{src_child}:{src_adult}",
        "AGENT_HEALTH_TARGET_DIR": str(target),
        "AGENT_HEALTH_CACHE_DIR": str(cache),
        "AGENT_HEALTH_OCR_ENGINE": "tesseract",
        "AGENT_HEALTH_OCR_TIMEOUT_SECONDS": "30",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    assert MODULE.main(["index"]) == 0
    outputs = sorted(p.name for p in target.glob("*.md"))
    assert outputs == ["report.md"]
    assert MODULE.main(["check"]) == 0


def test_profile_ignores_healthos_version_by_default(workspace, monkeypatch):
    first = MODULE.load_config()
    monkeypatch.setattr(MODULE, "VERSION", "99.0.0")
    second = MODULE.load_config()
    assert first.profile_hash == second.profile_hash
    assert second.profile["healthos_version"] == "99.0.0"
    assert second.profile_ignored == ("healthos_version",)


def test_profile_ignore_override_and_validation(workspace, monkeypatch):
    config = MODULE.load_config(ignore_profile="vision_model,healthos_version")
    assert config.profile_ignored == ("healthos_version", "vision_model")
    monkeypatch.setenv("AGENT_HEALTH_CACHE_IGNORE_PROFILE", "missing")
    with pytest.raises(MODULE.RecognitionError, match="Unknown profile fields"):
        MODULE.load_config()


def test_cache_hit_preserves_manual_output(workspace, capsys):
    source, target, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    output.write_text(output.read_text(encoding="utf-8") + "\nmanual note\n", encoding="utf-8")

    assert MODULE.main(["index"]) == 1
    assert "manual note" in output.read_text(encoding="utf-8")
    assert len(ocr_calls(log)) == 1
    assert "Conflict: preserving existing output" in capsys.readouterr().err


def test_force_ocr_does_not_overwrite_manual_output(workspace):
    source, target, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    output.write_text("manual replacement\n", encoding="utf-8")

    assert MODULE.main(["index", "--force-ocr"]) == 1
    assert output.read_text(encoding="utf-8") == "manual replacement\n"
    assert len(ocr_calls(log)) == 1


def test_force_overwrite_restores_cache_without_ocr(workspace):
    source, target, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    original = output.read_text(encoding="utf-8")
    output.write_text("manual replacement\n", encoding="utf-8")

    assert MODULE.main(["index", "--force-overwrite"]) == 0
    assert output.read_text(encoding="utf-8") == original
    assert len(ocr_calls(log)) == 1


def test_both_force_flags_reocr_and_overwrite(workspace):
    source, target, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    output.write_text("manual replacement\n", encoding="utf-8")

    assert MODULE.main(["index", "--force-ocr", "--force-overwrite"]) == 0
    assert "manual replacement" not in output.read_text(encoding="utf-8")
    assert len(ocr_calls(log)) == 2


def test_cache_miss_existing_output_requires_force_overwrite(workspace):
    source, target, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    output = target / "child.md"
    output.write_text("manual\n", encoding="utf-8")

    assert MODULE.main(["index"]) == 1
    assert output.read_text(encoding="utf-8") == "manual\n"
    assert ocr_calls(log) == []

    assert MODULE.main(["index", "--force-overwrite"]) == 0
    assert "manual" not in output.read_text(encoding="utf-8")
    assert len(ocr_calls(log)) == 1


def test_missing_output_is_restored_from_cache(workspace):
    source, target, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    original = output.read_text(encoding="utf-8")
    output.unlink()

    assert MODULE.main(["index"]) == 0
    assert output.read_text(encoding="utf-8") == original
    assert len(ocr_calls(log)) == 1


def test_index_dry_run_performs_no_ocr_or_writes(workspace, capsys):
    source, target, cache, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index", "--dry-run"]) == 0
    assert not (target / "child.md").exists()
    assert not cache.exists()
    assert ocr_calls(log) == []
    assert "Index plan (dry-run):" in capsys.readouterr().out


def test_single_file_cached_prompt_can_reocr(workspace, monkeypatch):
    source, _, _, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0

    class InteractiveInput:
        @staticmethod
        def isatty():
            return True

    monkeypatch.setattr(MODULE.sys, "stdin", InteractiveInput())
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    assert MODULE.main(["index", "--single-file", "child.png"]) == 0
    assert len(ocr_calls(log)) == 2


def test_check_reports_modified_output_as_warning(workspace, capsys):
    source, target, _, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    output.write_text(output.read_text(encoding="utf-8") + "manual\n", encoding="utf-8")

    assert MODULE.main(["check"]) == 0
    captured = capsys.readouterr().out
    assert "output modified" in captured
    assert "warnings: 1" in captured


def test_check_reports_source_hash_change(workspace, capsys):
    source, _, _, _ = workspace
    source_file = source / "child.png"
    source_file.write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    source_file.write_bytes(PNG_1X1 + b"changed")

    assert MODULE.main(["check"]) == 1
    assert "source hash changed" in capsys.readouterr().out


def test_prune_removes_orphans_and_preserves_manual_output(workspace, capsys):
    source, target, cache, _ = workspace
    source_file = source / "child.png"
    source_file.write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    generated = target / "child.md"
    manual = target / "notes.md"
    manual.write_text("manual\n", encoding="utf-8")
    source_file.unlink()

    assert MODULE.main(["prune", "--dry-run"]) == 0
    assert generated.exists()
    assert any((cache / "responses").glob("*/*.json"))
    assert "Prune report (dry-run):" in capsys.readouterr().out

    assert MODULE.main(["prune"]) == 0
    assert not generated.exists()
    assert manual.exists()
    assert not any((cache / "responses").glob("*/*.json"))


def test_prune_preserves_modified_orphan_output(workspace):
    source, target, _, _ = workspace
    source_file = source / "child.png"
    source_file.write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    generated = target / "child.md"
    generated.write_text(generated.read_text(encoding="utf-8") + "manual\n", encoding="utf-8")
    source_file.unlink()

    assert MODULE.main(["prune"]) == 0
    assert generated.exists()
    assert "manual" in generated.read_text(encoding="utf-8")


def test_inspection_disambiguates_case_only_output_names(workspace):
    source, _, _, _ = workspace
    first_path = source / "Report.png"
    second_path = source / "report.jpg"
    documents = [
        MODULE.SourceDocument(first_path, "Report.png", "a" * 64, 1, 1),
        MODULE.SourceDocument(second_path, "report.jpg", "b" * 64, 1, 1),
    ]
    inspection = MODULE.inspect_state(MODULE.load_config(), documents)
    names = [item.output_path.name for item in inspection.documents]
    assert len({name.casefold() for name in names}) == 2


def test_corrupt_manifest_blocks_index(workspace):
    source, target, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    output = target / "child.md"
    before = output.read_bytes()
    (cache / "manifest.json").write_text("not json", encoding="utf-8")

    assert MODULE.main(["index"]) == 2
    assert output.read_bytes() == before


def test_corrupt_cache_dry_run_fails_and_force_ocr_repairs(workspace):
    source, _, cache, log = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    cache_file = next((cache / "responses").glob("*/*.json"))
    cache_file.write_text("not json", encoding="utf-8")

    assert MODULE.main(["index", "--dry-run"]) == 1
    assert MODULE.main(["index", "--force-ocr"]) == 0
    assert len(ocr_calls(log)) == 2
    assert "markdown" in cache_file.read_text(encoding="utf-8")


def test_profile_change_replaces_superseded_manifest_entry(workspace, monkeypatch):
    source, _, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    old_cache = next((cache / "responses").glob("*/*.json"))
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "easyocr")

    # A profile difference alone is silent: --force-overwrite restores from the
    # matching historical cache and must not re-key the archive under today's
    # model.
    assert MODULE.main(["index", "--force-overwrite"]) == 0
    assert old_cache.exists()
    assert MODULE.main(["check"]) == 0

    # Only an explicit re-recognition publishes a new profile's result.
    assert MODULE.main(["index", "--force-ocr"]) == 0
    assert not old_cache.exists()
    manifest = yaml.safe_load((cache / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["entries"]) == 1
    assert MODULE.main(["check"]) == 0


def test_manifest_rejects_wrong_value_types(workspace):
    source, _, cache, _ = workspace
    (source / "child.png").write_bytes(PNG_1X1)
    assert MODULE.main(["index"]) == 0
    manifest = yaml.safe_load((cache / "manifest.json").read_text(encoding="utf-8"))
    manifest["entries"][0]["output_path"] = None
    (cache / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    assert MODULE.main(["index"]) == 2


def test_conflict_continues_to_later_ocr(workspace):
    source, target, _, log = workspace
    (source / "a.png").write_bytes(PNG_1X1)
    (source / "b.png").write_bytes(PNG_1X1 + b"b")
    (target / "a.md").write_text("manual\n", encoding="utf-8")

    assert MODULE.main(["index"]) == 1
    assert len(ocr_calls(log)) == 1
    assert ocr_calls(log)[0].endswith("/b.png|tesseract||")
    assert (target / "b.md").exists()


def test_partial_run_preserves_superseded_cache(workspace, monkeypatch):
    source, _, cache, _ = workspace
    (source / "a.png").write_bytes(PNG_1X1)
    (source / "b.png").write_bytes(PNG_1X1 + b"b")
    assert MODULE.main(["index"]) == 0
    old_cache_files = sorted((cache / "responses").glob("*/*.json"))
    old_manifest = (cache / "manifest.json").read_bytes()

    import pro.ledin.ocr as ocr

    def partial_recognize(path, options=None):
        if Path(path).name == "b.png":
            raise ocr.OcrError("second failed")
        return fake_recognize(path, options)

    monkeypatch.setattr(ocr, "recognize", partial_recognize)
    monkeypatch.setenv("AGENT_HEALTH_OCR_ENGINE", "easyocr")

    assert MODULE.main(["index", "--force-ocr", "--force-overwrite"]) == 1
    assert all(path.exists() for path in old_cache_files)
    assert (cache / "manifest.json").read_bytes() != old_manifest
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["entries"]) == 2
