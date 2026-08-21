import importlib.util
import json
import sys
from pathlib import Path


def load_benchmark_module():
    path = Path(__file__).parents[1] / "scripts" / "ocr-profile-benchmark.py"
    spec = importlib.util.spec_from_file_location("ocr_profile_benchmark", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_config_resolves_relative_paths_and_external_targets(tmp_path: Path):
    module = load_benchmark_module()
    config_path = tmp_path / "benchmark.json"
    config_path.write_text(
        json.dumps(
            {
                "source_dir": "input",
                "run_root": "reports",
                "targets": [
                    {"kind": "gpt", "model": "vision-model", "slug": "vision-model"}
                ],
                "judge": {"model": "judge-model"},
            }
        )
    )

    config = module.load_config(config_path)

    assert config["source_dir"] == str((tmp_path / "input").resolve())
    assert config["run_root"] == str((tmp_path / "reports").resolve())
    assert config["targets"] == [["gpt", "vision-model", "vision-model"]]
    assert config["judge"]["model"] == "judge-model"


def test_legacy_config_infers_targets_without_model_registry(tmp_path: Path):
    module = load_benchmark_module()
    config = module.normalize_config(
        {
            "source_dir": "input",
            "targets": [{"kind": "gpt", "model": "fallback", "slug": "fallback"}],
            "judge": {"model": "judge-model"},
        },
        tmp_path,
    )
    run_root = tmp_path / "legacy-run"
    run_root.mkdir()
    (run_root / "summary.tsv").write_text(
        "profile\tmodel\tkind\tresult\telapsed\tdocuments\tprofile_name\texposed\tcleanup\n"
        "vision-litellm-new-model\tnew-model\tgpt\tok\t1\t1\t-\tnew-model\tn/a\n"
    )

    inferred = module.infer_legacy_run_config(run_root, config)

    assert inferred["targets"] == [["gpt", "new-model", "new-model"]]


def test_new_run_passes_skip_judge_to_benchmark(tmp_path: Path, monkeypatch):
    module = load_benchmark_module()
    config_path = tmp_path / "benchmark.json"
    config_path.write_text(
        json.dumps(
            {
                "source_dir": "input",
                "targets": [
                    {"kind": "gpt", "model": "vision-model", "slug": "vision-model"}
                ],
                "judge": {"model": "judge-model"},
            }
        )
    )
    captured = {}

    class FakeBenchmark:
        def __init__(self, run_root, skip_judge, *, resume, source_dir, config):
            captured["skip_judge"] = skip_judge
            captured["run_root_existed"] = run_root.exists()
            run_root.mkdir(parents=True, exist_ok=True)
            self.run_root = run_root
            self.summary_path = run_root / "summary.tsv"
            self.judge_settings = config["judge"]

        def log(self, *_args, **_kwargs):
            pass

        def completed_profiles(self):
            return set()

        def run_gpt(self, *_args):
            pass

        def print_results(self):
            pass

        def cleanup(self):
            pass

    monkeypatch.setattr(module, "Benchmark", FakeBenchmark)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ocr-profile-benchmark.py",
            "--config",
            str(config_path),
            "--run-root",
            str(tmp_path / "run"),
            "--skip-judge",
        ],
    )

    assert module.main() == 0
    assert captured["skip_judge"] is True
    assert captured["run_root_existed"] is False


def test_login_admin_session_exchanges_api_key_for_cookie(monkeypatch):
    module = load_benchmark_module()

    def fake_http_json_with_headers(*_args, **_kwargs):
        return {"success": True}, {"set-cookie": "omlx_admin_session=signed-token; Path=/"}

    monkeypatch.setattr(module, "http_json_with_headers", fake_http_json_with_headers)

    assert module.login_admin_session("http://omlx", "api-key", 10) == "signed-token"


def test_judge_filters_by_document_count_not_page_count(tmp_path: Path):
    module = load_benchmark_module()
    summary_path = tmp_path / "summary.tsv"
    summary_path.write_text(
        "profile\tmodel\tkind\tresult\telapsed_seconds\toutput_documents\tprofile_name\texposed_model\tcleanup\n"
        "profile\tmodel\tomlx\tok\t10\t4\tname\texposed\tdeleted\n"
    )

    assert len(module.successful_judge_rows(summary_path, expected_documents=4)) == 1
    assert module.successful_judge_rows(summary_path, expected_documents=17) == []
