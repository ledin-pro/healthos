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
