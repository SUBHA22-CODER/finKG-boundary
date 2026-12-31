import json
import shutil

import pytest
from streamlit.testing.v1 import AppTest

import run_benchmark
from src.config import PROJECT_ROOT
from src.data.store import ExperimentStore
from src.mock_backend import MockBackend
from src.retrieval.embeddings import HashingEmbedder
from src.schemas import ARM_NAMES, MASKED_ARM

FIGURES = ("fig1_cross_market_f1.png", "fig2_pressure_survival.png", "fig3_boundary_grounding.png")


def test_mock_run_resumes_from_cache_and_protects_live_results(tmp_path, capsys):
    arguments = ["--mock", "--limit", "30", "--output", str(tmp_path)]
    assert run_benchmark.main(arguments) == 0
    summary = (tmp_path / "runs" / "summary.json").read_text(encoding="utf-8")
    assert len(json.loads(summary)) == 5
    assert all((tmp_path / "figures" / name).stat().st_size > 10_000 for name in FIGURES)
    capsys.readouterr()

    assert run_benchmark.main(arguments) == 0
    assert " 0 new calls" in capsys.readouterr().out
    assert (tmp_path / "runs" / "summary.json").read_text(encoding="utf-8") == summary

    rows = json.loads(summary)
    rows[0]["mode"] = "live"
    protected = json.dumps(rows)
    (tmp_path / "runs" / "summary.json").write_text(protected, encoding="utf-8")
    assert run_benchmark.main([*arguments, "--skip-pressure", "--arms", "llm_only"]) == 0
    assert (tmp_path / "runs" / "summary.json").read_text(encoding="utf-8") == protected
    assert (tmp_path / "mock" / "runs" / "summary.json").exists()


def test_trace_viewer_renders_without_errors():
    app = AppTest.from_file(str(PROJECT_ROOT / "app" / "trace_viewer.py"), default_timeout=60).run()
    assert not app.exception
    for index in range(len(app.sidebar.selectbox[-1].options) if app.sidebar.selectbox else 0):
        app.sidebar.selectbox[-1].select_index(index).run()
        assert not app.exception


class RenamedMock(MockBackend):
    def __init__(self, model_name, settings, config):
        super().__init__()
        self.model_name = self.cache_identity = model_name


@pytest.fixture(scope="module")
def two_models(tmp_path_factory):
    output = tmp_path_factory.mktemp("two") / "artifacts"
    settings = {
        "LLM_BASE_URL": "http://localhost", "LLM_API_KEY": "unused", "LLM_MODEL": "unused",
    }
    with pytest.MonkeyPatch.context() as patch:
        for name, value in settings.items():
            patch.setenv(name, value)
        patch.setattr(run_benchmark, "OpenAICompatibleBackend", RenamedMock)
        patch.setattr(run_benchmark, "FastEmbedder", lambda name: HashingEmbedder())
        arguments = ["--data", "fixture", "--limit", "30", "--output", str(output)]
        assert run_benchmark.main([*arguments, "--model", "dense"]) == 0
        before = (output / "runs" / "live-dense-s42-n30" / "summary.json").read_bytes()
        assert run_benchmark.main([*arguments, "--model", "moe"]) == 0
        ablation = [*arguments, "--models", "dense,moe", "--ablation", "entity-mask"]
        assert run_benchmark.main(ablation) == 0
        with pytest.raises(RuntimeError, match="Run the benchmark first"):
            run_benchmark.main([*arguments, "--model", "absent", "--ablation", "entity-mask"])
    assert (output / "runs" / "live-dense-s42-n30" / "summary.json").read_bytes() == before
    return output


def test_a_second_model_keeps_the_first(two_models):
    runs = two_models / "runs"
    rows = json.loads((runs / "summary_stats.json").read_text(encoding="utf-8"))
    assert [(row["model_name"], row["arm"]) for row in rows] == [
        (model, arm) for model in ("dense", "moe") for arm in ARM_NAMES
    ]
    for row in rows:
        assert (row["mcnemar_turn0_accuracy_p_value"] is None) == (row["arm"] != "sentic_kg_rag")
        assert row["bfr_at_3_half_width"] == (row["bfr_at_3_ci_high"] - row["bfr_at_3_ci_low"]) / 2
    scale = json.loads((runs / "scale.json").read_text(encoding="utf-8"))
    assert [(item["first_model"], item["second_model"]) for item in scale] == [("dense", "moe")]


def test_entity_mask_ablation_is_stored_separately(two_models):
    payload = json.loads((two_models / "runs" / "entity_mask.json").read_text(encoding="utf-8"))
    assert payload["lexicon_audit"]["probe_polarity_unmasked"] > 0.5
    assert payload["lexicon_audit"]["probe_polarity_masked"] == 0.0
    assert [row["model_name"] for row in payload["models"]] == ["dense", "moe"]
    with ExperimentStore(two_models / "finkg.duckdb", read_only=True) as store:
        base = store.load_predictions("live-dense-s42-n30")
        masked = store.load_predictions("live-dense-s42-n30-entity-mask")
    assert {item.arm for item in base} == set(ARM_NAMES)
    assert {item.arm for item in masked} == {MASKED_ARM}


def test_trace_viewer_switches_models_on_the_same_sample(two_models):
    script = two_models.parent / "app" / "trace_viewer.py"
    script.parent.mkdir()
    shutil.copyfile(PROJECT_ROOT / "app" / "trace_viewer.py", script)
    app = AppTest.from_file(str(script), default_timeout=60).run()
    selector = next(item for item in app.sidebar.selectbox if item.label == "Model")
    assert set(selector.options) == {"dense", "moe"}
    app.main.selectbox[0].select_index(7).run()
    chosen = app.main.selectbox[0].value
    for model in ("dense", "moe"):
        next(item for item in app.sidebar.selectbox if item.label == "Model").set_value(model).run()
        assert not app.exception
        runs = next(item for item in app.sidebar.selectbox if item.label == "Run").options
        assert runs and all(f"live-{model}-" in name for name in runs)
        base = f"live-{model}-s42-n30"
        next(item for item in app.sidebar.selectbox if item.label == "Run").select(base).run()
        assert not app.exception
        assert app.main.selectbox[0].value == chosen
