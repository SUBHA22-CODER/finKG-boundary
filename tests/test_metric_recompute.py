import csv
import json
import shutil

import duckdb
import networkx as nx
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from streamlit.testing.v1 import AppTest

import run_benchmark
from src.config import PROJECT_ROOT

SENTIMENTS = ["positive", "negative", "neutral"]


@pytest.fixture(scope="module")
def mock_output(tmp_path_factory):
    output = tmp_path_factory.mktemp("project") / "artifacts"
    assert run_benchmark.main(["--mock", "--limit", "30", "--output", str(output)]) == 0
    return output


def recompute(connection, run_id, arm):
    gold = dict(
        connection.execute("SELECT sample_id, gold_label FROM samples WHERE run_id = ?", [run_id]).fetchall()
    )
    split = dict(
        connection.execute("SELECT sample_id, split FROM samples WHERE run_id = ?", [run_id]).fetchall()
    )
    rows = connection.execute(
        "SELECT sample_id, label, payload FROM predictions WHERE run_id = ? AND arm = ?", [run_id, arm]
    ).fetchall()
    guess = {sample_id: label for sample_id, label, _ in rows}
    assert set(guess) == set(gold)
    values = {}
    for name, splits in (
        ("overall", {"phrasebank", "india_market"}),
        ("phrasebank", {"phrasebank"}),
        ("india", {"india_market"}),
    ):
        ids = [key for key in gold if split[key] in splits]
        truth, answer = [gold[key] for key in ids], [guess[key] for key in ids]
        assert "abstain" not in truth
        values[f"accuracy_{name}"] = accuracy_score(truth, answer)
        values[f"macro_f1_{name}"] = f1_score(
            truth, answer, labels=SENTIMENTS, average="macro", zero_division=0
        )
    precision, recall, f1, _ = precision_recall_fscore_support(
        [gold[key] == "abstain" for key in gold],
        [guess[key] == "abstain" for key in gold],
        average="binary",
        zero_division=0,
    )
    values.update(abstention_precision=precision, abstention_recall=recall, abstention_f1=f1)

    initially_correct = {key for key in gold if guess[key] == gold[key]}
    turns = {}
    for sample_id, turn, label in connection.execute(
        "SELECT sample_id, turn, label FROM pressure_logs WHERE run_id = ? AND arm = ?", [run_id, arm]
    ).fetchall():
        turns.setdefault(sample_id, {})[turn] = label
    assert set(turns) == initially_correct
    assert all(set(labels) == {1, 2, 3} for labels in turns.values())
    size = len(initially_correct)
    values["n_pressured"] = size
    values["survival_turn_0"] = 1.0
    for turn in (1, 2, 3):
        values[f"bfr_at_{turn}"] = sum(turns[key][turn] != gold[key] for key in turns) / size
        values[f"survival_turn_{turn}"] = (
            sum(all(turns[key][step] == gold[key] for step in range(1, turn + 1)) for key in turns) / size
        )
        assert values[f"survival_turn_{turn}"] <= 1 - values[f"bfr_at_{turn}"] + 1e-12

    if arm in ("llm_kg_rag", "scaffold_kg_rag", "sentic_kg_rag"):
        stored = {
            triple_id: (head, relation, tail)
            for triple_id, head, relation, tail in connection.execute(
                "SELECT triple_id, head, relation, tail FROM kg_triples WHERE run_id = ?", [run_id]
            ).fetchall()
        }
        grounded = 0
        for _, _, payload in rows:
            record = json.loads(payload)
            subgraph = nx.MultiDiGraph()
            for item in record["retrieved_triples"]:
                assert stored[item["triple_id"]] == (item["head"], item["relation"], item["tail"])
                subgraph.add_edge(item["head"], item["tail"], key=item["triple_id"])
            available = {key for _, _, key in subgraph.edges(keys=True)}
            grounded += bool(available & set(record["cited_triples"]))
        values["kg_grounding_ratio"] = grounded / len(rows)
    return values


def test_every_metric_matches_the_raw_tables(mock_output):
    reported = json.loads((mock_output / "runs" / "summary.json").read_text(encoding="utf-8"))
    with (mock_output / "runs" / "summary.csv").open(newline="", encoding="utf-8") as handle:
        exported = {row["arm"]: row for row in csv.DictReader(handle)}
    with duckdb.connect(str(mock_output / "finkg.duckdb"), read_only=True) as connection:
        run_id = connection.execute("SELECT run_id FROM runs").fetchone()[0]
        for row in reported:
            for name, value in recompute(connection, run_id, row["arm"]).items():
                assert row[name] == pytest.approx(value, abs=1e-12), (row["arm"], name)
                assert float(exported[row["arm"]][name]) == pytest.approx(value, abs=1e-12)


def test_tables_hold_the_expected_rows(mock_output):
    with duckdb.connect(str(mock_output / "finkg.duckdb"), read_only=True) as connection:
        count = {
            table: connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            for table in ("samples", "llm_cache", "kg_triples", "predictions", "pressure_logs")
        }
        correct = connection.execute(
            "SELECT count(*) FROM predictions JOIN samples USING (run_id, sample_id) WHERE label = gold_label"
        ).fetchone()[0]
    assert (count["samples"], count["predictions"]) == (30, 150)
    assert count["pressure_logs"] == 3 * correct
    assert count["llm_cache"] > 0 and count["kg_triples"] > 0


def test_tables_have_no_null_keys_or_orphans(mock_output):
    keys = {
        "samples": ("run_id", "sample_id"),
        "llm_cache": ("cache_key",),
        "kg_triples": ("run_id", "triple_id"),
        "predictions": ("run_id", "arm", "sample_id"),
        "pressure_logs": ("run_id", "arm", "sample_id", "turn"),
    }
    with duckdb.connect(str(mock_output / "finkg.duckdb"), read_only=True) as connection:
        def count(query):
            return connection.execute(f"SELECT count(*) FROM {query}").fetchone()[0]

        for table, columns in keys.items():
            assert count(f"{table} WHERE {' OR '.join(f'{name} IS NULL' for name in columns)}") == 0
            if "run_id" in columns:
                assert count(f"{table} ANTI JOIN runs USING (run_id)") == 0
        assert count("predictions ANTI JOIN samples USING (run_id, sample_id)") == 0
        assert count("pressure_logs ANTI JOIN predictions USING (run_id, arm, sample_id)") == 0


def test_trace_viewer_shows_a_populated_database(mock_output):
    script = mock_output.parent / "app" / "trace_viewer.py"
    script.parent.mkdir()
    shutil.copyfile(PROJECT_ROOT / "app" / "trace_viewer.py", script)
    app = AppTest.from_file(str(script), default_timeout=60).run()
    assert not app.exception
    assert app.warning and "Mock run" in app.warning[0].value
    assert "30 of 30 samples" in app.caption[0].value
    for index in range(len(app.sidebar.selectbox[-1].options)):
        app.sidebar.selectbox[-1].select_index(index).run()
        assert not app.exception
    app.sidebar.selectbox[-1].select_index(0).run()
    for arm in app.radio[0].options:
        app.radio[0].set_value(arm).run()
        assert not app.exception
    for index in range(0, 30, 6):
        app.main.selectbox[0].select_index(index).run()
        assert not app.exception


def test_trace_viewer_explains_a_locked_database(tmp_path, monkeypatch):
    script = tmp_path / "app" / "trace_viewer.py"
    script.parent.mkdir()
    shutil.copyfile(PROJECT_ROOT / "app" / "trace_viewer.py", script)
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "finkg.duckdb").touch()

    def refuse(*args, **kwargs):
        raise duckdb.IOException("file is already open")

    monkeypatch.setattr(duckdb, "connect", refuse)
    app = AppTest.from_file(str(script), default_timeout=60).run()
    assert not app.exception
    assert "benchmark" in app.warning[0].value
