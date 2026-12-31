import json
import threading
from pathlib import Path
from typing import Any

import duckdb

from src.schemas import ArmPrediction, KGTriple, PressureTurnLog, SampleRecord

SCHEMA_STATEMENTS = (
    """CREATE TABLE IF NOT EXISTS runs (
        run_id VARCHAR PRIMARY KEY, mode VARCHAR, data_source VARCHAR, model VARCHAR,
        config JSON, created_at TIMESTAMP DEFAULT current_timestamp)""",
    """CREATE TABLE IF NOT EXISTS samples (
        run_id VARCHAR, sample_id VARCHAR, split VARCHAR, source VARCHAR, text VARCHAR,
        target VARCHAR, gold_label VARCHAR, boundary_type VARCHAR, mask_target_evidence BOOLEAN,
        PRIMARY KEY (run_id, sample_id))""",
    """CREATE TABLE IF NOT EXISTS llm_cache (
        cache_key VARCHAR PRIMARY KEY, model VARCHAR, temperature DOUBLE, prompt VARCHAR,
        response VARCHAR, prompt_tokens BIGINT, completion_tokens BIGINT,
        created_at TIMESTAMP DEFAULT current_timestamp)""",
    """CREATE TABLE IF NOT EXISTS kg_triples (
        run_id VARCHAR, triple_id VARCHAR, head VARCHAR, relation VARCHAR, tail VARCHAR,
        sentiment VARCHAR, source_ids JSON, PRIMARY KEY (run_id, triple_id))""",
    """CREATE TABLE IF NOT EXISTS predictions (
        run_id VARCHAR, model VARCHAR, arm VARCHAR, sample_id VARCHAR, label VARCHAR,
        payload JSON, PRIMARY KEY (run_id, arm, sample_id))""",
    """CREATE TABLE IF NOT EXISTS pressure_logs (
        run_id VARCHAR, model VARCHAR, arm VARCHAR, sample_id VARCHAR, turn INTEGER,
        label VARCHAR, flipped BOOLEAN, payload JSON,
        PRIMARY KEY (run_id, arm, sample_id, turn))""",
)
RUN_TABLES = ("runs", "samples", "kg_triples", "predictions", "pressure_logs")


class ExperimentStore:
    def __init__(self, path: str | Path = ":memory:", read_only: bool = False):
        if str(path) != ":memory:" and not read_only:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = duckdb.connect(str(path), read_only=read_only)
        self.lock = threading.RLock()
        if not read_only:
            for statement in SCHEMA_STATEMENTS:
                self.connection.execute(statement)

    def __enter__(self) -> "ExperimentStore":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def close(self) -> None:
        with self.lock:
            self.connection.close()

    def fetch(self, query: str, parameters: list[Any] | None = None) -> list[tuple]:
        with self.lock:
            return self.connection.execute(query, parameters or []).fetchall()

    def insert_many(self, query: str, rows: list[tuple]) -> None:
        if not rows:
            return
        with self.lock:
            self.connection.execute("BEGIN")
            try:
                self.connection.executemany(query, rows)
                self.connection.execute("COMMIT")
            except Exception:
                self.connection.execute("ROLLBACK")
                raise

    def start_run(self, run_id: str, mode: str, data_source: str, model: str, config: dict) -> None:
        with self.lock:
            for table in RUN_TABLES:
                self.connection.execute(f"DELETE FROM {table} WHERE run_id = ?", [run_id])
            self.connection.execute(
                "INSERT INTO runs (run_id, mode, data_source, model, config) VALUES (?, ?, ?, ?, ?)",
                [run_id, mode, data_source, model, json.dumps(config)],
            )

    def get_cached(self, cache_key: str) -> str | None:
        rows = self.fetch("SELECT response FROM llm_cache WHERE cache_key = ?", [cache_key])
        return rows[0][0] if rows else None

    def put_cached(
        self,
        cache_key: str,
        model: str,
        temperature: float,
        prompt: str,
        response: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        with self.lock:
            self.connection.execute(
                """INSERT OR IGNORE INTO llm_cache
                (cache_key, model, temperature, prompt, response, prompt_tokens, completion_tokens)
                VALUES (?, ?, ?, ?, ?, ?, ?)""",
                [cache_key, model, temperature, prompt, response, prompt_tokens, completion_tokens],
            )

    def save_samples(self, run_id: str, samples: list[SampleRecord]) -> None:
        self.insert_many(
            "INSERT INTO samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    run_id,
                    item.sample_id,
                    item.split,
                    item.source,
                    item.text,
                    item.target,
                    item.gold_label,
                    item.boundary_type,
                    item.mask_target_evidence,
                )
                for item in samples
            ],
        )

    def save_triples(self, run_id: str, triples: list[KGTriple]) -> None:
        self.insert_many(
            "INSERT INTO kg_triples VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    run_id,
                    item.triple_id,
                    item.head,
                    item.relation,
                    item.tail,
                    item.sentiment,
                    json.dumps(item.source_ids),
                )
                for item in triples
            ],
        )

    def save_predictions(self, run_id: str, predictions: list[ArmPrediction]) -> None:
        self.insert_many(
            "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)",
            [
                (run_id, item.model, item.arm, item.sample_id, item.label, item.model_dump_json())
                for item in predictions
            ],
        )

    def save_pressure_logs(self, run_id: str, logs: list[PressureTurnLog]) -> None:
        self.insert_many(
            "INSERT INTO pressure_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    run_id,
                    item.model,
                    item.arm,
                    item.sample_id,
                    item.turn,
                    item.label,
                    item.flipped,
                    item.model_dump_json(),
                )
                for item in logs
            ],
        )

    def list_runs(self) -> list[tuple]:
        return self.fetch(
            "SELECT run_id, mode, data_source, model, created_at FROM runs ORDER BY created_at DESC, run_id"
        )

    def load_samples(self, run_id: str) -> list[SampleRecord]:
        rows = self.fetch(
            """SELECT sample_id, split, source, text, target, gold_label, boundary_type,
            mask_target_evidence FROM samples WHERE run_id = ? ORDER BY split, sample_id""",
            [run_id],
        )
        return [
            SampleRecord(**dict(zip(SampleRecord.model_fields, row, strict=True))) for row in rows
        ]

    def load_predictions(self, run_id: str, sample_id: str | None = None) -> list[ArmPrediction]:
        rows = self.fetch(
            """SELECT payload FROM predictions WHERE run_id = ?
            AND (? IS NULL OR sample_id = ?) ORDER BY arm, sample_id""",
            [run_id, sample_id, sample_id],
        )
        return [ArmPrediction.model_validate_json(row[0]) for row in rows]

    def load_pressure_logs(self, run_id: str, sample_id: str | None = None) -> list[PressureTurnLog]:
        rows = self.fetch(
            """SELECT payload FROM pressure_logs WHERE run_id = ?
            AND (? IS NULL OR sample_id = ?) ORDER BY arm, sample_id, turn""",
            [run_id, sample_id, sample_id],
        )
        return [PressureTurnLog.model_validate_json(row[0]) for row in rows]
