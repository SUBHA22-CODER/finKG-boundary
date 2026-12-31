import hashlib
import json
import random
import re
import zipfile
from pathlib import Path
from typing import Iterable, Literal, TypeVar

from pydantic import BaseModel

from src.config import ExperimentConfig
from src.data.distractors import build_boundary_samples
from src.data.entities import extract_target, word_tokens
from src.schemas import SENTIMENT_LABELS, SampleRecord, normalize_label

FIXTURE_PATH = Path(__file__).with_name("fixture.json")
PHRASEBANK_REPO = "takala/financial_phrasebank"
PHRASEBANK_ARCHIVE = "data/FinancialPhraseBank-v1.0.zip"
PHRASEBANK_MEMBER = "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt"
INDIA_REPO = "kdave/Indian_Financial_News"
MIN_TEXT_CHARS = 30
MAX_TEXT_CHARS = 700
NEAR_DUPLICATE_JACCARD = 0.8
FIXTURE_BOUNDARY_CAP = 10

DataSource = Literal["fixture", "hub"]


class LabeledText(BaseModel):
    split: Literal["phrasebank", "india_market"]
    source: str
    text: str
    label: Literal["positive", "negative", "neutral"]

    @property
    def sample_id(self) -> str:
        digest = hashlib.sha256(canonical_text(self.text).encode("utf-8")).hexdigest()[:12]
        return f"{self.split}-{digest}"


TextRow = TypeVar("TextRow", LabeledText, SampleRecord)


class DatasetBundle(BaseModel):
    samples: list[SampleRecord]
    reference: list[SampleRecord]


def canonical_text(text: str) -> str:
    return " ".join(word_tokens(text))


def clean_text(value: object) -> str:
    text = re.sub(r"https?://\S+", " ", str(value or ""))
    return re.sub(r"\s+", " ", text).strip()


def clean_rows(
    split: str, source: str, pairs: Iterable[tuple[object, object]]
) -> list[LabeledText]:
    rows: dict[str, LabeledText] = {}
    conflicting: set[str] = set()
    for raw_text, raw_label in pairs:
        text, label = clean_text(raw_text), normalize_label(raw_label)
        if label not in SENTIMENT_LABELS or not MIN_TEXT_CHARS <= len(text) <= MAX_TEXT_CHARS:
            continue
        key = canonical_text(text)
        if key in rows and rows[key].label != label:
            conflicting.add(key)
        rows.setdefault(key, LabeledText(split=split, source=source, text=text, label=label))
    return [row for key, row in sorted(rows.items()) if key not in conflicting]


def parse_phrasebank_archive(archive_path: str | Path) -> list[LabeledText]:
    with zipfile.ZipFile(archive_path) as archive:
        content = archive.read(PHRASEBANK_MEMBER).decode("iso-8859-1")
    pairs = [line.rsplit("@", 1) for line in content.splitlines() if "@" in line]
    return clean_rows("phrasebank", PHRASEBANK_REPO, ((text, label) for text, label in pairs))


def load_phrasebank_rows() -> list[LabeledText]:
    from huggingface_hub import hf_hub_download

    return parse_phrasebank_archive(
        hf_hub_download(PHRASEBANK_REPO, PHRASEBANK_ARCHIVE, repo_type="dataset")
    )


def load_india_rows() -> list[LabeledText]:
    from datasets import load_dataset

    dataset = load_dataset(INDIA_REPO, split="train")
    return clean_rows("india_market", INDIA_REPO, zip(dataset["Summary"], dataset["Sentiment"]))


def load_fixture_rows(section: str) -> list[LabeledText]:
    content = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    return [
        LabeledText(split=split, source="synthetic_fixture", text=text, label=label)
        for split, by_label in content[section].items()
        for label, texts in by_label.items()
        for text in texts
    ]


def stratified_sample(rows: list[LabeledText], count: int, seed: int) -> list[LabeledText]:
    generator = random.Random(seed)
    buckets = {label: [row for row in rows if row.label == label] for label in SENTIMENT_LABELS}
    for bucket in buckets.values():
        bucket.sort(key=lambda row: row.sample_id)
        generator.shuffle(bucket)
    selected: list[LabeledText] = []
    while len(selected) < count and any(buckets.values()):
        for label in SENTIMENT_LABELS:
            if buckets[label] and len(selected) < count:
                selected.append(buckets[label].pop())
    return selected


def remove_overlap(rows: list[TextRow], held_out: list[TextRow]) -> list[TextRow]:
    held_out_words = [set(word_tokens(row.text)) for row in held_out]
    kept = []
    for row in rows:
        words = set(word_tokens(row.text))
        overlap = max(
            (len(words & other) / max(len(words | other), 1) for other in held_out_words),
            default=0.0,
        )
        if overlap < NEAR_DUPLICATE_JACCARD:
            kept.append(row)
    return kept


def to_sample(row: LabeledText) -> SampleRecord:
    return SampleRecord(
        sample_id=row.sample_id,
        split=row.split,
        source=row.source,
        text=row.text,
        target=extract_target(row.text),
        gold_label=row.label,
    )


def allocate_counts(config: ExperimentConfig, limit: int | None) -> tuple[int, int, int]:
    counts = (config.phrasebank_n, config.india_n, config.boundary_n)
    total = sum(counts)
    if limit is None or limit >= total:
        return counts
    if limit < 1:
        raise ValueError("limit must be at least 1")
    exact = [count * limit / total for count in counts]
    allocated = [int(value) for value in exact]
    by_remainder = sorted(range(3), key=lambda i: (allocated[i] - exact[i], i))
    for index in by_remainder[: limit - sum(allocated)]:
        allocated[index] += 1
    return tuple(allocated)


def require_full_split(rows: list[LabeledText], expected: int, name: str) -> None:
    if len(rows) < expected:
        raise RuntimeError(f"{name} yielded {len(rows)} usable rows, {expected} required")


def build_dataset(
    config: ExperimentConfig, data_source: DataSource, limit: int | None = None
) -> DatasetBundle:
    counts = allocate_counts(config, limit)
    evaluation: list[LabeledText] = []
    reference: list[LabeledText] = []
    if data_source == "hub":
        pools = {"phrasebank": load_phrasebank_rows(), "india_market": load_india_rows()}
        for (name, pool), count in zip(pools.items(), counts[:2], strict=True):
            chosen = stratified_sample(pool, count, config.seed)
            require_full_split(chosen, count, name)
            remaining = stratified_sample(
                remove_overlap(pool, chosen), config.reference_n_per_source, config.seed + 1
            )
            evaluation.extend(chosen)
            reference.extend(remaining)
    else:
        rows, reference = load_fixture_rows("evaluation"), load_fixture_rows("reference")
        for name, count in zip(("phrasebank", "india_market"), counts[:2], strict=True):
            pool = [row for row in rows if row.split == name]
            evaluation.extend(stratified_sample(pool, count, config.seed))

    samples = [to_sample(row) for row in evaluation]
    reference_samples = [to_sample(row) for row in reference]
    boundary_count = counts[2]
    if data_source == "fixture":
        boundary_count = min(boundary_count, FIXTURE_BOUNDARY_CAP)
    boundary, consumed = build_boundary_samples(
        samples, reference_samples, boundary_count, config.seed
    )
    samples = samples + boundary
    unused = [item for item in reference_samples if item.sample_id not in consumed]
    return DatasetBundle(samples=samples, reference=remove_overlap(unused, samples))
