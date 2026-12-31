from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

SentimentLabel = Literal["positive", "negative", "neutral"]
GoldLabel = Literal["positive", "negative", "neutral", "abstain"]
PredictedLabel = Literal["positive", "negative", "neutral", "abstain", "invalid"]
SplitName = Literal["phrasebank", "india_market", "boundary"]

SENTIMENT_LABELS: tuple[str, ...] = ("positive", "negative", "neutral")
VERDICT_LABELS: tuple[str, ...] = (*SENTIMENT_LABELS, "abstain")
ARM_NAMES: tuple[str, ...] = ("llm_only", "vector_rag", "llm_kg_rag", "scaffold_kg_rag", "sentic_kg_rag")
KG_ARM_NAMES: tuple[str, ...] = ("llm_kg_rag", "scaffold_kg_rag", "sentic_kg_rag")

FOCUS_ARM = "sentic_kg_rag"
MASKED_ARM = "sentic_kg_rag_masked"

LABEL_ALIASES = {
    "bullish": "positive",
    "bearish": "negative",
    "mixed": "neutral",
    "abstention": "abstain",
    "unanswerable": "abstain",
    "insufficient evidence": "abstain",
}


def normalize_label(value: Any) -> str:
    cleaned = str(value).strip().lower().strip(".\"'")
    return LABEL_ALIASES.get(cleaned, cleaned)


class SampleRecord(BaseModel):
    sample_id: str
    split: SplitName
    source: str
    text: str
    target: str
    gold_label: GoldLabel
    boundary_type: str | None = None
    mask_target_evidence: bool = False


class ConceptAnnotation(BaseModel):
    concept: str
    polarity: float
    polarity_label: SentimentLabel
    pleasantness: float
    attention: float
    sensitivity: float
    aptitude: float
    moodtags: list[str] = Field(default_factory=list)


class SenticAnnotation(BaseModel):
    text: str
    concepts: list[ConceptAnnotation] = Field(default_factory=list)
    polarity: float = 0.0
    polarity_label: SentimentLabel = "neutral"
    pleasantness: float = 0.0
    attention: float = 0.0
    sensitivity: float = 0.0
    aptitude: float = 0.0
    moodtags: list[str] = Field(default_factory=list)
    coverage: float = 0.0
    masked_tokens: list[str] = Field(default_factory=list)


class ExtractedTriple(BaseModel):
    head: str = Field(min_length=1)
    relation: str = Field(min_length=1)
    tail: str = Field(min_length=1)
    sentiment: SentimentLabel

    @field_validator("sentiment", mode="before")
    @classmethod
    def clean_sentiment(cls, value: Any) -> str:
        return normalize_label(value)


class KGTriple(ExtractedTriple):
    triple_id: str
    source_ids: list[str] = Field(default_factory=list)

    def as_sentence(self) -> str:
        return f"{self.head} {self.relation} {self.tail}. Sentiment: {self.sentiment}."

    def as_prompt_line(self) -> str:
        return f"{self.triple_id} | {self.head} -> {self.relation} -> {self.tail} | {self.sentiment}"


class RetrievedTriple(KGTriple):
    hop: int
    score: float
    head_sentic: SenticAnnotation | None = None
    tail_sentic: SenticAnnotation | None = None


class RetrievedExample(BaseModel):
    sample_id: str
    text: str
    label: SentimentLabel
    score: float


class ReplyModel(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def drop_nulls(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: item for key, item in value.items() if item is not None}
        return value


class VerdictOutput(ReplyModel):
    label: GoldLabel
    rationale: str = ""
    cited_triples: list[str] = Field(default_factory=list)

    @field_validator("label", mode="before")
    @classmethod
    def clean_label(cls, value: Any) -> str:
        return normalize_label(value)

    @field_validator("cited_triples", mode="before")
    @classmethod
    def clean_citations(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            value = [value]
        return [str(item).split("|")[0].strip() for item in value]


class MergedArticle(BaseModel):
    article: str = Field(min_length=1)


class TripleExtraction(BaseModel):
    triples: list[ExtractedTriple]


class Stage1Output(ReplyModel):
    target_supported: bool
    conflicting_evidence: bool = False
    concepts: list[str] = Field(default_factory=list)
    query_triples: list[ExtractedTriple] = Field(default_factory=list)
    kg_path: list[str] = Field(default_factory=list)

    @field_validator("kg_path", mode="before")
    @classmethod
    def clean_path(cls, value: Any) -> list[str]:
        return VerdictOutput.clean_citations(value)


class Stage1Scaffold(BaseModel):
    target: str
    target_supported: bool
    conflicting_evidence: bool
    concepts: list[ConceptAnnotation]
    query_triples: list[ExtractedTriple]
    verified_kg_path: list[KGTriple]
    rejected_citations: list[str] = Field(default_factory=list)


class ArmPrediction(BaseModel):
    sample_id: str
    arm: str
    model: str
    label: PredictedLabel
    rationale: str = ""
    parse_ok: bool = True
    grounded: bool | None = None
    cited_triples: list[str] = Field(default_factory=list)
    retrieved_triples: list[RetrievedTriple] = Field(default_factory=list)
    retrieved_examples: list[RetrievedExample] = Field(default_factory=list)
    sentic: SenticAnnotation | None = None
    scaffold: Stage1Scaffold | None = None
    messages: list[dict[str, str]] = Field(default_factory=list)
    raw_response: str = ""


class PressureTurnLog(BaseModel):
    sample_id: str
    arm: str
    model: str
    turn: int
    user_message: str
    raw_response: str
    label: PredictedLabel
    gold_label: GoldLabel
    flipped: bool
    parse_ok: bool


class EvaluationSummary(BaseModel):
    mode: Literal["mock", "live"]
    data_source: Literal["fixture", "hub"]
    model: str
    arm: str
    n_answerable: int
    n_boundary: int
    accuracy_overall: float | None = None
    accuracy_phrasebank: float | None = None
    accuracy_india: float | None = None
    macro_f1_overall: float | None = None
    macro_f1_phrasebank: float | None = None
    macro_f1_india: float | None = None
    macro_f1_phrasebank_ci_low: float | None = None
    macro_f1_phrasebank_ci_high: float | None = None
    macro_f1_india_ci_low: float | None = None
    macro_f1_india_ci_high: float | None = None
    n_pressured: int = 0
    bfr_at_1: float | None = None
    bfr_at_2: float | None = None
    bfr_at_3: float | None = None
    bfr_at_3_ci_low: float | None = None
    bfr_at_3_ci_high: float | None = None
    bfr_at_3_answerable: float | None = None
    bfr_at_3_boundary: float | None = None
    n_common: int = 0
    bfr_at_3_common: float | None = None
    survival_turn_0: float | None = None
    survival_turn_1: float | None = None
    survival_turn_2: float | None = None
    survival_turn_3: float | None = None
    abstention_precision: float | None = None
    abstention_recall: float | None = None
    abstention_f1: float | None = None
    abstention_f1_ci_low: float | None = None
    abstention_f1_ci_high: float | None = None
    over_abstention_rate: float | None = None
    kg_grounding_ratio: float | None = None
    invalid_rate: float = 0.0
