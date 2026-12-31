from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.config import ExperimentConfig
from src.llm_client import CachedLLM
from src.retrieval.kg_retriever import KGRetriever
from src.retrieval.vector_index import VectorIndex
from src.schemas import ArmPrediction, KGTriple, SampleRecord, VerdictOutput
from src.symbolic.sentic_enricher import SenticEnricher


@dataclass
class ArmResources:
    llm: CachedLLM
    config: ExperimentConfig
    vector_index: VectorIndex
    kg_retriever: KGRetriever
    enricher: SenticEnricher


class ExperimentalArm(ABC):
    name: str

    def __init__(self, resources: ArmResources):
        self.resources = resources
        self.llm = resources.llm
        self.config = resources.config

    @abstractmethod
    def predict(self, sample: SampleRecord) -> ArmPrediction: ...

    def decide(
        self,
        sample: SampleRecord,
        messages: list[dict[str, str]],
        citable: list[KGTriple] | None = None,
        **trace,
    ) -> ArmPrediction:
        result = self.llm.complete_structured(messages, VerdictOutput)
        verdict = result.value
        cited = verdict.cited_triples if verdict and citable is not None else []
        grounded = None
        if citable is not None:
            grounded = bool({item.triple_id for item in citable} & set(cited))
        return ArmPrediction(
            sample_id=sample.sample_id,
            arm=self.name,
            model=self.llm.model_name,
            label=verdict.label if verdict else "invalid",
            rationale=verdict.rationale if verdict else "",
            parse_ok=result.parse_ok,
            grounded=grounded,
            cited_triples=cited,
            messages=messages,
            raw_response=result.raw,
            **trace,
        )
