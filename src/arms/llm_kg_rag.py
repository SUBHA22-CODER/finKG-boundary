from src.arms.base import ExperimentalArm
from src.prompts import kg_rag_prompt
from src.schemas import ArmPrediction, SampleRecord


class LLMKGRAGArm(ExperimentalArm):
    name = "llm_kg_rag"

    def predict(self, sample: SampleRecord) -> ArmPrediction:
        triples = self.resources.kg_retriever.retrieve(
            sample, self.config.top_k, self.config.max_hops
        )
        return self.decide(
            sample, kg_rag_prompt(sample, triples), citable=triples, retrieved_triples=triples
        )
