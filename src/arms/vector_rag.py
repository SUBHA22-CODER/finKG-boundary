from src.arms.base import ExperimentalArm
from src.prompts import vector_rag_prompt
from src.schemas import ArmPrediction, SampleRecord


class VectorRAGArm(ExperimentalArm):
    name = "vector_rag"

    def predict(self, sample: SampleRecord) -> ArmPrediction:
        examples = self.resources.vector_index.search(sample, self.config.top_k)
        return self.decide(
            sample, vector_rag_prompt(sample, examples), retrieved_examples=examples
        )
