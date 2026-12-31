from src.arms.base import ExperimentalArm
from src.prompts import llm_only_prompt
from src.schemas import ArmPrediction, SampleRecord


class LLMOnlyArm(ExperimentalArm):
    name = "llm_only"

    def predict(self, sample: SampleRecord) -> ArmPrediction:
        return self.decide(sample, llm_only_prompt(sample))
