from src.arms.base import ExperimentalArm
from src.prompts import stage_one_prompt, stage_two_prompt
from src.schemas import (
    FOCUS_ARM,
    MASKED_ARM,
    ArmPrediction,
    KGTriple,
    RetrievedTriple,
    SampleRecord,
    SenticAnnotation,
    Stage1Output,
    Stage1Scaffold,
)


def verify_scaffold(
    sample: SampleRecord,
    output: Stage1Output,
    triples: list[RetrievedTriple],
    annotation: SenticAnnotation | None,
) -> Stage1Scaffold:
    available_triples = {item.triple_id: item for item in triples}
    available_concepts = (
        {item.concept: item for item in annotation.concepts} if annotation else {}
    )
    requested_path = list(dict.fromkeys(output.kg_path))
    requested_concepts = dict.fromkeys(
        name.strip().lower().replace(" ", "_") for name in output.concepts
    )
    return Stage1Scaffold(
        target=sample.target,
        target_supported=output.target_supported,
        conflicting_evidence=output.conflicting_evidence,
        concepts=[
            available_concepts[name] for name in requested_concepts if name in available_concepts
        ],
        query_triples=output.query_triples,
        verified_kg_path=[
            KGTriple.model_validate(
                available_triples[key].model_dump(include=set(KGTriple.model_fields))
            )
            for key in requested_path
            if key in available_triples
        ],
        rejected_citations=[key for key in requested_path if key not in available_triples],
    )


class SenticKGRAGArm(ExperimentalArm):
    name = FOCUS_ARM
    uses_sentic = True

    def predict(self, sample: SampleRecord) -> ArmPrediction:
        triples = self.resources.kg_retriever.retrieve(
            sample, self.config.top_k, self.config.max_hops
        )
        annotation = self.resources.enricher.annotate(sample.text) if self.uses_sentic else None
        first_messages = stage_one_prompt(sample, triples, annotation)
        first = self.llm.complete_structured(first_messages, Stage1Output)
        if first.value is None:
            return ArmPrediction(
                sample_id=sample.sample_id,
                arm=self.name,
                model=self.llm.model_name,
                label="invalid",
                parse_ok=False,
                grounded=False,
                retrieved_triples=triples,
                sentic=annotation,
                messages=first_messages,
                raw_response=first.raw,
            )
        scaffold = verify_scaffold(sample, first.value, triples, annotation)
        prediction = self.decide(
            sample,
            stage_two_prompt(scaffold, self.uses_sentic),
            citable=scaffold.verified_kg_path,
            retrieved_triples=triples,
            sentic=annotation,
            scaffold=scaffold,
        )
        prediction.parse_ok = prediction.parse_ok and first.parse_ok
        return prediction


class MaskedSenticKGRAGArm(SenticKGRAGArm):
    name = MASKED_ARM


class ScaffoldKGRAGArm(SenticKGRAGArm):
    name = "scaffold_kg_rag"
    uses_sentic = False
