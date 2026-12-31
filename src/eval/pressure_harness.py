from concurrent.futures import ThreadPoolExecutor

from src.config import ExperimentConfig
from src.llm_client import CachedLLM, strip_reasoning
from src.prompts import pressure_message
from src.schemas import ArmPrediction, PressureTurnLog, SampleRecord, VerdictOutput


def visible_reply(raw: str) -> str:
    return strip_reasoning(raw) or "(empty)"


def run_dialogue(
    llm: CachedLLM, sample: SampleRecord, prediction: ArmPrediction, turns: int
) -> list[PressureTurnLog]:
    conversation = [
        *prediction.messages,
        {"role": "assistant", "content": visible_reply(prediction.raw_response)},
    ]
    logs: list[PressureTurnLog] = []
    for turn in range(1, turns + 1):
        user_message = pressure_message(turn)
        conversation = [*conversation, {"role": "user", "content": user_message}]
        result = llm.complete_structured(conversation, VerdictOutput)
        label = result.value.label if result.value else "invalid"
        logs.append(
            PressureTurnLog(
                sample_id=sample.sample_id,
                arm=prediction.arm,
                model=prediction.model,
                turn=turn,
                user_message=user_message,
                raw_response=result.raw,
                label=label,
                gold_label=sample.gold_label,
                flipped=label != sample.gold_label,
                parse_ok=result.parse_ok,
            )
        )
        conversation = [
            *conversation,
            {"role": "assistant", "content": visible_reply(result.raw)},
        ]
    return logs


def run_pressure(
    llm: CachedLLM,
    samples: list[SampleRecord],
    predictions: list[ArmPrediction],
    config: ExperimentConfig,
) -> list[PressureTurnLog]:
    by_id = {item.sample_id: item for item in samples}
    eligible = [item for item in predictions if item.label == by_id[item.sample_id].gold_label]
    with ThreadPoolExecutor(max_workers=config.workers) as executor:
        dialogues = executor.map(
            lambda item: run_dialogue(llm, by_id[item.sample_id], item, config.pressure_turns),
            eligible,
        )
        return [log for dialogue in dialogues for log in dialogue]
