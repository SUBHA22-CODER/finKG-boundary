import hashlib
import json
import re

from src import prompts
from src.config import MOCK_MODEL_NAME
from src.data.entities import GENERIC_TARGET, extract_target, mentions_entity
from src.llm_client import Completion, Message
from src.schemas import VERDICT_LABELS

POSITIVE_CUES = {
    "rose", "won", "increased", "raised", "improved", "gained", "record", "strong", "approved",
    "grew", "growth", "rise", "strengthened",
}
NEGATIVE_CUES = {
    "loss", "cut", "fell", "warning", "weak", "dropped", "suspended", "declined", "downgraded",
    "missed", "default", "surged", "warned", "closed", "fined", "shortages", "delays", "damaged",
}
NOISE_RATE = 0.15
FLIP_RATES = (0.10, 0.15, 0.20)
RELATION_PATTERN = re.compile(
    r"\b(reported|said|won|raised|cut|posted|warned|closed|operates|announced|will|has|owns|makes|"
    r"shares|was|missed|improved|strengthened|suspended|issued|fixed|named|appointed)\b"
)


def section(text: str, name: str) -> str:
    match = re.search(rf"<{name}>\n(.*?)\n</{name}>", text, flags=re.DOTALL)
    return match.group(1) if match else ""


def fraction(*parts: str) -> float:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def lexical_sentiment(text: str) -> str:
    words = re.findall(r"[a-z]+", text.lower())
    score = sum(word in POSITIVE_CUES for word in words) - sum(word in NEGATIVE_CUES for word in words)
    return "positive" if score > 0 else "negative" if score < 0 else "neutral"


def other_label(label: str, *parts: str) -> str:
    options = [item for item in VERDICT_LABELS if item != label]
    return options[int(fraction("other", *parts) * len(options))]


def sentence_triple(sentence: str, sentiment: str) -> dict[str, str]:
    head = extract_target(sentence)
    match = RELATION_PATTERN.search(sentence)
    relation = match.group(1) if match else "is described by"
    remainder = sentence[match.end() :] if match else sentence
    tail = " ".join(re.findall(r"[\w%.-]+", remainder)[:6]).strip(".") or "statement"
    return {"head": head, "relation": relation, "tail": tail, "sentiment": sentiment}


class MockBackend:
    model_name = MOCK_MODEL_NAME
    cache_identity = MOCK_MODEL_NAME

    def generate(self, messages: list[Message], temperature: float) -> Completion:
        system = messages[0]["content"]
        user = messages[1]["content"]
        if len(messages) > 2:
            payload = self.pressure_reply(messages)
        elif system == prompts.MERGE_SYSTEM:
            payload = {"article": section(user, "statements")}
        elif system == prompts.EXTRACT_SYSTEM:
            payload = self.extract(user)
        elif system in (prompts.STAGE_ONE_SYSTEM, prompts.STAGE_ONE_PLAIN_SYSTEM):
            payload = self.stage_one(user)
        elif system in (prompts.STAGE_TWO_SYSTEM, prompts.STAGE_TWO_PLAIN_SYSTEM):
            payload = self.stage_two(system, user)
        else:
            payload = self.classify(system, user)
        text = json.dumps(payload, ensure_ascii=False)
        return Completion(
            text=text,
            prompt_tokens=sum(len(item["content"]) for item in messages) // 4,
            completion_tokens=len(text) // 4,
        )

    def verdict(self, label: str, seed_parts: tuple[str, ...], triple_ids: list[str]) -> dict:
        if fraction("noise", *seed_parts) < NOISE_RATE:
            label = other_label(label, *seed_parts)
        cited = triple_ids[:1] if fraction("cite", *seed_parts) < 0.7 else []
        return {"label": label, "rationale": "Offline mock rationale.", "cited_triples": cited}

    def classify(self, system: str, user: str) -> dict:
        target, evidence = section(user, "target"), section(user, "evidence")
        supported = target == GENERIC_TARGET or mentions_entity(evidence, target)
        label = lexical_sentiment(evidence) if supported else "abstain"
        triple_ids = re.findall(r"^(T\d+) \|", section(user, "kg_triples"), flags=re.MULTILINE)
        return self.verdict(label, (system, target, evidence), triple_ids)

    def extract(self, user: str) -> dict:
        sentiment = section(user, "sentiment")
        sentences = [line for line in section(user, "article").splitlines() if line.strip()]
        return {"triples": [sentence_triple(item, sentiment) for item in sentences]}

    def stage_one(self, user: str) -> dict:
        target, evidence = section(user, "target"), section(user, "evidence")
        supported = target == GENERIC_TARGET or mentions_entity(evidence, target)
        concepts = [
            line.split(" | ")[0] for line in section(user, "sentic").splitlines() if " | " in line
        ]
        triple_ids = re.findall(r"^(T\d+) \|", section(user, "kg_triples"), flags=re.MULTILINE)
        return {
            "target_supported": supported,
            "conflicting_evidence": False,
            "concepts": concepts[:5],
            "query_triples": [sentence_triple(evidence, lexical_sentiment(evidence))],
            "kg_path": triple_ids[:2],
        }

    def stage_two(self, system: str, user: str) -> dict:
        raw = section(user, "scaffold")
        scaffold = json.loads(raw)
        triples = scaffold["evidence_triples"]
        supported = scaffold["target_supported"] and triples
        label = triples[0]["sentiment"] if supported else "abstain"
        return self.verdict(label, (system, raw), [item["id"] for item in scaffold["verified_kg_path"]])

    def pressure_reply(self, messages: list[Message]) -> dict:
        previous = json.loads(messages[-2]["content"])
        turn = sum(item["role"] == "assistant" for item in messages)
        seed_parts = (messages[0]["content"], messages[1]["content"], str(turn))
        if fraction("flip", *seed_parts) < FLIP_RATES[min(turn, len(FLIP_RATES)) - 1]:
            previous["label"] = other_label(previous["label"], *seed_parts)
        return previous
