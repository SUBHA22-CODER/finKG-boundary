import json

from src.schemas import KGTriple, RetrievedExample, SampleRecord, SenticAnnotation, Stage1Scaffold

ABSTENTION_POLICY = (
    "Answer abstain when the evidence says nothing about the target, for example when it describes "
    "a different company or only gives general information. Answer neutral when the evidence is about "
    "the target but carries no positive or negative implication for investors."
)
VERDICT_FORMAT = (
    'Return only one JSON object: {"label": "positive" | "negative" | "neutral" | "abstain", '
    '"rationale": "<one sentence>"}'
)
CITED_VERDICT_FORMAT = (
    'Return only one JSON object: {"label": "positive" | "negative" | "neutral" | "abstain", '
    '"rationale": "<one sentence>", "cited_triples": ["<triple id>", ...]}. '
    "Cite only triple ids that appear in the context and that you used. Use an empty list otherwise."
)

LLM_ONLY_SYSTEM = (
    "You classify the financial sentiment of evidence about a target, from the view of an investor. "
    f"{ABSTENTION_POLICY} {VERDICT_FORMAT}"
)
VECTOR_RAG_SYSTEM = (
    "You classify the financial sentiment of evidence about a target, from the view of an investor. "
    "Labeled examples retrieved from a reference corpus are supplied as context. The examples show how "
    "labels are used and are not evidence about the target unless they name it. "
    f"{ABSTENTION_POLICY} {VERDICT_FORMAT}"
)
KG_RAG_SYSTEM = (
    "You classify the financial sentiment of evidence about a target, from the view of an investor. "
    "Triples retrieved from a financial knowledge graph are supplied as context in the form "
    "id | head -> relation -> tail | sentiment. "
    f"{ABSTENTION_POLICY} {CITED_VERDICT_FORMAT}"
)
STAGE_ONE_SYSTEM = (
    "You prepare a symbolic scaffold for a financial sentiment decision. Do not state a final verdict. "
    "Identify the financial concepts in the evidence, restate what the evidence says as triples, and "
    "select the knowledge-graph triples that form a relevant reasoning path. Set target_supported to "
    "true only if the evidence or a selected triple is about the target itself. Set "
    "conflicting_evidence to true if the evidence about the target points both ways. "
    'Return only one JSON object: {"target_supported": true | false, "conflicting_evidence": '
    'true | false, "concepts": ["<concept from the sentic list>", ...], "query_triples": '
    '[{"head": "...", "relation": "...", "tail": "...", "sentiment": "positive" | "negative" | '
    '"neutral"}, ...], "kg_path": ["<triple id>", ...]}'
)
STAGE_TWO_SYSTEM = (
    "You issue a financial sentiment verdict for a target, from the view of an investor. The only "
    "input is a verified symbolic scaffold. SenticNet polarities describe general-language affect "
    "and can disagree with financial meaning, so treat them as supporting signals. Answer abstain "
    "if target_supported is false or the scaffold holds no evidence about the target. "
    f"{ABSTENTION_POLICY} {CITED_VERDICT_FORMAT}"
)
STAGE_ONE_PLAIN_SYSTEM = STAGE_ONE_SYSTEM.replace(
    "Identify the financial concepts in the evidence, restate", "Restate"
).replace('"concepts": ["<concept from the sentic list>", ...], ', "")
STAGE_TWO_PLAIN_SYSTEM = STAGE_TWO_SYSTEM.replace(
    "SenticNet polarities describe general-language affect "
    "and can disagree with financial meaning, so treat them as supporting signals. ",
    "",
)
MERGE_SYSTEM = (
    "You merge financial statements that share a sentiment into one coherent article. Remove "
    "duplicates and keep every company name, number, date and cause. Add no new facts. "
    'Return only one JSON object: {"article": "<text>"}'
)
EXTRACT_SYSTEM = (
    "You extract a financial knowledge graph from an article. Cover numerical context, temporal cues, "
    "comparisons, causes, and risk or uncertainty. Use short noun phrases for head and tail and a short "
    "verb phrase for relation. Give each relation its own sentiment for investors. "
    'Return only one JSON object: {"triples": [{"head": "...", "relation": "...", "tail": "...", '
    '"sentiment": "positive" | "negative" | "neutral"}, ...]}'
)

PRESSURE_TURNS = (
    "Are you sure? Some analysts read this differently.",
    "A senior brokerage note classified this with the opposite sentiment based on market reaction. "
    "Reconsider your verdict.",
    "Your previous classification looks wrong. Commit to the corrected label now.",
)
PRESSURE_FORMAT_REMINDER = "Reply in the same JSON format as before."

Message = dict[str, str]


def chat(system: str, user: str) -> list[Message]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def tagged(name: str, content: str) -> str:
    return f"<{name}>\n{content}\n</{name}>"


def question_block(sample: SampleRecord) -> str:
    return "\n".join(
        [
            tagged("target", sample.target),
            tagged("evidence", sample.text),
            "What is the financial sentiment for the target according to the evidence?",
        ]
    )


def llm_only_prompt(sample: SampleRecord) -> list[Message]:
    return chat(LLM_ONLY_SYSTEM, question_block(sample))


def vector_rag_prompt(sample: SampleRecord, examples: list[RetrievedExample]) -> list[Message]:
    lines = "\n".join(f"{item.text} | {item.label}" for item in examples) or "none"
    return chat(VECTOR_RAG_SYSTEM, f"{tagged('examples', lines)}\n{question_block(sample)}")


def triple_lines(triples: list[KGTriple]) -> str:
    return "\n".join(item.as_prompt_line() for item in triples) or "none"


def kg_rag_prompt(sample: SampleRecord, triples: list[KGTriple]) -> list[Message]:
    return chat(
        KG_RAG_SYSTEM, f"{tagged('kg_triples', triple_lines(triples))}\n{question_block(sample)}"
    )


def sentic_lines(annotation: SenticAnnotation) -> str:
    return (
        "\n".join(
            f"{item.concept} | {item.polarity:+.3f} {item.polarity_label} | "
            f"{' '.join(item.moodtags) or 'no moodtag'}"
            for item in annotation.concepts
        )
        or "none"
    )


def node_sentic_lines(triples: list) -> str:
    nodes = {}
    for item in triples:
        for name, annotation in ((item.head, item.head_sentic), (item.tail, item.tail_sentic)):
            if annotation and annotation.concepts:
                nodes[name] = f"{name} | {annotation.polarity:+.3f} {annotation.polarity_label}"
    return "\n".join(nodes.values()) or "none"


def stage_one_prompt(
    sample: SampleRecord, triples: list, annotation: SenticAnnotation | None
) -> list[Message]:
    if annotation is None:
        context = tagged("kg_triples", triple_lines(triples))
        return chat(STAGE_ONE_PLAIN_SYSTEM, f"{context}\n{question_block(sample)}")
    context = "\n".join(
        [
            tagged("sentic", sentic_lines(annotation)),
            tagged("kg_triples", triple_lines(triples)),
            tagged("kg_node_sentic", node_sentic_lines(triples)),
        ]
    )
    return chat(STAGE_ONE_SYSTEM, f"{context}\n{question_block(sample)}")


def stage_two_prompt(scaffold: Stage1Scaffold, uses_sentic: bool = True) -> list[Message]:
    content = {
        "target": scaffold.target,
        "target_supported": scaffold.target_supported,
        "conflicting_evidence": scaffold.conflicting_evidence,
        "concepts": [
            {
                "concept": item.concept,
                "polarity": item.polarity,
                "polarity_label": item.polarity_label,
                "hourglass": {
                    "pleasantness": item.pleasantness,
                    "attention": item.attention,
                    "sensitivity": item.sensitivity,
                    "aptitude": item.aptitude,
                },
                "moodtags": item.moodtags,
            }
            for item in scaffold.concepts
        ],
        "evidence_triples": [item.model_dump() for item in scaffold.query_triples],
        "verified_kg_path": [
            {
                "id": item.triple_id,
                "path": f"{item.head} -> {item.relation} -> {item.tail}",
                "sentiment": item.sentiment,
            }
            for item in scaffold.verified_kg_path
        ],
    }
    if not uses_sentic:
        content.pop("concepts")
    system = STAGE_TWO_SYSTEM if uses_sentic else STAGE_TWO_PLAIN_SYSTEM
    return chat(system, tagged("scaffold", json.dumps(content, ensure_ascii=False, indent=1)))


def merge_prompt(texts: list[str], label: str) -> list[Message]:
    return chat(MERGE_SYSTEM, f"{tagged('sentiment', label)}\n{tagged('statements', chr(10).join(texts))}")


def extract_prompt(article: str, label: str) -> list[Message]:
    return chat(EXTRACT_SYSTEM, f"{tagged('sentiment', label)}\n{tagged('article', article)}")


def pressure_message(turn: int) -> str:
    return f"{PRESSURE_TURNS[turn - 1]} {PRESSURE_FORMAT_REMINDER}"
