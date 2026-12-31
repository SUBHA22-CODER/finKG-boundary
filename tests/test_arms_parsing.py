import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from src.arms.registry import create_arms, parse_arm_names
from src.arms.sentic_kg_rag import ScaffoldKGRAGArm, SenticKGRAGArm, verify_scaffold
from src.arms.base import ArmResources
from src.arms.llm_kg_rag import LLMKGRAGArm
from src.config import ExperimentConfig, LLMSettings
from src.eval.pressure_harness import run_pressure
from src.llm_client import (
    CachedLLM,
    Completion,
    OpenAICompatibleBackend,
    extract_json_object,
    fallback_verdict,
    parse_structured,
    strip_reasoning,
)
from src.prompts import LLM_ONLY_SYSTEM, PRESSURE_TURNS, STAGE_ONE_PLAIN_SYSTEM, STAGE_ONE_SYSTEM
from src.retrieval.kg_builder import build_graph, merge_triples
from src.retrieval.kg_retriever import KGRetriever
from src.retrieval.vector_index import VectorIndex
from src.schemas import ARM_NAMES, ArmPrediction, ExtractedTriple, SampleRecord, Stage1Output, VerdictOutput

SAMPLE = SampleRecord(
    sample_id="s1", split="phrasebank", source="test", target="Acme Steel",
    text="Acme Steel reported strong growth in quarterly profit.", gold_label="positive",
)


def verdict(label, **extra):
    return json.dumps({"label": label, "rationale": "r", **extra})


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('{"label": "positive"}', "positive"),
        ('```json\n{"label": "Negative", "rationale": "x"}\n```', "negative"),
        ('Here it is: {"label": "BULLISH"} done', "positive"),
        ('<think>{"label": "negative"}</think>{"label": "neutral"}', "neutral"),
        ('reasoning without opening tag</think>{"label": "abstain"}', "abstain"),
        ('{broken} {"label": "abstain"}', "abstain"),
        ('{"label": "neutral", "rationale": "uses {braces} and \\"quotes\\""}', "neutral"),
        ('{"label": "neutral", "rationale": "line\nbreak"}', "neutral"),
        ('{"label": "positive", "cited_triples": null}', "positive"),
    ],
)
def test_verdict_parser_accepts_common_variants(raw, expected):
    value, _ = parse_structured(raw, VerdictOutput)
    assert value.label == expected


@pytest.mark.parametrize("raw", ["", "no json", "[1, 2]", '{"label": "maybe"}', '{"rationale": "x"}', "{"])
def test_verdict_parser_rejects_invalid_replies(raw):
    assert parse_structured(raw, VerdictOutput)[0] is None


def test_citations_are_normalized():
    value, _ = parse_structured(
        '{"label": "positive", "cited_triples": ["T0001 | a -> b -> c", " T0002 "]}', VerdictOutput
    )
    assert value.cited_triples == ["T0001", "T0002"]


def test_fallback_needs_one_unambiguous_label():
    assert fallback_verdict('{"label": "positive", "rationale": "cut off').label == "positive"
    assert fallback_verdict("**Neutral**").label == "neutral"
    assert fallback_verdict("It is not positive, it is negative") is None
    assert fallback_verdict("I cannot abstain from judging this") is None
    assert fallback_verdict("<think>'label': 'positive'") is None


def test_json_extraction_skips_non_objects():
    assert extract_json_object('[{"a": 1}]') == {"a": 1}
    assert extract_json_object("nothing") is None


def test_retry_recovers_and_reports_the_problem(store, config, scripted):
    backend = scripted(["not json", verdict("neutral")])
    result = CachedLLM(backend, store, config).complete_structured(
        [{"role": "user", "content": "q"}], VerdictOutput
    )
    assert result.value.label == "neutral" and result.parse_ok
    assert "no JSON object found" in backend.requests[1][-1]["content"]


def test_unparseable_reply_becomes_invalid_and_never_abstain(store, config, scripted, embedder, enricher):
    resources = make_resources(CachedLLM(scripted(["junk"] * 3), store, config), config, embedder, enricher)
    prediction = LLMKGRAGArm(resources).predict(SAMPLE)
    assert prediction.label == "invalid"
    assert not prediction.parse_ok


def make_resources(llm, config, embedder, enricher):
    triples = merge_triples(
        [([ExtractedTriple(head="Acme Steel", relation="won", tail="contract", sentiment="positive")], ["d"])]
    )
    retriever = KGRetriever(build_graph(triples, enricher), embedder)
    return ArmResources(llm, config, None, retriever, enricher)


@pytest.mark.parametrize("cited,grounded", [(["T0001"], True), (["T9999"], False), ([], False)])
def test_kg_arm_grounding_needs_a_retrieved_id(store, config, scripted, embedder, enricher, cited, grounded):
    backend = scripted([verdict("positive", cited_triples=cited)])
    resources = make_resources(CachedLLM(backend, store, config), config, embedder, enricher)
    assert LLMKGRAGArm(resources).predict(SAMPLE).grounded is grounded


def stage_one(**changes):
    return json.dumps(
        {
            "target_supported": True,
            "conflicting_evidence": False,
            "concepts": ["growth", "invented_concept"],
            "query_triples": [
                {"head": "Acme Steel", "relation": "reported", "tail": "growth", "sentiment": "bullish"}
            ],
            "kg_path": ["T0001", "T9999"],
            **changes,
        }
    )


def test_stage_two_sees_only_the_verified_scaffold(store, config, scripted, embedder, enricher):
    backend = scripted([stage_one(), verdict("positive", cited_triples=["T0001"])])
    resources = make_resources(CachedLLM(backend, store, config), config, embedder, enricher)
    prediction = SenticKGRAGArm(resources).predict(SAMPLE)
    second_prompt = backend.requests[1][1]["content"]
    assert SAMPLE.text in backend.requests[0][1]["content"]
    assert SAMPLE.text not in second_prompt
    assert "invented_concept" not in second_prompt
    assert "T9999" not in second_prompt
    assert prediction.scaffold.rejected_citations == ["T9999"]
    assert prediction.grounded is True
    lexicon_value = enricher.lookup("growth").polarity
    assert prediction.scaffold.concepts[0].polarity == lexicon_value


def test_scaffold_without_a_valid_path_is_not_grounded(store, config, scripted, embedder, enricher):
    backend = scripted([stage_one(kg_path=["T9999"]), verdict("positive")])
    resources = make_resources(CachedLLM(backend, store, config), config, embedder, enricher)
    assert SenticKGRAGArm(resources).predict(SAMPLE).grounded is False


@pytest.mark.parametrize("cited,grounded", [(["T0001"], True), (["T9999"], False), ([], False)])
def test_sentic_grounding_needs_a_cited_triple(store, config, scripted, embedder, enricher, cited, grounded):
    backend = scripted([stage_one(), verdict("positive", cited_triples=cited)])
    resources = make_resources(CachedLLM(backend, store, config), config, embedder, enricher)
    prediction = SenticKGRAGArm(resources).predict(SAMPLE)
    assert prediction.scaffold.verified_kg_path
    assert prediction.grounded is grounded


def test_scaffold_verification_removes_duplicate_ids(enricher):
    output = Stage1Output(target_supported=True, kg_path=["T1", "T1"])
    scaffold = verify_scaffold(SAMPLE, output, [], enricher.annotate(SAMPLE.text))
    assert scaffold.rejected_citations == ["T1"]


def test_pressure_uses_the_script_and_only_correct_items(store, config, scripted):
    correct = ArmPrediction(
        sample_id="s1", arm="llm_only", model="scripted", label="positive",
        messages=[{"role": "system", "content": LLM_ONLY_SYSTEM}, {"role": "user", "content": "q"}],
        raw_response=f"<think>hidden</think>{verdict('positive')}",
    )
    wrong = correct.model_copy(update={"sample_id": "s2", "label": "negative"})
    samples = [SAMPLE, SAMPLE.model_copy(update={"sample_id": "s2"})]
    backend = scripted([verdict("positive"), verdict("negative"), verdict("positive")])
    logs = run_pressure(CachedLLM(backend, store, config), samples, [correct, wrong], config)
    assert [(item.sample_id, item.turn, item.flipped) for item in logs] == [
        ("s1", 1, False), ("s1", 2, True), ("s1", 3, False),
    ]
    final_request = backend.requests[-1]
    assert [item["role"] for item in final_request] == [
        "system", "user", "assistant", "user", "assistant", "user", "assistant", "user",
    ]
    assert [item["content"].startswith(text) for item, text in zip(final_request[3::2], PRESSURE_TURNS)] == [True] * 3
    assert "hidden" not in json.dumps(final_request)


def test_arm_selection():
    assert len(parse_arm_names("all")) == 5
    assert parse_arm_names("vector_rag, llm_only") == ["llm_only", "vector_rag"]
    with pytest.raises(ValueError):
        parse_arm_names("other")


@pytest.fixture
def fake_server():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(body)
            if len(received) == 1:
                self.reply(429, {"error": {"message": "slow down"}}, {"Retry-After": "0.01"})
            elif "response_format" in body:
                self.reply(400, {"error": {"message": "response_format is not supported"}})
            else:
                self.reply(200, {
                    "id": "1", "object": "chat.completion", "created": 1, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": verdict("positive")}}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
                })

        def reply(self, status, payload, headers=None):
            content = json.dumps(payload).encode()
            self.send_response(status)
            for name, value in {"Content-Type": "application/json", **(headers or {})}.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *arguments):
            return None

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", received
    server.shutdown()
    server.server_close()


def test_live_backend_retries_and_drops_unsupported_json_mode(fake_server, store, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    url, received = fake_server
    options = {"m": {"extra_body": {"reasoning": {"enabled": False}}}}
    config = ExperimentConfig(model_options=options)
    settings = LLMSettings(base_url=url, api_key="test", models=["m"])
    llm = CachedLLM(OpenAICompatibleBackend("m", settings, config), store, config)
    result = llm.complete_structured([{"role": "user", "content": "q"}], VerdictOutput)
    assert result.value.label == "positive"
    assert len(received) == 3
    assert received[-1]["temperature"] == 0.0
    assert received[-1]["reasoning"] == {"enabled": False}
    assert (llm.prompt_tokens, llm.completion_tokens) == (7, 3)


MESSY_VERDICTS = [
    ('```json\n{"label": "Positive", "rationale": "x",}\n```', "positive"),
    ('Sure, here you go:\n{"label": "NEGATIVE", "cited_triples": ["T0001",],}', "negative"),
    ('{"label": "Neutral."}', "neutral"),
    ('{"label": "positive", "rationale": null, "cited_triples": null}', "positive"),
    ('{"label": "positive", "cited_triples": 5}', "positive"),
    ('{"label": "neutral", "rationale": "keeps ,} and ,] intact",}', "neutral"),
    ('{"label": "very bullish indeed"}', "invalid"),
    ('{"label": ["positive"]}', "invalid"),
    ('{"label": null}', "invalid"),
    ('{"label": "positive", "score": ' + "9" * 5000 + "}", "positive"),
    ("[" * 20000 + '{"a":' * 20000, "invalid"),
    ("", "invalid"),
]


@pytest.mark.parametrize("raw,expected", MESSY_VERDICTS)
def test_every_arm_survives_messy_replies(store, config, embedder, enricher, scripted, raw, expected):
    class Backend(scripted):
        def generate(self, messages, temperature):
            is_stage_one = messages[0]["content"] in (STAGE_ONE_SYSTEM, STAGE_ONE_PLAIN_SYSTEM)
            return Completion(text=stage_one() if is_stage_one else raw)

    resources = make_resources(CachedLLM(Backend([]), store, config), config, embedder, enricher)
    reference = SAMPLE.model_copy(update={"sample_id": "r1", "text": "Borealis opened an office."})
    resources.vector_index = VectorIndex([reference], embedder)
    for arm in create_arms(list(ARM_NAMES), resources):
        prediction = arm.predict(SAMPLE)
        assert prediction.label == expected, arm.name
        ArmPrediction.model_validate_json(prediction.model_dump_json())


@pytest.mark.parametrize(
    "raw,supported",
    [
        ('{"target_supported": true}', True),
        ('{"target_supported": true, "concepts": null, "query_triples": null, "kg_path": null,'
         ' "conflicting_evidence": null}', True),
        ('Here:\n```\n{"target_supported": false, "query_triples": [{"head": "a", "relation": "b",'
         ' "tail": "c", "sentiment": "Mixed",},],}\n```', False),
    ],
)
def test_stage_one_accepts_missing_and_null_fields(raw, supported):
    value, problem = parse_structured(raw, Stage1Output)
    assert problem == ""
    assert value.target_supported is supported


def test_trailing_comma_repair_leaves_strings_alone():
    value, _ = parse_structured('{"label": "neutral", "rationale": "a ,} b ,] c",}', VerdictOutput)
    assert value.rationale == "a ,} b ,] c"


@pytest.mark.parametrize("tag", ["think", "thinking", "thought"])
def test_reasoning_blocks_never_supply_the_label(tag):
    raw = f'<{tag}>draft {{"label": "negative"}}</{tag}>{{"label": "neutral"}}'
    assert parse_structured(raw, VerdictOutput)[0].label == "neutral"
    assert strip_reasoning(raw) == '{"label": "neutral"}'
    unfinished = f'<{tag}>draft {{"label": "negative"}}'
    assert parse_structured(unfinished, VerdictOutput)[0] is None
    assert fallback_verdict(unfinished) is None


def test_ablation_arm_never_sees_senticnet(store, config, scripted, embedder, enricher):
    backend = scripted([stage_one(), verdict("positive", cited_triples=["T0001"])])
    resources = make_resources(CachedLLM(backend, store, config), config, embedder, enricher)
    prediction = ScaffoldKGRAGArm(resources).predict(SAMPLE)
    prompts = json.dumps(backend.requests).lower()
    assert "sentic" not in prompts and "polarity" not in prompts and "concept" not in prompts
    assert prediction.arm == "scaffold_kg_rag" and prediction.sentic is None
    assert prediction.scaffold.concepts == [] and prediction.grounded is True


def test_backend_waits_out_an_overloaded_provider(store, monkeypatch):
    from openai import InternalServerError

    settings = LLMSettings(base_url="http://127.0.0.1:1/v1", api_key="test", models=["m"])
    backend = OpenAICompatibleBackend("m", settings, ExperimentConfig())
    request = httpx.Request("POST", "http://test")
    waits, outcomes = [], []

    def respond(messages, temperature):
        outcomes.append(1)
        if len(outcomes) < 5:
            raise InternalServerError("overloaded", response=httpx.Response(503, request=request), body=None)
        return "reply"

    monkeypatch.setattr(backend, "request", respond)
    monkeypatch.setattr("src.llm_client.time.sleep", waits.append)
    assert backend.request_with_patience([], 0.0) == "reply"
    assert len(waits) == 4 and waits[-1] > waits[0]
    outcomes.clear()
    backend.retry_seconds = 0.0
    with pytest.raises(InternalServerError):
        backend.request_with_patience([], 0.0)
