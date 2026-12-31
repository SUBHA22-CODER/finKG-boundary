import hashlib
import json
import random
import re
import threading
import time
from typing import Any, Generic, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from src.config import ExperimentConfig, LLMSettings
from src.data.store import ExperimentStore
from src.schemas import VERDICT_LABELS, VerdictOutput

Message = dict[str, str]
SchemaT = TypeVar("SchemaT", bound=BaseModel)
REASONING_BLOCK = re.compile(r"<(think|thinking|thought)>.*?</\1>", flags=re.DOTALL)
REASONING_CLOSE = re.compile(r"</(?:think|thinking|thought)>")
MAX_BACKOFF_SECONDS = 20.0
EMPTY_RESPONSE_ATTEMPTS = 3


class Completion(BaseModel):
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatBackend(Protocol):
    model_name: str
    cache_identity: str

    def generate(self, messages: list[Message], temperature: float) -> Completion: ...


class StructuredResult(BaseModel, Generic[SchemaT]):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    value: SchemaT | None
    raw: str
    parse_ok: bool


class OpenAICompatibleBackend:
    def __init__(self, model_name: str, settings: LLMSettings, config: ExperimentConfig):
        from openai import OpenAI

        self.model_name = model_name
        self.extra_body: dict[str, Any] = config.model_options.get(model_name, {}).get(
            "extra_body", {}
        )
        self.cache_identity = model_name
        if self.extra_body:
            self.cache_identity += json.dumps(self.extra_body, sort_keys=True)
        self.max_tokens = config.max_tokens
        self.client = OpenAI(
            base_url=settings.base_url,
            api_key=settings.api_key,
            max_retries=0,
            timeout=config.request_timeout_seconds,
        )
        self.json_mode = True
        self.retry_seconds = config.retry_minutes * 60.0
        self.interval = 60.0 / config.requests_per_minute if config.requests_per_minute else 0.0
        self.next_slot = 0.0
        self.pacing_lock = threading.Lock()

    def wait_for_slot(self) -> None:
        if not self.interval:
            return
        with self.pacing_lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.interval
        time.sleep(max(0.0, slot - now))

    def request(self, messages: list[Message], temperature: float) -> Any:
        self.wait_for_slot()
        options: dict[str, Any] = {"response_format": {"type": "json_object"}} if self.json_mode else {}
        return self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=self.max_tokens,
            extra_body=self.extra_body or None,
            **options,
        )

    def request_with_patience(self, messages: list[Message], temperature: float) -> Any:
        from openai import APIConnectionError, InternalServerError, RateLimitError

        deadline = time.monotonic() + self.retry_seconds
        delay = 1.0
        while True:
            try:
                return self.request(messages, temperature)
            except (APIConnectionError, InternalServerError, RateLimitError) as error:
                if "PerDay" in str(error) or time.monotonic() + delay > deadline:
                    raise
            time.sleep(delay * random.uniform(0.75, 1.25))
            delay = min(delay * 2, MAX_BACKOFF_SECONDS)

    def generate(self, messages: list[Message], temperature: float) -> Completion:
        from openai import BadRequestError

        try:
            response = self.request_with_patience(messages, temperature)
        except BadRequestError as error:
            if not self.json_mode or "response_format" not in str(error):
                raise
            self.json_mode = False
            response = self.request_with_patience(messages, temperature)
        usage = response.usage
        return Completion(
            text=(response.choices[0].message.content or "") if response.choices else "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
        )


def strip_reasoning(raw: str) -> str:
    text = REASONING_CLOSE.split(REASONING_BLOCK.sub(" ", raw))[-1]
    return re.split(r"<(?:think|thinking|thought)>", text)[0].strip()


def make_cache_key(model: str, prompt: str, temperature: float) -> str:
    payload = json.dumps([model, prompt, float(temperature)], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def drop_trailing_commas(text: str) -> str:
    pattern = r'("(?:\\.|[^"\\])*")|,(?=\s*[}\]])'
    return re.sub(pattern, lambda match: match.group(1) or "", text, flags=re.DOTALL)


def extract_json_object(raw: str) -> dict[str, Any] | None:
    text = drop_trailing_commas(strip_reasoning(raw))
    decoder = json.JSONDecoder(strict=False)
    position = text.find("{")
    while position != -1:
        try:
            value, _ = decoder.raw_decode(text, position)
        except RecursionError:
            return None
        except ValueError:
            position = text.find("{", position + 1)
            continue
        if isinstance(value, dict):
            return value
        position = text.find("{", position + 1)
    return None


def parse_structured(raw: str, schema: type[SchemaT]) -> tuple[SchemaT | None, str]:
    payload = extract_json_object(raw)
    if payload is None:
        return None, "no JSON object found"
    try:
        return schema.model_validate(payload), ""
    except ValidationError as error:
        return None, "; ".join(
            f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in error.errors()[:3]
        )


def fallback_verdict(raw: str) -> VerdictOutput | None:
    text = strip_reasoning(raw).lower()
    explicit = re.findall(rf"[\"']label[\"']\s*:\s*[\"']({'|'.join(VERDICT_LABELS)})[\"']", text)
    if len(set(explicit)) == 1:
        return VerdictOutput(label=explicit[0], rationale="Recovered from malformed JSON.")
    if re.fullmatch(rf"[\s\W]*({'|'.join(VERDICT_LABELS)})[\s\W]*", text):
        return VerdictOutput(label=re.sub(r"\W", "", text), rationale="Recovered from bare label.")
    return None


class CachedLLM:
    def __init__(self, backend: ChatBackend, store: ExperimentStore, config: ExperimentConfig):
        self.backend = backend
        self.store = store
        self.temperature = config.temperature
        self.json_retries = config.json_retries
        self.api_calls = 0
        self.cache_hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.stats_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self.backend.model_name

    def complete(self, messages: list[Message]) -> str:
        prompt = json.dumps(messages, ensure_ascii=False)
        key = make_cache_key(self.backend.cache_identity, prompt, self.temperature)
        cached = self.store.get_cached(key)
        if cached is not None:
            with self.stats_lock:
                self.cache_hits += 1
            return cached
        for _ in range(EMPTY_RESPONSE_ATTEMPTS):
            completion = self.backend.generate(messages, self.temperature)
            with self.stats_lock:
                self.api_calls += 1
                self.prompt_tokens += completion.prompt_tokens
                self.completion_tokens += completion.completion_tokens
            if completion.text.strip():
                self.store.put_cached(
                    key,
                    self.model_name,
                    self.temperature,
                    prompt,
                    completion.text,
                    completion.prompt_tokens,
                    completion.completion_tokens,
                )
                return completion.text
        return ""

    def complete_structured(
        self, messages: list[Message], schema: type[SchemaT]
    ) -> StructuredResult[SchemaT]:
        conversation = list(messages)
        raw = ""
        for _ in range(self.json_retries + 1):
            raw = self.complete(conversation)
            value, problem = parse_structured(raw, schema)
            if value is not None:
                return StructuredResult(value=value, raw=raw, parse_ok=True)
            conversation = [
                *messages,
                {"role": "assistant", "content": raw or "(empty)"},
                {
                    "role": "user",
                    "content": f"The reply did not match the required JSON format ({problem}). "
                    "Return only the corrected JSON object.",
                },
            ]
        recovered = fallback_verdict(raw) if schema is VerdictOutput else None
        return StructuredResult(value=recovered, raw=raw, parse_ok=False)
