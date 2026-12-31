import pytest

from src.config import ExperimentConfig
from src.data.loader import build_dataset
from src.data.store import ExperimentStore
from src.llm_client import Completion
from src.retrieval.embeddings import HashingEmbedder
from src.symbolic.sentic_enricher import SenticEnricher


class ScriptedBackend:
    def __init__(self, replies, model_name="scripted"):
        self.replies = list(replies)
        self.model_name = model_name
        self.cache_identity = model_name
        self.requests = []

    def generate(self, messages, temperature):
        self.requests.append(messages)
        return Completion(text=self.replies.pop(0))


@pytest.fixture
def config():
    return ExperimentConfig(workers=1, bootstrap_samples=50)


@pytest.fixture
def store():
    with ExperimentStore() as instance:
        yield instance


@pytest.fixture(scope="session")
def bundle():
    return build_dataset(ExperimentConfig(), "fixture", 30)


@pytest.fixture(scope="session")
def embedder():
    return HashingEmbedder()


@pytest.fixture(scope="session")
def enricher():
    return SenticEnricher()


@pytest.fixture
def scripted():
    return ScriptedBackend
