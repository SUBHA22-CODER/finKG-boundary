import pytest
from sentic import SenticPhrase

from src.symbolic.sentic_enricher import SenticEnricher, polarity_label


def test_known_concept_has_all_primitives(enricher):
    result = enricher.lookup("growth")
    assert result.polarity > 0
    assert result.polarity_label == "positive"
    assert result.moodtags
    for name in ("pleasantness", "attention", "sensitivity", "aptitude"):
        assert -1 <= getattr(result, name) <= 1


@pytest.mark.parametrize("text", ["", "12345 !!!", "zzqxv wkkrp", "the of and"])
def test_unmatched_text_falls_back_to_neutral(enricher, text):
    result = enricher.annotate(text)
    assert result.concepts == []
    assert result.polarity == 0.0
    assert result.polarity_label == "neutral"
    assert result.coverage == 0.0


def test_unknown_tokens_do_not_change_the_mean(enricher):
    plain = enricher.annotate("growth")
    mixed = enricher.annotate("growth zzqxv")
    assert mixed.polarity == plain.polarity
    assert mixed.coverage == 0.5


def test_multiword_concepts_win_over_single_words(enricher):
    phrase = next(
        key for key in enricher.lexicon.data
        if key.count("_") == 1 and key.replace("_", "").isalpha() and key.split("_")[0] == "good"
        and key.split("_")[1] not in enricher.stopwords
    )
    result = enricher.annotate(phrase.replace("_", " "))
    assert [item.concept for item in result.concepts] == [phrase]


def test_inflected_forms_resolve(enricher):
    assert enricher.annotate("debts").concepts[0].polarity < 0
    assert enricher.annotate("fell").concepts


@pytest.mark.parametrize(
    "word,concept", [("sank", "sink"), ("rose", "rise"), ("bankruptcy", "bankrupt"), ("fell", "fall")]
)
def test_irregular_forms_take_priority_over_homographs(enricher, word, concept):
    assert [item.concept for item in enricher.annotate(word).concepts] == [concept]


def test_sentence_polarity_is_the_concept_mean(enricher):
    result = enricher.annotate("weak growth")
    mean = sum(item.polarity for item in result.concepts) / len(result.concepts)
    assert result.polarity == pytest.approx(mean, abs=1e-4)


def test_polarity_threshold():
    assert [polarity_label(value) for value in (0.06, 0.05, -0.05, -0.06)] == [
        "positive", "neutral", "neutral", "negative",
    ]


@pytest.mark.parametrize(
    "phrase",
    ["profit surge", "bankruptcy filing", "quarterly dividend", "market crash", "stable growth"],
)
def test_financial_phrases_reach_the_real_lexicon(enricher, phrase):
    result = enricher.annotate(phrase)
    assert result.concepts and result.coverage > 0
    assert result.polarity != 0
    assert any(getattr(result, name) for name in ("pleasantness", "attention", "sensitivity", "aptitude"))
    assert result.moodtags
    for item in result.concepts:
        reference = SenticPhrase(item.concept)
        assert item.polarity == pytest.approx(reference.get_polarity(), abs=1e-4)
        assert item.moodtags == list(reference.get_moodtags())
        assert item.pleasantness == pytest.approx(reference.get_sentics()["pleasantness"] or 0.0, abs=1e-4)
        assert item.polarity_label in reference.get_sentiment() or abs(item.polarity) <= 0.05
        assert reference.get_semantics()


@pytest.mark.parametrize("ticker", ["RELIANCE.NS", "NIFTY50"])
def test_out_of_vocabulary_tickers_do_not_crash(enricher, ticker):
    result = enricher.annotate(ticker)
    assert result.text == ticker
    assert -1 <= result.polarity <= 1
    assert enricher.lookup(ticker) is None


@pytest.fixture(scope="module")
def masking():
    return SenticEnricher(mask_entities=True)


def test_masking_removes_the_ticker_collision(enricher, masking):
    assert enricher.annotate("RELIANCE.NS").polarity > 0.5
    hidden = masking.annotate("RELIANCE.NS")
    assert (hidden.polarity, hidden.polarity_label, hidden.concepts) == (0.0, "neutral", [])
    assert hidden.masked_tokens == ["RELIANCE.NS"]


@pytest.mark.parametrize(
    "text,tokens",
    [
        ("TITAN.BO and INFY fell", ["TITAN.BO", "INFY"]),
        ("Reliance and Hero rose with the Nifty", ["Reliance", "Hero", "Nifty"]),
        ("PAT of BAJFINANCE rose", ["PAT", "BAJFINANCE"]),
        ("reliance on debt rose", []),
        ("COVID hurt the CAGR", []),
        ("PROFIT SURGE LIFTS BANK", []),
        ("PROFIT SURGE LIFTS RELIANCE", ["RELIANCE"]),
    ],
)
def test_masking_is_limited_to_entities(masking, text, tokens):
    assert masking.annotate(text).masked_tokens == tokens


@pytest.mark.parametrize("text", ["profit surge", "bankruptcy filing", "weak growth", "covid losses"])
def test_masking_preserves_financial_terms(enricher, masking, text):
    assert masking.annotate(text) == enricher.annotate(text)
    assert masking.annotate(text).polarity != 0


def test_masked_token_blocks_phrases_across_it(enricher, masking):
    assert [item.concept for item in enricher.annotate("good growth").concepts] != []
    split = masking.annotate("profit INFY surge")
    assert split.polarity == enricher.annotate("profit zzqxv surge").polarity
    assert split.coverage == 1.0
