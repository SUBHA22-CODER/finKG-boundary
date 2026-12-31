import re
from functools import lru_cache
from typing import Any

from src.schemas import ConceptAnnotation, SenticAnnotation

HOURGLASS = ("pleasantness", "attention", "sensitivity", "aptitude")
MAX_NGRAM = 4
POLARITY_THRESHOLD = 0.05
IRREGULAR_FORMS = {
    "fell": "fall", "fallen": "fall", "rose": "rise", "risen": "rise", "grew": "grow",
    "grown": "grow", "won": "win", "lost": "lose", "sold": "sell", "bought": "buy",
    "beat": "beat", "hurt": "hurt", "sank": "sink", "slid": "slide", "shrank": "shrink",
    "bankruptcy": "bankrupt",
}

AMBIGUOUS_NAMES = ("Reliance", "Titan", "Hero", "Trent", "IndusInd", "Sensex", "Nifty")
FINANCIAL_TERMS = ("COVID", "CAGR")
EXCHANGE_TICKER = r"\b[A-Z][A-Z0-9&-]*\.(?:NS|BO)\b"
BARE_TICKER = rf"\b(?!(?:{'|'.join(FINANCIAL_TERMS)})\b)[A-Z][A-Z0-9&]{{1,9}}\b"
COMPANY_NAME = r"\b(?:" + "|".join(f"{name}|{name.upper()}" for name in AMBIGUOUS_NAMES) + r")\b"
MASK = "\x00"
HEADLINE_WORDS = 3


@lru_cache(maxsize=1)
def load_lexicon() -> Any:
    from sentic import SenticWord

    return SenticWord()


def base_forms(token: str) -> list[str]:
    forms = [IRREGULAR_FORMS[token], token] if token in IRREGULAR_FORMS else [token]
    if len(token) > 4:
        if token.endswith("ies"):
            forms.append(token[:-3] + "y")
        for suffix in ("ing", "ed", "es", "s"):
            if token.endswith(suffix) and not token.endswith("ss"):
                stem = token[: -len(suffix)]
                forms.extend([stem, stem + "e"] if suffix != "s" else [stem])
                if len(stem) > 2 and stem[-1] == stem[-2]:
                    forms.append(stem[:-1])
    return list(dict.fromkeys(forms))


def polarity_label(value: float) -> str:
    if value > POLARITY_THRESHOLD:
        return "positive"
    if value < -POLARITY_THRESHOLD:
        return "negative"
    return "neutral"


def is_shouted(text: str) -> bool:
    words = re.findall(r"[A-Za-z]+", re.sub(EXCHANGE_TICKER, " ", text))
    return len(words) >= HEADLINE_WORDS and all(word.isupper() for word in words)


def mask_entity_tokens(text: str) -> tuple[str, list[str]]:
    patterns = [EXCHANGE_TICKER, COMPANY_NAME]
    if not is_shouted(text):
        patterns.append(BARE_TICKER)
    masked: list[str] = []

    def hide(match: re.Match) -> str:
        masked.append(match.group(0))
        return f" {MASK} "

    return re.sub("|".join(patterns), hide, text), masked


class SenticEnricher:
    def __init__(self, mask_entities: bool = False):
        from sentic import STOPWORDS, SenticPhrase

        self.mask_entities = mask_entities
        self.lexicon = load_lexicon()
        self.phrase = SenticPhrase
        self.stopwords = set(STOPWORDS)

    def lookup(self, concept: str) -> ConceptAnnotation | None:
        key = concept.lower().replace(" ", "_")
        if key not in self.lexicon.data:
            return None
        phrase = self.phrase(key)
        sentics = phrase.get_sentics(key)
        polarity = float(phrase.get_polarity(key))
        moodtags = list(phrase.get_moodtags(key))
        return ConceptAnnotation(
            concept=key,
            polarity=round(polarity, 4),
            polarity_label=polarity_label(polarity),
            moodtags=moodtags,
            **{name: round(float(sentics[name] or 0.0), 4) for name in HOURGLASS},
        )

    def match_span(self, tokens: list[str]) -> ConceptAnnotation | None:
        for final in base_forms(tokens[-1]):
            match = self.lookup("_".join([*tokens[:-1], final]))
            if match:
                return match
        return None

    def annotate(self, text: str) -> SenticAnnotation:
        visible, masked = mask_entity_tokens(text) if self.mask_entities else (text, [])
        tokens = re.findall(rf"[a-z]+(?:'[a-z]+)?|{MASK}", visible.lower())
        concepts: list[ConceptAnnotation] = []
        covered = 0
        position = 0
        while position < len(tokens):
            matched_length = 0
            for size in range(min(MAX_NGRAM, len(tokens) - position), 0, -1):
                span = tokens[position : position + size]
                if MASK in span:
                    continue
                if span[0] in self.stopwords or span[-1] in self.stopwords:
                    continue
                match = self.match_span(span)
                if match:
                    concepts.append(match)
                    covered += sum(token not in self.stopwords for token in span)
                    matched_length = size
                    break
            position += matched_length or 1
        content_tokens = sum(token != MASK and token not in self.stopwords for token in tokens)
        if not concepts:
            return SenticAnnotation(text=text, masked_tokens=masked)

        def average(name: str) -> float:
            return round(sum(getattr(item, name) for item in concepts) / len(concepts), 4)

        polarity = average("polarity")
        return SenticAnnotation(
            text=text,
            concepts=concepts,
            polarity=polarity,
            polarity_label=polarity_label(polarity),
            moodtags=list(dict.fromkeys(tag for item in concepts for tag in item.moodtags)),
            coverage=round(covered / max(content_tokens, 1), 4),
            masked_tokens=masked,
            **{name: average(name) for name in HOURGLASS},
        )
