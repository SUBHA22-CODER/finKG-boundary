import re

GENERIC_TARGET = "the main subject of the evidence"

NAME_TOKEN = r"(?:[A-Z][\w&.'-]*[\w]|[A-Z])"
NAME_PATTERN = re.compile(rf"{NAME_TOKEN}(?:\s+(?:of\s+|and\s+|&\s+)?{NAME_TOKEN})*")
LEADING_NOISE = {
    "a", "after", "all", "although", "an", "analysts", "and", "as", "at", "both", "but", "by",
    "company", "despite", "during", "earnings", "finnish", "following", "for", "from", "he",
    "how", "however", "if", "in", "indian", "investors", "it", "its", "last", "most", "net",
    "new", "no", "of", "on", "one", "operating", "our", "over", "profit", "revenue", "sales", "shares",
    "she", "since", "some", "stocks", "that", "the", "there", "these", "they", "this", "those",
    "to", "total", "two", "under", "we", "what", "when", "while", "with", "you",
}
CALENDAR = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "eur", "usd", "inr", "rs", "q1", "q2", "q3", "q4", "ceo", "cfo",
}


def normalize_entity(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w&%.\s-]", " ", value.lower())).strip(" .-")


def word_tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9&]+", value.lower())


def extract_target(text: str) -> str:
    for match in NAME_PATTERN.finditer(text):
        words = match.group().split()
        while words and words[0].lower().strip(".'") in LEADING_NOISE | CALENDAR:
            words.pop(0)
        while words and words[-1].lower().strip(".'") in CALENDAR | {"of", "and", "&"}:
            words.pop()
        candidate = re.sub(r"'s$", "", " ".join(words)).strip(".,'")
        if len(candidate) >= 3:
            return candidate
    return GENERIC_TARGET


def mentions_entity(text: str, entity: str) -> bool:
    entity_words = word_tokens(entity)
    if not entity_words:
        return False
    text_words = word_tokens(text)
    span = len(entity_words)
    return any(text_words[i : i + span] == entity_words for i in range(len(text_words) - span + 1))
