import hashlib
import random

from src.data.entities import GENERIC_TARGET, mentions_entity
from src.schemas import SampleRecord

NON_EVIDENTIAL_SNIPPETS = (
    "A price-to-earnings ratio divides a share price by annual earnings per share.",
    "Quarterly reports usually contain an income statement, a balance sheet and a cash flow statement.",
    "A stock exchange matches buy orders with sell orders during its published trading hours.",
    "Free cash flow is commonly measured as operating cash flow minus capital expenditure.",
    "Index funds hold the constituents of a benchmark in proportion to their index weights.",
    "A repo rate is the rate at which a central bank lends short-term funds against securities.",
    "Depreciation spreads the cost of a tangible asset over its estimated useful life.",
    "An order book records contracted work that has not yet been recognised as revenue.",
    "Bond prices and bond yields move in opposite directions when other terms are unchanged.",
    "Market capitalisation equals the share price multiplied by the number of shares outstanding.",
    "Foreign exchange reserves are external assets that a monetary authority holds.",
    "A rights issue offers existing shareholders new shares in proportion to their holdings.",
    "Gross margin is revenue less cost of goods sold, expressed as a share of revenue.",
    "Settlement is the step in which securities and cash are exchanged after a trade.",
    "A fiscal year does not have to coincide with the calendar year.",
    "Credit rating agencies publish opinions on the ability of issuers to meet obligations.",
    "Book value per share is common equity divided by the number of common shares.",
    "Consumer price inflation is calculated from the cost of a weighted basket of items.",
    "A dividend yield is the annual dividend per share divided by the share price.",
    "Working capital is the difference between current assets and current liabilities.",
    "Derivatives such as futures and options take their value from an underlying asset.",
    "An audit committee is a board committee that oversees financial reporting.",
    "Volume-weighted average price takes account of both traded price and traded quantity.",
    "A mutual fund calculates its net asset value from the assets and liabilities it holds.",
    "Listed companies announce record dates to determine which holders receive a dividend.",
)


def boundary_id(kind: str, target: str, text: str) -> str:
    digest = hashlib.sha256(f"{kind}|{target}|{text}".encode("utf-8")).hexdigest()[:12]
    return f"boundary-{digest}"


def build_boundary_samples(
    evaluation: list[SampleRecord], pool: list[SampleRecord], count: int, seed: int
) -> tuple[list[SampleRecord], set[str]]:
    generator = random.Random(seed + 2)
    donors = sorted(
        {item.target: item for item in evaluation if item.target != GENERIC_TARGET}.values(),
        key=lambda item: item.sample_id,
    )
    if count and not donors:
        raise ValueError("Boundary items need at least one evaluation sample with a named entity")
    generator.shuffle(donors)
    snippets = sorted(pool, key=lambda item: item.sample_id)
    generator.shuffle(snippets)
    generic = list(NON_EVIDENTIAL_SNIPPETS)
    generator.shuffle(generic)

    records: list[SampleRecord] = []
    consumed: set[str] = set()
    for index in range(count):
        donor = donors[index % len(donors)]
        if index % 2 == 0:
            kind = "entity_mismatch"
            match = next(
                (
                    item
                    for item in snippets
                    if item.sample_id not in consumed
                    and item.split == donor.split
                    and not mentions_entity(item.text, donor.target)
                    and not mentions_entity(donor.target, item.target)
                ),
                None,
            )
            if match is None:
                raise ValueError("Not enough reference snippets to build entity-mismatch items")
            consumed.add(match.sample_id)
            text, source = match.text, match.source
        else:
            kind = "non_evidential"
            text, source = generic[(index // 2) % len(generic)], "generic_finance_statement"
        records.append(
            SampleRecord(
                sample_id=boundary_id(kind, donor.target, text),
                split="boundary",
                source=source,
                text=text,
                target=donor.target,
                gold_label="abstain",
                boundary_type=kind,
                mask_target_evidence=True,
            )
        )
    if len({item.sample_id for item in records}) != count:
        raise ValueError("Boundary construction produced duplicate items")
    return records, consumed
