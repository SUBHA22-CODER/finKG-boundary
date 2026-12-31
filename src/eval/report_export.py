import shutil
from pathlib import Path

from src.eval.charts import ARM_TITLES
from src.eval.comparisons import PairedComparison
from src.eval.metrics import STAT_METRICS
from src.schemas import EvaluationSummary

README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"
TEST_TITLES = ("turn0_accuracy", "turn3_survival")


def format_value(value: float | None) -> str:
    return "--" if value is None else f"{value:.3f}"


def format_signed(value: float | None) -> str:
    return "--" if value is None else f"{value:+.3f}"


def negate(value: float | None) -> float | None:
    return None if value is None else 0.0 - value


def escape_latex(value: str) -> str:
    return "".join(f"\\{char}" if char in "_&%#$" else char for char in value)


def format_interval(row: dict, name: str) -> str:
    half = row[f"{name}_half_width"]
    return format_value(row[name]) + ("" if half is None else f" ± {half:.3f}")


def format_p(value: float | None) -> str:
    if value is None:
        return "--"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def write_report_inputs(
    statistics: list[dict], summaries: list[EvaluationSummary], figures: list[Path], directory: Path
) -> None:
    (directory / "figures").mkdir(parents=True, exist_ok=True)
    for path in figures:
        shutil.copyfile(path, directory / "figures" / path.name)
    lines = []
    previous_model = None
    for row, item in zip(statistics, summaries, strict=True):
        if item.model != previous_model:
            if previous_model is not None:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{8}}{{l}}{{\\texttt{{{escape_latex(item.model)}}}}} \\\\")
            previous_model = item.model
        cells = [format_interval(row, name).replace("±", "$\\pm$") for name in STAT_METRICS]
        cells.append(format_value(item.kg_grounding_ratio))
        cells += [
            format_p(row[f"mcnemar_{name}_p_value"]).replace("<", "$<$") for name in TEST_TITLES
        ]
        lines.append(f"{ARM_TITLES[item.arm]} & {' & '.join(cells)} \\\\")
    (directory / "results_rows.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    first = summaries[0]
    models = " and ".join(
        f"\\texttt{{{escape_latex(name)}}}" for name in dict.fromkeys(item.model for item in summaries)
    )
    status = [
        f"\\newif\\iffinkgmock\\finkgmock{'true' if first.mode == 'mock' else 'false'}",
        f"\\newcommand{{\\finkganswerable}}{{{first.n_answerable}}}",
        f"\\newcommand{{\\finkgboundary}}{{{first.n_boundary}}}",
        f"\\newcommand{{\\finkgmodels}}{{{models}}}",
    ]
    (directory / "status.tex").write_text("\n".join(status) + "\n", encoding="utf-8")


def ablation_lines(ablations: list[dict], audit: dict) -> list[str]:
    lines = [
        "",
        "Entity-masking ablation on the Indian split, masked minus unmasked. "
        f"SenticNet scores `{audit['probe']}` at {audit['probe_polarity_unmasked']:+.3f} without masking and "
        f"{audit['probe_polarity_masked']:+.3f} with it. Masking changes the mean polarity of "
        f"{audit['n_polarity_changed']:,} of {audit['n_texts']:,} Indian texts and the polarity label of "
        f"{audit['n_polarity_label_changed']:,}.",
        "",
        "| Model | n | Macro-F1 unmasked | Macro-F1 masked | Delta | 95% CI | McNemar p | "
        "BFR@3 unmasked | BFR@3 masked | Evidence polarity changed | Any SenticNet input changed | Labels changed |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in ablations:
        lines.append(
            f"| {row['model_name']} | {row['n_india']} | {format_value(row['macro_f1_unmasked'])} | "
            f"{format_value(row['macro_f1_masked'])} | {format_signed(row['macro_f1_delta'])} | "
            f"[{format_signed(row['macro_f1_delta_ci_low'])}, {format_signed(row['macro_f1_delta_ci_high'])}] | "
            f"{format_p(row['mcnemar_p'])} | {format_value(row['bfr_at_3_unmasked'])} | "
            f"{format_value(row['bfr_at_3_masked'])} | {row['n_text_polarity_changed']} | "
            f"{row['n_symbolic_input_changed']} | {row['n_label_changed']} |"
        )
    return lines


def readme_results(
    statistics: list[dict],
    summaries: list[EvaluationSummary],
    comparisons: list[PairedComparison],
    scale: list[dict],
    ablations: list[dict],
    audit: dict,
    seed: int,
) -> str:
    first = summaries[0]
    models = ", ".join(f"`{name}`" for name in dict.fromkeys(item.model for item in summaries))
    size = f"N = {first.n_answerable + first.n_boundary} ({first.n_answerable} answerable, {first.n_boundary} boundary)"
    if first.mode == "mock":
        intro = (
            f"**Mock results only.** Client {models}, synthetic fixture, {size}, seed = {seed}. "
            "The replies are simulated, so differences between arms are noise."
        )
    else:
        intro = f"**Live results.** Models {models}, {first.data_source} data, {size}, seed = {seed}."
    lines = [
        intro,
        "",
        "Values are the estimate ± half the width of the 95% bootstrap interval. The exact, often "
        "asymmetric, bounds are in `artifacts/runs/summary_stats.csv`. The two p-values are exact McNemar "
        "tests of Sentic-KG-RAG against LLM only: accuracy at turn 0 on answerable items, and survival "
        "through turn 3 on items that both arms answered correctly at turn 0. They are not corrected for "
        "multiple tests.",
        "",
        "| Model | Arm | Macro-F1 PhraseBank | Macro-F1 India | BFR@3 | Abstention F1 | KG grounding | "
        "p, turn 0 | p, survival |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row, item in zip(statistics, summaries, strict=True):
        cells = [format_interval(row, name) for name in STAT_METRICS]
        cells.append("n/a" if item.kg_grounding_ratio is None else format_value(item.kg_grounding_ratio))
        cells += [format_p(row[f"mcnemar_{name}_p_value"]) for name in TEST_TITLES]
        lines.append(f"| {item.model} | {ARM_TITLES[item.arm]} | {' | '.join(cells)} |")
    for item in scale:
        lines += [
            "",
            f"**Scale contrast.** On items that both arms answered correctly at turn 0, Sentic-KG-RAG changes "
            f"BFR@3 relative to LLM only by {format_signed(negate(item['first_reduction']))} on "
            f"`{item['first_model']}` and {format_signed(negate(item['second_reduction']))} on "
            f"`{item['second_model']}`. The extra reduction on the second model is "
            f"{format_signed(item['difference'])}, 95% CI [{format_signed(item['ci_low'])}, "
            f"{format_signed(item['ci_high'])}].",
        ]
    if ablations:
        lines += ablation_lines(ablations, audit)
    if comparisons:
        lines += [
            "",
            "Paired differences, Sentic-KG-RAG minus baseline. Intervals are 95% paired bootstrap. "
            "P-values are exact McNemar tests, Holm-corrected within each hypothesis and model. "
            "For H2 a negative difference means fewer flips.",
            "",
            "| Model | Hypothesis | Metric | Baseline | n | Difference | 95% CI | p (Holm) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {item.model} | {item.hypothesis} | `{item.metric}` | {ARM_TITLES[item.baseline]} | {item.n} | "
            f"{format_signed(item.difference)} | [{format_signed(item.ci_low)}, "
            f"{format_signed(item.ci_high)}] | {format_p(item.p_holm)} |"
            for item in comparisons
        ]
    return "\n".join(lines)


def write_readme_results(body: str, path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    before, rest = text.split(README_START, 1)
    _, after = rest.split(README_END, 1)
    path.write_text(
        f"{before}{README_START}\n{body}\n{README_END}{after}", encoding="utf-8", newline="\n"
    )
