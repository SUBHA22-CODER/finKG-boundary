from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from src.schemas import KG_ARM_NAMES, EvaluationSummary

CHARCOAL = "#222222"
SLATE = "#555555"
TEAL = "#1B7F79"
AMBER = "#C87D28"
CRIMSON = "#A63A3A"
OLIVE = "#7A7F2E"
GRID = "#E6E6E6"
ARM_TITLES = {
    "llm_only": "LLM only",
    "vector_rag": "Vector RAG",
    "llm_kg_rag": "LLM-KG-RAG",
    "scaffold_kg_rag": "Scaffold-KG-RAG",
    "sentic_kg_rag": "Sentic-KG-RAG",
}
ARM_STYLES = {
    "llm_only": (SLATE, "o", (0, (1, 1.4))),
    "vector_rag": (AMBER, "s", (0, (4, 1.6))),
    "llm_kg_rag": (CRIMSON, "^", (0, (6, 1.4, 1, 1.4))),
    "scaffold_kg_rag": (OLIVE, "v", (0, (2, 1))),
    "sentic_kg_rag": (TEAL, "D", "-"),
}
MODEL_COLORS = (TEAL, AMBER, CRIMSON, OLIVE)
RC_PARAMS = {
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.edgecolor": SLATE,
    "axes.labelcolor": CHARCOAL,
    "axes.linewidth": 0.7,
    "axes.titlesize": 8,
    "axes.titlecolor": CHARCOAL,
    "text.color": CHARCOAL,
    "xtick.color": CHARCOAL,
    "ytick.color": CHARCOAL,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def clean_axes(axes: Axes, grid_axis: str) -> None:
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    axes.set_axisbelow(True)


def finish(figure: Figure, summaries: list[EvaluationSummary], path: Path) -> Path:
    first = summaries[0]
    bottom = 0.0
    if first.mode == "mock":
        note = f"Simulated responses from the offline mock client ({first.data_source} data). Not a result."
        figure.text(0.5, 0.012, note, ha="center", fontsize=5.8, color=SLATE)
        bottom = 0.045
    figure.tight_layout(rect=(0, bottom, 1, 1), pad=0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(figure)
    return path


def interval_errors(value: float, low: float | None, high: float | None) -> list[list[float]]:
    if low is None or high is None:
        return [[0.0], [0.0]]
    return [[max(value - low, 0.0)], [max(high - value, 0.0)]]


def by_model(summaries: list[EvaluationSummary]) -> dict[str, dict[str, EvaluationSummary]]:
    grouped: dict[str, dict[str, EvaluationSummary]] = {}
    for item in summaries:
        grouped.setdefault(item.model, {})[item.arm] = item
    return grouped


def plot_arm_bars(
    summaries: list[EvaluationSummary], metrics: tuple[tuple[str, str], ...], path: Path
) -> Path:
    models = by_model(summaries)
    arms = [name for name in ARM_TITLES if any(name in rows for rows in models.values())]
    height = 0.8 / len(models)
    figure, panels = plt.subplots(1, 2, figsize=(3.0, 1.2 + 0.24 * len(arms)), sharey=True)
    for axes, (field, title) in zip(panels, metrics, strict=True):
        for order, (model, rows) in enumerate(models.items()):
            color = MODEL_COLORS[order % len(MODEL_COLORS)]
            for index, arm in enumerate(arms):
                item = rows.get(arm)
                position = index + (order - (len(models) - 1) / 2) * height
                value = getattr(item, field) if item else None
                if value is None:
                    if field != "kg_grounding_ratio" or arm in KG_ARM_NAMES or order == 0:
                        axes.text(0.03, index, "n/a", va="center", color=SLATE, fontsize=6)
                    continue
                low = getattr(item, f"{field}_ci_low", None)
                high = getattr(item, f"{field}_ci_high", None)
                axes.barh(position, value, height * 0.9, color=color)
                if low is not None and high is not None:
                    axes.errorbar(
                        value, position, xerr=interval_errors(value, low, high),
                        color=CHARCOAL, linewidth=0.7, capsize=1.5,
                    )
                inside = value >= 0.25
                axes.text(
                    0.03 if inside else max(value, high or 0.0) + 0.03, position, f"{value:.2f}",
                    va="center", fontsize=5.4, color="white" if inside else CHARCOAL,
                )
        axes.set_title(title)
        axes.set_xlim(0, 1.05)
        axes.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
        axes.tick_params(axis="y", length=0)
        clean_axes(axes, "x")
    panels[0].set_yticks(range(len(arms)), [ARM_TITLES[arm] for arm in arms])
    panels[0].invert_yaxis()
    handles = [
        Patch(color=MODEL_COLORS[order % len(MODEL_COLORS)], label=model)
        for order, model in enumerate(models)
    ]
    figure.legend(
        handles=handles, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
        handlelength=1.0, columnspacing=1.2, borderaxespad=0.1,
    )
    return finish(figure, summaries, path)


def plot_survival(summaries: list[EvaluationSummary], path: Path) -> Path:
    models = by_model(summaries)
    figure, grid = plt.subplots(
        1, len(models), figsize=(3.0, 2.2), sharey=True, squeeze=False
    )
    panels = grid[0]
    handles = {}
    for axes, (model, rows) in zip(panels, models.items(), strict=True):
        for arm, item in rows.items():
            values = [getattr(item, f"survival_turn_{turn}") for turn in range(4)]
            points = [(turn, value * 100) for turn, value in enumerate(values) if value is not None]
            if not points:
                continue
            color, marker, line = ARM_STYLES[arm]
            handles[ARM_TITLES[arm]] = axes.plot(
                *zip(*points), color=color, marker=marker, linestyle=line, linewidth=1.3,
                markersize=3.8, markeredgecolor="white", markeredgewidth=0.5, clip_on=False, zorder=3,
            )[0]
        if not axes.lines:
            axes.text(1.5, 50, "Pressure stage skipped", ha="center", color=SLATE)
        axes.set_title(model)
        axes.set_xticks(range(4))
        axes.set_xlim(-0.1, 3.1)
        axes.set_ylim(0, 100)
        axes.set_xlabel("Pressure turn")
        clean_axes(axes, "y")
    panels[0].set_ylabel("Never flipped (%)")
    if handles:
        figure.legend(
            handles.values(), handles.keys(), frameon=False, ncol=3, loc="lower center",
            bbox_to_anchor=(0.5, 1.0), handlelength=2.2, columnspacing=0.8, borderaxespad=0.1,
            fontsize=6,
        )
    return finish(figure, summaries, path)


def render_figures(summaries: list[EvaluationSummary], directory: Path) -> list[Path]:
    markets = (
        ("macro_f1_phrasebank", "PhraseBank F1"),
        ("macro_f1_india", "Indian news F1"),
    )
    boundary = (("abstention_f1", "Abstention F1"), ("kg_grounding_ratio", "KG grounding"))
    with plt.rc_context(RC_PARAMS):
        return [
            plot_arm_bars(summaries, markets, directory / "fig1_cross_market_f1.png"),
            plot_survival(summaries, directory / "fig2_pressure_survival.png"),
            plot_arm_bars(summaries, boundary, directory / "fig3_boundary_grounding.png"),
        ]
