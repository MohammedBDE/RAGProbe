"""Draw the README charts from two exported runs, so no number is typed by hand.

ragprobe export RUN_ID --out basic.json
ragprobe export RUN_ID --out harder.json
python scripts/make_benchmark_charts.py basic.json harder.json
"""

from __future__ import annotations

import sys
from html import escape
from pathlib import Path

from ragprobe.metrics.aggregate import summarize
from ragprobe.storage.records import ResultRecord, RunData

OUT = Path(__file__).parent.parent / "docs" / "images"
FONT = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
SURFACE, BORDER, GRID = "#ffffff", "#e2e2e8", "#ececf0"
INK, MUTED = "#191919", "#666666"
BASIC, HARDER = "#257de0", "#f47230"
WIDTH = 960

METRICS = (
    ("correctness", "Correctness"),
    ("faithfulness", "Faithfulness"),
    ("citation_accuracy", "Citation accuracy"),
    ("hit@5", "Hit@5"),
    ("recall@5", "Recall@5"),
    ("mrr", "MRR"),
)
LANGUAGES = (("ar", "Arabic"), ("en", "English"), ("he", "Hebrew"))
# value: (name, fill, mark color, mark drawn on a 40 px tile)
OUTCOMES = {
    1.0: ("Correct", "#0aac23", "#ffffff", "M12 21 L18 27 L29 14"),
    0.5: ("Partially correct", "#fbb315", "#191919", "M12 20 H28"),
    0.0: ("Incorrect", "#dc3c3d", "#ffffff", "M13 13 L27 27 M27 13 L13 27"),
}


def text(x: float, y: float, value: str, size: int = 15, **attrs: str) -> str:
    """One line of text; keyword names use _ for -."""
    extra = "".join(f' {name.replace("_", "-")}="{val}"' for name, val in attrs.items())
    fill = "" if "fill" in attrs else f' fill="{INK}"'
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}"{fill}{extra}>{escape(value)}</text>'


def card(height: int, title: str, subtitle: str, body: list[str]) -> str:
    """Wrap a chart in a white card that is readable in GitHub's light and dark themes."""
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
            f'width="{WIDTH}" height="{height}" font-family="{FONT}" role="img">',
            f"<title>{escape(title)}</title>",
            f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="14" '
            f'fill="{SURFACE}" stroke="{BORDER}"/>',
            text(40, 52, title, 24, font_weight="700"),
            text(40, 80, subtitle, 15, fill=MUTED),
            *body,
            "</svg>\n",
        ]
    )


def bar(x: float, y: float, width: float, height: float, color: str) -> str:
    """A bar that is square at the baseline and rounded at its end."""
    return (
        f'<path fill="{color}" d="M{x:g} {y:g} h{width - 4:.1f} q4 0 4 4 '
        f'v{height - 8:g} q0 4 -4 4 h{4 - width:.1f} z"/>'
    )


def metrics_chart(basic: list[ResultRecord], harder: list[ResultRecord]) -> str:
    """Grouped bars: every quality metric on both test sets."""
    left, plot, top, band = 200, 660, 156, 62
    bottom = top + band * len(METRICS)
    body = []
    series = ((BASIC, "Basic questions", basic), (HARDER, "Harder questions", harder))
    for index, (color, name, results) in enumerate(series):
        x = 40 + index * 240
        body.append(f'<rect x="{x}" y="104" width="14" height="14" rx="3" fill="{color}"/>')
        body.append(text(x + 22, 116, f"{name} ({len(results)})"))
    for tick in range(0, 101, 25):
        x = left + plot * tick / 100
        body.append(f'<path d="M{x:g} {top - 8} V{bottom}" stroke="{GRID}"/>')
        body.append(text(x, bottom + 24, f"{tick}%", 13, fill=MUTED, text_anchor="middle"))
    summaries = [(color, summarize(results)) for color, _, results in series]
    for row, (metric, label) in enumerate(METRICS):
        y = top + row * band
        body.append(text(left - 16, y + 27, label, 15, text_anchor="end", font_weight="600"))
        for offset, (color, summary) in zip((0, 22), summaries, strict=True):
            value = summary[metric].value
            body.append(bar(left, y + offset, plot * value, 20, color))
            label_x = left + plot * value + 10
            body.append(text(label_x, y + offset + 15, f"{value:.1%}", 14))
    return card(
        bottom + 48,
        "CiteLens AI: easy questions hide the weak spot",
        "Same app, two test sets. The drop is in retrieval, and correctness follows it.",
        body,
    )


def outcomes_chart(harder: list[ResultRecord]) -> str:
    """One tile per question, so the small sample is visible."""
    body, top, step = [], 154, 50
    graded = [(result.language, score(result)) for result in harder]
    x = 40
    for value, (name, fill, ink, mark) in OUTCOMES.items():
        count = sum(1 for _, graded_value in graded if graded_value == value)
        body.append(tile(x, 100, fill, ink, mark, scale=0.5))
        body.append(text(x + 28, 115, f"{name}: {count}"))
        x += 190
    for row, (code, name) in enumerate(LANGUAGES):
        y = top + row * 62
        values = sorted((value for lang, value in graded if lang == code), reverse=True)
        body.append(text(40, y + 26, name, 16, font_weight="600"))
        for column, value in enumerate(values):
            _, fill, ink, mark = OUTCOMES[value]
            body.append(tile(130 + column * step, y, fill, ink, mark))
        summary = f"{values.count(1.0)} of {len(values)} correct"
        body.append(text(WIDTH - 40, y + 26, summary, 15, text_anchor="end", fill=MUTED))
    return card(
        top + 62 * len(LANGUAGES) + 14,
        f"The {len(harder)} harder questions, one tile each",
        "Answers graded by an LLM judge. The samples are too small to rank the languages.",
        body,
    )


def tile(x: float, y: float, fill: str, ink: str, mark: str, scale: float = 1) -> str:
    """A colored tile with a mark, so the outcome does not depend on color alone."""
    return (
        f'<g transform="translate({x:g} {y:g}) scale({scale:g})">'
        f'<rect width="40" height="40" rx="8" fill="{fill}"/>'
        f'<path d="{mark}" fill="none" stroke="{ink}" stroke-width="4" '
        'stroke-linecap="round" stroke-linejoin="round"/></g>'
    )


def score(result: ResultRecord) -> float:
    """The correctness of one answer."""
    values = [item.value for item in result.scores if item.metric == "correctness"]
    if len(values) != 1 or values[0] is None:
        raise SystemExit(f"{result.question_id} has no correctness score")
    return values[0]


def load(path: Path) -> list[ResultRecord]:
    """The results of an exported run."""
    return RunData.model_validate_json(path.read_text(encoding="utf-8")).results


def main() -> None:
    """Write both charts to docs/images."""
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    basic, harder = (load(Path(path)) for path in sys.argv[1:])
    OUT.mkdir(parents=True, exist_ok=True)
    charts = {
        "benchmark-metrics.svg": metrics_chart(basic, harder),
        "benchmark-outcomes.svg": outcomes_chart(harder),
    }
    for name, svg in charts.items():
        (OUT / name).write_text(svg, encoding="utf-8", newline="\n")
        print(f"Wrote {OUT / name}")


if __name__ == "__main__":
    main()
