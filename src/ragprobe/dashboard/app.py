"""The dashboard. Start it with ``ragprobe dashboard``."""

from __future__ import annotations

from html import escape

import streamlit as st

from ragprobe.compare import compare_runs
from ragprobe.dashboard.frames import (
    breakdown_frame,
    changes_frame,
    comparison_frame,
    filter_results,
    questions_frame,
    runs_frame,
)
from ragprobe.errors import RagProbeError
from ragprobe.formatting import NOT_GRADED, format_metric
from ragprobe.judge.prompts import CORRECTNESS
from ragprobe.metrics.aggregate import (
    LOWER_IS_BETTER,
    failure_reasons,
    summarize,
    summarize_by_language,
    summarize_by_tag,
)
from ragprobe.storage import ResultRecord, RunData, Storage

CARDS_PER_ROW = 4


def show_text(text: str) -> None:
    """Show plain text with the direction of its own language."""
    st.html(f'<div dir="auto" style="white-space: pre-wrap">{escape(text)}</div>')


def show_judge_trust(storage: Storage, data: RunData) -> None:
    """Say how far this run's judge has been checked against people."""
    if data.run.judge_model is None:
        st.info(NOT_GRADED)
        return
    check = storage.latest_judge_check(data.run.judge_model, CORRECTNESS.version)
    if check is None:
        st.info(
            f"{data.run.judge_model} has not been compared with human labels. "
            "Run `ragprobe judge-check` before relying on correctness."
        )
        return
    kappa = "undefined" if check["kappa"] is None else f"{check['kappa']:.2f}"
    st.caption(
        f"Judge {data.run.judge_model}: agrees with {check['n']} human labels at accuracy "
        f"{check['accuracy']:.2f}, Cohen's kappa {kappa}."
    )


def show_run(storage: Storage, data: RunData) -> None:
    """Show metrics, breakdowns and questions of one run."""
    if data.run.error:
        st.error(data.run.error)
    unreviewed = sum(result.review_status == "needs_review" for result in data.results)
    if unreviewed:
        st.warning(f"{unreviewed} of {len(data.results)} test items were not reviewed by a person.")
    if not data.results:
        st.write("This run has no results.")
        return

    items = list(summarize(data.results).items())
    for start in range(0, len(items), CARDS_PER_ROW):
        columns = st.columns(CARDS_PER_ROW)
        for column, (name, metric) in zip(columns, items[start:], strict=False):
            column.metric(name, format_metric(name, metric.value), border=True)
            note = f"{metric.n} questions"
            column.caption(note + (f", {metric.errors} not scored" if metric.errors else ""))
    show_judge_trust(storage, data)

    languages, tags = summarize_by_language(data.results), summarize_by_tag(data.results)
    st.subheader("By language")
    st.dataframe(breakdown_frame(languages, "language"), hide_index=True)
    if tags:
        st.subheader("By tag")
        st.dataframe(breakdown_frame(tags, "tag"), hide_index=True)

    st.subheader("Questions")
    left, middle, right = st.columns([2, 2, 1], vertical_alignment="bottom")
    results = filter_results(
        data.results,
        left.multiselect("Language", list(languages)),
        middle.multiselect("Tag", list(tags)),
        right.toggle("Failed only"),
    )
    if not results:
        st.write("No question matches these filters.")
        return
    st.dataframe(questions_frame(results), hide_index=True)

    labels = {result.question_id: f"{result.question_id}: {result.question}" for result in results}
    first_failed = next((i for i, r in enumerate(results) if failure_reasons(r)), 0)
    chosen = st.selectbox(
        "Inspect a question", list(labels), index=first_failed, format_func=labels.__getitem__
    )
    show_question(next(result for result in results if result.question_id == chosen))


def show_question(result: ResultRecord) -> None:
    """Show everything known about one question."""
    if reasons := failure_reasons(result):
        st.error("Failed: " + "; ".join(reasons))
    with st.container(border=True):
        st.caption("Question")
        show_text(result.question)
        left, right = st.columns(2)
        with left:
            st.caption("Reference answer")
            show_text(result.reference_answer)
            for source in result.reference_sources:
                page = f", page {source.page}" if source.page else ""
                st.caption(f"Expected source: {source.source}{page}")
        with right:
            st.caption("Answer")
            show_text(result.answer if result.answer is not None else "No answer")

    for score in result.scores:
        with st.expander(f"{score.metric}: {format_metric(score.metric, score.value)}"):
            show_text(score.reason or "No explanation for this metric.")
            for key in ("claims", "citations"):
                if rows := score.details.get(key):
                    st.dataframe(rows, hide_index=True)

    st.caption(f"Retrieved contexts ({len(result.contexts)}), best match first")
    for number, context in enumerate(result.contexts, start=1):
        page = f", page {context.page}" if context.page else ""
        with st.container(border=True):
            st.caption(f"{number}. {context.source or 'no source'}{page}")
            show_text(context.text)


def show_comparison(storage: Storage, run_ids: list[str]) -> None:
    """Compare two runs side by side."""
    if len(run_ids) < 2:
        st.write("Comparing needs at least two runs.")
        return
    left, right = st.columns(2)
    baseline_id = left.selectbox("Baseline", run_ids, index=1)
    candidate_id = right.selectbox("Candidate", run_ids, index=0)
    baseline, candidate = storage.load_run(baseline_id), storage.load_run(candidate_id)
    comparison = compare_runs(baseline, candidate)
    for warning in comparison.warnings:
        st.warning(warning)

    for start in range(0, len(comparison.metrics), CARDS_PER_ROW):
        columns = st.columns(CARDS_PER_ROW)
        for column, item in zip(columns, comparison.metrics[start:], strict=False):
            changed = item.verdict in ("improved", "regressed")
            column.metric(
                item.metric,
                format_metric(item.metric, item.candidate.value),
                format_metric(item.metric, item.delta, signed=True) if changed else None,
                delta_color="inverse" if item.metric in LOWER_IS_BETTER else "normal",
                border=True,
            )
    st.dataframe(comparison_frame(comparison), hide_index=True)

    st.subheader("Changed questions")
    if not comparison.questions:
        st.write("No question changed its score.")
        return
    st.dataframe(changes_frame(comparison), hide_index=True)
    changed_ids = list(dict.fromkeys(change.question_id for change in comparison.questions))
    chosen = st.selectbox("Compare answers", changed_ids)
    left, right = st.columns(2)
    for column, data in ((left, baseline), (right, candidate)):
        with column:
            st.caption(data.run.id)
            show_question(next(r for r in data.results if r.question_id == chosen))


def main() -> None:
    """Draw the page."""
    st.set_page_config(page_title="RAGProbe", layout="wide")
    st.title("RAGProbe")
    storage = Storage()
    try:
        runs = storage.list_runs()
        if not runs:
            st.write("No runs yet. Start one with:")
            st.code("ragprobe run --target configs/demo.yaml --no-judge", language="shell")
            return
        run_ids = [info.id for info in runs]
        run_tab, compare_tab, runs_tab = st.tabs(["Run", "Compare", "All runs"])
        with run_tab:
            show_run(storage, storage.load_run(st.selectbox("Run", run_ids)))
        with compare_tab:
            show_comparison(storage, run_ids)
        with runs_tab:
            st.dataframe(runs_frame(runs), hide_index=True)
    except RagProbeError as exc:
        st.error(str(exc))
    finally:
        storage.close()


main()
