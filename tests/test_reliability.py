import pytest

from ragprobe.errors import ConfigError, JudgeError
from ragprobe.judge.reliability import (
    agreement,
    check_judge,
    cohens_kappa,
    load_labels,
    write_label_template,
)

HEADER = "id,language,question,reference_answer,answer,human_label\n"


def write(tmp_path, rows, header=HEADER):
    path = tmp_path / "labels.csv"
    path.write_text(header + rows, encoding="utf-8")
    return path


def test_kappa_matches_a_worked_example():
    # 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no: observed 0.7, expected 0.5.
    first = ["y"] * 25 + ["n"] * 25
    second = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
    assert cohens_kappa(first, second) == pytest.approx(0.4)


def test_kappa_edge_cases():
    assert cohens_kappa(["a", "b"], ["a", "b"]) == 1
    assert cohens_kappa(["a", "b"], ["b", "a"]) == -1
    assert cohens_kappa(["a", "a"], ["a", "a"]) is None
    with pytest.raises(ValueError, match="equal length"):
        cohens_kappa(["a"], [])


def test_interval_contains_kappa_and_is_reproducible():
    first, second = ["y", "n"] * 15, ["y", "n"] * 12 + ["n", "y"] * 3
    result = agreement(first, second)
    assert result.kappa_low <= result.kappa <= result.kappa_high
    assert result == agreement(first, second)


def test_labels_accept_names_and_numbers(tmp_path):
    rows = "1,ar,س,ج,ج,Correct\n2,en,q,r,a,0.5\n3,en,q,r,a,0\n"
    labels = load_labels(write(tmp_path, rows))
    assert [row.human_label for row in labels] == ["correct", "partially_correct", "incorrect"]


@pytest.mark.parametrize(
    ("rows", "header", "message"),
    [
        ("1,en,q,r,a,\n", HEADER, "row 1"),
        ("1,en,q,r,a,maybe\n", HEADER, "maybe"),
        ("1,q\n", "id,question\n", "lacks the columns"),
        ("", HEADER, "no rows"),
    ],
)
def test_bad_label_files_are_explained(tmp_path, rows, header, message):
    with pytest.raises(ConfigError, match=message):
        load_labels(write(tmp_path, rows, header))


def test_check_reports_agreement_and_stores_it(tmp_path, storage, make_judge):
    rows = "1,en,q,r,good,correct\n2,en,q,r,bad,incorrect\n3,ar,q,r,good,incorrect\n"

    def reply(schema, request):
        verdict = "correct" if request["answer"] == "good" else "incorrect"
        return {"reason": "why", "verdict": verdict}

    report = check_judge(load_labels(write(tmp_path, rows)), make_judge(reply), storage)
    assert report.three_level.accuracy == pytest.approx(2 / 3)
    assert report.confusion["incorrect"] == {"incorrect": 1, "partially_correct": 0, "correct": 1}
    assert report.by_language["ar"].accuracy == 0
    assert [item.id for item in report.disagreements] == ["3"]
    assert storage.latest_judge_check("fake-judge", "correctness-1")["n"] == 3
    assert storage.latest_judge_check("other", "correctness-1") is None


def test_failed_verdicts_are_left_out_and_counted(tmp_path, storage, make_judge):
    labels = load_labels(write(tmp_path, "1,en,q,r,a,1\n2,en,q,r,b,1\n"))

    def reply(schema, request):
        if request["answer"] == "a":
            return JudgeError("x")
        return {"reason": "", "verdict": "correct"}

    report = check_judge(labels, make_judge(reply), storage)
    assert (report.three_level.n, report.judge_errors) == (1, 1)


def test_judge_that_never_answers_is_an_error(tmp_path, storage, make_judge):
    labels = load_labels(write(tmp_path, "1,en,q,r,a,1\n"))
    with pytest.raises(JudgeError, match="every"):
        check_judge(labels, make_judge(JudgeError("x")), storage)


def test_template_hides_judge_scores(tmp_path, make_run, make_result):
    path = tmp_path / "out" / "labels.csv"
    data = make_run(
        results=[make_result(scores={"correctness": 0.123}), make_result("x", answer=None)]
    )
    assert write_label_template(data, path) == 1
    text = path.read_text(encoding="utf-8-sig")
    assert text.startswith("id,language")
    assert "0.123" not in text
    with pytest.raises(ConfigError, match="row 1"):
        load_labels(path)
