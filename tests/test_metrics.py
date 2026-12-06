import math

from foodclf import metrics as m

NAMES = ["a", "b", "c"]


def test_accuracy_and_topk():
    probs = [[0.7, 0.2, 0.1], [0.1, 0.3, 0.6], [0.5, 0.4, 0.1]]
    y = [0, 1, 0]
    pred = [m.argmax(r) for r in probs]
    assert pred == [0, 2, 0]
    assert m.accuracy(y, pred) == 2 / 3
    assert m.top_k_accuracy(y, probs, k=2) == 1.0
    assert m.top_k_accuracy(y, probs, k=1) == 2 / 3


def test_per_class_report_and_macro_f1():
    y, p = [0, 0, 1, 1, 2], [0, 1, 1, 1, 0]
    rep = m.per_class_report(y, p, NAMES)
    assert rep["a"]["precision"] == 0.5 and rep["a"]["recall"] == 0.5
    assert rep["b"]["recall"] == 1.0 and math.isclose(rep["b"]["precision"], 2 / 3)
    assert rep["c"]["f1"] == 0.0 and rep["c"]["support"] == 1
    assert 0 < m.macro_f1(rep) < 1


def test_confusion_and_pairs():
    cm = m.confusion_matrix([0, 0, 1], [1, 1, 1], 3)
    assert cm[0][1] == 2 and cm[1][1] == 1
    assert m.most_confused_pairs(cm, NAMES)[0] == {"true": "a", "pred": "b", "count": 2}


def test_calibration_perfect_and_overconfident():
    perfect = [[1.0, 0.0]] * 4
    assert m.expected_calibration_error([0, 0, 0, 0], perfect) == 0.0
    overconfident = [[0.99, 0.01]] * 4
    assert m.expected_calibration_error([0, 1, 1, 1], overconfident) > 0.5


def test_worst_misses_sorted_by_confidence():
    probs = [[0.6, 0.4], [0.95, 0.05], [0.2, 0.8]]
    out = m.worst_misses([1, 1, 1], probs, ["x", "y"], n=5)
    assert [o["index"] for o in out] == [1, 0]
    assert out[0]["pred"] == "x" and out[0]["true"] == "y"


def test_coverage_at_threshold():
    probs = [[0.9, 0.1], [0.55, 0.45], [0.2, 0.8]]
    r = m.coverage_at_threshold([0, 1, 1], probs, 0.7)
    assert r["coverage"] == 2 / 3 and r["accuracy"] == 1.0
    assert math.isnan(m.coverage_at_threshold([0], [[0.6, 0.4]], 0.99)["accuracy"])


def test_bootstrap_ci_contains_point_estimate():
    y = [0, 1] * 50
    pred = [0, 1] * 45 + [1, 0] * 5
    lo, hi = m.bootstrap_ci(y, pred, n_boot=300)
    assert lo <= m.accuracy(y, pred) <= hi


def test_stratified_split_keeps_every_class_and_is_deterministic():
    labels = [0] * 20 + [1] * 20 + [2] * 5
    tr, va = m.stratified_split(labels, 0.1, seed=1)
    assert set(tr).isdisjoint(va) and len(tr) + len(va) == len(labels)
    assert {labels[i] for i in va} == {0, 1, 2}
    assert (tr, va) == m.stratified_split(labels, 0.1, seed=1)


def test_evaluate_probs_end_to_end():
    from foodclf.evaluate import evaluate_probs

    probs = [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.6, 0.3, 0.1]]
    r = evaluate_probs([0, 1, 2, 1], probs, NAMES)
    assert r["n"] == 4 and r["accuracy"] == 0.75
    assert r["worst_misses"][0]["pred"] == "a"
    assert len(r["confusion_matrix"]) == 3
