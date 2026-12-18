import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bootstrap_ci as b  # noqa: E402


def test_constant_values_give_a_point_interval():
    mean, lo, hi = b.bootstrap([0.5] * 10, 500, random.Random(0))
    assert mean == lo == hi == 0.5


def test_interval_brackets_mean_and_is_seeded():
    vals = [1.0, 0.0, 0.5, 1.0, 0.25, 0.0, 1.0, 0.5]
    one = b.bootstrap(vals, 2000, random.Random(1))
    assert one[1] <= one[0] <= one[2]
    assert one == b.bootstrap(vals, 2000, random.Random(1))


def test_paired_diff_of_identical_lists_is_zero():
    vals = [1.0, 0.5, 0.0, 0.25]
    assert b.paired_diff(vals, vals, 500, random.Random(0)) == (0.0, 0.0, 0.0)


def test_per_question_skips_unanswerable():
    rows = [{"rank": 2}, {"rank": None}, {"rank": None}]
    items = [{}, {}, {"answerable": False}]
    assert b.per_question(rows, items) == [(1.0, 0.5), (0.0, 0.0)]
