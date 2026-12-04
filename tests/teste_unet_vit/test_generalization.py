import numpy as np
from sklearn.linear_model import LogisticRegression

from xbd.generalization import leave_one_disaster_out


def test_lodo_runs_and_skips_small_groups():
    rng = np.random.default_rng(0)
    n = 1200
    y = rng.integers(0, 4, n)
    X = np.eye(4)[y] * 2 + rng.normal(size=(n, 4))
    dis = np.array(["a"] * 500 + ["b"] * 600 + ["tiny"] * 100)
    df = leave_one_disaster_out(X, y, dis, lambda: LogisticRegression(max_iter=300), min_n=300)
    assert list(df["catastrophe"]) == ["a", "b"] and (df["balanced_acc"] > 0.5).all()


def test_lodo_ignores_absent_class_in_macro_f1():
    rng = np.random.default_rng(1)
    n = 900
    y = rng.integers(0, 4, n); dis = np.array(["x"] * 400 + ["y"] * 500)
    y[:400] = np.where(y[:400] == 1, 0, y[:400])                # catastrophe x sans « minor »
    X = np.eye(4)[y] * 3 + rng.normal(size=(n, 4)) * 0.5
    row = leave_one_disaster_out(X, y, dis, lambda: LogisticRegression(max_iter=300), min_n=300).set_index("catastrophe").loc["x"]
    assert row["classes_presentes"] == 3 and row["macro_f1"] > 0.5
