import pandas as pd
from src.splits import usable, balance, protocol_b
from src.crops import window_box


def _fake():
    rows = []
    for ev, n in [("hurricane-matthew", 40), ("hurricane-harvey", 40), ("hurricane-michael", 40), ("palu-tsunami", 400)]:
        for cls, k in [("no-damage", n), ("minor-damage", 5), ("major-damage", 5), ("destroyed", 5)]:
            for i in range(k):
                rows.append(dict(split="train", event=ev, image=f"{ev}_{i % 3}", subtype=cls, border=False))
    return pd.DataFrame(rows)


def test_balance_equal_classes_and_events():
    b = balance(usable(_fake()), seed=0)
    assert b.subtype.value_counts().nunique() == 1
    nd = b[b.subtype == "no-damage"]
    assert nd.event.nunique() == 4          # no-damage is spread over all events


def test_protocol_b_no_overlap():
    tr, te = protocol_b(_fake(), "hurricane-harvey")
    assert "hurricane-harvey" not in set(tr.event) and set(te.event) == {"hurricane-harvey"}


def test_window_stays_inside_image():
    l, t, r, b = window_box(0, 0, 10, 10)
    assert (l, t, r, b) == (0, 0, 128, 128)
    l, t, r, b = window_box(1010, 1010, 1023, 1023)
    assert r == 1024 and b == 1024
