"""Tests for the user-log streaming filter, consolidation and window aggregation."""
import json

import numpy as np
import pandas as pd
import pytest

from src.data.kkbox_stream import LOG_COLUMNS, clean_chunk, consolidate, filter_logs
from src.features.kkbox_log_features import aggregate_log_windows

HEADER = ",".join(LOG_COLUMNS)


def write_csv(path, rows):
    path.write_text(HEADER + "\n" + "\n".join(",".join(map(str, r)) for r in rows) + "\n")
    return path


def row(msno, date, secs=100.0, n100=1, n25=0, unq=1):
    return [msno, date, n25, 0, 0, 0, n100, unq, secs]


@pytest.fixture
def logfile(tmp_path):
    rows = [
        row("A", 20160131), row("A", 20160201), row("A", 20170131), row("A", 20170201),   # date boundaries
        row("B", 20160601), row("Z", 20160601), row("Z", 20160602),                         # Z not sampled
        row("A", 20160301, secs=-9223372036854212.0), row("B", 20160302, secs=90000.0),     # cleaning
        row("B", 20160401), row("B", 20160401),                                             # exact duplicate
        row("A", 20160501, secs=10.0, n100=2), row("A", 20160501, secs=20.0, n100=3),      # same day, conflicting
    ] + [row("C", 20160700 + d) for d in range(1, 11)]
    return write_csv(tmp_path / "logs.csv", rows)


def run(logfile, out, chunksize, **kw):
    m = filter_logs(logfile, {"A", "B", "C"}, 20160201, 20170131, out, chunksize=chunksize, log=lambda *_: None, **kw)
    df, stats = consolidate(out)
    return m, df, stats


def test_header_not_a_record_and_counts(logfile, tmp_path):
    m, df, _ = run(logfile, tmp_path / "o", 1000)
    assert m["totals"]["rows_read"] == 23            # data lines only
    assert "msno" not in set(df.msno)


def test_chunk_boundaries_do_not_change_result(logfile, tmp_path):
    _, big, s_big = run(logfile, tmp_path / "big", 1000)
    _, small, s_small = run(logfile, tmp_path / "small", 4)  # boundary falls inside the duplicate pair
    pd.testing.assert_frame_equal(big, small)
    assert s_big == s_small


def test_inclusive_date_filter(logfile, tmp_path):
    _, df, _ = run(logfile, tmp_path / "o", 5)
    a = set(df[df.msno == "A"].date)
    assert 20160201 in a and 20170131 in a
    assert 20160131 not in a and 20170201 not in a


def test_user_filter(logfile, tmp_path):
    _, df, _ = run(logfile, tmp_path / "o", 5)
    assert set(df.msno) == {"A", "B", "C"}


def test_cleaning_flags(logfile, tmp_path):
    m, df, _ = run(logfile, tmp_path / "o", 5)
    neg = df[(df.msno == "A") & (df.date == 20160301)].iloc[0]
    big = df[(df.msno == "B") & (df.date == 20160302)].iloc[0]
    assert np.isnan(neg.total_secs) and neg.secs_flag == 1
    assert big.total_secs == 86400.0 and big.secs_flag == 2
    assert m["totals"]["secs_negative_to_nan"] == 1 and m["totals"]["secs_capped"] == 1


def test_duplicate_handling(logfile, tmp_path):
    _, df, stats = run(logfile, tmp_path / "o", 4)
    assert stats["exact_duplicates_removed"] == 1
    assert stats["conflicting_msno_date_rows"] == 2
    merged = df[(df.msno == "A") & (df.date == 20160501)]
    assert len(merged) == 1 and merged.iloc[0].num_100 == 5 and merged.iloc[0].total_secs == 30.0
    assert not df.duplicated(["msno", "date"]).any()


def test_header_inside_file_raises(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text(HEADER + "\nA,20160301,0,0,0,0,1,1,1.0\n" + HEADER + "\nA,20160302,0,0,0,0,1,1,1.0\n")
    with pytest.raises(ValueError):
        filter_logs(p, {"A"}, 20160101, 20170131, tmp_path / "o", chunksize=10, log=lambda *_: None)


def test_resume_and_parameter_guard(logfile, tmp_path):
    out = tmp_path / "o"
    filter_logs(logfile, {"A", "B", "C"}, 20160201, 20170131, out, chunksize=4, log=lambda *_: None)
    first = json.loads((out / "manifest.json").read_text())
    again = filter_logs(logfile, {"A", "B", "C"}, 20160201, 20170131, out, chunksize=4, log=lambda *_: None)
    assert again["totals"] == first["totals"]
    with pytest.raises(ValueError):
        filter_logs(logfile, {"A", "B", "C"}, 20160201, 20170131, out, chunksize=5, log=lambda *_: None)


def test_clean_chunk_valid_rows_untouched():
    df = pd.DataFrame([row("A", 20160101, secs=5.5)], columns=LOG_COLUMNS)
    out, st = clean_chunk(df)
    assert out.total_secs.iloc[0] == 5.5 and out.secs_flag.iloc[0] == 0 and st["secs_capped"] == 0


# --------------------------------------------------------------------------- aggregation vs hand calculation
def _logs():
    r = lambda m, d, n25, n100, unq, s: dict(msno=m, date=d, num_25=n25, num_50=0, num_75=0, num_985=0,
                                             num_100=n100, num_unq=unq, total_secs=s)
    return pd.DataFrame([
        r("A", 20170131, 1, 9, 8, 1000.0),   # 0 days before T
        r("A", 20170102, 2, 8, 5, 500.0),    # 29 -> inside 30
        r("A", 20170101, 0, 10, 10, 2000.0), # 30 -> outside 30, inside 90, "previous 30" bucket
        r("A", 20161103, 5, 5, 4, 300.0),    # 89 -> inside 90
        r("A", 20161102, 0, 1, 1, 100.0),    # 90 -> outside 90, inside 180
        r("A", 20160805, 0, 2, 2, 50.0),     # 179 -> inside 180
        r("A", 20160804, 0, 99, 99, 9999.0), # 180 -> outside 180
        r("A", 20170201, 50, 50, 50, 5e4),   # after T -> must be ignored
        r("C", 20170215, 1, 1, 1, 10.0),     # C has only future logs
    ])


def test_aggregation_matches_manual_calculation():
    f = aggregate_log_windows(_logs(), ["A", "B", "C"], 20170131).set_index("msno")
    a = f.loc["A"]
    expected = {"active_days_30": 2, "total_secs_30": 1500.0, "num_unq_30": 13, "num_songs_30": 20,
                "active_days_90": 4, "total_secs_90": 3800.0, "num_unq_90": 27, "num_songs_90": 40,
                "active_days_180": 6, "total_secs_180": 3950.0, "num_unq_180": 30, "num_songs_180": 43,
                "completion_ratio_90": 32 / 40, "skip_ratio_90": 8 / 40, "secs_per_active_day_30": 750.0,
                "listening_trend": 1500.0 / 2001.0, "days_since_last_listen": 0, "active_months_180": 3,
                "has_logs_180": 1}
    for k, v in expected.items():
        assert a[k] == pytest.approx(v), k
    for u in ("B", "C"):                      # no usable logs
        assert f.loc[u, "active_days_180"] == 0 and f.loc[u, "has_logs_180"] == 0
        assert np.isnan(f.loc[u, "days_since_last_listen"]) and np.isnan(f.loc[u, "completion_ratio_90"])


def test_aggregation_ignores_future_rows():
    logs = _logs()
    base = aggregate_log_windows(logs[logs.date <= 20170131], ["A", "B", "C"], 20170131)
    with_future = aggregate_log_windows(logs, ["A", "B", "C"], 20170131)
    pd.testing.assert_frame_equal(base, with_future)
