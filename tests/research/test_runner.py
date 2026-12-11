import pandas as pd
import pytest

from research.run_walkforward import should_skip, check_table


def test_resume_skips_only_complete_runs_with_the_same_config():
    cfg = {"models": ["m0", "m4"], "table": "t.pkl"}
    res = {"F1": {"config": cfg, "metrics": {}}}
    assert should_skip(res, "F1", cfg, pred_exists=True)
    assert not should_skip(res, "F1", cfg, pred_exists=False)                         # predictions missing
    assert not should_skip({}, "F1", cfg, pred_exists=True)                           # metrics never written
    assert not should_skip(res, "F1", {**cfg, "models": ["m0", "m2", "m4"]}, True)    # different models
    assert not should_skip(res, "F1", {**cfg, "table": "other.pkl"}, True)            # different table


def test_tables_without_2023_are_refused():
    ok = pd.DataFrame({"date": pd.to_datetime(["2023-01-01", "2026-10-31"])})
    check_table(ok)
    with pytest.raises(ValueError):
        check_table(pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2026-10-31"])}))


def test_needed_columns_cover_models_typhoon_module_and_evaluation():
    from research.run_walkforward import needed_columns, KEEP
    import typhoon_v2 as tv
    feats = ["lag7", "med4", "holiday_type", "fc_precip_day"]
    cols = needed_columns(feats)
    for c in feats + KEEP + tv.COLS + ["typhoon_name", "base_adj", "mean4", "lag1d", "sun4", "is_makeup_workday",
                                       "typhoon_p1", "typhoon_p2", "nye", "st_weekend_ratio"]:
        assert c in cols, c
