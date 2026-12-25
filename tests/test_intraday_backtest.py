"""盤中進場訊號回測引擎的測試。行情全部是人工構造的，只驗證機制，不代表任何績效。"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from backtest import intraday_data as D
from backtest.intraday_engine import (VETOES, Costs, Params, StockTape, align_close, daily_contexts, day_bootstrap,
                                      grid, limit_prices, replay_stock, rescore,
                                      same_time_volume, simulate, split_days, tick_size, tune)
from backtest.run_intraday import fidelity, run_backtest, verdict
from utils.tz import TW_TZ

FREE = Costs(0, 0, 0, 0, 0)


def make_feat(days, score=90.0):
    """days: [[(o,h,l,c), ...], ...] → StockTape 需要的欄位；vwap/低點設成使停損 = -4%。"""
    rows = []
    for n, bars in enumerate(days):
        for k, (o, h, l, c) in enumerate(bars):
            day = (datetime(2026, 3, 2) + timedelta(days=n)).strftime("%Y-%m-%d")
            rows.append({"stock_id": "9999", "date": day, "open": o, "high": h, "low": l, "close": c,
                         "ts": datetime(2026, 3, 2, 9, 5, tzinfo=TW_TZ) + timedelta(days=n, minutes=5 * k),
                         "vwap": 90.0, "day_low": 90.0, "limit_up": 110.0, "prod_score": score,
                         **{f"c_{k2}": score for k2 in ("flow_net", "flow_accel", "obi", "vol_surge",
                                                        "price_pos", "daily_chips")},
                         **{f"v_{v}": False for v in VETOES}})
    return pd.DataFrame(rows)


def tape(days, **kw):
    return StockTape("9999", make_feat(days, **kw))


FLAT = (100, 100, 100, 100)


# ── 成本與價格規則 ────────────────────────────────────────────────────────────

def test_costs_include_both_fees_and_tax():
    c = Costs(slippage_ticks=0)
    assert c.net_return(100, 100, same_day=False) == pytest.approx(
        100 * (1 - 0.001425 - 0.003) / (100 * 1.001425) - 1)
    assert c.net_return(100, 100, same_day=True) > c.net_return(100, 100, same_day=False)
    assert c.net_return(100, 95, False, dividend=5) > c.net_return(100, 95, False)


@pytest.mark.parametrize("price,tick", [(9.9, 0.01), (10, 0.05), (99.9, 0.1), (100, 0.5),
                                        (500, 1.0), (1000, 5.0)])
def test_tick_size(price, tick):
    assert tick_size(price) == tick


def test_limit_prices_round_towards_prev_close():
    assert limit_prices(100) == (110.0, 90.0)
    up, down = limit_prices(33.35)
    assert up <= 33.35 * 1.1 and down >= 33.35 * 0.9
    assert (up, down) == (36.65, 30.05)


# ── 出場規則 ──────────────────────────────────────────────────────────────────

def test_entry_is_next_bar_open_not_signal_close():
    t = tape([[FLAT, (101, 101, 101, 101)], [FLAT], [FLAT], [FLAT]]).trade(0, Params(), FREE)
    assert t["buy"] == 101


def test_stop_wins_when_bar_touches_both():
    t = tape([[FLAT, (100, 108, 95, 100)]]).trade(0, Params(), FREE)
    assert t["reason"] == "stop" and t["net"] == pytest.approx(-0.04)
    assert t["ambiguous"] and t["net_best"] == pytest.approx(0.04)


def test_no_entry_when_next_open_is_already_below_stop():
    assert tape([[FLAT, (95, 99, 95, 98)], [FLAT], [FLAT], [FLAT]]).trade(0, Params(), FREE) is None


def test_gap_through_stop_fills_at_open():
    t = tape([[FLAT, FLAT], [(92, 93, 91, 92)]]).trade(0, Params(), FREE)
    assert t["net"] == pytest.approx(-0.08)


def test_targets_are_half_and_half():
    t = tape([[FLAT, FLAT, (100, 104.5, 100, 104), (104, 107.5, 104, 107)]]).trade(0, Params(), FREE)
    assert t["reason"] == "target_2" and t["net"] == pytest.approx(0.055)


def test_time_stop_after_two_days_without_target():
    t = tape([[FLAT, FLAT], [FLAT], [(101, 101, 101, 101)], [FLAT]]).trade(0, Params(), FREE)
    assert t["reason"] == "time" and t["exit_date"] == "2026-03-04"
    assert t["net"] == pytest.approx(0.01)


def test_remaining_half_exits_at_max_hold():
    up = (104, 104, 104, 104)
    t = tape([[FLAT, up]] + [[up]] * 6).trade(0, Params(), FREE)
    assert t["reason"] == "time" and t["exit_date"] == "2026-03-07"


def test_no_fill_at_limit_up_and_no_result_when_unfinished():
    assert tape([[FLAT, (110, 110, 110, 110)]]).trade(0, Params(), FREE) is None
    assert tape([[FLAT, FLAT]]).trade(0, Params(), FREE) is None


def test_dividend_is_credited_when_held_over_ex_date():
    tp = tape([[FLAT, FLAT], [(98, 98, 98, 98)], [(98, 98, 98, 98)]])
    tp.dividends = {"2026-03-03": 2.0}
    assert tp.trade(0, Params(), FREE)["net"] == pytest.approx(0.0)


def test_one_entry_per_day_and_no_overlap():
    tp = tape([[FLAT] * 4] * 8)
    days = set(tp.days)
    got = simulate({"9999": tp}, Params(), FREE, days)
    assert got["date"].is_unique
    assert (got["entry_date"].iloc[1:].to_numpy() > got["exit_date"].iloc[:-1].to_numpy()).all()


# ── 前視偏差 ──────────────────────────────────────────────────────────────────

def synthetic_stock(seed=0, n_days=30, minutes=5):
    rng = np.random.default_rng(seed)
    bars, daily, chips, price = [], [], [], 100.0
    for n in range(n_days + 25):
        day = datetime(2026, 1, 5, 9, 0, tzinfo=TW_TZ) + timedelta(days=n)
        iso = day.strftime("%Y-%m-%d")
        if n >= 25:
            for k in range(270 // minutes):
                o = price
                price = float(np.clip(price * (1 + rng.normal(0, 0.002)), 60, 160))
                bars.append({"ts": pd.Timestamp(day + timedelta(minutes=k * minutes)), "date": iso,
                             "open": o, "high": max(o, price) * 1.001, "low": min(o, price) * 0.999,
                             "close": price, "volume": float(rng.integers(5e4, 5e5))})
        daily.append({"date": iso, "close": price, "volume": 1.2e7})
        chips.append({"date": iso, "foreign": float(rng.normal(0, 500)), "trust": 10.0})
    return {"bars": pd.DataFrame(bars), "daily": pd.DataFrame(daily), "chips": pd.DataFrame(chips),
            "dividends": pd.DataFrame(columns=["date", "amount"])}


def test_daily_context_excludes_same_day():
    daily = pd.DataFrame({"date": [f"2026-01-{d:02d}" for d in range(1, 26)],
                          "close": np.arange(25.0), "volume": np.arange(25) * 1000.0})
    chips = pd.DataFrame({"date": daily["date"], "foreign": np.arange(25.0), "trust": 0.0})
    c = daily_contexts(daily, chips, ["2026-01-22"])["2026-01-22"]
    assert c["prev_close"] == 20
    assert c["avg_volume_5d"] == pytest.approx(np.mean([16, 17, 18, 19, 20]))
    assert c["foreign_net_5d"] == 16 + 17 + 18 + 19 + 20


def test_same_time_volume_uses_previous_days_only():
    bars = pd.DataFrame([{"ts": pd.Timestamp(2026, 1, d, 9, 5 * k, tz=TW_TZ), "date": f"2026-01-{d:02d}",
                          "volume": d * 1000.0} for d in range(1, 8) for k in range(2)])
    got = same_time_volume(bars)
    assert np.isnan(got[:10]).all()
    assert got[10:12] == pytest.approx([3, 6]) and got[12:] == pytest.approx([4, 8])


def test_align_close_uses_auction_price_but_ignores_rebased_series():
    bars = pd.DataFrame({"ts": [pd.Timestamp(2026, 1, d, 13, 25, tz=TW_TZ) for d in (5, 6)],
                         "date": ["2026-01-05", "2026-01-06"], "high": 100.0, "low": 100.0, "close": 100.0})
    out = align_close(bars, pd.DataFrame({"date": ["2026-01-05", "2026-01-06"], "close": [101.0, 50.0]}))
    assert out["close"].tolist() == [101.0, 100.0] and out["high"].tolist() == [101.0, 100.0]


def test_trade_across_capital_reduction_gap_is_discarded():
    assert tape([[FLAT, FLAT], [(150, 150, 150, 150)]]).trade(0, Params(), FREE) is None


def test_changing_the_future_does_not_change_past_scores():
    d = synthetic_stock()
    before = replay_stock("9999", d, 5)
    cut = 54 * 10 + 20
    d["bars"].loc[cut:, ["open", "high", "low", "close"]] *= 1.05
    after = replay_stock("9999", d, 5)
    pd.testing.assert_series_equal(before["prod_score"][:cut], after["prod_score"][:cut])


@pytest.mark.parametrize("minutes", [5, 60])
def test_default_rescore_matches_production_score(minutes):
    feat = replay_stock("9999", synthetic_stock(minutes=minutes if minutes == 5 else 54), minutes)
    assert np.abs(rescore(feat, Params()) - feat["prod_score"].to_numpy()).max() < 0.15
    assert (feat["c_obi"] == 50).all()          # K 線沒有五檔，必須維持中性


# ── 調參流程 ──────────────────────────────────────────────────────────────────

def test_split_has_embargo_and_no_overlap():
    days = [f"d{i:03d}" for i in range(100)]
    a, b = split_days(days)
    assert len(a) == 60 and b[0] == "d065" and not set(a) & set(b)


def test_bootstrap_resamples_days_not_trades():
    """同一天的 100 筆相同交易只算一個觀察值，區間不能因此變窄。"""
    few = pd.DataFrame({"date": ["a", "b", "c", "d"], "net": [0.1, -0.1, 0.1, -0.1]})
    many = pd.concat([few] * 100)
    assert day_bootstrap(few) == pytest.approx(day_bootstrap(many))


def test_grid_contains_prior_and_never_drops_untestable_obi():
    names = [n for n, _ in grid()]
    assert "prior|prior|70" in names and len(names) == len(set(names))
    assert not any("no_obi" in n for n in names)


def test_tune_marks_small_samples_ineligible():
    tp = {"9999": tape([[FLAT] * 3] * 8)}
    assert not tune(tp, FREE, tp["9999"].days, 1000, 1)["eligible"].any()


def test_verdict_requires_positive_lower_bound_and_beating_baseline():
    ok = {"trades": 100, "days": 30, "ci_low": 0.001, "excess": 0.001}
    assert verdict(ok) == "adopt"
    assert verdict({**ok, "ci_low": -0.001}) == "reject"
    assert verdict({**ok, "excess": -0.001}) == "reject"
    assert verdict({**ok, "days": 3}) == "insufficient"


def test_run_backtest_end_to_end_on_synthetic_data():
    tapes = {}
    for s in range(3):
        sid = str(9000 + s)
        tapes[sid] = StockTape(sid, replay_stock(sid, synthetic_stock(seed=s, n_days=40), 5))
    r = run_backtest(tapes, "5m")
    assert r["tune_period"][1] < r["validation_period"][0]
    assert r["configs_tried"] == len(grid()) and len(r["vetoes"]) == len(VETOES)


def test_fidelity_of_identical_tapes_is_perfect():
    tapes = {"9999": StockTape("9999", replay_stock("9999", synthetic_stock(), 5))}
    r = fidelity(tapes, tapes)
    assert r["correlation"] == pytest.approx(1) and r["mean_abs_diff"] == 0
    assert r["prior_1m"] == r["prior_5m"]


# ── 資料解析 ──────────────────────────────────────────────────────────────────

def test_parse_yahoo_chart_and_session_filter():
    base = int(datetime(2026, 3, 2, 8, 55, tzinfo=TW_TZ).timestamp())
    ts = [base + 300 * k for k in range(3)] + [int(datetime(2026, 3, 2, 13, 30, tzinfo=TW_TZ).timestamp())]
    v = [1.0, 2.0, None, 4.0]
    out = D.parse_yahoo_chart({"chart": {"result": [{
        "timestamp": ts, "indicators": {"quote": [{k: v for k in ("open", "high", "low", "close", "volume")}]},
        "events": {"dividends": {"x": {"date": base, "amount": 3.5}}}}]}})
    bars = D.clean_intraday(out["bars"], 5)
    assert bars["ts"].dt.strftime("%H:%M").tolist() == ["09:00"]
    assert out["dividends"].iloc[0].to_dict() == {"date": "2026-03-02", "amount": 3.5}
    assert D.parse_yahoo_chart({"chart": {"result": None}})["bars"].empty


def test_parse_institutional_converts_shares_to_lots():
    rows = [{"date": "2026-03-02", "name": n, "buy": b, "sell": 0} for n, b in
            (("Foreign_Investor", 5000), ("Investment_Trust", 2000), ("Dealer_self", 9000))]
    assert D.parse_institutional(rows).iloc[0].to_dict() == {
        "date": "2026-03-02", "foreign": 5.0, "trust": 2.0}


def test_universe_uses_only_days_before_sample_and_skips_etf(monkeypatch):
    asked = []

    def fake(url, params, **_):
        asked.append(params["date"])
        return {"tables": [{"fields": ["證券代號", "成交金額"],
                            "data": [["0050", "9,999"], ["2330", "500"], ["1101", "10"], ["030001", "99"]]}]}
    monkeypatch.setattr(D, "_get_json", fake)
    monkeypatch.setattr(D.time, "sleep", lambda s: None)
    assert D.select_universe(datetime(2026, 3, 2).date(), 2) == ["2330", "1101"]
    assert max(asked) < "20260302"
