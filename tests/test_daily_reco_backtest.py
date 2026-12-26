"""每日推薦回測：公布時點、成交規則、停止進場線。全部用合成資料，不連網。"""

import json

import numpy as np
import pandas as pd
import pytest

from backtest.daily_reco import rebuild as rb
from backtest.daily_reco.simulate import (
    COMMISSION, SLIPPAGE, TAX, Market, Rule, gate_warning, run_account, select, summarize_path,
)


def _panel(closes, opens=None):
    idx = pd.bdate_range("2024-01-01", periods=len(closes))
    c = pd.Series(closes, idx, dtype=float)
    o = pd.Series(opens if opens is not None else closes, idx, dtype=float)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.1, "low": np.minimum(o, c) - 0.1,
                         "close": c, "volume": 1e6, "adj": c, "k": 1.0})


def _market(**stocks):
    panel = {s: _panel(*v) if isinstance(v, tuple) else _panel(v) for s, v in stocks.items()}
    return Market(panel, next(iter(panel.values())).index)


@pytest.mark.parametrize("quarter_end,usable", [
    ("2024-03-31", "2024-05-16"), ("2024-06-30", "2024-08-15"),
    ("2024-09-30", "2024-11-15"), ("2024-12-31", "2025-04-01"),
])
def test_financials_not_usable_before_deadline(quarter_end, usable):
    assert rb.financial_available(pd.Timestamp(quarter_end)) == pd.Timestamp(usable)


def test_asof_fetcher_hides_unpublished_data(tmp_path):
    (tmp_path / "fm").mkdir()
    (tmp_path / "fm" / "TaiwanStockFinancialStatements_1.json").write_text(
        json.dumps([["2023-12-31", "EPS", 1.0], ["2024-03-31", "EPS", 9.0]]))
    (tmp_path / "fm" / "TaiwanStockMonthRevenue_1.json").write_text(
        json.dumps([["2024-04-01", 100], ["2024-05-01", 200]]))
    f = rb.AsOfDataFetcher(rb.Store(str(tmp_path)), {})
    f.as_of = pd.Timestamp("2024-05-08")
    assert f._fm_request("TaiwanStockFinancialStatements", "1", "2020-01-01")["value"].tolist() == [1.0]
    assert f._fm_request("TaiwanStockMonthRevenue", "1", "2020-01-01")["revenue"].tolist() == [100]
    f.as_of = pd.Timestamp("2024-05-16")
    assert f._fm_request("TaiwanStockFinancialStatements", "1", "2020-01-01")["value"].tolist() == [1.0, 9.0]


def test_universe_uses_turnover_and_price_cap():
    day = pd.Timestamp("2024-01-02")
    close = pd.DataFrame({"A": [100.0], "B": [3000.0], "C": [50.0], "D": [100.0]}, index=[day])
    volume = pd.DataFrame({"A": [2e7], "B": [1e8], "C": [1e8], "D": [6e5]}, index=[day])
    assert rb.universe_on(close, volume, day).index.tolist() == ["C", "A"]   # B 超過股價上限、D 成交值不足


def test_buys_next_open_and_charges_costs():
    m = _market(A=([100, 110, 110, 110], [100, 105, 110, 110]))
    rule = Rule(position_pct=0.5, exposure_pct=1.0, max_hold_days=1, stop_loss=None)
    eq, trades, _ = run_account({0: [0]}, m, rule, 1_000_000, 0, 3)
    assert eq[0] == 1_000_000
    expected = 110 * (1 - SLIPPAGE) * (1 - COMMISSION - TAX) / (105 * (1 + SLIPPAGE) * (1 + COMMISSION)) - 1
    assert trades == [pytest.approx(expected)]


def test_stop_loss_exits_at_following_open():
    m = _market(A=([100, 100, 87, 80, 80], [100, 100, 95, 82, 80]))
    _, trades, _ = run_account({0: [0]}, m, Rule(), 1_000_000, 0, 4)
    assert len(trades) == 1 and trades[0] == pytest.approx(82 / 100 - 1, abs=0.01)


def test_exposure_cap_limits_positions():
    m = _market(**{s: [100] * 4 for s in "ABCDEFGH"})
    eq, _, _ = run_account({0: list(range(8))}, m, Rule(), 1_000_000, 0, 3)
    fee = 600_000 * (COMMISSION + SLIPPAGE)
    assert eq[-1] == pytest.approx(1_000_000 - fee, rel=1e-4)       # 只買 6 檔 × 10%


def test_halt_stops_new_entries():
    m = _market(A=[100, 100, 80, 80, 80, 80], B=[100, 100, 100, 100, 100, 200])
    rule = Rule(position_pct=0.6, exposure_pct=2.0, stop_loss=None)   # 上限放寬，只看停止線
    _, _, halted = run_account({0: [0]}, m, rule, 1_000_000, 0, 5, halt_drawdown=0.10)
    assert halted == 2
    stopped, _, _ = run_account({0: [0], 3: [1]}, m, rule, 1_000_000, 0, 5, halt_drawdown=0.10)
    going, _, _ = run_account({0: [0], 3: [1]}, m, rule, 1_000_000, 0, 5)
    assert going[-1] > stopped[-1]


def test_select_applies_both_thresholds_and_gate():
    d1, d2 = pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")
    scores = pd.DataFrame({"date": [d1, d1, d1, d2], "stock_id": list("ABCA"),
                           "base": [70, 65, 59, 80], "final": [61, 59, 70, 75]})
    warning = pd.Series({d1: False, d2: True})
    assert select(scores, Rule(), warning) == {d1: ["A"]}
    assert select(scores, Rule(gate=False), warning) == {d1: ["A"], d2: ["A"]}


def test_gate_matches_live_rule():
    idx = pd.bdate_range("2024-01-01", periods=62)
    up = pd.Series(np.linspace(100, 130, 62), idx)
    assert not gate_warning(up).iloc[-1]
    up.iloc[-1] = up.iloc[-2] * 0.98
    assert gate_warning(up).iloc[-1]


def test_path_summary_orders_halt_and_goal():
    out = {2: []}
    summarize_path(np.array([1, 0.89, 1.2]), ((2, 0.1),), 0.10, out)
    end, touched, halt_first, mdd = out[2][0]
    assert end == pytest.approx(0.2) and touched and halt_first and mdd == pytest.approx(-0.11)
