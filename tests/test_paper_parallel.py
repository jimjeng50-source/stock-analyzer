"""
tests/test_paper_parallel.py
強勢股訊號、兩本帳並行與 0050 對照（不打網路）
"""

import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import config
import jobs
from screener.recommendation_db import RecommendationDB
from trading import compare, engine, momentum
from trading.paper_broker import PaperBroker

DAYS = pd.bdate_range("2025-11-03", "2026-03-03")       # 最後兩天是週一、週二
MON, TUE = DAYS[-2], DAYS[-1]


def _bars(daily_pct, days=DAYS):
    close = 100 * np.cumprod(np.full(len(days), 1 + daily_pct / 100))
    return pd.DataFrame({"date": days, "open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": 1_000_000})


def _universe(ids):
    return pd.DataFrame({"stock_id": ids, "stock_name": [f"股票{i}" for i in ids]})


def _evening(day):
    return datetime.combine(day.date(), datetime.min.time()).replace(hour=23)


@pytest.fixture
def db(tmp_path):
    return RecommendationDB(db_path=str(tmp_path / "m.db"))


@pytest.fixture
def market(monkeypatch):
    """7 檔股票，漲勢由弱到強；大盤緩漲。"""
    ids = [f"110{i}" for i in range(7)]
    bars = {sid: _bars(-0.6 + 0.2 * i) for i, sid in enumerate(ids)}
    state = {"index": pd.Series(np.linspace(100, 110, len(DAYS)), index=DAYS), "bars": bars,
             "universe": _universe(ids)}
    monkeypatch.setattr(momentum, "fetch_index", lambda: state["index"])
    monkeypatch.setattr(momentum, "fetch_universe", lambda: state["universe"])
    monkeypatch.setattr(momentum, "fetch_bars", lambda ids, start, end: state["bars"])
    return state


class TestGate:
    def test_open_when_rising(self):
        assert momentum.market_block_reason(pd.Series(np.linspace(100, 110, 80))) == ""

    def test_blocks_one_day_drop(self):
        s = pd.Series([100.0] * 40 + [120.0] * 40 + [118.2])
        assert "單日下跌" in momentum.market_block_reason(s)          # 恰為 -1.5%，仍在季線上

    def test_blocks_below_ma60(self):
        assert "季線" in momentum.market_block_reason(pd.Series(np.linspace(110, 100, 80)))

    def test_blocks_when_history_is_short(self):
        assert "資料不足" in momentum.market_block_reason(pd.Series([100.0] * 59))


class TestSignals:
    def test_saves_strongest_five(self, db, market):
        assert momentum.save_signals(db, _evening(TUE)) == []
        recs = db.get_recommendations(TUE.date())
        assert len(recs) == 5
        scores = [r["total_score"] for r in sorted(recs, key=lambda r: r["rank"])]
        assert scores == sorted(scores, reverse=True)
        assert "1100" not in {r["stock_id"] for r in recs}

    def test_gate_saves_nothing(self, db, market):
        market["index"] = market["index"][::-1].set_axis(DAYS)
        assert "不進場" in momentum.save_signals(db, _evening(TUE))[0]
        assert db.get_recommendations(TUE.date()) == []

    def test_unfinished_day_is_not_used(self, db, market):
        # 週二上午執行：週二的 K 棒尚未收盤，只能用到週一
        momentum.save_signals(db, _evening(TUE).replace(hour=10))
        assert db.get_recommendations(TUE.date()) == []
        rec = db.get_recommendations(MON.date())[0]
        bars = market["bars"][rec["stock_id"]].set_index("date")
        assert rec["current_price"] == pytest.approx(bars.loc[MON, "close"], abs=0.01)

    def test_stock_without_todays_bar_is_skipped(self, db, market):
        market["bars"]["1106"] = market["bars"]["1106"].iloc[:-1]
        momentum.save_signals(db, _evening(TUE))
        assert "1106" not in {r["stock_id"] for r in db.get_recommendations(TUE.date())}

    def test_fake_holiday_bars_are_dropped(self):
        bars = {sid: _bars(0.1) for sid in ("1101", "1102", "1103")}
        for df in bars.values():
            df.loc[10, "volume"] = 0                   # 全部沒成交：休市日
        bars["1101"].loc[20, "volume"] = 0             # 只有一檔沒成交：停牌，保留日期
        cleaned = momentum.drop_holidays(bars)
        assert all(len(df) == len(DAYS) - 1 and DAYS[10] not in set(df["date"]) for df in cleaned.values())

    def test_data_failure_means_no_entry(self, db, market, monkeypatch):
        def boom():
            raise RuntimeError("連線失敗")
        monkeypatch.setattr(momentum, "fetch_index", boom)
        assert "今日不進場" in momentum.save_signals(db, _evening(TUE))[0]

    def test_stale_index_is_reported(self, db, market):
        market["index"] = market["index"].iloc[:-1]
        assert MON.date().isoformat() in momentum.save_signals(db, _evening(TUE))[0]

    def test_universe_excludes_etf(self, monkeypatch):
        df = _universe(["0050", "00878", "2330"]).assign(last_price=100.0, market_cap_b=50.0, avg_volume_k=9999)
        monkeypatch.setattr("screener.universe.UniverseManager.get_universe", lambda self: df)
        assert momentum.fetch_universe()["stock_id"].tolist() == ["2330"]

    def test_five_picks_fill_the_account(self, db, market):
        settings = config.get_paper_settings("momentum")
        broker = PaperBroker(settings, db)
        momentum.save_signals(db, _evening(TUE))
        result = engine.run(broker, settings, _evening(TUE), get_prices=lambda s, d: pd.DataFrame())
        assert len(result.new_orders) == 5 and not result.rejected
        assert broker.get_account().available_cash >= 0


class TestSettings:
    def test_momentum_overrides_only_its_own_keys(self):
        reco, mom = config.get_paper_settings(), config.get_paper_settings("momentum")
        assert {k for k in reco if reco[k] != mom[k]} == {
            "max_position_pct", "max_total_exposure_pct", "max_holding_days", "min_order_amount"}
        assert mom["initial_capital"] == 3_000_000 and mom["max_total_loss_pct"] == 10

    def test_committed_file_matches_overrides(self):
        with open(config.PAPER_MOMENTUM_SETTINGS_PATH, encoding="utf-8") as f:
            assert json.load(f) == config.PAPER_MOMENTUM_OVERRIDES

    def test_bad_momentum_file_raises(self, monkeypatch, tmp_path):
        path = tmp_path / "m.json"
        path.write_text('{"max_holding": 20}')
        monkeypatch.setattr(config, "PAPER_MOMENTUM_SETTINGS_PATH", str(path))
        with pytest.raises(ValueError):
            config.get_paper_settings("momentum")
        config.get_paper_settings()                    # 每日推薦不受影響


def _summary(points, closed=()):
    from types import SimpleNamespace
    return {"equity": pd.DataFrame(points, columns=["as_of_date", "equity"]),
            "closed": pd.DataFrame(closed, columns=["exit_date", "realized_pnl"]),
            "halted": False, "account": SimpleNamespace(initial_capital=1000.0)}


NO_COST = {"slippage_pct": 0, "commission_rate_pct": 0}


class TestCompare:
    def _bench(self, start):
        return pd.DataFrame({"Open": [90.0, 100.0, 110.0], "Close": [95.0, 110.0, 99.0]},
                            index=["2026-03-02", "2026-03-03", "2026-03-04"])

    def test_common_start_and_bench_entry(self):
        # 每日推薦先跑了一天且已賺 10%；比較要從兩本帳都有的 3/2 起算
        c = compare.build({
            "reco": _summary([("2026-02-27", 1000), ("2026-03-02", 1100), ("2026-03-04", 1210)],
                             [("2026-03-02", 100), ("2026-03-04", 110)]),
            "momentum": _summary([("2026-03-02", 1000), ("2026-03-03", 800), ("2026-03-04", 900)]),
        }, NO_COST, "2026-03-04", self._bench)
        reco, mom, bench = c["rows"]
        assert c["start"] == "2026-03-02" and c["end"] == "2026-06-02" and not c["done"]
        assert reco["return_pct"] == pytest.approx(10) and reco["trades"] == 1
        assert mom["return_pct"] == pytest.approx(-10) and mom["mdd_pct"] == pytest.approx(-20)
        assert bench["return_pct"] == pytest.approx(-1)            # 3/3 開盤 100 買進，3/4 收 99
        assert bench["mdd_pct"] == pytest.approx(-10)

    def test_frozen_after_three_months(self):
        s = _summary([("2026-03-02", 1000), ("2026-06-02", 1200), ("2026-06-03", 500)])
        c = compare.build({"reco": s, "momentum": s}, NO_COST, "2026-06-03", self._bench)
        assert c["done"] and c["rows"][0]["return_pct"] == pytest.approx(20)
        assert "已滿" in compare.format_message(c)

    def test_bench_costs(self):
        eq = compare.bench_equity(self._bench(""), "2026-03-02", "2026-03-03", 1000,
                                  {"slippage_pct": 0.1, "commission_rate_pct": 0.1425})
        assert eq.iloc[-1] == pytest.approx(1100 / (1.001 * 1.001425))

    def test_missing_bench_is_reported(self):
        def boom(start):
            raise RuntimeError("x")
        s = _summary([("2026-03-02", 1000)])
        c = compare.build({"reco": s, "momentum": s}, NO_COST, "2026-03-02", boom)
        assert len(c["rows"]) == 2 and "0050" in compare.format_message(c)


class TestJob:
    @pytest.fixture
    def sent(self, tmp_path, monkeypatch, market):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("utils.tz.now_tw", lambda: _evening(TUE))
        monkeypatch.setattr(compare, "fetch_bench", lambda start: pd.DataFrame(columns=["Open", "Close"]))
        messages = []
        monkeypatch.setattr("alerts.notifier.Notifier.send_telegram",
                            lambda self, message, chat_id=None: messages.append(message) or True)
        return messages

    def test_ledgers_are_separate(self, sent, tmp_path):
        reco_db = RecommendationDB(str(tmp_path / "data" / "recommendations.db"))
        reco_db.save_recommendations(TUE.date(), [{
            "rank": 1, "stock_id": "9999", "stock_name": "甲", "total_score": 70,
            "recommendation": "買進", "current_price": 50.0}])
        assert jobs.job_paper_trade() == 0
        orders = {}
        for key, info in config.PAPER_STRATEGIES.items():
            broker = PaperBroker(config.get_paper_settings(key), RecommendationDB(info["db"]))
            orders[key] = {o.stock_id for o in broker.get_pending_orders()}
        assert orders["reco"] == {"9999"}
        assert len(orders["momentum"]) == 5 and "9999" not in orders["momentum"]
        assert len(reco_db.get_recommendations(TUE.date())) == 1   # 強勢股不寫入每日推薦
        assert len(sent) == 3 and "並行模擬比較" in sent[2]
        names = {p.name for p in (tmp_path / "reports").iterdir()}
        assert {"paper_trading.md", "paper_momentum.md", "paper_compare.md", "paper_compare.csv"} <= names

    def test_one_failure_does_not_stop_the_other(self, sent, monkeypatch):
        def boom(db, now):
            raise RuntimeError("壞掉")
        monkeypatch.setattr(momentum, "save_signals", boom)
        assert jobs.job_paper_trade() == 1
        assert "每日推薦" in sent[0] and "未連接券商" in sent[0]
        assert "強勢股" in sent[1] and "執行失敗" in sent[1]
