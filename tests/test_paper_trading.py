"""
tests/test_paper_trading.py
模擬下單流程測試（不打網路，價格由假資料提供）
"""

import json
from datetime import date, datetime

import pandas as pd
import pytest

import config
import jobs
from screener.recommendation_db import RecommendationDB
from trading import engine, report
from trading.broker import BUY, FILLED, PENDING, Account, Bar, OrderRequest, Position
from trading.paper_broker import PaperBroker
from trading.risk import check_buy, check_exit, loss_floor

# 2026-03-02 是週一
MON, TUE, WED, THU, FRI = (f"2026-03-0{d}" for d in range(2, 7))
NO_COST = {"commission_rate_pct": 0, "min_commission": 0, "tax_rate_pct": 0, "slippage_pct": 0}


def _settings(**overrides):
    return {**config.PAPER_TRADING_DEFAULTS, "initial_capital": 1_000_000, **overrides}


def _evening(day):
    return datetime.fromisoformat(f"{day}T17:30:00")


def _recommend(db, day, stock_id="2330", price=100.0, rank=1, label="買進"):
    db.save_recommendations(date.fromisoformat(day), [{
        "rank": rank, "stock_id": stock_id, "stock_name": f"股票{stock_id}",
        "total_score": 70, "recommendation": label, "current_price": price,
    }])


def _prices(**by_stock):
    """_prices(s2330=[(日期, 開, 高, 低, 收), ...]) → get_prices 函式"""
    frames = {k[1:]: pd.DataFrame(v, columns=["date", "open", "high", "low", "close"])
              for k, v in by_stock.items()}
    return lambda stock_id, days: frames.get(stock_id, pd.DataFrame())


@pytest.fixture
def db(tmp_path):
    return RecommendationDB(db_path=str(tmp_path / "rec.db"))


def _account(**kw):
    base = dict(initial_capital=1_000_000, cash=1_000_000, reserved=0,
                market_value=0, realized_pnl=0, unrealized_pnl=0)
    return Account(**{**base, **kw})


# ── 風控 ───────────────────────────────────────────────────────────────────────

class TestCheckBuy:
    def test_position_cap(self):
        d = check_buy(100, _account(), False, _settings(**NO_COST))
        assert d.quantity == 1000                      # 10% × 100 萬 / 100 元

    def test_cap_includes_costs(self):
        s = _settings()
        qty = check_buy(100, _account(), False, s).quantity
        broker_cost = qty * 100.1 * (1 + 0.001425)
        assert 99_000 < broker_cost <= 100_000

    def test_total_exposure_leaves_partial_room(self):
        # 已曝險 55%（持股 50%＋待成交 5%），只剩 5% 額度
        a = _account(cash=500_000, market_value=500_000, reserved=50_000)
        assert check_buy(100, a, False, _settings(**NO_COST)).quantity == 500

    def test_total_exposure_full(self):
        a = _account(cash=400_000, market_value=600_000)
        d = check_buy(100, a, False, _settings())
        assert not d.approved and "總曝險" in d.reason

    def test_cash_limit(self):
        a = _account(cash=30_000, market_value=970_000)
        s = _settings(max_total_exposure_pct=100, **NO_COST)
        assert check_buy(100, a, False, s).quantity == 300

    def test_round_lot_too_expensive(self):
        d = check_buy(395.5, _account(), False, _settings(lot_size=1000))
        assert not d.approved and "單檔上限" in d.reason

    @pytest.mark.parametrize("price", [None, 0, float("nan")])
    def test_invalid_price(self, price):
        assert not check_buy(price, _account(), False, _settings()).approved

    def test_held_and_disabled(self):
        assert not check_buy(100, _account(), True, _settings()).approved
        assert not check_buy(100, _account(), False, _settings(enabled=False)).approved


class TestCheckExit:
    def _pos(self, close, last_date=TUE):
        return Position(1, "2330", "台積電", 1000, MON, 100.0, 100_000, last_date, close)

    def test_stop_loss_boundary(self):
        assert check_exit(self._pos(88.01), _settings()) == ""
        assert "停損" in check_exit(self._pos(88.0), _settings())

    def test_max_holding(self):
        assert check_exit(self._pos(100, "2026-04-30"), _settings()) == ""
        assert "持有滿 60 天" in check_exit(self._pos(100, "2026-05-01"), _settings())


# ── 流程 ───────────────────────────────────────────────────────────────────────

class TestEngine:
    def test_signal_fills_at_next_open(self, db):
        s = _settings(**NO_COST)
        broker = PaperBroker(s, db)
        _recommend(db, MON)
        bars = [(MON, 90, 101, 89, 100)]
        r = engine.run(broker, s, _evening(MON), _prices(s2330=bars))
        assert [o.status for o in r.new_orders] == [PENDING]
        assert broker.get_positions() == []

        bars.append((TUE, 98, 105, 97, 104))
        r = engine.run(broker, s, _evening(TUE), _prices(s2330=bars))
        assert [o.fill_date for o in r.filled] == [TUE]
        pos, = broker.get_positions()
        assert (pos.entry_price, pos.last_close, pos.quantity) == (98, 104, 1000)
        assert broker.get_account().equity == pytest.approx(1_006_000)

    def test_rerun_is_idempotent(self, db):
        s = _settings()
        broker = PaperBroker(s, db)
        _recommend(db, MON)
        prices = _prices(s2330=[(MON, 100, 100, 99, 100), (TUE, 100, 101, 99, 100)])
        engine.run(broker, s, _evening(MON), prices)
        engine.run(broker, s, _evening(MON), prices)
        engine.run(broker, s, _evening(TUE), prices)
        before = broker.get_account()
        r = engine.run(broker, s, _evening(TUE), prices)
        assert not (r.filled or r.new_orders or r.rejected)
        assert broker.get_account() == before
        assert len(report.load_summary(broker)["equity"]) == 2

    def test_stop_loss_sells_next_open_and_books_costs(self, db):
        s = _settings()
        broker = PaperBroker(s, db)
        _recommend(db, MON)
        prices = _prices(s2330=[(TUE, 100, 100, 99, 100), (WED, 90, 90, 80, 85),
                                (THU, 84, 86, 83, 86)])
        engine.run(broker, s, _evening(MON), prices)
        engine.run(broker, s, _evening(WED), prices)
        sell, = broker.get_pending_orders()
        assert "停損" in sell.reason and sell.decision_date == WED

        engine.run(broker, s, _evening(THU), prices)
        assert broker.get_positions() == []
        qty = sell.quantity
        buy_amount, sell_amount = qty * 100.1, qty * 83.92
        expected = (sell_amount * (1 - 0.001425 - 0.003)) - buy_amount * 1.001425
        account = broker.get_account()
        assert account.realized_pnl == pytest.approx(expected)
        assert account.equity == pytest.approx(1_000_000 + expected)

    def test_catch_up_equals_daily_runs(self, tmp_path):
        """排程漏跑後補跑，結果與每天跑相同。"""
        prices = _prices(s2330=[(TUE, 100, 100, 99, 100), (WED, 90, 90, 80, 85),
                                (THU, 84, 86, 83, 86), (FRI, 86, 90, 85, 90)])
        s, accounts = _settings(), []
        for name, days in (("daily", (MON, TUE, WED, THU, FRI)), ("gap", (MON, FRI))):
            broker = PaperBroker(s, RecommendationDB(db_path=str(tmp_path / f"{name}.db")))
            _recommend(broker.db, MON)
            for day in days:
                engine.run(broker, s, _evening(day), prices)
            accounts.append(broker.get_account())
        assert accounts[0] == accounts[1]
        assert accounts[0].realized_pnl < 0

    def test_total_exposure_across_signals(self, db):
        s = _settings(max_position_pct=25, **NO_COST)
        broker = PaperBroker(s, db)
        for i in range(4):
            _recommend(db, MON, stock_id=f"110{i}", rank=i + 1)
        r = engine.run(broker, s, _evening(MON), _prices())
        assert [o.quantity for o in r.new_orders] == [2500, 2500, 1000]   # 25+25+10＝60%
        assert len(r.rejected) == 1 and "總曝險" in r.rejected[0].note
        assert broker.get_account().exposure == pytest.approx(600_000)

    def test_ignores_backfill_and_stale_signals(self, db):
        s = _settings()
        _recommend(db, FRI, stock_id="1101", label=engine.BACKFILL_LABEL)
        _recommend(db, MON, stock_id="1102")
        r = engine.run(PaperBroker(s, db), s, _evening(FRI), _prices())
        assert not (r.new_orders or r.rejected)

    def test_after_midnight_run_still_catches_next_open(self, db):
        """GitHub Actions 常延遲到台灣時間隔日凌晨才跑，仍應以當天開盤成交。"""
        s = _settings(**NO_COST)
        broker = PaperBroker(s, db)
        _recommend(db, MON)
        r = engine.run(broker, s, datetime.fromisoformat(f"{TUE}T00:40:00"), _prices())
        assert r.as_of_date == MON and r.new_orders[0].decision_date == MON
        r = engine.run(broker, s, _evening(TUE), _prices(s2330=[(TUE, 100, 101, 99, 100)]))
        assert r.filled[0].fill_date == TUE

    def test_intraday_run_ignores_partial_bar(self, db):
        s = _settings()
        broker = PaperBroker(s, db)
        _recommend(db, MON)
        prices = _prices(s2330=[(TUE, 100, 101, 99, 100)])
        engine.run(broker, s, _evening(MON), prices)
        r = engine.run(broker, s, datetime.fromisoformat(f"{TUE}T10:30:00"), prices)
        assert not r.filled

    def test_missing_prices_warns_and_keeps_order(self, db):
        s = _settings()
        broker = PaperBroker(s, db)
        _recommend(db, MON)
        engine.run(broker, s, _evening(MON), _prices())

        def boom(stock_id, days):
            raise RuntimeError("quota")
        r = engine.run(broker, s, _evening(TUE), boom)
        assert "2330" in r.warnings[0]
        assert len(broker.get_pending_orders()) == 1

    def test_expired_buy_is_cancelled(self, db):
        s = _settings()
        broker = PaperBroker(s, db)
        _recommend(db, MON)
        engine.run(broker, s, _evening(MON), _prices())
        r = engine.run(broker, s, _evening("2026-03-16"), _prices())
        assert len(r.cancelled) == 1 and broker.get_account().reserved == 0


class TestTotalLossLimit:
    def _run_to_loss(self, db, close, **overrides):
        """以 300 萬全數買進 100 元的股票，隔日收在 close。"""
        s = _settings(initial_capital=3_000_000, max_position_pct=100,
                      max_total_exposure_pct=100, stop_loss_pct=50, **NO_COST, **overrides)
        broker = PaperBroker(s, db)
        _recommend(db, MON)
        bars = [(TUE, 100, 100, close, close)]
        engine.run(broker, s, _evening(MON), _prices(s2330=bars))
        _recommend(db, TUE, stock_id="1101", price=50)
        return s, broker, bars, engine.run(broker, s, _evening(TUE), _prices(s2330=bars))

    def test_confirmed_numbers(self):
        s = config.get_paper_settings()
        assert loss_floor(s["initial_capital"], s) == pytest.approx(2_700_000)

    def test_just_above_limit_keeps_trading(self, db):
        _, broker, _, _ = self._run_to_loss(db, 90.01)
        assert not broker.is_halted()

    def test_halts_at_limit_and_keeps_position(self, db):
        s, broker, _, r = self._run_to_loss(db, 90)
        assert broker.get_account().equity == 2_700_000
        assert "總虧損" in r.rejected[0].note and not r.new_orders
        assert len(broker.get_positions()) == 1
        summary = report.load_summary(broker)
        assert "停止新進場" in report.format_message(r, summary, s)

    def test_recovery_does_not_resume_until_limit_raised(self, db):
        s, broker, bars, _ = self._run_to_loss(db, 90)
        bars.append((WED, 95, 120, 95, 120))
        engine.run(broker, s, _evening(WED), _prices(s2330=bars))
        assert broker.get_account().equity > 3_000_000 and broker.is_halted()
        assert not PaperBroker({**s, "max_total_loss_pct": 15}, db).is_halted()

    def test_halted_account_still_stops_out(self, db):
        s, broker, bars, _ = self._run_to_loss(db, 90)
        bars.append((WED, 60, 60, 45, 45))
        r = engine.run(broker, s, _evening(WED), _prices(s2330=bars))
        assert "停損" in r.new_orders[0].reason

    def test_halt_cancels_unfilled_buy(self, db):
        s, broker, bars, _ = self._run_to_loss(db, 95)
        broker.submit_order(OrderRequest("B9", "1102", "亞泥", BUY, 10, 50, TUE))
        bars.append((WED, 90, 90, 80, 80))
        r = engine.run(broker, s, _evening(WED), _prices(s2330=bars))
        assert [o.stock_id for o in r.cancelled] == ["1102"]


# ── 撮合 ───────────────────────────────────────────────────────────────────────

class TestPaperBroker:
    def _buy(self, broker, qty=1000, price=100.0):
        broker.open_account()
        broker.submit_order(OrderRequest("B1", "2330", "台積電", BUY, qty, price, MON))

    def test_limit_up_locked_buy_cancelled(self, db):
        broker = PaperBroker(_settings(), db)
        self._buy(broker)
        order, = broker.on_bar(Bar("2330", TUE, 110, 110, 110, 110, prev_close=100))
        assert "漲停" in order.note and broker.get_positions() == []

    def test_limit_down_locked_sell_waits(self, db):
        s = _settings(**NO_COST)
        broker = PaperBroker(s, db)
        self._buy(broker)
        broker.on_bar(Bar("2330", TUE, 100, 100, 85, 85, prev_close=100))
        broker.submit_order(OrderRequest("S1", "2330", "台積電", "sell", 1000, 85, TUE))
        assert broker.on_bar(Bar("2330", WED, 76.5, 76.5, 76.5, 76.5, prev_close=85)) == []
        order, = broker.on_bar(Bar("2330", THU, 70, 72, 69, 71, prev_close=76.5))
        assert order.status == FILLED and broker.get_account().realized_pnl == -30_000

    def test_gap_up_never_makes_cash_negative(self, db):
        broker = PaperBroker(_settings(initial_capital=100_000), db)
        self._buy(broker, qty=990)
        order, = broker.on_bar(Bar("2330", TUE, 109, 110, 108, 110, prev_close=100))
        assert 0 < order.quantity < 990
        assert broker.get_account().cash >= 0

    def test_initial_capital_fixed_after_opening(self, db):
        PaperBroker(_settings(), db).open_account()
        broker = PaperBroker(_settings(initial_capital=5_000_000), db)
        broker.open_account()
        assert broker.get_account().initial_capital == 1_000_000


# ── 設定與 job ─────────────────────────────────────────────────────────────────

class TestSettings:
    def _write(self, tmp_path, monkeypatch, text):
        path = tmp_path / "paper_settings.json"
        path.write_text(text, encoding="utf-8")
        monkeypatch.setattr(config, "PAPER_SETTINGS_PATH", str(path))

    def test_committed_file_matches_defaults(self):
        with open("data/paper_settings.json", encoding="utf-8") as f:
            assert set(json.load(f)) == set(config.PAPER_TRADING_DEFAULTS)
        config.get_paper_settings()                    # 內容合法

    def test_missing_file_uses_defaults(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config, "PAPER_SETTINGS_PATH", str(tmp_path / "none.json"))
        assert config.get_paper_settings() == config.PAPER_TRADING_DEFAULTS

    def test_partial_override_is_labelled(self, monkeypatch, tmp_path):
        self._write(tmp_path, monkeypatch, '{"stop_loss_pct": 8}')
        s = config.get_paper_settings()
        assert s["stop_loss_pct"] == 8 and s["max_position_pct"] == 10
        table = report.settings_table(s).set_index("設定")["狀態"]
        assert table[report.SETTING_LABELS["stop_loss_pct"]] == "已自訂"
        assert (table == "預設值").sum() == len(table) - 1

    @pytest.mark.parametrize("text", [
        "{", "[]", '{"stop_loss": 8}', '{"stop_loss_pct": -8}', '{"stop_loss_pct": "8"}',
        '{"max_position_pct": 150}', '{"lot_size": 0.5}', '{"enabled": "no"}',
        '{"slippage_pct": NaN}',
    ])
    def test_invalid_settings_raise(self, monkeypatch, tmp_path, text):
        self._write(tmp_path, monkeypatch, text)
        with pytest.raises(ValueError):
            config.get_paper_settings()


class TestJob:
    @pytest.fixture
    def sent(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setitem(config.PAPER_STRATEGIES["reco"], "db", str(tmp_path / "rec.db"))
        monkeypatch.setattr("trading.momentum.save_signals", lambda db, now: ["測試：無訊號"])
        monkeypatch.setattr("trading.compare.fetch_bench", lambda start: pd.DataFrame(columns=["Open", "Close"]))
        monkeypatch.setattr("utils.tz.now_tw", lambda: _evening(MON))
        messages = []
        monkeypatch.setattr("alerts.notifier.Notifier.send_telegram",
                            lambda self, message, chat_id=None: messages.append(message) or True)
        return messages

    def test_job_reports_same_numbers_everywhere(self, sent, tmp_path):
        db = RecommendationDB(db_path=str(tmp_path / "rec.db"))
        _recommend(db, MON)
        assert jobs.job_paper_trade() == 0
        assert "模擬下單" in sent[0] and "未連接券商" in sent[0] and "買進 2330" in sent[0]
        md = (tmp_path / "reports" / "paper_trading.md").read_text(encoding="utf-8")
        assert "3,000,000" in md and "3,000,000" in sent[0]
        assert "2330" in md and "預設值" in md
        assert (tmp_path / "reports" / "paper_trading_trades.csv").exists()

    def test_job_stops_on_bad_settings(self, sent, tmp_path):
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "paper_settings.json").write_text('{"stop_loss_pct": 0}')
        assert jobs.job_paper_trade() == 1
        assert "設定有誤" in sent[0]
        assert not (tmp_path / "reports" / "paper_trading.md").exists()
        assert not (tmp_path / "reports" / "paper_compare.md").exists()
