"""
trading/engine.py
模擬下單流程：讀推薦訊號 → 風控 → 產生委託 → 更新部位與損益

每次執行：
1. 對每檔持股與待成交委託，逐日套用上次執行後新增的日 K（撮合 → 更新價格 → 檢查出場）。
   排程漏跑幾天也會依序補齊，結果與每天跑相同。
2. 讀取近期推薦，通過風控者產生買進委託，於下一個交易日開盤成交。
3. 記錄當日權益。

重複執行是安全的：已處理的 K 棒與已產生的委託都不會再處理一次。
"""

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import pandas as pd

from trading.broker import BUY, SELL, Bar, OrderRequest
from trading.paper_broker import PaperBroker
from trading.risk import check_buy, check_exit

logger = logging.getLogger(__name__)

MARKET_OPEN_HOUR = 9
BAR_COMPLETE_HOUR = 14          # 13:30 收盤，14:00 後才把當日 K 棒視為完整
BACKFILL_LABEL = "歷史回補"      # history_backfill 寫入的歷史評分，不是當時發出的訊號


@dataclass
class RunResult:
    as_of_date: str
    filled: list = field(default_factory=list)
    cancelled: list = field(default_factory=list)
    new_orders: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def completed_day(now: datetime) -> str:
    """最近一個日 K 已完整的日期（不考慮假日）。now 為台灣時間。"""
    day = now.date() if now.hour >= BAR_COMPLETE_HOUR else now.date() - timedelta(days=1)
    return day.isoformat()


def fetch_prices(stock_id: str, days: int) -> pd.DataFrame:
    """預設價格來源，與每日績效追蹤相同（FinMind → yfinance）。"""
    from data.fetcher import FinMindFetcher
    return FinMindFetcher(stock_id, days=days).get_price()


def run(broker: PaperBroker, settings: dict, now: datetime, get_prices=fetch_prices) -> RunResult:
    """
    執行一次流程。now 為台灣時間。
    get_prices(stock_id, days) 回傳含 date/open/high/low/close 的 DataFrame。
    """
    today = now.date()
    yesterday = today - timedelta(days=1)
    completed = completed_day(now)
    # 開盤前做的決策仍可趕上今天開盤；開盤後就只能等下一個交易日
    decision_date = (today if now.hour >= MARKET_OPEN_HOUR else yesterday).isoformat()

    result = RunResult(as_of_date=completed)
    broker.open_account()
    _advance_market(broker, settings, today, completed, get_prices, result)
    result.cancelled += broker.cancel_expired_buys(completed)
    halted = broker.is_halted()
    if halted:
        result.cancelled += broker.cancel_pending_buys("總虧損達上限，停止新進場")
    _process_signals(broker, settings, today, decision_date, halted, result)
    broker.save_equity(completed)
    return result


def _advance_market(broker, settings, today, completed, get_prices, result) -> None:
    # 各檔需要從哪一天之後開始處理
    since = {p.stock_id: p.last_date for p in broker.get_positions()}
    for order in broker.get_pending_orders():
        since[order.stock_id] = min(since.get(order.stock_id, order.decision_date),
                                    order.decision_date)

    for stock_id, start in since.items():
        days = (today - date.fromisoformat(start)).days + 15
        try:
            bars = _to_bars(stock_id, get_prices(stock_id, days))
        except Exception as e:
            logger.warning("取得 %s 價格失敗：%s", stock_id, e)
            bars = []
        if not bars:
            result.warnings.append(f"{stock_id} 取不到價格，本次未檢查成交與停損")
            continue
        for bar in bars:
            if start < bar.date <= completed:
                _apply_bar(broker, settings, bar, result)


def _apply_bar(broker, settings, bar, result) -> None:
    for order in broker.on_bar(bar):
        (result.filled if order.fill_date else result.cancelled).append(order)

    selling = {o.stock_id for o in broker.get_pending_orders() if o.side == SELL}
    for p in broker.get_positions():
        if p.stock_id != bar.stock_id or p.last_date != bar.date or p.stock_id in selling:
            continue
        reason = check_exit(p, settings)
        if reason:
            result.new_orders.append(broker.submit_order(OrderRequest(
                client_order_id=f"SELL-{p.id}", stock_id=p.stock_id, stock_name=p.stock_name,
                side=SELL, quantity=p.quantity, ref_price=p.last_close,
                decision_date=bar.date, reason=reason,
            )))


def _process_signals(broker, settings, today, decision_date, halted, result) -> None:
    oldest = date.fromisoformat(decision_date) - timedelta(days=settings["signal_max_age_days"])
    signals = []
    # 由新到舊：同一檔連續多日被推薦時，以最新一次為準
    day = today
    while day >= oldest:
        signals += broker.db.get_recommendations(day)
        day -= timedelta(days=1)

    for rec in signals:
        if rec.get("recommendation") == BACKFILL_LABEL:
            continue
        order_id = f"BUY-{rec['recommend_date']}-{rec['stock_id']}"
        if broker.get_order(order_id):
            continue
        stock_id = str(rec["stock_id"])
        price = rec.get("current_price")
        held = {p.stock_id for p in broker.get_positions()}
        held |= {o.stock_id for o in broker.get_pending_orders()}
        decision = check_buy(price, broker.get_account(), stock_id in held, settings, halted)
        request = OrderRequest(
            client_order_id=order_id, stock_id=stock_id,
            stock_name=rec.get("stock_name") or stock_id, side=BUY,
            quantity=decision.quantity, ref_price=price, decision_date=decision_date,
            reason=f"{rec['recommend_date']} 推薦 #{rec['rank']}（{rec.get('total_score') or 0:.0f} 分）",
        )
        if decision.approved:
            result.new_orders.append(broker.submit_order(request))
        else:
            result.rejected.append(broker.record_rejection(request, decision.reason))


def _to_bars(stock_id: str, df: pd.DataFrame) -> list:
    """轉成 Bar 清單。停牌日（價格為 0 或缺值）略過。"""
    if df is None or df.empty:
        return []
    df = df.assign(date=pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")).sort_values("date")
    prices = df[["open", "high", "low", "close"]]
    df = df[(prices > 0).all(axis=1)]
    bars, prev_close = [], None
    for r in df.itertuples():
        bars.append(Bar(stock_id, r.date, float(r.open), float(r.high),
                        float(r.low), float(r.close), prev_close))
        prev_close = float(r.close)
    return bars
