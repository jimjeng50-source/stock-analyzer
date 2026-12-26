"""
trading/paper_broker.py
模擬券商：委託、部位、損益全部存在 data/recommendations.db，不連任何外部服務。

撮合規則（日 K）：
- 委託只在決策日之後的第一個交易日，以開盤價加減滑價成交。
- 買單當日有效：開盤即漲停鎖死 → 取消。
- 賣單持續有效：跌停鎖死 → 留到下一個交易日再試。
"""

from datetime import date, timedelta

from screener.recommendation_db import RecommendationDB
from trading.broker import (
    BUY, CANCELLED, FILLED, PENDING, REJECTED, SELL,
    Account, Bar, Broker, Order, OrderRequest, Position,
)
from trading.risk import loss_floor

LIMIT_LOCK_PCT = 9.5       # 台股漲跌幅 10%，考慮檔位進位後的判定門檻
BUY_EXPIRE_DAYS = 10       # 買單超過此日曆天仍無任何成交資料（停牌等）→ 取消

_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_account (
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    initial_capital REAL NOT NULL,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS paper_orders (
    client_order_id TEXT PRIMARY KEY,
    stock_id        TEXT NOT NULL,
    stock_name      TEXT,
    side            TEXT NOT NULL,
    quantity        INTEGER NOT NULL,
    ref_price       REAL,
    decision_date   DATE NOT NULL,
    status          TEXT NOT NULL,
    reason          TEXT,
    note            TEXT,
    fill_date       DATE,
    fill_price      REAL,
    fee             REAL NOT NULL DEFAULT 0,
    tax             REAL NOT NULL DEFAULT 0,
    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS paper_positions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    stock_id     TEXT NOT NULL,
    stock_name   TEXT,
    quantity     INTEGER NOT NULL,
    entry_date   DATE NOT NULL,
    entry_price  REAL NOT NULL,
    cost         REAL NOT NULL,
    last_date    DATE NOT NULL,
    last_close   REAL NOT NULL,
    exit_date    DATE,
    exit_price   REAL,
    exit_reason  TEXT,
    proceeds     REAL,
    realized_pnl REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_paper_open_position
    ON paper_positions(stock_id) WHERE exit_date IS NULL;
CREATE TABLE IF NOT EXISTS paper_equity (
    as_of_date     DATE PRIMARY KEY,
    cash           REAL NOT NULL,
    market_value   REAL NOT NULL,
    equity         REAL NOT NULL,
    realized_pnl   REAL NOT NULL,
    unrealized_pnl REAL NOT NULL
);
"""

_ORDER_FIELDS = tuple(Order.__dataclass_fields__)
_POSITION_FIELDS = tuple(Position.__dataclass_fields__)


class PaperBroker(Broker):
    def __init__(self, settings: dict, db: RecommendationDB = None):
        self.settings = settings
        self.db = db or RecommendationDB()
        with self.db._conn() as conn:
            conn.executescript(_SCHEMA)

    # ── 成本計算 ───────────────────────────────────────────────────────────────

    def _fee(self, amount: float) -> float:
        return max(amount * self.settings["commission_rate_pct"] / 100,
                   self.settings["min_commission"])

    def estimate_buy_cost(self, quantity: int, price: float) -> float:
        """以參考價估算買進總成本（含滑價與手續費）。"""
        amount = quantity * price * (1 + self.settings["slippage_pct"] / 100)
        return amount + self._fee(amount)

    # ── 帳戶 ───────────────────────────────────────────────────────────────────

    def open_account(self) -> None:
        """
        首次執行時建立帳戶。起始資金只在此刻寫入一次，
        之後修改 initial_capital 設定不會影響既有帳戶，避免損益失真。
        """
        with self.db._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO paper_account (id, initial_capital) VALUES (1, ?)",
                (self.settings["initial_capital"],),
            )

    def get_account(self) -> Account:
        with self.db._conn() as conn:
            row = conn.execute("SELECT initial_capital FROM paper_account").fetchone()
            invested, returned, realized = conn.execute(
                "SELECT COALESCE(SUM(cost), 0), COALESCE(SUM(proceeds), 0), "
                "COALESCE(SUM(realized_pnl), 0) FROM paper_positions"
            ).fetchone()
        initial = row[0] if row else self.settings["initial_capital"]
        positions = self.get_positions()
        return Account(
            initial_capital=initial,
            cash=initial - invested + returned,
            reserved=sum(self.estimate_buy_cost(o.quantity, o.ref_price)
                         for o in self.get_pending_orders() if o.side == BUY),
            market_value=sum(p.market_value for p in positions),
            realized_pnl=realized,
            unrealized_pnl=sum(p.unrealized_pnl for p in positions),
        )

    def save_equity(self, as_of_date: str) -> None:
        """記錄當日權益（同日重跑會覆寫）。"""
        a = self.get_account()
        with self.db._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO paper_equity VALUES (?, ?, ?, ?, ?, ?)",
                (as_of_date, a.cash, a.market_value, a.equity,
                 a.realized_pnl, a.unrealized_pnl),
            )

    def is_halted(self) -> bool:
        """
        總虧損是否曾達上限。看的是歷史最低淨值：之後淨值回升也不會自動恢復，
        要由使用者評估後調高 max_total_loss_pct 才會解除。
        """
        account = self.get_account()
        with self.db._conn() as conn:
            lowest = conn.execute("SELECT MIN(equity) FROM paper_equity").fetchone()[0]
        lowest = account.equity if lowest is None else min(lowest, account.equity)
        return lowest <= loss_floor(account.initial_capital, self.settings)

    # ── 委託 ───────────────────────────────────────────────────────────────────

    def submit_order(self, request: OrderRequest) -> Order:
        if request.quantity <= 0:
            raise ValueError(f"委託股數必須大於 0：{request}")
        return self._insert_order(request, PENDING, "")

    def record_rejection(self, request: OrderRequest, note: str) -> Order:
        """記錄被風控擋下的訊號（不會成交，只供檢視）。"""
        return self._insert_order(request, REJECTED, note)

    def _insert_order(self, r: OrderRequest, status: str, note: str) -> Order:
        with self.db._conn() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO paper_orders (client_order_id, stock_id, stock_name, "
                "side, quantity, ref_price, decision_date, status, reason, note) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (r.client_order_id, r.stock_id, r.stock_name, r.side, r.quantity,
                 r.ref_price, r.decision_date, status, r.reason, note),
            )
        return self.get_order(r.client_order_id)

    def get_order(self, client_order_id: str):
        """依 id 取得委託；不存在回傳 None。"""
        orders = self._select_orders("client_order_id = ?", (client_order_id,))
        return orders[0] if orders else None

    def get_pending_orders(self) -> list:
        return self._select_orders("status = ?", (PENDING,))

    def _select_orders(self, where: str, params: tuple) -> list:
        with self.db._conn() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(_ORDER_FIELDS)} FROM paper_orders "
                f"WHERE {where} ORDER BY rowid", params,
            ).fetchall()
        return [Order(**dict(r)) for r in rows]

    def cancel_expired_buys(self, as_of_date: str) -> list:
        """取消遲遲沒有成交資料的買單，釋放佔用的資金。"""
        cutoff = (date.fromisoformat(as_of_date) - timedelta(days=BUY_EXPIRE_DAYS)).isoformat()
        expired = [o for o in self.get_pending_orders()
                   if o.side == BUY and o.decision_date < cutoff]
        return [self._cancel(o, "逾期無成交資料") for o in expired]

    def cancel_pending_buys(self, note: str) -> list:
        return [self._cancel(o, note) for o in self.get_pending_orders() if o.side == BUY]

    def _cancel(self, order: Order, note: str) -> Order:
        with self.db._conn() as conn:
            conn.execute(
                "UPDATE paper_orders SET status = ?, note = ? WHERE client_order_id = ?",
                (CANCELLED, note, order.client_order_id),
            )
        return self.get_order(order.client_order_id)

    # ── 部位 ───────────────────────────────────────────────────────────────────

    def get_positions(self) -> list:
        with self.db._conn() as conn:
            rows = conn.execute(
                f"SELECT {', '.join(_POSITION_FIELDS)} FROM paper_positions "
                "WHERE exit_date IS NULL ORDER BY entry_date, id"
            ).fetchall()
        return [Position(**dict(r)) for r in rows]

    # ── 撮合 ───────────────────────────────────────────────────────────────────

    def on_bar(self, bar: Bar) -> list:
        changed = []
        for order in self.get_pending_orders():
            if order.stock_id != bar.stock_id or bar.date <= order.decision_date:
                continue
            result = self._fill_buy(order, bar) if order.side == BUY else self._fill_sell(order, bar)
            if result:
                changed.append(result)
        with self.db._conn() as conn:
            conn.execute(
                "UPDATE paper_positions SET last_date = ?, last_close = ? "
                "WHERE stock_id = ? AND exit_date IS NULL AND last_date < ?",
                (bar.date, bar.close, bar.stock_id, bar.date),
            )
        return changed

    @staticmethod
    def _locked_pct(bar: Bar) -> float:
        """整日鎖在同一價位時回傳相對昨收的漲跌幅，否則回傳 0。"""
        if bar.high != bar.low or not bar.prev_close:
            return 0.0
        return (bar.open / bar.prev_close - 1) * 100

    def _fill_buy(self, order: Order, bar: Bar) -> Order:
        if self._locked_pct(bar) >= LIMIT_LOCK_PCT:
            return self._cancel(order, f"{bar.date} 漲停鎖死，買不到")
        price = round(bar.open * (1 + self.settings["slippage_pct"] / 100), 2)

        # 開盤跳空可能使成本超過現金：縮減股數，現金不得為負
        lot = self.settings["lot_size"]
        cash = self.get_account().cash
        quantity = order.quantity
        while quantity > 0 and quantity * price + self._fee(quantity * price) > cash:
            quantity -= lot
        if quantity <= 0:
            return self._cancel(order, "現金不足")

        amount = quantity * price
        fee = self._fee(amount)
        with self.db._conn() as conn:
            conn.execute(
                "UPDATE paper_orders SET status = ?, quantity = ?, fill_date = ?, "
                "fill_price = ?, fee = ? WHERE client_order_id = ?",
                (FILLED, quantity, bar.date, price, fee, order.client_order_id),
            )
            conn.execute(
                "INSERT INTO paper_positions (stock_id, stock_name, quantity, entry_date, "
                "entry_price, cost, last_date, last_close) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (order.stock_id, order.stock_name, quantity, bar.date, price,
                 amount + fee, bar.date, bar.close),
            )
        return self.get_order(order.client_order_id)

    def _fill_sell(self, order: Order, bar: Bar):
        if self._locked_pct(bar) <= -LIMIT_LOCK_PCT:
            return None
        price = round(bar.open * (1 - self.settings["slippage_pct"] / 100), 2)
        amount = order.quantity * price
        fee = self._fee(amount)
        tax = amount * self.settings["tax_rate_pct"] / 100
        proceeds = amount - fee - tax
        with self.db._conn() as conn:
            conn.execute(
                "UPDATE paper_orders SET status = ?, fill_date = ?, fill_price = ?, "
                "fee = ?, tax = ? WHERE client_order_id = ?",
                (FILLED, bar.date, price, fee, tax, order.client_order_id),
            )
            conn.execute(
                "UPDATE paper_positions SET exit_date = ?, exit_price = ?, exit_reason = ?, "
                "proceeds = ?, realized_pnl = ? - cost, last_date = ?, last_close = ? "
                "WHERE stock_id = ? AND exit_date IS NULL",
                (bar.date, price, order.reason, proceeds, proceeds, bar.date, bar.close,
                 order.stock_id),
            )
        return self.get_order(order.client_order_id)
