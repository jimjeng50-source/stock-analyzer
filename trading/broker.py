"""
trading/broker.py
委託層介面

流程（trading/engine.py）只認得這裡的 Broker，不知道背後是模擬還是真實券商。
目前唯一的實作是 trading/paper_broker.py 的 PaperBroker。

日後若決定接券商，新增一個 Broker 子類別；風控規則可直接沿用。
本專案刻意不含任何真實下單程式碼，也不讀取券商憑證。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

BUY = "buy"
SELL = "sell"

PENDING = "pending"        # 已送出，等待下一個交易日成交
FILLED = "filled"
CANCELLED = "cancelled"
REJECTED = "rejected"      # 風控擋下，從未送出（留紀錄供檢視）


@dataclass(frozen=True)
class Bar:
    """單一交易日的日 K。date 為 YYYY-MM-DD。"""
    stock_id: str
    date: str
    open: float
    high: float
    low: float
    close: float
    prev_close: Optional[float] = None


@dataclass(frozen=True)
class OrderRequest:
    """
    client_order_id 是去重鍵：同一個 id 重複送出不會產生第二筆委託，
    因此排程重跑或手動補跑都不會重複下單。
    """
    client_order_id: str
    stock_id: str
    stock_name: str
    side: str
    quantity: int
    ref_price: float           # 決策當下的參考價（收盤價）
    decision_date: str         # 只有「晚於」這天的 K 棒才能成交，避免偷看未來
    reason: str = ""


@dataclass(frozen=True)
class Order:
    client_order_id: str
    stock_id: str
    stock_name: str
    side: str
    quantity: int
    ref_price: float
    decision_date: str
    status: str
    reason: str = ""
    note: str = ""
    fill_date: Optional[str] = None
    fill_price: Optional[float] = None
    fee: float = 0.0
    tax: float = 0.0


@dataclass(frozen=True)
class Position:
    id: int
    stock_id: str
    stock_name: str
    quantity: int
    entry_date: str
    entry_price: float
    cost: float                # 含買進手續費
    last_date: str             # 最近一次更新價格的交易日
    last_close: float

    @property
    def market_value(self) -> float:
        return self.quantity * self.last_close

    @property
    def unrealized_pnl(self) -> float:
        """未實現損益（已扣買進手續費，尚未扣賣出成本）。"""
        return self.market_value - self.cost

    @property
    def return_pct(self) -> float:
        """相對成交價的漲跌幅，停損以此判斷。"""
        return (self.last_close / self.entry_price - 1) * 100


@dataclass(frozen=True)
class Account:
    initial_capital: float
    cash: float
    reserved: float            # 待成交買單預估佔用的金額
    market_value: float
    realized_pnl: float
    unrealized_pnl: float

    @property
    def equity(self) -> float:
        return self.cash + self.market_value

    @property
    def exposure(self) -> float:
        """總曝險：持股市值＋待成交買單。"""
        return self.market_value + self.reserved

    @property
    def available_cash(self) -> float:
        return self.cash - self.reserved


class Broker(ABC):
    """委託層介面。"""

    @abstractmethod
    def submit_order(self, request: OrderRequest) -> Order:
        """送出委託。client_order_id 已存在時回傳既有委託，不重複送出。"""

    @abstractmethod
    def on_bar(self, bar: Bar) -> list:
        """
        以一根新的日 K 更新該檔的委託與持股價格，回傳狀態有變動的 Order。
        模擬券商在此撮合；真實券商的實作可在此同步成交回報。
        """

    @abstractmethod
    def get_pending_orders(self) -> list:
        """尚未成交的 Order。"""

    @abstractmethod
    def get_positions(self) -> list:
        """目前持有的 Position。"""

    @abstractmethod
    def get_account(self) -> Account:
        """資金、曝險與損益。"""
