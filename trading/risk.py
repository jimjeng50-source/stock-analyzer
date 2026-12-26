"""
trading/risk.py
風控規則（純函式，不碰資料庫與網路）

門檻全部來自 data/paper_settings.json；預設值見 config.PAPER_TRADING_DEFAULTS。
"""

from dataclasses import dataclass
from datetime import date

from trading.broker import Account, Position


@dataclass(frozen=True)
class RiskDecision:
    quantity: int              # 0 表示不下單
    reason: str = ""           # 不下單的原因

    @property
    def approved(self) -> bool:
        return self.quantity > 0


def loss_floor(initial_capital: float, settings: dict) -> float:
    """總虧損上限對應的淨值；淨值曾降到這裡（含）就停止新進場。"""
    return initial_capital * (1 - settings["max_total_loss_pct"] / 100)


def check_buy(price: float, account: Account, already_held: bool, settings: dict,
              halted: bool = False) -> RiskDecision:
    """
    決定買進股數。金額取「單檔上限、總曝險剩餘額度、可用現金」三者最小值。
    """
    if not settings["enabled"]:
        return RiskDecision(0, "已暫停新進場")
    if halted:
        return RiskDecision(0, "總虧損達上限，停止新進場")
    if already_held:
        return RiskDecision(0, "已持有或已有待成交委託")
    if not price or price != price or price <= 0:
        return RiskDecision(0, "推薦紀錄沒有有效價格")

    limits = {
        "單檔上限": account.equity * settings["max_position_pct"] / 100,
        "總曝險上限": account.equity * settings["max_total_exposure_pct"] / 100 - account.exposure,
        "可用現金": account.available_cash,
    }
    binding = min(limits, key=limits.get)
    budget = limits[binding]

    # 先扣掉滑價與手續費，讓「含成本」的金額不超過預算
    unit_cost = price * (1 + settings["slippage_pct"] / 100)
    rate = settings["commission_rate_pct"] / 100
    affordable = min(budget / (1 + rate), budget - settings["min_commission"])
    lot = settings["lot_size"]
    quantity = max(int(affordable / unit_cost // lot) * lot, 0)

    if quantity == 0 or quantity * price < settings["min_order_amount"]:
        return RiskDecision(0, f"{binding}剩餘額度不足（{max(budget, 0):,.0f} 元）")
    return RiskDecision(quantity)


def check_exit(position: Position, settings: dict) -> str:
    """回傳出場原因；空字串代表續抱。以最近收盤價判斷。"""
    if position.return_pct <= -settings["stop_loss_pct"]:
        return f"停損（{position.return_pct:+.1f}%）"
    held = (date.fromisoformat(position.last_date) - date.fromisoformat(position.entry_date)).days
    if held >= settings["max_holding_days"]:
        return f"持有滿 {held} 天（{position.return_pct:+.1f}%）"
    return ""
