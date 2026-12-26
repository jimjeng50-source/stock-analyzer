"""
每日推薦的績效模擬。

規則沿用模擬下單（PAPER_TRADING.md）的預設值：收盤後決策、下一個交易日開盤成交，
收盤價跌破停損或持有期滿後於下一個交易日開盤賣出。價格使用還原股價，報酬含股利。
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

COMMISSION = 0.001425
MIN_COMMISSION = 20
TAX = 0.003
SLIPPAGE = 0.001
LIMIT_LOCK = 0.095      # 開盤即漲停/跌停且全日單一價，視為買不到/賣不掉


@dataclass(frozen=True)
class Rule:
    threshold: float = 60.0         # 快篩門檻（基礎分）與推薦門檻（重排後分數）
    gate: bool = True               # 大盤閘門
    top_n: int = 5
    position_pct: float = 0.10
    exposure_pct: float = 0.60
    stop_loss: float = 0.12         # None 表示不停損
    max_hold_days: int = 60         # 日曆天
    score: str = "final"            # 排名與門檻使用的欄位

    def but(self, **kw):
        return replace(self, **kw)


class Market:
    """以 (日期 × 股票) 矩陣保存還原開盤、收盤與漲跌停鎖死旗標。"""

    def __init__(self, panel: dict, calendar: pd.DatetimeIndex):
        self.dates = calendar
        self.ids = {s: i for i, s in enumerate(panel)}
        n, m = len(calendar), len(panel)
        self.open, self.close = np.full((n, m), np.nan), np.full((n, m), np.nan)
        self.lock_up, self.lock_down = np.zeros((n, m), bool), np.zeros((n, m), bool)
        for s, i in self.ids.items():
            d = panel[s].reindex(calendar)
            ratio = d["adj"] / d["close"]
            bad_open = ~((d["open"] >= d["low"] * 0.999) & (d["open"] <= d["high"] * 1.001))
            self.open[:, i] = d["open"].where(~bad_open) * ratio     # 無有效開盤價 → 當天不成交
            self.close[:, i] = d["adj"].ffill()
            chg = d["adj"] / d["adj"].ffill().shift(1) - 1
            one_price = d["high"] == d["low"]
            self.lock_up[:, i] = one_price & (chg > LIMIT_LOCK)
            self.lock_down[:, i] = one_price & (chg < -LIMIT_LOCK)
        self.day_no = calendar.to_numpy().astype("datetime64[D]").astype(int)


def gate_warning(index_close: pd.Series) -> pd.Series:
    """與 RiskMonitor.check_market_risk 相同：單日跌幅 ≥1.5% 或收盤低於 60 日均線。"""
    return (index_close.pct_change() * 100 <= -1.5) | (index_close < index_close.rolling(60).mean())


def select(scores: pd.DataFrame, rule: Rule, warning: pd.Series) -> dict:
    """依規則挑出每日推薦：{日期: [stock_id, ...]}（依分數排序）。"""
    df = scores[(scores["base"] >= rule.threshold) & (scores[rule.score] >= rule.threshold)]
    if rule.gate:
        df = df[~df["date"].map(warning).astype(bool)]
    df = df.sort_values(["date", rule.score], ascending=[True, False])
    return df.groupby("date").head(rule.top_n).groupby("date")["stock_id"].apply(list).to_dict()


def to_index(picks: dict, market: Market) -> dict:
    pos = {d: i for i, d in enumerate(market.dates)}
    return {pos[d]: [market.ids[s] for s in v if s in market.ids] for d, v in picks.items() if d in pos}


def _fee(amount):
    return max(MIN_COMMISSION, amount * COMMISSION)


def run_account(picks_idx: dict, market: Market, rule: Rule, capital: float,
                start: int, end: int, halt_drawdown: float = None):
    """
    從 start 日收盤後開始決策，跑到 end 日收盤。

    halt_drawdown：總權益低於 capital*(1-halt) 後不再進場，既有部位照原規則出場。
    回傳 (每日權益陣列, 已平倉報酬率 list, 停止進場的日序或 None)。
    """
    O, C, day_no = market.open, market.close, market.day_no
    cash, held, orders, exits = float(capital), {}, [], set()
    equity, trades, halted = np.empty(end - start + 1), [], None
    for t in range(start, end + 1):
        if t > start:
            for j in list(exits):
                px = O[t, j]
                if np.isnan(px) or market.lock_down[t, j]:
                    continue
                gross = held[j][0] * px * (1 - SLIPPAGE)
                net = gross - _fee(gross) - gross * TAX
                cash += net
                trades.append(net / held[j][3] - 1)
                del held[j]
                exits.discard(j)
            for j, budget in orders:
                px = O[t, j]
                budget = min(budget, cash)
                if j in held or np.isnan(px) or market.lock_up[t, j] or budget < 10_000:
                    continue
                gross = budget / (1 + COMMISSION)
                shares = gross / (px * (1 + SLIPPAGE))
                cost = gross + _fee(gross)
                cash -= cost
                held[j] = (shares, px * (1 + SLIPPAGE), day_no[t], cost)
        value = sum(h[0] * C[t, j] for j, h in held.items())
        eq = equity[t - start] = cash + value
        if halt_drawdown is not None and halted is None and eq <= capital * (1 - halt_drawdown):
            halted = t - start
        for j, h in held.items():
            stop = rule.stop_loss is not None and C[t, j] <= h[1] * (1 - rule.stop_loss)
            if stop or day_no[t] - h[2] >= rule.max_hold_days:
                exits.add(j)
        orders, planned = [], value
        if halted is None:
            for j in picks_idx.get(t, ()):
                size = eq * rule.position_pct
                if j in held or planned + size > eq * rule.exposure_pct + 1:
                    continue
                orders.append((j, size))
                planned += size
    return equity, trades, halted


def signal_returns(picks: dict, market: Market, bench: str, horizons=(5, 20, 40)) -> pd.DataFrame:
    """每筆推薦隔日開盤買進、持有 h 個交易日後收盤賣出的淨報酬，與同期 bench（同成本）比較。"""
    cost_in, cost_out = 1 + COMMISSION + SLIPPAGE, 1 - COMMISSION - TAX - SLIPPAGE
    b, rows = market.ids[bench], []
    for t, ids in to_index(picks, market).items():
        for rank, j in enumerate(ids, 1):
            row = {"date": market.dates[t], "col": j, "rank": rank}
            for h in horizons:
                if t + h < len(market.dates) and not market.lock_up[t + 1, j]:
                    row[f"r{h}"] = market.close[t + h, j] * cost_out / (market.open[t + 1, j] * cost_in) - 1
                    row[f"b{h}"] = market.close[t + h, b] * cost_out / (market.open[t + 1, b] * cost_in) - 1
            rows.append(row)
    return pd.DataFrame(rows)


# 交易日數與報酬目標：約 1 個月 10%、3 個月 30%、12 個月翻倍
GOALS = ((20, 0.10), (61, 0.30), (245, 1.00))


def goal_table(picks_idx, market, rule, capital, starts, halt=0.10,
               goals=GOALS) -> dict:
    """從每個起始日各開一個新帳戶，統計各期間達標、虧損、先碰到停止線的比例。"""
    longest = max(h for h, _ in goals)
    out = {h: [] for h, _ in goals}
    for s in starts:
        last = min(s + longest, len(market.dates) - 1)
        eq, _, _ = run_account(picks_idx, market, rule, capital, s, last, halt)
        summarize_path(eq / capital, goals, halt, out)
    return finish_goals(out, goals)


def bench_goal_table(market, bench, starts, halt=0.10, goals=GOALS):
    """同樣的起始日，全額買進 bench 並持有。"""
    longest, b, out = max(h for h, _ in goals), market.ids[bench], {h: [] for h, _ in goals}
    for s in starts:
        last = min(s + longest, len(market.dates) - 1)
        if s + 1 > last:
            continue
        path = market.close[s:last + 1, b] / market.open[s + 1, b] / (1 + COMMISSION + SLIPPAGE)
        path[0] = 1.0
        summarize_path(path, goals, halt, out)
    return finish_goals(out, goals)


def summarize_path(path, goals, halt, out):
    for h, g in goals:
        if len(path) <= h:
            continue
        p = path[:h + 1]
        hit, low = np.flatnonzero(p >= 1 + g), np.flatnonzero(p <= 1 - halt)
        first_hit = hit[0] if len(hit) else np.inf
        first_low = low[0] if len(low) else np.inf
        out[h].append((p[-1] - 1, len(hit) > 0, first_low < first_hit,
                       (p / np.maximum.accumulate(p) - 1).min()))


def finish_goals(out, goals):
    table = {}
    for h, g in goals:
        a = np.array(out[h], float)
        table[h] = {"goal": g, "n": len(a), "end_ge_goal": (a[:, 0] >= g).mean(),
                    "touched_goal": a[:, 1].mean(), "loss": (a[:, 0] < 0).mean(),
                    "halt_first": a[:, 2].mean(), "median": np.median(a[:, 0]),
                    "p5": np.quantile(a[:, 0], .05), "p95": np.quantile(a[:, 0], .95),
                    "best": a[:, 0].max(), "worst_mdd": a[:, 3].min(), "median_mdd": np.median(a[:, 3])}
    return table
