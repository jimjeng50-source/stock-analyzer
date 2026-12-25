"""
backtest/intraday_engine.py
盤中小波段進場訊號（factors/entry_signal.py）的回測引擎。

作法：把歷史 K 棒逐根轉成 Quote，餵給「正式環境同一份」FlowTracker 與
evaluate_entry，因此測的是線上真正在跑的評分程式，不是另寫一份近似版。

避免前視偏差：
  * 訊號在 K 棒「收盤後」才成立，下一根 K 棒開盤價才進場。
  * 5 日均量、MA20、法人買賣超只用「前一交易日以前」的資料。
  * 同一根 K 棒同時碰到停損與停利時，一律當作先停損。

已知近似（K 線沒有的東西補不回來）：
  * 沒有五檔 → obi 固定為中性 50 分，內外盤退回 tick rule（正式程式既有的退路）。
  * Yahoo 每日第一根 K 棒的量恆為 0，也不含收盤集合競價 → 量能倍率的分母改用
    「同來源前 5 日、同一時點的累積量」，否則會系統性偏低；收盤價以日線校正。
  * 一根 K 棒當成一張快照，比正式的 30 秒輪詢粗。
"""

from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backtest.engine import BUY_FEE, SELL_FEE, SELL_TAX
from data.realtime import MARKET_CLOSE, Quote
from factors.entry_signal import SIGNAL_WEIGHTS, VETO_CAPS, evaluate_entry
from factors.intraday_flow import FlowTracker, expected_volume_ratio

DAYTRADE_TAX = 0.0015      # 現股當沖證交稅（減半優惠至 2027-12-31）
COMPONENTS = list(SIGNAL_WEIGHTS)
VETOES = list(VETO_CAPS)
# evaluate_entry 的否決說明開頭 → VETO_CAPS 的鍵
_VETO_PREFIX = {
    "跌停鎖死": "limit_down", "漲停鎖死": "limit_up_lock", "資金淨流出": "flow_reversal",
    "跌破當日均價": "below_vwap", "成交量僅": "illiquid",
    "追蹤期間尚無成交": "no_flow",      # PR #35 新增；舊版程式不會出現
}


# ── 台股價格規則 ──────────────────────────────────────────────────────────────

def tick_size(price: float) -> float:
    """上市普通股升降單位。"""
    for limit, tick in ((10, 0.01), (50, 0.05), (100, 0.1), (500, 0.5), (1000, 1.0)):
        if price < limit:
            return tick
    return 5.0


def limit_prices(prev_close: float) -> Tuple[float, float]:
    """(漲停, 跌停)：昨收 ±10%，往昨收方向取到升降單位。"""
    up, down = prev_close * 1.1, prev_close * 0.9
    tu, td = tick_size(up), tick_size(down)
    return (round(np.floor(up / tu + 1e-6) * tu, 2), round(np.ceil(down / td - 1e-6) * td, 2))


@dataclass(frozen=True)
class Costs:
    """交易成本。滑價以「檔」計，只加在市價成交（進場、停損、時間出場）。"""
    buy_fee: float = BUY_FEE
    sell_fee: float = SELL_FEE
    tax: float = SELL_TAX
    daytrade_tax: float = DAYTRADE_TAX
    slippage_ticks: float = 1.0

    def net_return(self, buy: float, sell: float, same_day: bool, dividend: float = 0.0) -> float:
        """單位部位的淨報酬率（含來回手續費、證交稅、持有期間現金股利）。"""
        paid = buy * (1 + self.buy_fee)
        tax = self.daytrade_tax if same_day else self.tax
        return (sell * (1 - self.sell_fee - tax) + dividend) / paid - 1

    def buy_fill(self, price: float) -> float:
        return price + self.slippage_ticks * tick_size(price)

    def sell_fill(self, price: float) -> float:
        return price - self.slippage_ticks * tick_size(price)


@dataclass(frozen=True)
class Params:
    """一組可調參數；預設值＝線上目前的先驗值。"""
    min_score: float = 70.0
    weights: Tuple[Tuple[str, float], ...] = tuple(SIGNAL_WEIGHTS.items())
    vetoes: Tuple[str, ...] = tuple(VETOES)
    max_stop: float = 0.04         # 停損最遠
    min_stop: float = 0.015        # 停損最近
    target_1: float = 0.04
    target_2: float = 0.07
    time_stop_days: int = 2        # 第 N 個交易日收盤前未達第一目標就出場
    max_hold_days: int = 5         # 小波段上限

    def exit_key(self) -> tuple:
        return (self.max_stop, self.min_stop, self.target_1, self.target_2,
                self.time_stop_days, self.max_hold_days)


# ── 特徵重播 ──────────────────────────────────────────────────────────────────

def daily_contexts(daily: pd.DataFrame, chips: pd.DataFrame, dates: List[str]) -> Dict[str, dict]:
    """每個交易日「開盤前就知道」的日線背景。"""
    d = daily.sort_values("date").reset_index(drop=True)
    c = chips.sort_values("date").reset_index(drop=True)
    d_dates, c_dates = d["date"].to_numpy(str), c["date"].to_numpy(str)
    out = {}
    for day in dates:
        i, j = np.searchsorted(d_dates, day), np.searchsorted(c_dates, day)
        ctx = {"avg_volume_5d": None, "foreign_net_5d": None, "trust_net_5d": None,
               "ma20": None, "prev_close": None}
        if i >= 1:
            ctx["prev_close"] = float(d["close"].iloc[i - 1])
        if i >= 5:
            ctx["avg_volume_5d"] = float(d["volume"].iloc[i - 5:i].mean()) / 1000.0
        if i >= 20:
            ctx["ma20"] = float(d["close"].iloc[i - 20:i].mean())
        if j >= 5:
            ctx["foreign_net_5d"] = float(c["foreign"].iloc[j - 5:j].sum())
            ctx["trust_net_5d"] = float(c["trust"].iloc[j - 5:j].sum())
        out[day] = ctx
    return out


def align_close(bars: pd.DataFrame, daily: pd.DataFrame, tolerance: float = 0.03) -> pd.DataFrame:
    """
    把每天最後一根 K 棒的收盤價換成日線收盤（盤中 K 不含 13:30 集合競價）。
    差距超過 tolerance 視為兩邊還原基準不同，保留原值。
    """
    b = bars.sort_values("ts").reset_index(drop=True)
    last = b.groupby("date").tail(1).index
    official = b.loc[last, "date"].map(daily.drop_duplicates("date").set_index("date")["close"])
    ok = (official / b.loc[last, "close"] - 1).abs() <= tolerance
    idx = last[ok.to_numpy()]
    b.loc[idx, "close"] = official[ok].astype(float)
    b.loc[idx, "high"] = b.loc[idx, ["high", "close"]].max(axis=1)
    b.loc[idx, "low"] = b.loc[idx, ["low", "close"]].min(axis=1)
    return b


def same_time_volume(bars: pd.DataFrame, lookback: int = 5) -> np.ndarray:
    """每根 K 棒對應「前 lookback 個交易日、同一時點」的平均累積量（張）；不足者為 NaN。"""
    b = bars.assign(hm=bars["ts"].dt.strftime("%H:%M"),
                    cum=bars.groupby("date")["volume"].cumsum() / 1000.0)
    wide = b.pivot(index="date", columns="hm", values="cum").ffill(axis=1)
    prev = wide.shift(1).rolling(lookback, min_periods=lookback).mean().stack(future_stack=True)
    return prev.reindex(pd.MultiIndex.from_arrays([b["date"], b["hm"]])).to_numpy(float)


def _coarse_accel(tracker: FlowTracker) -> float:
    """60 分 K 一天只有 5 根，正式公式的最少樣本不夠；改用「最後一根 ÷ 全段」。"""
    pts = list(tracker.points)
    if len(pts) < 3:
        return 0.0
    base = tracker._rate_per_min(pts)
    if abs(base) < 1e-9:
        return 0.0
    return max(-5.0, min(5.0, tracker._rate_per_min(pts[-2:]) / abs(base)))


def replay_stock(stock_id: str, data: dict, minutes: int) -> pd.DataFrame:
    """
    重播單一股票，回傳每根 K 棒一列：OHLC、六個子訊號分數、各否決條件、VWAP、當日低點。
    `minutes` ≥ 30 時加速度採粗略版。
    """
    bars = align_close(data["bars"], data["daily"])
    bars["usual"] = same_time_volume(bars)
    ctxs = daily_contexts(data["daily"], data["chips"], sorted(bars["date"].unique()))
    rows = []
    for day, g in bars.groupby("date", sort=True):
        ctx = ctxs[day]
        if not ctx["prev_close"]:
            continue
        prev_close = ctx["prev_close"]
        up, down = limit_prices(prev_close)
        tracker = FlowTracker(stock_id)
        first = g.iloc[0]
        common = dict(stock_id=stock_id, open=float(first["open"]), prev_close=prev_close,
                      limit_up=up, limit_down=down, trade_date=day)
        # 開盤那一刻的起點快照，讓第一根 K 棒的量也算進資金流
        tracker.update(Quote(price=float(first["open"]), high=float(first["open"]),
                             low=float(first["open"]), cum_volume=0,
                             ts=first["ts"].to_pydatetime(), **common))
        high, low, shares = -np.inf, np.inf, 0.0
        close_at = first["ts"].to_pydatetime().replace(
            hour=MARKET_CLOSE.hour, minute=MARKET_CLOSE.minute, second=0)
        for b in g.itertuples(index=False):
            high, low, shares = max(high, b.high), min(low, b.low), shares + b.volume
            end = min(b.ts.to_pydatetime() + timedelta(minutes=minutes), close_at)
            tracker.update(Quote(price=float(b.close), high=float(high), low=float(low),
                                 cum_volume=int(shares // 1000), ts=end, **common))
            # summary() 會再乘上「該時點應有比例」，先除掉，倍率就剛好是 今日累積 ÷ 平常同時點累積
            usual = (b.usual / max(expected_volume_ratio(end), 0.02)
                     if np.isfinite(b.usual) and b.usual > 0 else None)
            summary = tracker.summary(avg_volume_5d=usual)
            if minutes >= 30:
                summary["flow_accel"] = _coarse_accel(tracker)
            sig = evaluate_entry(summary, ctx)
            hit = {_VETO_PREFIX[p] for v in sig["vetoes"] for p in _VETO_PREFIX if v.startswith(p)}
            if len(hit) != len(sig["vetoes"]):
                raise ValueError(f"無法辨識的否決條件：{sig['vetoes']}")
            rows.append({
                "stock_id": stock_id, "date": day, "ts": end, "open": b.open, "high": b.high,
                "low": b.low, "close": b.close, "volume": b.volume, "limit_up": up,
                "vwap": summary["vwap"], "day_low": low, "prod_score": sig["score"],
                **{f"c_{k}": sig["components"][k]["score"] for k in COMPONENTS},
                **{f"v_{k}": k in hit for k in VETOES},
            })
    return pd.DataFrame(rows)


def rescore(feat: pd.DataFrame, params: Params) -> np.ndarray:
    """以指定權重／否決線重算分數；用預設參數時應與正式程式的分數一致。"""
    w = dict(params.weights)
    total = sum(w.values())
    raw = sum(feat[f"c_{k}"].to_numpy(float) * v for k, v in w.items()) / total
    for k in params.vetoes:
        raw = np.where(feat[f"v_{k}"].to_numpy(bool), np.minimum(raw, VETO_CAPS[k]), raw)
    return np.clip(raw, 0, 100)


# ── 交易模擬 ──────────────────────────────────────────────────────────────────

@dataclass
class StockTape:
    """單一股票的陣列化行情與出場結果快取（同一進場點、同一出場規則只算一次）。"""
    stock_id: str
    feat: pd.DataFrame
    dividends: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        f = self.feat
        self.o, self.h = f["open"].to_numpy(float), f["high"].to_numpy(float)
        self.l, self.c = f["low"].to_numpy(float), f["close"].to_numpy(float)
        self.vwap, self.day_low = f["vwap"].to_numpy(float), f["day_low"].to_numpy(float)
        self.limit_up = f["limit_up"].to_numpy(float)
        self.dates = f["date"].to_numpy(str)
        uniq, self.day_no = np.unique(self.dates, return_inverse=True)
        self.days = list(uniq)
        self.last_of_day = np.append(self.day_no[1:] != self.day_no[:-1], True)
        # 隔夜跳空超過漲跌幅限制（扣除現金股利後）＝減資、分割或資料錯誤，不可當成損益
        prev = np.append(np.nan, self.c[:-1])
        div = np.array([self.dividends.get(d, 0.0) for d in self.dates])
        first = np.append(True, self.last_of_day[:-1])
        with np.errstate(invalid="ignore"):
            self.broken = first & (np.abs((self.o + div) / prev - 1) > 0.115)
        self._cache: Dict[tuple, Optional[dict]] = {}

    def trade(self, i: int, params: Params, costs: Costs) -> Optional[dict]:
        key = (i, params.exit_key(), costs)
        if key not in self._cache:
            self._cache[key] = self._trade(i, params, costs)
        return self._cache[key]

    def _trade(self, i: int, p: Params, costs: Costs) -> Optional[dict]:
        """訊號在第 i 根收盤成立、第 i+1 根開盤進場。無法成交或樣本結束前未出場回 None。"""
        e = i + 1
        if e >= len(self.o) or self.o[e] >= self.limit_up[e] - 1e-6:
            return None                                   # 漲停開出買不到
        buy = min(costs.buy_fill(self.o[e]), self.limit_up[e])
        # 停損算法同 entry_signal._build_trade_plan，以訊號當下價格計
        price = self.c[i]
        stop = min(self.vwap[i] * 0.985, self.day_low[i] * 0.995)
        stop = min(max(stop, price * (1 - p.max_stop)), price * (1 - p.min_stop))
        t1, t2 = price * (1 + p.target_1), price * (1 + p.target_2)
        if self.o[e] <= stop:
            return None                                   # 開盤已在停損價之下，計畫失效不進場

        best_sell = None          # 同一根同時碰到停損與停利時，「其實先停利」的賣價
        legs: List[Tuple[float, float, int, str]] = []    # (比例, 賣價, K 棒, 原因)
        left, d0 = 1.0, self.day_no[e]
        for k in range(e, len(self.o)):
            if self.broken[k]:
                return None
            if self.l[k] <= stop:                         # 跳空跌破時以開盤價成交
                goal = t1 if left == 1.0 else t2
                if self.h[k] >= goal and self.o[k] > stop:
                    best_sell = goal
                legs.append((left, costs.sell_fill(min(stop, self.o[k])), k, "stop"))
                left = 0.0
            else:
                if left == 1.0 and self.h[k] >= t1:
                    legs.append((0.5, max(t1, self.o[k]), k, "target_1"))
                    left = 0.5
                if left == 0.5 and self.h[k] >= t2:
                    legs.append((0.5, max(t2, self.o[k]), k, "target_2"))
                    left = 0.0
            if left > 0 and self.last_of_day[k]:
                held = self.day_no[k] - d0
                if (held >= p.time_stop_days and left == 1.0) or held >= p.max_hold_days:
                    legs.append((left, costs.sell_fill(self.c[k]), k, "time"))
                    left = 0.0
            if left == 0.0:
                break
        if left > 0:
            return None
        net = gross = net_best = 0.0
        for n, (frac, sell, k, _) in enumerate(legs):
            div = sum(a for d, a in self.dividends.items() if self.dates[e] < d <= self.dates[k])
            net += frac * costs.net_return(buy, sell, self.day_no[k] == d0, div)
            alt = best_sell if best_sell and n == len(legs) - 1 else sell
            net_best += frac * costs.net_return(buy, alt, self.day_no[k] == d0, div)
            gross += frac * ((sell + div) / buy - 1)
        end = legs[-1][2]
        return {"stock_id": self.stock_id, "signal_i": i, "exit_i": end,
                "date": self.dates[i], "entry_date": self.dates[e], "exit_date": self.dates[end],
                "buy": buy, "net": net, "gross": gross,
                "net_best": net_best, "ambiguous": best_sell is not None, "reason": legs[-1][3]}


def simulate(tapes: Dict[str, StockTape], params: Params, costs: Costs,
             days: set, overnight_entry: bool = False) -> pd.DataFrame:
    """
    在 `days` 內的訊號日逐檔交易：每檔每天最多進場一次，持有中不加碼。

    overnight_entry: 當日最後一根才成立的訊號是否允許隔日開盤進場
                     （60 分 K 用；細 K 線下線上推播只在盤中有意義，故不允許）。
    """
    rows = []
    for tape in tapes.values():
        score = rescore(tape.feat, params)
        ok = score >= params.min_score
        if not overnight_entry:
            ok &= ~tape.last_of_day
        free_from, last_day = 0, None
        for i in np.flatnonzero(ok):
            day = tape.dates[i]
            if i < free_from or day == last_day or day not in days:
                continue
            t = tape.trade(int(i), params, costs)
            if t is None:
                continue
            rows.append({**t, "score": round(float(score[i]), 1)})
            free_from, last_day = t["exit_i"] + 1, day
    cols = ["stock_id", "signal_i", "exit_i", "date", "entry_date", "exit_date",
            "buy", "net", "gross", "net_best", "ambiguous", "reason", "score"]
    return pd.DataFrame(rows, columns=cols)


def random_baseline(tapes: Dict[str, StockTape], trades: pd.DataFrame, params: Params,
                    costs: Costs, draws: int = 20, seed: int = 0) -> float:
    """
    對照組：同一天、同一時點，隨機換成股票池裡另一檔，用同一套出場規則。
    回傳平均淨報酬；策略必須贏過它，才算訊號有選股能力（而非只是大盤漲）。
    """
    if trades.empty:
        return float("nan")
    rng, ids = np.random.default_rng(seed), list(tapes)
    index = {s: {(d, t): i for i, (d, t) in enumerate(zip(
        tp.dates, tp.feat["ts"].map(lambda x: x.strftime("%H:%M"))))} for s, tp in tapes.items()}
    out = []
    for t in trades.itertuples(index=False):
        when = tapes[t.stock_id].feat["ts"].iloc[t.signal_i].strftime("%H:%M")
        for s in rng.choice(ids, size=draws):
            i = index[s].get((t.date, when))
            r = tapes[s].trade(i, params, costs) if i is not None else None
            if r:
                out.append(r["net"])
    return float(np.mean(out)) if out else float("nan")


# ── 統計 ──────────────────────────────────────────────────────────────────────

def split_days(days: List[str], tune_fraction: float = 0.6, embargo: int = 5
               ) -> Tuple[List[str], List[str]]:
    """依時間切調參期／驗證期，中間空出 embargo 個交易日，避免持倉跨期洩漏。"""
    days = sorted(days)
    cut = int(len(days) * tune_fraction)
    return days[:cut], days[cut + embargo:]


def day_bootstrap(trades: pd.DataFrame, n: int = 2000, seed: int = 0,
                  level: float = 0.90) -> Tuple[float, float]:
    """以「交易日」為單位重抽的平均淨報酬信賴區間（同日各檔高度相關，不能當獨立樣本）。"""
    if trades.empty:
        return float("nan"), float("nan")
    g = trades.groupby("date")["net"].agg(["sum", "count"]).to_numpy(float)
    pick = np.random.default_rng(seed).integers(0, len(g), size=(n, len(g)))
    means = g[pick, 0].sum(axis=1) / g[pick, 1].sum(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def stats(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0, "days": 0}
    r = trades["net"]
    loss = -r[r < 0].sum()
    lo, hi = day_bootstrap(trades)
    return {"trades": int(len(r)), "days": int(trades["date"].nunique()),
            "win_rate": float((r > 0).mean()), "mean_net": float(r.mean()),
            "mean_gross": float(trades["gross"].mean()), "median_net": float(r.median()),
            "profit_factor": float(r[r > 0].sum() / loss) if loss > 0 else float("inf"),
            "ci_low": lo, "ci_high": hi}


def weight_schemes() -> Dict[str, Tuple[Tuple[str, float], ...]]:
    """
    候選權重：只測少數有理由的組合，不做連續最佳化（樣本撐不起）。
    先驗、等權、以及逐一拿掉某個子訊號。
    """
    out = {"prior": tuple(SIGNAL_WEIGHTS.items()),
           "equal": tuple((k, 1.0) for k in COMPONENTS)}
    for k in COMPONENTS:
        if k != "obi":            # obi 在 K 線資料下恆為 50，拿掉它不構成檢驗
            out[f"no_{k}"] = tuple((c, 0.0 if c == k else w) for c, w in SIGNAL_WEIGHTS.items())
    return out


def grid(base: Params = Params()) -> List[Tuple[str, Params]]:
    """調參網格：門檻 × 權重組 × 出場規則。"""
    exits = {
        "prior": {}, "tight": {"max_stop": 0.03},
        "wide": {"max_stop": 0.06, "target_1": 0.06, "target_2": 0.10},
        "wide_long": {"max_stop": 0.06, "target_1": 0.06, "target_2": 0.10, "time_stop_days": 4},
    }
    return [(f"{wn}|{en}|{th}", replace(base, weights=w, min_score=float(th), **ex))
            for wn, w in weight_schemes().items() for en, ex in exits.items()
            for th in (55, 60, 65, 70, 75, 80)]


def tune(tapes: Dict[str, StockTape], costs: Costs, days: List[str], min_trades: int,
         min_days: int, overnight_entry: bool = False) -> pd.DataFrame:
    """在調參期跑完整網格，依「信賴區間下緣」排序（偏好穩定而非平均最高）。"""
    rows, dayset = [], set(days)
    for name, p in grid():
        s = stats(simulate(tapes, p, costs, dayset, overnight_entry))
        s.update(name=name, params=p,
                 eligible=s["trades"] >= min_trades and s["days"] >= min_days)
        rows.append(s)
    df = pd.DataFrame(rows)
    if "ci_low" not in df:
        df["ci_low"] = np.nan
    return df.sort_values(["eligible", "ci_low"], ascending=[False, False]).reset_index(drop=True)


def component_ic(tapes: Dict[str, StockTape], costs: Costs, days: List[str],
                 when: str, params: Params = Params()) -> pd.DataFrame:
    """
    各子訊號的橫斷面 rank IC：每天固定時點，子訊號分數與「之後那筆交易淨報酬」
    的等級相關，再取日平均與 t 值。不受門檻影響，能看出哪個子訊號真的有資訊。
    """
    rows, dayset = [], set(days)
    for tape in tapes.values():
        hhmm = tape.feat["ts"].map(lambda x: x.strftime("%H:%M")).to_numpy(str)
        for i in np.flatnonzero(hhmm == when):
            if tape.dates[i] in dayset:
                t = tape.trade(int(i), params, costs)
                if t:
                    f = tape.feat.iloc[i]
                    rows.append({"date": t["date"], "net": t["net"], "total": f["prod_score"],
                                 **{k: f[f"c_{k}"] for k in COMPONENTS}})
    df = pd.DataFrame(rows)
    out = []
    for k in ["total"] + COMPONENTS:
        ics = []
        for _, g in (df.groupby("date") if not df.empty else []):
            if len(g) >= 10 and g[k].nunique() > 1 and g["net"].nunique() > 1:
                ics.append(g[k].rank().corr(g["net"].rank()))
        a = np.array(ics)
        sd = a.std(ddof=1) if len(a) > 1 else 0.0
        out.append({"component": k, "days": len(a), "ic": a.mean() if len(a) else np.nan,
                    "t": a.mean() / (sd / np.sqrt(len(a))) if sd > 0 else np.nan})
    return pd.DataFrame(out)
