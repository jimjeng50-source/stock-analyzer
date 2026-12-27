"""
逐日還原每日推薦：每個交易日只用當時已公布的資料，重算候選池、過濾與評分。

評分直接呼叫線上的 factors/、models/scorer.py 與 ForwardEPSCalculator，不另寫一份公式。
與 screener/history_backfill.py 的差別：
- 候選池用「當天」的成交值排行，不是今天的排行
- 財報、月營收按法定公布期限延後生效；history_backfill 在季末當天就看得到財報，會用到未來資料
"""

import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd

import data.fetcher as fetcher_mod
import factors.forward_eps as feps_mod
from config import (
    DEFAULT_DAYS, FACTOR_WEIGHTS, FILTER_MAX_PRICE, FILTER_MIN_AVG_VOLUME_K,
    FILTER_MIN_MARKET_CAP_BILLION, FILTER_MIN_PRICE, FILTER_MIN_REVENUE_YOY,
    FUNDAMENTAL_DAYS,
)
from factors import compute_chips, compute_fundamental, compute_momentum, compute_technical
from models.scorer import Scorer

UNIVERSE_SIZE = 40          # daily-jobs.yml 的線上設定
DEEP_MIN_SCORE = 50.0       # 為了比較較低門檻，深度分析範圍比線上（60）放寬
DEEP_TOP_N = 20


def revenue_available(d: pd.Timestamp) -> pd.Timestamp:
    """月營收：FinMind 日期為次月 1 日，法定期限為次月 10 日，隔天才視為可用。"""
    return d + timedelta(days=10)


def financial_available(d: pd.Timestamp) -> pd.Timestamp:
    """季報法定期限：Q1 5/15、Q2 8/14、Q3 11/14、年報 3/31，隔天才視為可用。"""
    y = d.year
    deadline = {3: (y, 5, 15), 6: (y, 8, 14), 9: (y, 11, 14), 12: (y + 1, 3, 31)}[d.month]
    return pd.Timestamp(*deadline) + timedelta(days=1)


class Store:
    """讀取 download.py 存下的原始檔，並依 as_of 切片。"""

    def __init__(self, root: str):
        self.root = root
        self._cache = {}

    def _load(self, name, stock_id, columns):
        key = (name, stock_id)
        if key not in self._cache:
            path = os.path.join(self.root, "fm", f"{name}_{stock_id}.json")
            rows = json.load(open(path)) if os.path.exists(path) else []
            df = pd.DataFrame(rows, columns=columns)
            df["date"] = pd.to_datetime(df["date"])
            self._cache[key] = df
        return self._cache[key]

    def has_fundamentals(self, stock_id):
        return not self.financial(stock_id).empty and not self.revenue(stock_id).empty

    def revenue(self, stock_id):
        df = self._load("TaiwanStockMonthRevenue", stock_id, ["date", "revenue"])
        if "avail" not in df:
            df["avail"] = df["date"].map(revenue_available)
        return df

    def financial(self, stock_id):
        df = self._load("TaiwanStockFinancialStatements", stock_id, ["date", "type", "value"])
        if "avail" not in df:
            df["avail"] = df["date"].map(financial_available)
        return df

    def institutional(self, stock_id):
        key = ("inst_long", stock_id)
        if key not in self._cache:
            w = self._load("TaiwanStockInstitutionalInvestorsBuySell", stock_id,
                           ["date", "Foreign_Investor", "Investment_Trust", "Dealer_self"])
            self._cache[key] = w.melt("date", var_name="name", value_name="net").sort_values("date")
        return self._cache[key]


def _between(df, start, end, col="date"):
    return df[(df["date"] >= start) & (df[col] <= end)]


class AsOfDataFetcher(fetcher_mod.DataFetcher):
    """讓 ForwardEPSCalculator 只看得到 as_of 當天已公布的資料。存貨資料未下載，回空表。"""

    def __init__(self, store: Store, prices: dict):
        self.store, self.prices, self.as_of = store, prices, None

    def _fm_request(self, dataset, stock_id, start, end=None):
        start = pd.Timestamp(start)
        if dataset == "TaiwanStockPrice":
            return _between(self.prices[stock_id], start, self.as_of).copy()
        if dataset == "TaiwanStockMonthRevenue":
            return _between(self.store.revenue(stock_id), start, self.as_of, "avail").copy()
        if dataset == "TaiwanStockFinancialStatements":
            return _between(self.store.financial(stock_id), start, self.as_of, "avail").copy()
        return pd.DataFrame()


def forward_score(growth, upside) -> float:
    """與 DailyRecommender._rerank_with_forward_eps 內的公式相同。"""
    parts = []
    if growth is not None:
        parts.append(100 / (1 + np.exp(-(growth - 10) / 15)))
    if upside is not None:
        parts.append(100 / (1 + np.exp(-(upside - 5) / 15)))
    return round(float(np.mean(parts)), 1) if parts else 50.0


def universe_on(close, volume, day, size=UNIVERSE_SIZE):
    """當日成交值前 size 名（股價與成交量條件同線上），再套用成交值下限。"""
    c, v = close.loc[day], volume.loc[day] / 1000
    ok = (c >= FILTER_MIN_PRICE) & (c <= FILTER_MAX_PRICE) & (v >= FILTER_MIN_AVG_VOLUME_K)
    turnover = (c * v / 1e5)[ok].nlargest(size)
    return turnover[turnover >= FILTER_MIN_MARKET_CAP_BILLION]


def rebuild_days(days, prices: dict, close, volume, store: Store) -> pd.DataFrame:
    """回傳每個 (交易日, 股票) 的各面向分數、基礎分與前瞻資料。"""
    scorer = Scorer(FACTOR_WEIGHTS)
    fetcher = AsOfDataFetcher(store, prices)
    calc = feps_mod.ForwardEPSCalculator(fetcher)
    # 關閉 yfinance 備援：它只有「今天」的數字，會把未來資料帶進歷史
    import data.yf_fundamentals as yf_mod
    fetcher_mod._HAS_YFINANCE = False
    yf_mod.get_yf_fundamentals = lambda *_: {}

    rows = []
    for day in days:
        as_of = pd.Timestamp(day)
        fetcher.as_of = as_of
        fetcher_mod.now_tw = lambda: as_of
        scored = []
        for sid, turnover in universe_on(close, volume, day).items():
            has_fund = store.has_fundamentals(sid)
            rev_yoy = fetcher.get_monthly_revenue(sid, months=3)
            if rev_yoy is not None:
                y = rev_yoy["revenue_yoy"].dropna()
                if len(y) and y.iloc[-1] < FILTER_MIN_REVENUE_YOY:
                    continue
            eps = fetcher.get_quarterly_eps(sid, n_quarters=4)
            if eps is not None and eps["eps"].tail(4).sum() <= 0:
                continue

            short, long = as_of - timedelta(days=DEFAULT_DAYS), as_of - timedelta(days=FUNDAMENTAL_DAYS)
            p = _between(prices[sid], short, as_of)
            price = float(p["close"].iloc[-1])
            inst = _between(store.institutional(sid), short, as_of)
            result = scorer.score(
                compute_chips(inst, pd.DataFrame()),
                compute_technical(p),
                compute_fundamental(_between(store.revenue(sid), long, as_of, "avail"),
                                    _between(store.financial(sid), long, as_of, "avail"), price),
                compute_momentum(p),
            )
            scored.append({"date": as_of, "stock_id": sid, "turnover": turnover, "price": price,
                           "has_fund": has_fund, "has_inst": not inst.empty,
                           "base": result["total_score"], **result["category_scores"]})
        scored.sort(key=lambda r: -r["base"])
        for i, r in enumerate(scored):
            r["growth"] = r["upside"] = None
            if i < DEEP_TOP_N and r["base"] >= DEEP_MIN_SCORE:
                f = calc.calculate(r["stock_id"])
                if not f.get("error"):
                    r["growth"], r["upside"] = f["eps_growth_rate"], f["upside_pct"]
        rows += scored
    return pd.DataFrame(rows)
