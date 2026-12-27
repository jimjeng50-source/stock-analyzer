"""
trading/momentum.py
強勢股訊號：成交值前段的個股中，動能分數最高的 5 檔

規則與回測相同（reports/daily_reco_backtest/README.md 的「動能前 5 名」）：
- 候選池與過濾條件同每日掃描，排除 ETF
- 只用股價：factors.compute_momentum + models.scorer 的動能面分數，不看財報與籌碼
- 大盤閘門：單日跌幅 ≥1.5% 或收盤低於 60 日均線時不進場

訊號存進強勢股自己的資料庫，之後的下單、停損、記帳全部走 trading/engine.py。
"""

import logging
from datetime import date, datetime, timedelta

import pandas as pd

from alerts.risk_monitor import MARKET_DROP_PCT
from config import DEFAULT_DAYS
from factors import compute_momentum
from models.scorer import Scorer
from trading.engine import completed_day

logger = logging.getLogger(__name__)

TOP_N = 5
LABEL = "強勢股"
MIN_BARS = 40           # 90 個日曆天約 60 根日 K；資料太少時動能分數沒有意義


def fetch_universe() -> pd.DataFrame:
    from screener.filter import QuickFilter
    from screener.universe import UniverseManager
    df = UniverseManager().get_universe()
    if df.empty:
        return df
    f = QuickFilter()
    df = f._filter_market_cap_volume(f._filter_price(df))
    return df[~df["stock_id"].astype(str).str.startswith("00")]


def fetch_bars(stock_ids: list, start: date, end: date) -> dict:
    from screener.history_backfill import HistoryBackfiller
    return HistoryBackfiller._bulk_price_history(stock_ids, start, end)


def fetch_index() -> pd.Series:
    import yfinance as yf
    raw = yf.Ticker("^TWII").history(period="6mo", auto_adjust=True)
    if raw.empty:
        raise ValueError("取不到大盤指數")
    closes = raw["Close"].dropna()
    closes.index = closes.index.tz_localize(None).normalize()
    return closes


def market_block_reason(closes: pd.Series) -> str:
    """大盤閘門。空字串代表可以進場。"""
    if len(closes) < 60:
        return "大盤資料不足，今日不進場"
    change = (closes.iloc[-1] / closes.iloc[-2] - 1) * 100
    if change <= MARKET_DROP_PCT:
        return f"大盤單日下跌 {change:.1f}%，今日不進場"
    if closes.iloc[-1] < closes.tail(60).mean():
        return "大盤低於季線，今日不進場"
    return ""


def drop_holidays(bars: dict) -> dict:
    """
    Yahoo 在部分休市日會補一根成交量為 0 的假 K 棒。多出一根會讓 90 天內的根數跨過 61，
    「近 3 個月報酬」因子從無變有，排名就和回測不同，所以剔除多數股票都沒有成交的日期。
    """
    if not bars:
        return bars
    volume = pd.concat({sid: df.set_index("date")["volume"] for sid, df in bars.items()}, axis=1)
    traded = volume.index[(volume.fillna(0) > 0).mean(axis=1) > 0.5]
    return {sid: df[df["date"].isin(traded)] for sid, df in bars.items()}


def rank_stocks(universe: pd.DataFrame, bars: dict, as_of: pd.Timestamp) -> list:
    """回傳動能分數最高的 TOP_N 檔（推薦紀錄格式）。as_of 當天沒有成交資料的股票不列入。"""
    scorer, rows = Scorer(), []
    names = dict(zip(universe["stock_id"].astype(str), universe["stock_name"]))
    for sid, name in names.items():
        df = bars.get(sid)
        if df is None:
            continue
        df = df[(df["date"] <= as_of) & (df["date"] >= as_of - timedelta(days=DEFAULT_DAYS))]
        if len(df) < MIN_BARS or df["date"].iloc[-1] != as_of:
            continue
        score = scorer.score({}, {}, {}, compute_momentum(df))["category_scores"]["momentum"]
        rows.append({"stock_id": sid, "stock_name": name or sid, "total_score": score,
                     "recommendation": LABEL, "current_price": round(float(df["close"].iloc[-1]), 2)})
    rows.sort(key=lambda r: -r["total_score"])
    return [{**r, "rank": i} for i, r in enumerate(rows[:TOP_N], 1)]


def save_signals(db, now: datetime) -> list:
    """
    產生最近一個交易日的訊號並存入 db，回傳要顯示給使用者的說明。
    任何資料取不到時都不進場（既有持股仍由 engine 照常處理）。
    """
    completed, notes = pd.Timestamp(completed_day(now)), []
    try:
        closes = fetch_index()
        closes = closes[closes.index <= completed]
        reason = market_block_reason(closes)
        if reason:
            return [reason]
        as_of = closes.index[-1]
        # 平日沒有當天的大盤資料：休市，或資料來源晚更新
        if as_of < completed and completed.weekday() < 5:
            notes.append(f"大盤資料只到 {as_of.date()}（休市或資料延遲）")
        if db.get_recommendations(as_of.date()):
            return notes
        universe = fetch_universe()
        if universe.empty:
            return ["取不到候選池，今日不進場"]
        ids = universe["stock_id"].astype(str).tolist()
        bars = drop_holidays(fetch_bars(ids, (as_of - timedelta(days=DEFAULT_DAYS)).date(), as_of.date()))
        picks = rank_stocks(universe, bars, as_of)
    except Exception as e:
        logger.warning("強勢股訊號產生失敗：%s", e, exc_info=True)
        return [f"強勢股訊號產生失敗，今日不進場：{e}"]
    if not picks:
        return [f"{as_of.date()} 沒有可用的股價，今日不進場"]
    db.save_recommendations(as_of.date(), picks)
    return notes
