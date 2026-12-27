"""
trading/compare.py
並行模擬的比較：每日推薦、強勢股、0050 買進持有

起算日是兩本帳都已建立的第一天，三者從同一天開始比。
0050 以起算日的下一個交易日開盤全額買進，用還原股價計算（含股利），扣買進手續費與滑價。
"""

import logging
import os

import pandas as pd

from config import PAPER_STRATEGIES, PAPER_TRIAL_MONTHS

logger = logging.getLogger(__name__)

BENCH = "0050"
MD_PATH = "reports/paper_compare.md"
CSV_PATH = "reports/paper_compare.csv"


def fetch_bench(start: str) -> pd.DataFrame:
    """0050 還原開盤與收盤價，索引為日期字串。"""
    import yfinance as yf
    # 往前多抓幾天：起算日若是假日，當天之後可能還沒有任何交易日
    since = (pd.Timestamp(start) - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    raw = yf.Ticker(f"{BENCH}.TW").history(start=since, auto_adjust=True)
    if raw.empty:
        raise ValueError(f"取不到 {BENCH} 股價")
    raw = raw[["Open", "Close"]].dropna()
    raw.index = raw.index.strftime("%Y-%m-%d")
    return raw


def bench_equity(prices: pd.DataFrame, start: str, end: str, capital: float, settings: dict) -> pd.Series:
    """起算日為 capital，之後為每日收盤淨值；尚未到進場日時只有起算日一筆。"""
    held = prices[(prices.index > start) & (prices.index <= end)]
    equity = pd.Series({start: float(capital)})
    if held.empty:
        return equity
    cost = (1 + settings["slippage_pct"] / 100) * (1 + settings["commission_rate_pct"] / 100)
    return pd.concat([equity, held["Close"] / (held["Open"].iloc[0] * cost) * capital])


def _stats(equity: pd.Series) -> dict:
    return {"equity": float(equity.iloc[-1]),
            "return_pct": float(equity.iloc[-1] / equity.iloc[0] - 1) * 100,
            "mdd_pct": float((equity / equity.cummax() - 1).min()) * 100}


def build(summaries: dict, settings: dict, as_of: str, get_bench=None) -> dict:
    curves = {k: s["equity"].set_index("as_of_date")["equity"] for k, s in summaries.items()}
    start = max(c.index[0] for c in curves.values())
    end = (pd.Timestamp(start) + pd.DateOffset(months=PAPER_TRIAL_MONTHS)).strftime("%Y-%m-%d")
    # 期滿後數字停在到期日，之後照常模擬但不再改變這份比較
    last = min(as_of, end)
    curves = {k: c[(c.index >= start) & (c.index <= last)] for k, c in curves.items()}

    rows = []
    for key, curve in curves.items():
        closed = summaries[key]["closed"]
        closed = closed[(closed["exit_date"] > start) & (closed["exit_date"] <= last)]
        rows.append({"name": PAPER_STRATEGIES[key]["name"], **_stats(curve), "trades": len(closed),
                     "win_pct": (closed["realized_pnl"] > 0).mean() * 100 if len(closed) else None,
                     "halted": summaries[key]["halted"]})
    try:
        capital = next(iter(summaries.values()))["account"].initial_capital
        bench = bench_equity((get_bench or fetch_bench)(start), start, last, capital, settings)
        curves[BENCH] = bench
        rows.append({"name": "0050 買進持有", **_stats(bench), "trades": None, "win_pct": None, "halted": False})
        warning = ""
    except Exception as e:
        logger.warning("0050 對照資料取得失敗：%s", e)
        warning = "今天取不到 0050 股價，對照暫缺"
    curve_df = pd.DataFrame(curves).sort_index()
    curve_df.columns = [PAPER_STRATEGIES[c]["name"] if c in PAPER_STRATEGIES else c for c in curve_df.columns]
    return {"start": start, "end": end, "as_of": last, "done": as_of >= end,
            "rows": rows, "warning": warning, "curves": curve_df}


def _period(c: dict) -> str:
    if c["done"]:
        return f"{c['start']} 至 {c['end']}，{PAPER_TRIAL_MONTHS} 個月已滿，請依結果決定下一步"
    left = (pd.Timestamp(c["end"]) - pd.Timestamp(c["as_of"])).days
    return f"{c['start']} 起算，{c['end']} 期滿，還有 {left} 天"


def format_message(c: dict) -> str:
    lines = [f"📊【並行模擬比較】{c['as_of']}", _period(c), ""]
    for r in c["rows"]:
        halted = "｜⛔ 已停止進場" if r["halted"] else ""
        lines.append(f"・{r['name']}：{r['return_pct']:+.2f}%（最大回撤 {r['mdd_pct']:.1f}%）{halted}")
    if c["warning"]:
        lines += ["", f"⚠️ {c['warning']}"]
    return "\n".join(lines)


def write_report(c: dict) -> None:
    os.makedirs("reports", exist_ok=True)
    lines = ["# 並行模擬比較", "", f"資料日期：{c['as_of']}　{_period(c)}", "",
             "**模擬交易，未連接任何券商。**", "",
             "| 做法 | 淨值 | 報酬 | 最大回撤 | 已平倉筆數 | 勝率 | 狀態 |",
             "|------|------|------|------|------|------|------|"]
    for r in c["rows"]:
        trades = "—" if r["trades"] is None else r["trades"]
        win = "—" if r["win_pct"] is None else f"{r['win_pct']:.0f}%"
        lines.append(f"| {r['name']} | {r['equity']:,.0f} | {r['return_pct']:+.2f}% | {r['mdd_pct']:.1f}% "
                     f"| {trades} | {win} | {'⛔ 已停止進場' if r['halted'] else '進行中'} |")
    if c["warning"]:
        lines += ["", f"⚠️ {c['warning']}"]
    lines += ["", "- 每日推薦最多投入 60%，強勢股與 0050 可投入 100%，比較報酬時請一併看回撤。",
              "- 0050 含股利；兩個模擬帳戶不計股利。",
              "- 3 個月的交易筆數不多，結果含有運氣成分。",
              "", "明細：[每日推薦](paper_trading.md)、[強勢股](paper_momentum.md)"]
    with open(MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    c["curves"].round(0).to_csv(CSV_PATH, index_label="date", encoding="utf-8-sig")
