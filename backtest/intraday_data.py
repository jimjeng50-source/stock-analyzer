"""
backtest/intraday_data.py
盤中進場訊號回測的歷史資料層（下載 + 本機快取）。

能免費取得的盤中歷史只有 Yahoo 的 K 線：
    1m ≈ 近 29 天、5m ≈ 近 58 天、60m ≈ 近 728 天。
它們「沒有」五檔委買賣，也沒有逐筆內外盤，所以 obi 子訊號無法用這份資料回測。

其他資料：
    日線（5 日均量、MA20、昨收）  Yahoo 1d
    外資／投信買賣超              FinMind TaiwanStockInstitutionalInvestorsBuySell
    股票池                        證交所 MI_INDEX（只用樣本期「之前」的成交金額排名）

原始行情不進版控，快取在 backtest/cache/（已列入 .gitignore）。
"""

import json
import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests

from utils.tz import TW_TZ

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent / "cache"

_YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
_FINMIND = "https://api.finmindtrade.com/api/v4/data"
_MI_INDEX = "https://www.twse.com.tw/exchangeReport/MI_INDEX"
_HEADERS = {"User-Agent": "Mozilla/5.0"}

# Yahoo 各週期可回溯天數（留 1~2 天緩衝）與單次請求天數上限
INTERVALS = {
    "1m": {"minutes": 1, "lookback": 28, "chunk": 7},
    "5m": {"minutes": 5, "lookback": 58, "chunk": 58},
    "60m": {"minutes": 60, "lookback": 725, "chunk": 725},
    "1d": {"minutes": 0, "lookback": 900, "chunk": 900},
}

_FOREIGN = ("Foreign_Investor", "Foreign_Dealer_Self")
_TRUST = ("Investment_Trust",)


def _get_json(url: str, params: dict, retries: int = 3, pause: float = 2.0) -> dict:
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, headers=_HEADERS, timeout=40)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
            if r.status_code in (400, 404, 422):
                break
        except (requests.RequestException, ValueError) as e:
            last = type(e).__name__
        if i < retries - 1:
            time.sleep(pause * (i + 1))
    raise RuntimeError(f"下載失敗（{last}）：{url}")


def parse_yahoo_chart(payload: dict) -> Dict[str, pd.DataFrame]:
    """
    Yahoo chart JSON → {"bars": ts/open/high/low/close/volume, "dividends": date/amount}。
    ts 為台灣時間的「K 棒起始時間」；量維持 Yahoo 原始單位（股）。
    """
    empty = {"bars": pd.DataFrame(columns=["ts", "open", "high", "low", "close", "volume"]),
             "dividends": pd.DataFrame(columns=["date", "amount"])}
    result = ((payload or {}).get("chart") or {}).get("result") or []
    if not result or not result[0].get("timestamp"):
        return empty
    res = result[0]
    q = res["indicators"]["quote"][0]
    bars = pd.DataFrame({"ts": res["timestamp"], **{k: q.get(k) for k in
                         ("open", "high", "low", "close", "volume")}})
    bars = bars.dropna(subset=["open", "high", "low", "close"])
    bars["volume"] = bars["volume"].fillna(0)
    bars["ts"] = pd.to_datetime(bars["ts"], unit="s", utc=True).dt.tz_convert(TW_TZ)
    div = ((res.get("events") or {}).get("dividends") or {}).values()
    dividends = pd.DataFrame(
        [{"date": datetime.fromtimestamp(d["date"], TW_TZ).date().isoformat(),
          "amount": float(d["amount"])} for d in div], columns=["date", "amount"])
    return {"bars": bars.reset_index(drop=True), "dividends": dividends}


def clean_intraday(bars: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """只留 09:00–13:30 的 K 棒、去重、補上 date 欄。"""
    if bars.empty:
        return bars.assign(date=pd.Series(dtype=str))
    b = bars.drop_duplicates("ts", keep="last").sort_values("ts")
    mins = b["ts"].dt.hour * 60 + b["ts"].dt.minute
    b = b[(mins >= 9 * 60) & (mins < 13 * 60 + 30) & (b["ts"].dt.dayofweek < 5)
          & (mins % minutes == 0)].copy()
    b["date"] = b["ts"].dt.strftime("%Y-%m-%d")
    return b.reset_index(drop=True)


def download_bars(stock_id: str, interval: str, now: Optional[datetime] = None,
                  suffix: str = ".TW") -> Dict[str, pd.DataFrame]:
    """下載單一股票的 K 線（依週期自動分段）。"""
    spec = INTERVALS[interval]
    now = now or datetime.now(TW_TZ)
    start, parts, divs = now - timedelta(days=spec["lookback"]), [], []
    while start < now:
        end = min(start + timedelta(days=spec["chunk"]), now)
        out = parse_yahoo_chart(_get_json(_YAHOO.format(symbol=stock_id + suffix), {
            "interval": interval, "period1": int(start.timestamp()),
            "period2": int(end.timestamp()), "events": "div"}))
        parts.append(out["bars"])
        divs.append(out["dividends"])
        start = end
        time.sleep(0.25)
    bars = pd.concat(parts, ignore_index=True)
    dividends = pd.concat(divs, ignore_index=True).drop_duplicates()
    if interval == "1d":
        bars["date"] = bars["ts"].dt.strftime("%Y-%m-%d") if not bars.empty else []
        bars = bars.drop_duplicates("date", keep="last").reset_index(drop=True)
    else:
        bars = clean_intraday(bars, spec["minutes"])
    return {"bars": bars, "dividends": dividends}


def parse_institutional(rows: List[dict]) -> pd.DataFrame:
    """FinMind 三大法人原始列 → date / foreign / trust（單位：張）。"""
    if not rows:
        return pd.DataFrame(columns=["date", "foreign", "trust"])
    df = pd.DataFrame(rows)
    df["net"] = (df["buy"] - df["sell"]) / 1000.0
    out = pd.DataFrame({
        "foreign": df[df["name"].isin(_FOREIGN)].groupby("date")["net"].sum(),
        "trust": df[df["name"].isin(_TRUST)].groupby("date")["net"].sum(),
    }).fillna(0.0)
    return out.rename_axis("date").reset_index()


def download_institutional(stock_id: str, start: str, token: str = "") -> pd.DataFrame:
    params = {"dataset": "TaiwanStockInstitutionalInvestorsBuySell",
              "data_id": stock_id, "start_date": start}
    if token:
        params["token"] = token
    return parse_institutional(_get_json(_FINMIND, params).get("data") or [])


def _cell_num(v) -> float:
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return 0.0


def parse_turnover(payload: dict) -> Dict[str, float]:
    """MI_INDEX → {四碼普通股代號: 成交金額}。排除 ETF（00 開頭）與權證等。"""
    for table in (payload or {}).get("tables") or []:
        fields = table.get("fields") or []
        if "證券代號" in fields and "成交金額" in fields:
            i, j = fields.index("證券代號"), fields.index("成交金額")
            return {str(r[i]).strip(): _cell_num(r[j]) for r in table.get("data") or []
                    if len(str(r[i]).strip()) == 4 and str(r[i]).strip().isdigit()
                    and not str(r[i]).startswith("00")}
    return {}


def select_universe(before: date, n: int, sample_days: int = 5) -> List[str]:
    """
    以 `before` 之前的 sample_days 個交易日平均成交金額，取前 n 檔上市普通股。
    只看樣本期之前的資料，避免「用後來的熱門股回測過去」的前視偏差。
    """
    total: Dict[str, float] = {}
    d, got, tries = before, 0, 0
    while got < sample_days and tries < 25:
        d -= timedelta(days=1)
        tries += 1
        if d.weekday() >= 5:
            continue
        t = parse_turnover(_get_json(_MI_INDEX, {
            "response": "json", "date": d.strftime("%Y%m%d"), "type": "ALLBUT0999"}))
        time.sleep(3)          # 證交所對頻繁請求會封鎖
        if not t:
            continue
        got += 1
        for k, v in t.items():
            total[k] = total.get(k, 0.0) + v
    if not total:
        raise RuntimeError("證交所成交排名抓不到，無法建立股票池")
    return [k for k, _ in sorted(total.items(), key=lambda kv: -kv[1])[:n]]


# ── 快取 ──────────────────────────────────────────────────────────────────────

def _save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def fetch_dataset(interval: str, n_stocks: int, token: str = "",
                  root: Path = CACHE_DIR) -> dict:
    """下載整組資料到快取；已存在的檔案不重抓。回傳 manifest。"""
    base = root / interval
    manifest_path = base / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        today = datetime.now(TW_TZ).date()
        start = today - timedelta(days=INTERVALS[interval]["lookback"])
        manifest = {"interval": interval, "sample_start": start.isoformat(),
                    "downloaded": today.isoformat(),
                    "universe": select_universe(start, n_stocks), "failed": {}}
    chips_from = (date.fromisoformat(manifest["sample_start"]) - timedelta(days=20)).isoformat()
    base.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    manifest["failed"] = {}
    for sid in manifest["universe"]:
        try:
            if not (base / f"{sid}_bars.csv").exists():
                intraday = download_bars(sid, interval)
                daily = download_bars(sid, "1d")
                if intraday["bars"].empty or daily["bars"].empty:
                    raise RuntimeError("Yahoo 無資料")
                _save(daily["bars"], base / f"{sid}_daily.csv")
                _save(daily["dividends"], base / f"{sid}_div.csv")
                _save(intraday["bars"], base / f"{sid}_bars.csv")
            if not (base / f"{sid}_chips.csv").exists():
                _save(download_institutional(sid, chips_from, token), base / f"{sid}_chips.csv")
                time.sleep(0.3)
        except RuntimeError as e:
            logger.warning("%s：%s", sid, e)
            manifest["failed"][sid] = str(e)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def load_dataset(interval: str, root: Path = CACHE_DIR) -> Dict[str, dict]:
    """讀快取 → {stock_id: {"bars", "daily", "chips", "dividends"}}（缺籌碼者 chips 為空表）。"""
    base = root / interval
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for sid in manifest["universe"]:
        if not (base / f"{sid}_bars.csv").exists():
            continue
        bars = pd.read_csv(base / f"{sid}_bars.csv", dtype={"date": str})
        bars["ts"] = pd.to_datetime(bars["ts"])
        chips_path = base / f"{sid}_chips.csv"
        out[sid] = {
            "bars": bars,
            "daily": pd.read_csv(base / f"{sid}_daily.csv", dtype={"date": str}),
            "dividends": pd.read_csv(base / f"{sid}_div.csv", dtype={"date": str}),
            "chips": (pd.read_csv(chips_path, dtype={"date": str}) if chips_path.exists()
                      else parse_institutional([])),
        }
    return out
