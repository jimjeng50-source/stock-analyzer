"""
下載回測用的原始資料（可中斷續跑，已存在的檔案會略過）。

    python -m backtest.daily_reco.download --root /path/to/cache

- 股價：Yahoo 日 K（上市＋上櫃全部代號，用來重建每天的成交值排行）
- 月營收、季報、三大法人：FinMind，只抓曾進入成交值前 40 名、出現天數最多的 300 檔

FinMind 免註冊每小時 300 次，全部約 900 次，需要 3 小時左右；設定 FINMIND_TOKEN 可加快。
"""

import argparse
import collections
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from backtest.daily_reco.rebuild import UNIVERSE_SIZE, universe_on
from config import get_runtime_config

FINMIND = "https://api.finmindtrade.com/api/v4/data"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/"
START = "2021-06-01"
TOP_STOCKS = 300
DEALERS = ("Dealer_self", "Dealer_Hedging")


def _finmind(**params):
    token = get_runtime_config("FINMIND_TOKEN")
    if token:
        params["token"] = token
    while True:
        r = requests.get(FINMIND, params=params, timeout=60)
        if r.status_code == 200 and r.json().get("status") == 200:
            return r.json()["data"]
        if r.status_code != 402:
            r.raise_for_status()
            raise RuntimeError(r.json().get("msg", "FinMind 回應異常"))
        print("FinMind 額度用盡，2 分鐘後再試", time.strftime("%H:%M:%S"), flush=True)
        time.sleep(120)


def _save(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(path + ".tmp", path)


def download_prices(root):
    os.makedirs(f"{root}/yh", exist_ok=True)
    info_path = f"{root}/info.json"
    if not os.path.exists(info_path):
        _save(info_path, _finmind(dataset="TaiwanStockInfo"))
    markets = {}
    for r in json.load(open(info_path)):
        if re.match(r"^\d{4,6}$", r["stock_id"]) and r["type"] in ("twse", "tpex"):
            markets.setdefault(r["stock_id"], r["type"])

    def one(item):
        sid, market = item
        path = f"{root}/yh/{sid}.json"
        if os.path.exists(path):
            return
        suffixes = [""] if sid.startswith("^") else [".TW", ".TWO"][::1 if market == "twse" else -1]
        for suffix in suffixes:
            r = requests.get(f"{YAHOO}{sid}{suffix}", timeout=30, headers={"User-Agent": "Mozilla/5.0"},
                             params={"period1": 1530000000, "period2": int(time.time()),
                                     "interval": "1d", "events": "div,split"})
            if r.status_code == 429:
                time.sleep(20)
            elif r.status_code == 200 and (r.json()["chart"]["result"] or [{}])[0].get("timestamp"):
                _save(path, r.json()["chart"]["result"][0])
                return

    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, [("^TWII", "")] + list(markets.items())))


def load_panel(root) -> dict:
    """{代號: DataFrame(open/high/low/close/volume/adj/k)}；close*k、volume/k 為當時的原始值。"""
    panel = {}
    for name in sorted(os.listdir(f"{root}/yh")):
        c = json.load(open(f"{root}/yh/{name}"))
        q = c["indicators"]["quote"][0]
        d = pd.DataFrame({**{k: q[k] for k in ("open", "high", "low", "close", "volume")},
                          "adj": c["indicators"]["adjclose"][0]["adjclose"]}, dtype=float,
                         index=pd.to_datetime(np.array(c["timestamp"]) + 28800, unit="s").normalize())
        d = d[~d.index.duplicated(keep="last")].dropna(subset=["close"])
        k = pd.Series(1.0, index=d.index)
        for e in (c.get("events", {}).get("splits") or {}).values():
            day = pd.Timestamp(e["date"] + 28800, unit="s").normalize()
            k[d.index < day] *= e["numerator"] / e["denominator"]
        d["k"] = k
        if len(d):
            panel[name[:-5]] = d
    return panel


def raw_matrices(panel, start=START):
    """原始收盤價與成交量矩陣；剔除 Yahoo 資料不完整的日期。"""
    cal = panel["^TWII"].loc[start:].index
    stocks = {s: d for s, d in panel.items() if s != "^TWII"}
    close = pd.DataFrame({s: d["close"] * d["k"] for s, d in stocks.items()}).reindex(cal)
    volume = pd.DataFrame({s: d["volume"] / d["k"] for s, d in stocks.items()}).reindex(cal)
    ok = close.notna().sum(axis=1) > 800
    return close[ok], volume[ok]


def frequent_stocks(close, volume, top=TOP_STOCKS):
    """曾進入候選池的股票，依出現天數排序。ETF 沒有財報，不在 FinMind 下載範圍。"""
    n = collections.Counter(s for day in close.index for s in universe_on(close, volume, day, UNIVERSE_SIZE).index)
    return [s for s, _ in n.most_common() if not s.startswith("00")][:top]


def download_finmind(root, stocks):
    os.makedirs(f"{root}/fm", exist_ok=True)

    def fetch(dataset, sid, start, shape):
        path = f"{root}/fm/{dataset}_{sid}.json"
        if not os.path.exists(path):
            _save(path, shape(_finmind(dataset=dataset, data_id=sid, start_date=start)))
            time.sleep(0.3)

    def inst(rows):
        net = collections.defaultdict(lambda: [0, 0, 0])
        for x in rows:
            col = {"Foreign_Investor": 0, "Investment_Trust": 1}.get(x["name"], 2 if x["name"] in DEALERS else None)
            if col is not None:
                net[x["date"]][col] += x["buy"] - x["sell"]
        return [[d, *v] for d, v in sorted(net.items())]

    for s in stocks:
        fetch("TaiwanStockMonthRevenue", s, "2020-06-01", lambda d: [[x["date"], x["revenue"]] for x in d])
        fetch("TaiwanStockFinancialStatements", s, "2018-01-01",
              lambda d: [[x["date"], x["type"], x["value"]] for x in d])
    for s in stocks:
        fetch("TaiwanStockInstitutionalInvestorsBuySell", s, "2021-10-01", inst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    root = ap.parse_args().root
    download_prices(root)
    download_finmind(root, frequent_stocks(*raw_matrices(load_panel(root))))
