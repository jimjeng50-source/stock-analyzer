"""
backtest/run_intraday.py
盤中進場訊號回測的執行入口。

    python -m backtest.run_intraday fetch --interval 5m --stocks 100
    python -m backtest.run_intraday run   --interval 5m      # 或 60m
    python -m backtest.run_intraday fidelity                 # 需先 fetch 1m 與 5m

run 的流程（順序固定，不看驗證期結果回頭改參數）：
    1. 重播 K 棒 → 正式評分程式的子訊號
    2. 依時間切調參期 60%／間隔 5 日／驗證期
    3. 只在調參期跑網格，選出信賴區間下緣最高的一組
    4. 先驗值與入選參數各在驗證期跑「一次」，並和隨機選股對照
結果寫到 reports/intraday_backtest/<interval>.json 與 .csv。
"""

import argparse
import json
import logging
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd

from backtest import intraday_data as data_mod
from backtest.intraday_engine import (Costs, Params, StockTape, component_ic, random_baseline,
                                      replay_stock, simulate, split_days, stats, tune)

OUT_DIR = Path(__file__).resolve().parent.parent / "reports" / "intraday_backtest"
# 樣本太少的參數組不列入選拔
MIN_TRADES, MIN_DAYS = 30, 10
IC_TIMES = {"5m": "10:30", "60m": "12:00"}


def build_tapes(interval: str, root: Path = data_mod.CACHE_DIR) -> dict:
    minutes = data_mod.INTERVALS[interval]["minutes"]
    tapes = {}
    for sid, d in data_mod.load_dataset(interval, root).items():
        feat = replay_stock(sid, d, minutes)
        if not feat.empty:
            tapes[sid] = StockTape(sid, feat, dict(zip(d["dividends"]["date"],
                                                       d["dividends"]["amount"])))
    return tapes


def evaluate(tapes, params, costs, days, overnight) -> dict:
    trades = simulate(tapes, params, costs, set(days), overnight)
    out = stats(trades)
    if out["trades"]:
        out["baseline_net"] = random_baseline(tapes, trades, params, costs)
        out["excess"] = out["mean_net"] - out["baseline_net"]
        # 同一根 K 棒先後順序不明的比例，以及「全部當成先停利」的樂觀上限
        out["ambiguous_share"] = float(trades["ambiguous"].mean())
        out["mean_net_if_target_first"] = float(trades["net_best"].mean())
        out["exit_reasons"] = trades["reason"].value_counts().to_dict()
    return out


def verdict(val: dict) -> str:
    """事先定好的採用標準：驗證期成本後仍為正、下緣 > 0，且贏過隨機選股。"""
    if val.get("trades", 0) < MIN_TRADES or val.get("days", 0) < MIN_DAYS:
        return "insufficient"
    if val["ci_low"] > 0 and val["excess"] > 0:
        return "adopt"
    return "reject"


def run_backtest(tapes: dict, interval: str, costs: Costs = Costs()) -> dict:
    overnight = data_mod.INTERVALS[interval]["minutes"] >= 30
    all_days = sorted({d for t in tapes.values() for d in t.days})
    # 最後幾天的部位還沒走完持有期；若留下，只有「很快停損」的單會被算到
    usable = all_days[:-(Params().max_hold_days + 1)]
    tune_days, val_days = split_days(usable)
    grid_df = tune(tapes, costs, tune_days, MIN_TRADES, MIN_DAYS, overnight)
    best = grid_df.iloc[0]
    prior = Params()
    result = {
        "interval": interval, "stocks": len(tapes), "bars": int(sum(len(t.o) for t in tapes.values())),
        "tune_period": [tune_days[0], tune_days[-1], len(tune_days)],
        "validation_period": [val_days[0], val_days[-1], len(val_days)],
        "configs_tried": len(grid_df), "configs_eligible": int(grid_df["eligible"].sum()),
        "prior": {"tune": evaluate(tapes, prior, costs, tune_days, overnight),
                  "validation": evaluate(tapes, prior, costs, val_days, overnight)},
        "ic_tune": component_ic(tapes, costs, tune_days, IC_TIMES[interval]).to_dict("records"),
        "ic_validation": component_ic(tapes, costs, val_days, IC_TIMES[interval]).to_dict("records"),
    }
    if best["eligible"]:
        p = best["params"]
        val = evaluate(tapes, p, costs, val_days, overnight)
        result["selected"] = {
            "name": best["name"], "min_score": p.min_score, "weights": dict(p.weights),
            "exit": dict(zip(("max_stop", "min_stop", "target_1", "target_2", "time_stop_days",
                              "max_hold_days"), p.exit_key())),
            "tune": evaluate(tapes, p, costs, tune_days, overnight), "validation": val,
            "verdict": verdict(val)}
    # 門檻敏感度（固定先驗權重與出場），兩期並列，看關係是否穩定
    result["thresholds"] = [
        {"min_score": th, "tune": stats(simulate(tapes, Params(min_score=th), costs, set(tune_days), overnight)),
         "validation": stats(simulate(tapes, Params(min_score=th), costs, set(val_days), overnight))}
        for th in (50, 55, 60, 65, 70, 75, 80)]
    # 成本敏感度：先驗參數、全部可用日期
    variants = {"free": Costs(0, 0, 0, 0, 0), "no_slippage": replace(costs, slippage_ticks=0.0),
                "fee_60pct": replace(costs, buy_fee=costs.buy_fee * 0.6, sell_fee=costs.sell_fee * 0.6),
                "base": costs, "two_ticks": replace(costs, slippage_ticks=2.0)}
    result["cost_sensitivity"] = {
        k: stats(simulate(tapes, prior, c, set(usable), overnight)) for k, c in variants.items()}
    # 否決線：拿掉單一否決後，全樣本多出來的交易表現如何
    base = simulate(tapes, prior, costs, set(usable), overnight)
    seen = set(zip(base["stock_id"], base["signal_i"]))
    result["vetoes"] = []
    for v in prior.vetoes:
        t = simulate(tapes, Params(vetoes=tuple(x for x in prior.vetoes if x != v)),
                     costs, set(usable), overnight)
        extra = t[[k not in seen for k in zip(t["stock_id"], t["signal_i"])]]
        result["vetoes"].append({"veto": v, "extra": stats(extra)})
    result["_grid"] = grid_df
    return result


def fidelity(fine: dict, coarse: dict, costs: Costs = Costs(), min_score: float = 70) -> dict:
    """
    1 分 K 與 5 分 K 在同股票、同時點的分數差異。1 分 K 較接近正式的 30 秒輪詢，
    用來判斷 5 分 K 近似可不可信。1 分 K 只有約 20 天，不足以切調參／驗證期。
    """
    parts = [fine[s].feat[["stock_id", "ts", "prod_score"]].merge(
        coarse[s].feat[["stock_id", "ts", "prod_score"]], on=["stock_id", "ts"],
        suffixes=("_1m", "_5m")) for s in fine if s in coarse]
    m = pd.concat(parts)
    a, b = m["prod_score_1m"], m["prod_score_5m"]
    both, either = ((a >= min_score) & (b >= min_score)).sum(), ((a >= min_score) | (b >= min_score)).sum()
    days = sorted({d for t in fine.values() for d in t.days})[:-(Params().max_hold_days + 1)]
    ids = {s: coarse[s] for s in fine if s in coarse}
    return {"points": len(m), "stocks": len(parts), "correlation": float(a.corr(b)),
            "mean_abs_diff": float((a - b).abs().mean()),
            "alert_overlap": float(both / either) if either else float("nan"),
            "same_days": [days[0], days[-1], len(days)],
            "prior_1m": stats(simulate(fine, Params(), costs, set(days))),
            "prior_5m": stats(simulate(ids, Params(), costs, set(days)))}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="下載行情到快取")
    f.add_argument("--stocks", type=int, default=100)
    r = sub.add_parser("run", help="用快取跑回測")
    r.add_argument("--fee-discount", type=float, default=1.0, help="手續費折數，例如 0.6＝六折")
    r.add_argument("--slippage", type=float, default=1.0, help="每次市價成交的滑價檔數")
    r.add_argument("--no-write", action="store_true", help="只印結果，不寫檔")
    f.add_argument("--interval", choices=["1m", "5m", "60m"], default="5m")
    r.add_argument("--interval", choices=["5m", "60m"], default="5m")
    sub.add_parser("fidelity", help="比較 1 分 K 與 5 分 K 的分數（兩者都要先 fetch）")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if a.cmd == "fetch":
        m = data_mod.fetch_dataset(a.interval, a.stocks, os.getenv("FINMIND_TOKEN", ""))
        print(f"{len(m['universe']) - len(m['failed'])} 檔完成，失敗 {m['failed']}")
        return
    if a.cmd == "fidelity":
        text = json.dumps(fidelity(build_tapes("1m"), build_tapes("5m")), ensure_ascii=False,
                          indent=1, default=float)
        print(text)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "fidelity.json").write_text(text + "\n", encoding="utf-8")
        return
    base = Costs()
    costs = Costs(buy_fee=base.buy_fee * a.fee_discount, sell_fee=base.sell_fee * a.fee_discount,
                  slippage_ticks=a.slippage)
    result = run_backtest(build_tapes(a.interval), a.interval, costs)
    grid_df: pd.DataFrame = result.pop("_grid").drop(columns="params")
    result["costs"] = costs.__dict__
    text = json.dumps(result, ensure_ascii=False, indent=1, default=float)
    print(text)
    if not a.no_write:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"{a.interval}.json").write_text(text + "\n", encoding="utf-8")
        grid_df.round(5).to_csv(OUT_DIR / f"{a.interval}_grid.csv", index=False)


if __name__ == "__main__":
    main()
