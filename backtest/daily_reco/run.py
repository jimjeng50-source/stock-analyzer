"""
執行每日推薦回測並輸出結果表。

    python -m backtest.daily_reco.run --root /path/to/cache --out reports/daily_reco_backtest

先用 backtest.daily_reco.download 下載資料。逐日還原的分數會存成 <root>/scores.pkl 供重複使用。
"""

import argparse
import itertools
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from backtest.daily_reco import rebuild as rb
from backtest.daily_reco import simulate as sim
from backtest.daily_reco.download import START, load_panel, raw_matrices
from config import FORWARD_EPS_RERANK_WEIGHT as W_FWD

BENCH = "0050"
SPLIT = "2025-01-01"            # 之前用來挑參數，之後只用來驗證
FIRST = "2022-01-01"
LIVE = sim.Rule()
FULL = dict(position_pct=0.20, exposure_pct=1.00)
_ctx = {}


def _init(root, start=START):
    panel = load_panel(root)
    close, volume = raw_matrices(panel, start)
    prices = {s: pd.DataFrame({"date": d.index, "open": d["open"] * d["k"], "high": d["high"] * d["k"],
                               "low": d["low"] * d["k"], "close": d["close"] * d["k"],
                               "volume": d["volume"] / d["k"]}).reset_index(drop=True)
              for s, d in panel.items()}
    _ctx.update(prices=prices, close=close, volume=volume, root=root)


def _rebuild(days):
    return rb.rebuild_days(days, _ctx["prices"], _ctx["close"], _ctx["volume"], rb.Store(_ctx["root"]))


def build_scores(root, days, workers=4):
    chunks = [days[i:i + 10] for i in range(0, len(days), 10)]
    with Pool(workers, initializer=_init, initargs=(root,)) as pool:
        return pd.concat(pool.map(_rebuild, chunks, chunksize=1), ignore_index=True)


def _momentum(days):
    from factors import compute_momentum
    from models.scorer import Scorer
    scorer, rows = Scorer(), []
    for day in days:
        for sid in rb.universe_on(_ctx["close"], _ctx["volume"], day).index:
            if sid.startswith("00"):
                continue
            c = _ctx["close"][sid].loc[day - pd.Timedelta(days=rb.DEFAULT_DAYS):day].dropna()
            m = compute_momentum(pd.DataFrame({"date": c.index, "close": c.to_numpy()}))
            score = scorer.score({}, {}, {}, m)["category_scores"]["momentum"]
            rows.append({"date": day, "stock_id": sid, "base": score, "final": score, "has_fund": True})
    return rows


def build_momentum(root, days, workers=4):
    """只用股價的動能分數。不需要財報，可以往前測到挑參數時沒看過的 2019-2021 年。"""
    with Pool(workers, initializer=_init, initargs=(root, "2018-10-01")) as pool:
        return pd.DataFrame(sum(pool.map(_momentum, [days[i::workers] for i in range(workers)]), []))


def add_final(scores):
    s = scores.copy()
    none = lambda v: None if pd.isna(v) else v
    s["forward"] = [rb.forward_score(none(g), none(u)) for g, u in zip(s["growth"], s["upside"])]
    # eps_growth_rate 是小數（0.38 = 38%），但線上公式以百分比計算；另算修正版供比較
    s["forward_fix"] = [rb.forward_score(None if pd.isna(g) else g * 100, none(u))
                        for g, u in zip(s["growth"], s["upside"])]
    for col, f in (("final", "forward"), ("final_fix", "forward_fix")):
        s[col] = (1 - W_FWD) * s["base"] + W_FWD * s[f]
    return s


class Study:
    def __init__(self, scores, panel, calendar, capital):
        self.scores = scores[scores["has_fund"]].reset_index(drop=True)
        self.market = sim.Market({s: panel[s] for s in set(scores["stock_id"]) | {BENCH}}, calendar)
        self.warning = sim.gate_warning(panel["^TWII"]["close"]).reindex(calendar).fillna(False)
        self.capital = capital

    def span(self, start=None, end=None):
        d = self.market.dates
        return (d.searchsorted(pd.Timestamp(start or FIRST)),
                len(d) - 1 if end is None else d.searchsorted(pd.Timestamp(end)) - 1)

    def picks(self, rule):
        return sim.select(self.scores, rule, self.warning)

    @staticmethod
    def _summary(path, days):
        return {"cagr": path[-1] ** (365.25 / days) - 1, "total": path[-1] - 1,
                "mdd": (path / np.maximum.accumulate(path) - 1).min()}

    def account(self, rule, start=None, end=None, picks_idx=None):
        a, b = self.span(start, end)
        idx = sim.to_index(self.picks(rule), self.market) if picks_idx is None else picks_idx
        eq, trades, _ = sim.run_account(idx, self.market, rule, self.capital, a, b)
        days = (self.market.dates[b] - self.market.dates[a]).days
        t = np.array(trades)
        return {**self._summary(eq / self.capital, days), "trades": len(t),
                "win": (t > 0).mean() if len(t) else np.nan, "avg_trade": t.mean() if len(t) else np.nan}

    def bench(self, start=None, end=None, weight=1.0):
        """買進持有 0050；weight<1 為固定比例（每日再平衡，其餘放現金）。"""
        a, b = self.span(start, end)
        px = self.market.close[a:b + 1, self.market.ids[BENCH]]
        path = np.concatenate([[1.0], np.cumprod(1 + weight * (px[1:] / px[:-1] - 1))])
        return self._summary(path, (self.market.dates[b] - self.market.dates[a]).days)

    def random_control(self, rule, start=None, end=None, n=200, seed=0):
        """同一天、同樣檔數，但從當天通過過濾的股票中隨機挑。"""
        rng = np.random.default_rng(seed)
        pool = self.scores.groupby("date")["stock_id"].apply(np.array).to_dict()
        real = self.picks(rule)
        out = []
        for _ in range(n):
            fake = {d: list(rng.choice(pool[d], len(v), replace=False)) for d, v in real.items()}
            out.append(self.account(rule, start, end, sim.to_index(fake, self.market)))
        return pd.DataFrame(out)

    def signal_row(self, rule, start=None, end=None):
        r = sim.signal_returns(self.picks(rule), self.market, BENCH)
        if r.empty:
            return {}
        r = r[(r["date"] >= (start or FIRST)) & (r["date"] < (end or "2100"))]
        row = {"days": r["date"].nunique(), "picks": len(r)}
        for h in (5, 20, 40):
            x = r.dropna(subset=[f"r{h}"])
            ex = x[f"r{h}"] - x[f"b{h}"]
            by_month = ex.groupby(x["date"].dt.to_period("M")).mean()
            row.update({f"ret{h}": x[f"r{h}"].mean(), f"win{h}": (x[f"r{h}"] > 0).mean(), f"excess{h}": ex.mean(),
                        f"t{h}": by_month.mean() / by_month.std() * np.sqrt(len(by_month))})
        return row

    def rank_ic(self, horizon=20):
        """各面向分數與未來報酬的每日橫斷面等級相關；t 值以月平均計算，降低重疊樣本的影響。"""
        m, s = self.market, self.scores
        t = m.dates.get_indexer(s["date"])
        j = s["stock_id"].map(m.ids).to_numpy()
        ok = t + horizon < len(m.dates)
        fwd = np.full(len(s), np.nan)
        fwd[ok] = m.close[t[ok] + horizon, j[ok]] / m.open[t[ok] + 1, j[ok]] - 1
        d = s.assign(fwd=fwd).dropna(subset=["fwd"])
        rows = {}
        for col in ("base", "fundamental", "chips", "technical", "momentum", "risk"):
            ranked = d.groupby("date")[[col, "fwd"]].rank()
            ic = ranked.groupby(d["date"]).apply(lambda g: g[col].corr(g["fwd"]))
            monthly = ic.groupby(ic.index.to_period("M")).mean()
            rows[col] = {"ic": ic.mean(), "t": monthly.mean() / monthly.std() * np.sqrt(len(monthly)),
                         "ic_before": ic[ic.index < SPLIT].mean(), "ic_after": ic[ic.index >= SPLIT].mean()}
        return pd.DataFrame(rows).T

    def grid(self):
        rows = []
        for score, th, gate, hold, stop, full in itertools.product(
                ("final", "final_fix", "fundamental", "chips", "momentum", "risk"), (0, 50, 55, 60, 65),
                (True, False), (20, 60, 120), (None, 0.08, 0.12, 0.20), (False, True)):
            rule = LIVE.but(score=score, threshold=th, gate=gate, max_hold_days=hold, stop_loss=stop,
                            **(FULL if full else {}))
            idx = sim.to_index(self.picks(rule), self.market)
            before, after = self.account(rule, None, SPLIT, idx), self.account(rule, SPLIT, None, idx)
            rows.append({"score": score, "threshold": th, "gate": gate, "hold": hold, "stop": stop, "full": full,
                         **{f"{k}_before": v for k, v in before.items()},
                         **{f"{k}_after": v for k, v in after.items()}})
        return pd.DataFrame(rows)

    def gate_effect(self, grid):
        """同一組參數只差有沒有大盤閘門，閘門版本較好的比例與差距中位數。"""
        keys = ["score", "threshold", "hold", "stop", "full"]
        g = grid.fillna({"stop": 9}).set_index(keys + ["gate"]).unstack("gate")
        return pd.DataFrame({p: {f"{m}_{k}": f((g[f"{m}_{p}"][True] - g[f"{m}_{p}"][False]))
                                 for m in ("cagr", "mdd")
                                 for k, f in (("better", lambda d: (d > 0).mean()), ("diff", lambda d: d.median()))}
                             for p in ("before", "after")})

    def goals(self, rule, start=None, picks_idx=None):
        a, b = self.span(start)
        idx = sim.to_index(self.picks(rule), self.market) if picks_idx is None else picks_idx
        return sim.goal_table(idx, self.market, rule, self.capital, range(a, b - 19))

    def bench_goals(self, start=None):
        a, b = self.span(start)
        return sim.bench_goal_table(self.market, BENCH, range(a, b - 19))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--capital", type=float, default=1_000_000)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    panel = load_panel(args.root)
    close, _ = raw_matrices(panel)
    calendar = close.loc["2021-12-01":].index
    cache = os.path.join(args.root, "scores.pkl")
    if not os.path.exists(cache):
        build_scores(args.root, list(calendar), args.workers).to_pickle(cache)
    raw = pd.read_pickle(cache)
    study = Study(add_final(raw), panel, calendar, args.capital)

    coverage = raw[raw["date"] >= FIRST].groupby(raw["date"].dt.year)[["has_fund", "has_inst"]].mean()
    coverage.to_csv(f"{args.out}/coverage.csv", float_format="%.3f")

    rows = []
    for gate, th in itertools.product((True, False), (0, 50, 55, 60, 65, 70)):
        rule = LIVE.but(threshold=th, gate=gate)
        for period, a, b in (("全部", None, None), ("2022-2024", None, SPLIT), ("2025-2026", SPLIT, None)):
            rows.append({"gate": gate, "threshold": th, "period": period,
                         **study.signal_row(rule, a, b), **study.account(rule, a, b)})
    pd.DataFrame(rows).to_csv(f"{args.out}/thresholds.csv", index=False, float_format="%.4f")

    rows = []
    for period, a, b in (("全部", None, None), ("2022-2024", None, SPLIT), ("2025-2026", SPLIT, None)):
        rows.append({"period": period, "who": "每日推薦", **study.account(LIVE, a, b)})
        ctl = study.random_control(LIVE, a, b)
        rows.append({"period": period, "who": "隨機選股（中位數）", **ctl.median().to_dict(),
                     "beat_random": (rows[-1]["cagr"] > ctl["cagr"]).mean()})
        rows.append({"period": period, "who": "0050 六成部位", **study.bench(a, b, 0.6)})
        rows.append({"period": period, "who": "0050 全額", **study.bench(a, b)})
    pd.DataFrame(rows).to_csv(f"{args.out}/versus.csv", index=False, float_format="%.4f")

    study.rank_ic().to_csv(f"{args.out}/score_ic.csv", float_format="%.4f")
    grid = study.grid().sort_values("cagr_before", ascending=False)
    grid.to_csv(f"{args.out}/grid.csv", index=False, float_format="%.4f")

    study.gate_effect(grid).to_csv(f"{args.out}/gate_effect.csv", float_format="%.3f")

    long_cal = raw_matrices(panel, "2018-10-01")[0].loc["2018-12-28":].index
    momentum = Study(build_momentum(args.root, list(long_cal), args.workers), panel, long_cal, args.capital)
    rows = []
    for hold, stop, gate in itertools.product((10, 20, 40, 60), (None, 0.08, 0.12), (True, False)):
        rule = LIVE.but(threshold=0, max_hold_days=hold, stop_loss=stop, gate=gate, **FULL)
        idx = sim.to_index(momentum.picks(rule), momentum.market)
        for period, a, b in (("2019-2021", "2019-01-01", FIRST), ("2022-2024", FIRST, SPLIT), ("2025-2026", SPLIT, None)):
            rows.append({"hold": hold, "stop": stop, "gate": gate, "period": period, **momentum.account(rule, a, b, idx)})
    pd.DataFrame(rows).to_csv(f"{args.out}/momentum.csv", index=False, float_format="%.4f")
    mom_rule = LIVE.but(threshold=0, max_hold_days=20, stop_loss=0.12, **FULL)

    goal_rows = []
    for name, table in (("每日推薦", study.goals(LIVE)),
                        ("每日推薦，滿倉（5 檔各 20%）", study.goals(LIVE.but(**FULL))),
                        ("動能前 5 名，滿倉，持有 20 天", momentum.goals(mom_rule, FIRST)),
                        ("0050 全額", study.bench_goals())):
        goal_rows += [{"who": name, "days": h, **v} for h, v in table.items()]
    pd.DataFrame(goal_rows).to_csv(f"{args.out}/goals.csv", index=False, float_format="%.4f")
    print(json.dumps({"rows": len(raw), "coverage": coverage.mean().round(3).to_dict()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
