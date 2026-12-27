"""
trading/report.py
模擬下單的彙整與輸出

Telegram、Streamlit、reports/ 都從 load_summary() 取數字，確保三邊一致。
"""

import os

import pandas as pd

from trading.broker import BUY
from trading.risk import loss_floor

SETTING_LABELS = {
    "enabled": "允許新進場",
    "initial_capital": "起始資金（元，僅首次建立帳戶時生效）",
    "max_position_pct": "單檔上限（% 總權益）",
    "max_total_exposure_pct": "總曝險上限（% 總權益）",
    "max_total_loss_pct": "總虧損上限（% 起始資金，達到即停止新進場）",
    "stop_loss_pct": "停損（% 跌幅）",
    "max_holding_days": "最長持有（日曆天）",
    "lot_size": "交易單位（股；1＝零股，1000＝整張）",
    "min_order_amount": "單筆最低金額（元）",
    "signal_max_age_days": "推薦訊號有效期（日曆天）",
    "commission_rate_pct": "手續費率（%）",
    "min_commission": "最低手續費（元）",
    "tax_rate_pct": "證交稅率（%，賣出）",
    "slippage_pct": "滑價（%）",
}


def settings_table(settings: dict, strategy: str = "reco") -> pd.DataFrame:
    """設定值與是否為預設值。"""
    from config import get_paper_defaults
    defaults = get_paper_defaults(strategy)
    return pd.DataFrame([
        {"設定": label, "目前值": str(settings[key]),
         "狀態": "預設值" if settings[key] == defaults[key] else "已自訂"}
        for key, label in SETTING_LABELS.items()
    ])


def load_summary(broker) -> dict:
    """帳戶、持股、已平倉交易、待成交委託、權益曲線。"""
    account = broker.get_account()
    with broker.db._conn() as conn:
        closed = pd.read_sql_query(
            "SELECT stock_id, stock_name, quantity, entry_date, entry_price, exit_date, "
            "exit_price, exit_reason, realized_pnl, realized_pnl / cost * 100 AS return_pct "
            "FROM paper_positions WHERE exit_date IS NOT NULL ORDER BY exit_date DESC, id DESC",
            conn)
        equity = pd.read_sql_query("SELECT * FROM paper_equity ORDER BY as_of_date", conn)
    return {
        "account": account,
        "halted": broker.is_halted(),
        "total_return_pct": (account.equity / account.initial_capital - 1) * 100,
        "exposure_pct": account.exposure / account.equity * 100 if account.equity > 0 else 0.0,
        "positions": broker.get_positions(),
        "pending": broker.get_pending_orders(),
        "closed": closed,
        "win_rate": float((closed["realized_pnl"] > 0).mean()) if len(closed) else None,
        "equity": equity,
    }


def halt_text(summary: dict, settings: dict) -> str:
    """總虧損達上限時的說明；未達上限回傳空字串。"""
    if not summary["halted"]:
        return ""
    floor = loss_floor(summary["account"].initial_capital, settings)
    return (f"總虧損已達 {settings['max_total_loss_pct']:g}% 上限（淨值曾降至 {floor:,.0f} 元或更低），"
            "已停止新進場，請重新評估。既有持股仍依原規則出場。")


def _side(order) -> str:
    return "買進" if order.side == BUY else "賣出"


def format_message(result, summary: dict, settings: dict, name: str = "每日推薦") -> str:
    """Telegram 訊息。"""
    a = summary["account"]
    lines = [
        f"🧪【模擬下單：{name}】{result.as_of_date}",
        "（非真實交易，未連接券商）",
        "",
        f"💼 總權益 {a.equity:,.0f} 元（{summary['total_return_pct']:+.2f}%）",
        f"　已實現 {a.realized_pnl:+,.0f}｜未實現 {a.unrealized_pnl:+,.0f}",
        f"　曝險 {summary['exposure_pct']:.0f}%（上限 {settings['max_total_exposure_pct']:g}%）",
    ]
    if summary["halted"]:
        lines += ["", f"⛔ {halt_text(summary, settings)}"]
    if result.warnings:
        lines += ["", "⚠️ 注意"] + [f"・{w}" for w in result.warnings]
    if result.filled:
        lines += ["", "✅ 成交"]
        lines += [f"・{o.fill_date} {_side(o)} {o.stock_id} {o.stock_name} "
                  f"{o.quantity:,} 股 @ {o.fill_price:,.2f}" for o in result.filled]
    if result.new_orders:
        lines += ["", "📝 新委託（下一交易日開盤）"]
        lines += [f"・{_side(o)} {o.stock_id} {o.stock_name} {o.quantity:,} 股｜{o.reason}"
                  for o in result.new_orders]
    if result.cancelled:
        lines += ["", "🚫 取消"]
        lines += [f"・{o.stock_id} {o.stock_name}：{o.note}" for o in result.cancelled]
    if result.rejected:
        lines += ["", "🛡️ 風控未下單"]
        lines += [f"・{o.stock_id} {o.stock_name}：{o.note}" for o in result.rejected]
    if summary["positions"]:
        lines += ["", f"📦 持股（{len(summary['positions'])} 檔）"]
        for p in summary["positions"]:
            stale = f"｜價格為 {p.last_date}" if p.last_date < result.as_of_date else ""
            lines.append(f"・{p.stock_id} {p.stock_name}｜{p.entry_price:,.2f}→{p.last_close:,.2f}"
                         f"（{p.return_pct:+.1f}%）{stale}")
    else:
        lines += ["", "📦 目前無持股"]
    return "\n".join(lines)


def write_reports(result, summary: dict, settings: dict, strategy: str = "reco") -> None:
    """輸出 reports/ 下該做法的報告與已平倉明細 CSV（由 workflow commit 回 repo）。"""
    from config import PAPER_STRATEGIES
    info = PAPER_STRATEGIES[strategy]
    os.makedirs("reports", exist_ok=True)
    a = summary["account"]
    win = f"{summary['win_rate'] * 100:.0f}%" if summary["win_rate"] is not None else "—"
    lines = [
        f"# 模擬下單報告：{info['name']}", "",
        f"資料日期：{result.as_of_date}　**模擬交易，未連接任何券商。**", "",
        "| 總權益 | 總報酬 | 現金 | 持股市值 | 已實現 | 未實現 | 曝險 | 已平倉勝率 |",
        "|------|------|------|------|------|------|------|------|",
        f"| {a.equity:,.0f} | {summary['total_return_pct']:+.2f}% | {a.cash:,.0f} "
        f"| {a.market_value:,.0f} | {a.realized_pnl:+,.0f} | {a.unrealized_pnl:+,.0f} "
        f"| {summary['exposure_pct']:.0f}% | {win} |",
    ]
    if summary["halted"]:
        lines += ["", f"**⛔ {halt_text(summary, settings)}**"]
    lines += ["", "## 持股", ""]
    if summary["positions"]:
        lines += ["| 代號 | 名稱 | 股數 | 進場日 | 進場價 | 最新價（日期） | 漲跌 | 停損價 | 未實現 |",
                  "|------|------|------|------|------|------|------|------|------|"]
        for p in summary["positions"]:
            stop = p.entry_price * (1 - settings["stop_loss_pct"] / 100)
            lines.append(
                f"| {p.stock_id} | {p.stock_name} | {p.quantity:,} | {p.entry_date} "
                f"| {p.entry_price:,.2f} | {p.last_close:,.2f}（{p.last_date}） "
                f"| {p.return_pct:+.1f}% | {stop:,.2f} | {p.unrealized_pnl:+,.0f} |")
    else:
        lines.append("（無）")
    lines += ["", "## 待成交委託", ""]
    lines += [f"- {_side(o)} {o.stock_id} {o.stock_name} {o.quantity:,} 股｜{o.reason}"
              for o in summary["pending"]] or ["（無）"]
    if result.rejected:
        lines += ["", "## 本次風控未下單", ""]
        lines += [f"- {o.stock_id} {o.stock_name}：{o.note}" for o in result.rejected]
    if result.warnings:
        lines += ["", "## 注意", ""] + [f"- {w}" for w in result.warnings]
    lines += ["", "## 設定", "", "| 設定 | 目前值 | 狀態 |", "|------|------|------|"]
    lines += [f"| {r['設定']} | {r['目前值']} | {r['狀態']} |"
              for _, r in settings_table(settings, strategy).iterrows()]
    lines += ["", "*由 stock-analyzer 自動產出。僅供研究參考，不構成投資建議。*"]
    with open(f"reports/{info['report']}.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    summary["closed"].to_csv(f"reports/{info['report']}_trades.csv", index=False, encoding="utf-8-sig")
