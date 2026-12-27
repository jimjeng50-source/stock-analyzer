import json
import os
from dotenv import load_dotenv

load_dotenv()

_LOCAL_CONFIG_PATH = "data/local_config.json"


def _get_secret(key: str, default: str = "") -> str:
    """
    讀取 API 金鑰，依序嘗試：
      1. 環境變數 / .env 檔（本地開發、Docker、Render）
      2. st.secrets（Streamlit Community Cloud）
    """
    val = os.getenv(key, "")
    if val:
        return val
    try:
        import streamlit as st
        return st.secrets.get(key, default)
    except Exception:
        return default


def get_runtime_config(key: str, default: str = "") -> str:
    """
    在執行時（非模組載入時）讀取設定值。
    優先序：data/local_config.json → 環境變數 → .env → st.secrets
    供需要動態讀取的場景使用（例如透過 Streamlit 設定頁面更新 API key）。
    """
    try:
        with open(_LOCAL_CONFIG_PATH, "r", encoding="utf-8") as f:
            local = json.load(f)
        val = local.get(key, "")
        if val:
            return str(val)
    except Exception:
        pass
    return _get_secret(key, default)


def save_local_config(updates: dict) -> None:
    """將 API key 更新寫入 data/local_config.json。"""
    os.makedirs(os.path.dirname(_LOCAL_CONFIG_PATH), exist_ok=True)
    try:
        with open(_LOCAL_CONFIG_PATH, "r", encoding="utf-8") as f:
            existing = json.load(f)
    except Exception:
        existing = {}
    existing.update(updates)
    with open(_LOCAL_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


FINMIND_TOKEN = _get_secret("FINMIND_TOKEN")
ANTHROPIC_API_KEY = _get_secret("ANTHROPIC_API_KEY")
TELEGRAM_BOT_TOKEN = _get_secret("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = _get_secret("TELEGRAM_CHAT_ID")   # 推播目標 chat_id（向 Bot 發 /start 後取得）

# v3 新增
SMTP_HOST = _get_secret("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(_get_secret("SMTP_PORT", "587") or "587")
SMTP_USER = _get_secret("SMTP_USER")
SMTP_PASSWORD = _get_secret("SMTP_PASSWORD")
ALERT_EMAIL = _get_secret("ALERT_EMAIL")
CLAUDE_MODEL = "claude-sonnet-4-6"

# 預設取資料天數（股價、籌碼）
DEFAULT_DAYS = 90
# 基本面資料需更長回溯（年增率比較）
FUNDAMENTAL_DAYS = 450

# 因子權重（總和 = 1.0）
# v5 穩健配置：基本面優先（長線投資導向），籌碼保留領先性、技術/動能降為輔助
# 註：這是「預設」權重；週度調參（job weekly-tune）會把最新權重寫到
# data/weights.json，執行時以 get_active_factor_weights() 讀取最新值。
FACTOR_WEIGHTS = {
    "chips":       0.20,
    "fundamental": 0.45,
    "technical":   0.10,
    "momentum":    0.10,
    "risk":        0.15,
}

# 可調整權重的持久化位置（由 workflow commit 回 repo；非 gitignore）
WEIGHTS_STORE_PATH = "data/weights.json"


def get_active_factor_weights() -> dict:
    """
    讀取「目前生效」的因子權重：週度調參後寫入 data/weights.json 的最新值；
    無檔／格式無效／缺鍵時，回退到預設 FACTOR_WEIGHTS。
    """
    try:
        with open(WEIGHTS_STORE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        w = data.get("factor_weights")
        if isinstance(w, dict) and set(FACTOR_WEIGHTS).issubset(w.keys()):
            vals = {k: float(w[k]) for k in FACTOR_WEIGHTS}
            if all(v >= 0 for v in vals.values()) and sum(vals.values()) > 0:
                return vals
    except Exception:
        pass
    return dict(FACTOR_WEIGHTS)


def get_weights_meta() -> dict:
    """讀取 data/weights.json 完整內容（含 updated_at/win_rate_60d 等 metadata）；無檔回 {}。"""
    try:
        with open(WEIGHTS_STORE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_factor_weights(weights: dict, meta: dict = None) -> None:
    """把調整後的因子權重寫入 data/weights.json（含調參當時的 metadata）。"""
    os.makedirs(os.path.dirname(WEIGHTS_STORE_PATH) or ".", exist_ok=True)
    payload = {"factor_weights": {k: round(float(v), 4) for k, v in weights.items()}}
    if meta:
        payload.update(meta)
    with open(WEIGHTS_STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

RECOMMENDATION_DB_PATH = "data/recommendations.db"

# ===== 模擬下單（paper trading）=====
# 以下是「預設值」，不是投資建議。要調整請改 data/paper_settings.json
# （Telegram、Streamlit、GitHub Actions 讀同一份），不必改程式。
PAPER_SETTINGS_PATH = "data/paper_settings.json"

PAPER_TRADING_DEFAULTS = {
    "enabled": True,                # False：停止新進場，既有持股仍照常停損
    "initial_capital": 3_000_000,   # 僅在首次建立模擬帳戶時生效
    "max_position_pct": 10,         # 單檔上限（% 總權益）
    "max_total_exposure_pct": 60,   # 總曝險上限（% 總權益）
    "max_total_loss_pct": 10,       # 淨值自起始資金虧損達此比例 → 停止新進場，等人評估
    "stop_loss_pct": 12,            # 停損跌幅，與 alerts/risk_monitor.py 的停損線一致
    "max_holding_days": 60,         # 持有滿 N 日曆天出場，對應 60 日績效評估期
    "lot_size": 1,                  # 1＝零股；1000＝整張
    "min_order_amount": 10_000,
    "signal_max_age_days": 3,       # 涵蓋週末：週五推薦週一仍有效
    "commission_rate_pct": 0.1425,  # 牌告費率，未計券商折扣
    "min_commission": 20,
    "tax_rate_pct": 0.3,
    "slippage_pct": 0.1,
}

# 各設定的合法範圍（含端點）
_PAPER_SETTING_RANGES = {
    "initial_capital": (1, float("inf")),
    "max_position_pct": (0, 100),
    "max_total_exposure_pct": (0, 100),
    "max_total_loss_pct": (0.1, 100),
    "stop_loss_pct": (0.1, 100),
    "max_holding_days": (1, float("inf")),
    "lot_size": (1, float("inf")),
    "min_order_amount": (0, float("inf")),
    "signal_max_age_days": (0, 30),
    "commission_rate_pct": (0, 5),
    "min_commission": (0, float("inf")),
    "tax_rate_pct": (0, 5),
    "slippage_pct": (0, 10),
}


# 強勢股做法與每日推薦不同的設定；資金、總虧損上限與交易成本沿用 paper_settings.json。
# 數值即回測的「動能前 5 名，滿倉，持有 20 天」（reports/daily_reco_backtest/README.md）。
PAPER_MOMENTUM_SETTINGS_PATH = "data/paper_settings_momentum.json"
PAPER_MOMENTUM_OVERRIDES = {
    "max_position_pct": 20,
    "max_total_exposure_pct": 100,
    "stop_loss_pct": 12,
    "max_holding_days": 20,
    "min_order_amount": 300_000,    # 剩餘額度太小就不進場，避免零碎部位
}

# 並行模擬的做法。各用一個資料庫檔，帳本與推薦訊號完全分開。
PAPER_STRATEGIES = {
    "reco": {"name": "每日推薦", "db": RECOMMENDATION_DB_PATH, "report": "paper_trading"},
    "momentum": {"name": "強勢股", "db": "data/paper_momentum.db", "report": "paper_momentum"},
}
PAPER_TRIAL_MONTHS = 3              # 並行比較的期間


def _read_paper_file(path: str) -> dict:
    """讀取設定檔；無檔回傳空 dict，格式或名稱有誤丟 ValueError。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            custom = json.load(f)
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as e:
        raise ValueError(f"{path} 不是有效的 JSON：{e}") from e
    if not isinstance(custom, dict):
        raise ValueError(f"{path} 內容必須是 JSON 物件")
    unknown = set(custom) - set(PAPER_TRADING_DEFAULTS)
    if unknown:
        raise ValueError(f"{path} 有不認得的設定：{', '.join(sorted(unknown))}")
    return custom


def get_paper_defaults(strategy: str = "reco") -> dict:
    extra = PAPER_MOMENTUM_OVERRIDES if strategy == "momentum" else {}
    return {**PAPER_TRADING_DEFAULTS, **extra}


def get_paper_settings(strategy: str = "reco") -> dict:
    """
    讀取模擬下單設定。無檔或缺鍵時用預設值；
    內容有誤則丟 ValueError —— 風控數值打錯時應該停下來，而不是悄悄改用別的數字。
    """
    settings = {**PAPER_TRADING_DEFAULTS, **_read_paper_file(PAPER_SETTINGS_PATH)}
    if strategy == "momentum":
        settings.update(PAPER_MOMENTUM_OVERRIDES)
        settings.update(_read_paper_file(PAPER_MOMENTUM_SETTINGS_PATH))
    if not isinstance(settings["enabled"], bool):
        raise ValueError("enabled 必須是 true 或 false")
    for key, (low, high) in _PAPER_SETTING_RANGES.items():
        value = settings[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f"{key} 的值 {value!r} 不在允許範圍 {low}～{high}")
    for key in ("lot_size", "max_holding_days", "signal_max_age_days"):
        if not isinstance(settings[key], int):
            raise ValueError(f"{key} 必須是整數")
    return settings


# 評分門檻（對應投資建議標誌）
SCORE_THRESHOLDS = {
    "strong_buy": 80,
    "buy":        65,
    "hold":       45,
    "sell":       30,
}

# ===== v4 Screener 設定 =====

SCREENER_UNIVERSE_SIZE = int(_get_secret("SCREENER_UNIVERSE_SIZE", "200"))
SCREENER_TOP_N = int(_get_secret("SCREENER_TOP_N", "5"))

FILTER_MIN_MARKET_CAP_BILLION = 5
FILTER_MIN_AVG_VOLUME_K = 500
FILTER_MIN_PRICE = 10.0
FILTER_MAX_PRICE = 2000.0
FILTER_EXCLUDE_ETF = True
FILTER_MIN_REVENUE_YOY = -30.0

SCREENER_QUICK_SCORE_THRESHOLD = int(_get_secret("SCREENER_QUICK_SCORE_THRESHOLD", "60"))
# 推薦門檻：免費 FinMind 配額常用盡，批次評分抓不到財報/籌碼 → 分數被壓在
# 60-66，設 70 會導致每日 0 推薦。降到 60 讓每日掃描選得出股票；有付費
# FinMind（分數較完整）可用 secret/Variable SCREENER_MIN_RECOMMEND_SCORE 調高。
SCREENER_MIN_RECOMMEND_SCORE = int(_get_secret("SCREENER_MIN_RECOMMEND_SCORE", "60"))

# 大盤狀態閘門：大盤有系統性風險警訊時，當日推薦降級為觀察名單（設 "0" 停用）
SCREENER_REGIME_FILTER = _get_secret("SCREENER_REGIME_FILTER", "1") == "1"

# Forward EPS 在最終排名的權重（0~1）：final = (1-w)*基礎分 + w*前瞻分
FORWARD_EPS_RERANK_WEIGHT = float(_get_secret("FORWARD_EPS_RERANK_WEIGHT", "0.25"))

BATCH_FETCH_DELAY_SEC = 0.8
BATCH_MAX_WORKERS = 3


SCREENER_SCHEDULE_HOUR = 17
SCREENER_SCHEDULE_MINUTE = 30
