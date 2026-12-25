# 模擬下單（Paper Trading）

依每日推薦自動模擬買賣，記錄部位與損益，並推播到 Telegram。

> **只做模擬。** 程式不連接任何券商，也不需要券商帳號、憑證或 API 金鑰。

## 流程

平日盤後排程在「掃描 → 風險警訊 → 績效追蹤」之後執行 `python jobs.py paper-trade`：

1. **更新部位**：用新的日 K 撮合待成交委託、更新持股價格、檢查是否停損或到期。
2. **讀取推薦**：從 `data/recommendations.db` 取近幾日的推薦（不含「歷史回補」）。
3. **風控檢查**：通過才產生買進委託；沒通過的也會留下原因。
4. **回報**：寫入報告並推播 Telegram。

重複執行不會重複下單。排程漏跑幾天，下次執行會逐日補上成交與停損。

## 成交規則

| 項目 | 規則 |
|------|------|
| 成交時間 | 決策後的**下一個交易日開盤價**，不使用當天收盤價，避免高估績效 |
| 成本 | 手續費、證交稅、滑價都計入 |
| 開盤漲停鎖死 | 買單取消 |
| 跌停鎖死 | 賣單留到下一個交易日 |
| 停損 | 收盤價相對進場價跌幅達門檻 → 下一交易日開盤賣出，實際虧損可能大於門檻 |
| 到期 | 持有滿設定天數 → 下一交易日開盤賣出 |

## 設定

修改 `data/paper_settings.json` 並 commit 到 `main`，下次排程就會生效。

**下表都是預設值，不是投資建議，請依自己的狀況調整。** 報告與 Streamlit 會標示每一項是「預設值」還是「已自訂」。

| 設定 | 預設值 | 說明 |
|------|------|------|
| `enabled` | `true` | 改成 `false` 停止新進場；既有持股仍照常停損 |
| `initial_capital` | 1,000,000 | 起始資金（元）。只在首次建立帳戶時生效 |
| `max_position_pct` | 10 | 單檔上限（% 總權益，含成本） |
| `max_total_exposure_pct` | 60 | 總曝險上限（% 總權益，含待成交買單） |
| `stop_loss_pct` | 12 | 停損跌幅（%），與現有風險警訊的停損線相同 |
| `max_holding_days` | 60 | 最長持有日曆天，對應現有的 60 日績效評估 |
| `lot_size` | 1 | 交易單位：1 是零股，1000 是整張 |
| `min_order_amount` | 10,000 | 低於此金額不下單 |
| `signal_max_age_days` | 3 | 推薦幾天內有效，預設值可涵蓋週末 |
| `commission_rate_pct` | 0.1425 | 手續費率（%），未計券商折扣 |
| `min_commission` | 20 | 最低手續費（元） |
| `tax_rate_pct` | 0.3 | 賣出證交稅（%） |
| `slippage_pct` | 0.1 | 滑價（%） |

- 單檔與總曝險上限在**下單時**以推薦價計算。隔日跳空或之後上漲，實際占比可能略高於上限，不會因此自動減碼。
- 數值填錯（格式錯誤、超出範圍、名稱拼錯）時，流程會停止並推播錯誤，不會改用其他數字繼續跑。

## 在哪裡看結果

三處都來自同一份 `data/recommendations.db`：

- **Telegram**：每次執行後的摘要
- **Streamlit**：「🧭 綜合儀表板」的「🧪 模擬下單」
- **GitHub**：`reports/paper_trading.md`（總覽）與 `reports/paper_trading_trades.csv`（已平倉明細）

資料表：`paper_account`、`paper_orders`（含風控未下單的紀錄）、`paper_positions`、`paper_equity`。

## 手動執行

- GitHub：Actions → Daily Jobs → Run workflow → 選 `paper-trade`
- 本機：`python jobs.py paper-trade`

## 限制

- 不計現金股利、股票股利、減資與分割。除權息當天的價格下跌會被當成虧損，可能觸發停損。
- 只用日 K，不模擬盤中觸價與成交量不足。
- FinMind 額度用盡而改用 yfinance 時，當日 K 棒可能晚一天才取得；訊息會標示價格日期。

## 日後若要接券商

`trading/broker.py` 的 `Broker` 是委託層介面。新增一個子類別並在 `jobs.py` 換掉 `PaperBroker` 即可，風控規則可沿用；`trading/report.py` 與推薦讀取目前使用模擬帳戶的資料表，需一併對接。是否接真實券商由使用者決定，本專案目前不含任何相關程式碼。
