# 實作任務

每個任務只動列出的檔案，函式簽名已在骨架中定義（`raise NotImplementedError("Txx")`）。
規則細節以 [strategy.md](strategy.md) 為準，參數一律從 `config/settings.yaml` 讀取，不寫死在程式裡。

## 共用約定

- 日 K DataFrame：`DatetimeIndex`，欄位 `open, high, low, close, volume`（還原權值）
- 訊號函式只用當日（含）以前的資料，不可向後看
- 每個任務都要附 `tests/test_<模組>.py`，用手造的小型 DataFrame 測試，不連網

## 相依關係

```
T01 ─┬─ T02 ─┬─ T03
     │       │
     ├─ T04 ─┤
     ├─ T05 ─┤
     ├─ T06 ─┼─ T12 ── T13 ── T17 ── T18
     ├─ T07 ─┤
     ├─ T08 ─┤
     ├─ T09 ─┤
     ├─ T10 ─┤
     └─ T11 ─┘
T14、T15 ── T16  （Phase 2，接入 T07 評分）
```

T04～T11 彼此獨立，可平行分派。

---

## Phase 1：核心回測

| ID | 狀態 | 檔案 | 內容 | 驗收 |
|---|---|---|---|---|
| T01 | 完成 | `config.py`、`models.py` | 設定載入、資料模型 | `tests/test_skeleton.py` 通過 |
| T02 | 待辦 | `data/market.py`、`data/store.py` | yfinance 抓日 K；parquet 快取，已有就不重抓 | 第二次呼叫不發網路請求；欄位與索引符合約定 |
| T03 | 待辦 | `data/macro.py` | FRED CSV（免金鑰）抓 `DGS2`、`DFF`；yfinance 抓 VIX、USD/TWD；合併成日頻表並向前填補 | 輸出欄位 `us2y, fed_funds, vix, usdtwd` |
| T04 | 待辦 | `signals/technical.py` | MA、ATR、RSI、均量、N 日高點；趨勢前提、拉回、突破三個布林序列 | 手造的上升、拉回、突破走勢分別觸發對應訊號 |
| T05 | 待辦 | `signals/regime.py` | 五條件評分 → `Regime` | 每個條件的邊界值各一個測試 |
| T06 | 待辦 | `signals/supply_chain.py` | 鏈強度；美股序列對齊到台股下一交易日 | 美股 t 日的值只出現在台股 t+1 日之後 |
| T07 | 待辦 | `strategy/scoring.py` | 因子正規化與加權排序 | 缺少的因子（籌碼、消息）視為 0 |
| T08 | 待辦 | `strategy/sizing.py` | 風險部位股數、單檔上限、曝險上限 | 股數不讓單筆風險超過 1%，也不超過單檔上限 |
| T09 | 待辦 | `strategy/rules.py` | 停損更新、四種出場判斷 | 每種出場各一個測試；停損只上調 |
| T10 | 待辦 | `backtest/costs.py` | 台美股手續費、稅、滑價 | 台股最低手續費 20 元生效；ETF 稅率 0.1% |
| T11 | 待辦 | `backtest/metrics.py` | CAGR、最大回撤、Sharpe、勝率、獲利因子、平均持有天數 | 對已知序列算出已知值 |
| T12 | 待辦 | `backtest/engine.py` | 逐日迴圈：更新持倉 → 出場 → 選股 → 進場（次日開盤），台美帳戶分開計算 | 固定資料下結果可重現；沒有任何成交使用到當日之後的價格 |
| T13 | 待辦 | `cli.py` | `fetch`、`backtest`、`scan` 三個子命令 | `python -m quant_trader.cli backtest --period oos` 輸出績效表 |

## Phase 2：籌碼與消息

| ID | 狀態 | 檔案 | 內容 | 驗收 |
|---|---|---|---|---|
| T14 | 待辦 | `data/chips.py`、`signals/chips.py` | FinMind 三大法人買賣超；籌碼分數 | 分數符合 strategy.md L4 表格 |
| T15 | 待辦 | `data/news.py` | 公開資訊觀測站重大訊息、SEC 8-K、RSS → `NewsItem` | 時間戳統一為台北時間 |
| T16 | 待辦 | `signals/sentiment.py` | LLM 結構化打分並落地存檔；否決規則 | 回測只讀存檔；收盤後新聞歸到下一交易日 |

## Phase 3：上線準備

| ID | 狀態 | 檔案 | 內容 | 驗收 |
|---|---|---|---|---|
| T17 | 待辦 | `cli.py scan` | 盤後輸出候選股、建議股數、停損價 | 產出 CSV 與終端表格 |
| T18 | 待辦 | `execution/` | `PaperBroker`、`ShioajiBroker`、`AlpacaBroker` 實作 `Broker` 介面 | 模擬盤下單、查詢持倉成功 |
