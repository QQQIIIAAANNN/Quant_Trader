# 實作任務

規則細節以 [strategy.md](strategy.md) 為準，參數一律從 `config/` 讀取，不寫死在程式裡。

## 共用約定

- 日 K DataFrame：`DatetimeIndex`，欄位 `open, high, low, close, volume`（還原權值）
- 訊號函式只用當日（含）以前的資料，不可向後看
- 每個模組都有對應的測試，用合成資料，不連網

## Phase 1：核心回測（完成）

| ID | 檔案 | 內容 |
|---|---|---|
| T01 | `config.py`、`models.py` | 設定組合（profile）、資料模型 |
| T02 | `data/market.py`、`data/store.py` | yfinance 日 K、parquet 快取、拆股跳空修正 |
| T03 | `data/macro.py` | FRED CSV、VIX、USD/TWD（各自保留原始日曆） |
| T04 | `signals/technical.py` | MA、ATR、RSI、趨勢前提、拉回、突破 |
| T05 | `signals/regime.py` | 五條件評分、分市場對齊、曝險上限 |
| T06 | `signals/supply_chain.py`、`signals/timing.py` | 鏈強度；跨市場時間對齊 |
| T07 | `strategy/scoring.py`、`strategy/selection.py` | 因子加權排序；收盤後候選篩選 |
| T08 | `strategy/sizing.py` | 風險部位股數、單檔與同鏈上限 |
| T09 | `strategy/rules.py` | 初始與移動停損、四種出場 |
| T10 | `backtest/costs.py` | 台美股手續費、稅、滑價 |
| T11 | `backtest/metrics.py` | CAGR、回撤、Sharpe、勝率、獲利因子、持股比例 |
| T12 | `backtest/dataset.py`、`backtest/engine.py` | 資料組裝；逐日回測（台美帳戶分開） |
| T13 | `cli.py`、`backtest/report.py` | `fetch`、`backtest`、`scan`；Markdown 與 CSV 報表 |
| T17 | `strategy/scan.py` | 盤後候選、建議股數、停損價 |
| T20 | `backtest/engine.py`、`execution/paper.py` | 回測與模擬交易共用 `step_day`；模擬帳戶存檔接續 |
| T21 | `backtest/html_report.py`、`report_template.html` | 互動 HTML 報表：淨值、回撤、持股比例、交易明細 |
| T19 | `backtest/sweep.py`、`config/sweep_etf.yaml` | 參數掃描；ETF 出場參數調校（[backtest_etf.md](backtest_etf.md)） |

## 下一步

| ID | 狀態 | 檔案 | 內容 | 驗收 |
|---|---|---|---|---|
| T14 | 待辦 | `data/chips.py`、`signals/chips.py` | FinMind 三大法人買賣超；籌碼分數 | 分數符合 strategy.md L4；需開放 `api.finmindtrade.com` |
| T15 | 待辦 | `data/news.py` | 公開資訊觀測站重大訊息、SEC 8-K、RSS → `NewsItem` | 時間戳統一為台北時間 |
| T16 | 待辦 | `signals/sentiment.py` | LLM 結構化打分並落地存檔；否決規則 | 回測只讀存檔；收盤後新聞歸到下一交易日 |
| T18 | 待辦 | `execution/` | `ShioajiBroker`、`AlpacaBroker`：把模擬交易排定的訂單送到券商 | 券商模擬環境下單、查詢持倉成功 |
