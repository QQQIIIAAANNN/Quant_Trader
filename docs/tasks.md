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
| T14 | `data/chips.py`、`signals/chips.py` | FinMind 三大法人買賣超；籌碼分數（匿名額度用完時略過，可設 `FINMIND_TOKEN`） |
| T15 | `data/news.py` | Google 新聞 RSS → `NewsItem`，每日存檔、同日合併 |
| T16 | `signals/sentiment.py` | Claude 結構化打分並存檔；每日分數與否決旗標接入選股 |
| T19 | `backtest/sweep.py` | 參數掃描；ETF 出場參數調校 |
| T24 | `backtest/sweep.py`、`config/sweep_etf_*.yaml` | 掃描支援任意參數（每組重算訊號）；進場型態可設定（新增趨勢型態）；ETF 20 年分階段校正（[backtest_etf.md](backtest_etf.md)） |
| T25 | `signals/technical.py`、`signals/candles.py`、`strategy/selection.py`、`strategy/rules.py` | MACD 動能前提；布林、KD、K 線進場；訊號出場；個股 20 年校正（[backtest_stocks.md](backtest_stocks.md)） |
| T26 | `backtest/dataset.py`、`data/market.py`、`signals/prices.py` | 回測共用單一資料快照；未上市標的略過；跨日價格比較容許下載誤差 |
| T27 | `legacy/research/kronos/` | Kronos 零樣本 5 日預測評估：無穩定預測力，不接入策略（[backtest_kronos.md](backtest_kronos.md)） |

## 現況（2026-12-21）

架構以 [architecture.md](architecture.md) 為準：事件 E、價值 V、動能 M 三個策略各自驗證，再由組合層合併。2026-12-20 以前的研究紀錄移到 [legacy/docs/tasks_2026-12-20.md](../legacy/docs/tasks_2026-12-20.md)。

| 項目 | 狀態 | 說明 |
|---|---|---|
| 回撤煞車 | 已修正 | 回撤改從近一年高點起算，清倉後不再永久停買 |
| 動能 M | 上線 | MACD＋保守風控，台美股都入選 |
| 價值 V | 台股合格、未入選；美股無法驗證 | 見[價值回測](backtest_value.md) |
| 事件 E1–E3 | 台股合格、未入選；美股 E2 不合格 | 見[事件研究](events.md) |
| 組合選拔 | 完成 | 依事前規則兩市場都只選 M，見[選拔紀錄](strategy_selection.md) |
| 模擬盤 | v2 | 見[模擬盤](practice.md) |
| LLM 萃取 | 待本機執行 | 只處理模型訓練截止日之後的公告 |

## 下一步

| ID | 內容 | 前提 |
|---|---|---|
| N1 | 在 Windows 每日執行 v2 模擬盤 | 已可執行 |
| N2 | 本機回補 SEC 8-K 並用本地 LLM 萃取截止日後的公告，月底產生前瞻月報 | `config/llm.local.yaml` 填齊 model、version、quantization、cutoff |
| N3 | 決定是否改組合規則：組合在樣本外較好，但事前規則選 M | 使用者決定；改規則等於依樣本外結果選擇 |
| N4 | 任一事件策略上線前，建每日資料更新與候選發布（FinMind 月營收、財報、除權息） | N3 決定採用事件策略 |
| N5 | 美股估值（以股價、股數自算本益比與股價淨值比） | 樣本內只剩 2014–2016，價值有限，暫緩 |
