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

## 下一步

| ID | 狀態 | 檔案 | 內容 | 驗收 |
|---|---|---|---|---|
| T22 | 待辦 | `data/news.py` | 公開資訊觀測站重大訊息、SEC 8-K 加入新聞來源 | 時間戳統一為台北時間；與 RSS 以網址去重 |
| T23 | 待辦 | `docs/` | 新聞累積 3 個月以上後，比較 sentiment 開啟前後的回測 | 同期間、同參數，只差 `sentiment.enabled` |

## 純多頭研究進度

- 模擬盤續跑會用同一歷史交易日的新舊還原價比率，等比例調整成本、最高收盤、停損、待買 ATR，反向調整股數。持倉以允許小數的含息再投資單位表示，歷史成交及費用維持當時紀錄，不另派現。若參考價缺漏，停止該帳戶更新。資料供應商的歷史修訂也會觸發重算，不能代替券商公司行動與稅務對帳。
- ETF／現金比較與年度重算見 [ETF 報告第 9 節](backtest_etf.md)。H1 進度見 [Kronos 報告第 7 節](backtest_kronos.md)。
- 短期籌碼研究執行 `python -m quant_trader.cli --profile stocks flows --period oos`。依台股交易日對齊外資、投信、自營商（含避險），計算近 1／5／20 日各類淨買股數合計除以同期成交量，延後一個交易日。依訊號日 RISK_ON、NEUTRAL、RISK_OFF 分組，比較次日開盤至第 1／5／20 日收盤的毛報酬，超出評估期的結果排除。只採台股，未把法人分類套用到美股。
- `reports/stocks_oos_flows.csv` 含每日橫斷面 Rank IC 平均、有效日數、股票數、淨買樣本勝率與平均報酬、同組所有樣本平均報酬。無籌碼資料時不輸出新估計。缺日或零成交量會排除相關視窗。既有 FinMind 解析會把當天未列的類別補零。需留意資料缺漏、拆股前後成交量單位與重疊報酬，筆數不能視為獨立樣本。僅為訊號檢驗，不調整生產排序與交易規則。
- 中長期基本面另以財報實際發布時間建置歷史資料，追蹤月營收、獲利品質、槓桿與產業相對估值。預計用 60／120 日結果驗證，再對照加入短期量價與法人訊號後的差異。後續財報來源與 H3 進度見下方。H4 未開始。

### 固定快照實測

- [每日比較](backtest_etf.md#9-純多頭-etf-與現金配置)與[三大法人研究](backtest_stocks.md#三大法人短期訊號實測)已完成。執行 `python -m quant_trader.cli dashboard` 可從本地報表重建互動儀表板。
- H1 已完成 21 檔、各 32 路徑的零樣本檢驗。見 [H1 實測結果](backtest_kronos.md#h1-實測結果)。目前保留 ATR，H2 暫不執行。

### 流動性動能與 20 日分類

已完成既有 18 檔的流動性篩選、基本面快照、三大法人分段分析、換倉起點敏感度，以及 Kronos-small／base 的局部微調。見 [重跑方式](../research/trend/README.md)、[個股報告](backtest_stocks.md)、[模型報告](backtest_kronos.md)。儀表板會在 reports/trend 存有研究結果時顯示比較。本階段採用原 18 檔，維持原模擬盤。

### 成交與訊號檢查

修正整日無量、缺開盤、最低手續費、持倉名額與風險狀態檢查。籌碼按交易日對齊，舊新聞依實際評分時間決定最早可用日。ETF 不再抓取排序不需要的法人資料。用 `python -m research.ablation` 產生[個股七組比較](backtest_stocks.md#成交修正與個股訊號拆解)，重跑兩個 profile 的 compare 及 dashboard 即可在策略頁切換市場與期間。

### 預測前瞻核對與區間校準

已完成 [Kronos-base 多期驗證](backtest_kronos.md#9-多期回放與收盤區間校準)與[前瞻到期核對](forecast.md#預測驗證與前瞻核對)。K 線可對照近 20 日波動，歷史回放與前瞻統計分開。2026-12-18 截止的 63 筆前瞻紀錄最早於 2026-12-28 到期，尚未有前瞻命中率。維持研究用途，H2 未啟動。

### 量化儀表板

已整合[盤後篩選、基本面、回測結論與 K 線](forecast.md)。總覽可直接開啟個股，歷史回放隱藏本次收盤資訊。K 線與盤後清單的批次不一致時不合併。個股和 ETF 分開排名，維持原本的純多頭策略、股票池及風控參數。

### 擴大池與跨市場研究

- 2026-12-20　新增 broad 獨立設定、權值優先名單、批次行情驗證、價格斷點處理、同條件對照及最新盤後掃描。單檔儀表板支援族群排行、代號查詢與各項實驗。見[重跑說明](../legacy/research/broad/README.md)。
- 已完成[成交集中度、廣度、法人連買、相對強度與四項財報條件](backtest_broad.md)、[量價及籌碼聯合微調](backtest_kronos.md#10-量價籌碼與聯合微調)及[事件回看和前瞻核對](monitor.md#事件實際報酬)。資料分母、時間限制及負面結果均保留。尚缺長期歷史成分及判讀後到期事件，原策略與風控維持不變。

### SQLite 交易儀表板與 ETF 擴池

已完成[交易查詢與逐日重播](live.md)、[多元 ETF 比較](backtest_etf.md#10-多元-etf-名單比較)和[擴大個股逐筆核對](backtest_broad.md#6-交易逐日核對)。量化總覽呈現傳統篩選和基本面，市場觀察呈現產業成交與三大法人，K 線頁保留價格預測、區間與回放。原模擬帳戶、風控和排程未改動。

### 盤中報價

[交易總覽](live.md#盤中報價)可依 SQLite 標的清單查詢最近成交，支援分時走勢及失效提示。Yahoo 已在休市期間實測，Fugle 與 Alpaca IEX 已做模擬回應測試，交易時段的實際延遲待驗證。

## Kronos-base 指數條件預測

- 已完成 48 檔、5 段滾動驗證與最近一年鎖定測試。新增同日大盤方向機率、日波動與前瞻成對核對。[結果和限制](backtest_kronos.md#11-個股與大盤的二十年回放)
- 待驗證項目為分開估計未來大盤跌勢與個股相對大盤的殘差，並在新到期資料檢查跌勢辨識。保留既有交易策略。

## 波段月調倉與單一技術模型

- 已改用一個模型同時計算大盤、個股方向與未來相對排名。新增月末長倉、逐筆成本、同池等權、特徵遮罩、滾動 12 期比較及回撤。[實測與限制](backtest_kronos.md#12-單一模型的波段月調倉)
- 後續優先驗證新月份的排名與回撤，補歷史成分及可核對的自然人交易資料。融資融券只作信用交易指標。產業輪動仍由市場觀察處理。

## 月調倉與盤中停損對照

新增[月動能、突破、均線和 RSI 的進出場研究](swing.md)，比較無固定停損、收盤與盤中 8% 停損。可用獨立 SQLite 查逐筆成交。原策略及 Kronos-base 未變動。[盤中觀察](live.md#波段持股觀察)支援延長時段分組、異常回看、單檔模擬停損及選用的前瞻記錄。實際延遲、滑價與多檔持倉風控仍待前瞻驗證。

- 2026-12-20　完成 [Kronos 純技術預測與權重驗證](backtest_kronos.md#13-純技術預測與權重驗證)。獨立收盤預測模式逐段估計十組指標保留量，輸出排名相關、方向機率誤差與配對區間。未替換交易流程，等待新增前瞻觀測。

## 台美股前瞻驗證

已新增[虛擬帳戶](practice.md)、盤前資料更新、基本面查核、具名事件過濾及選用的 LLM 複核。可匯入純技術模型每日排名，帳戶分別與 0050、SPY 比較。待平日一般盤驗證行情新鮮度、報價涵蓋、停損落差及跨月換股。尚未在此環境使用實際 LLM 服務或聯合權重推論。
