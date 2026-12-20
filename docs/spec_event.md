# Spec A：事件策略、時點正確資料與 LLM

給 Codex 的工作說明。先讀 [architecture.md](architecture.md)，它是兩位 agent 共同遵守的目標架構與評估標準。另一位 agent 依 [spec_portfolio.md](spec_portfolio.md) 負責價值、動能、組合層與模擬盤。

## 1. 角色

你負責三件事：

1. **時點正確的基本面與事件資料層**：價值策略也從這裡讀資料。
2. **事件策略 E1～E4**：輸出統一格式的候選清單。
3. **LLM 萃取與複核**：使用者的本機模型，透過 OpenAI 相容端點呼叫；只能否決或減碼，不能加碼。

你不負責組合、部位、模擬盤，也不修改回測引擎。

## 2. 範圍

**可以改或新增**
- `src/quant_trader/data/fundamentals.py`、`data/filings.py`、`data/events.py`（新）；`data/news.py`
- `src/quant_trader/llm/`（新）：`client.py`、`extract.py`、`review.py`、`memo.py`
- `config/llm.yaml`（新）
- `src/quant_trader/strategy/event.py`（新）
- `src/quant_trader/monitor/`：併入事件資料層；重複的功能移到 `legacy/`
- `research/events/`（新）
- `config/events.yaml`（新）、`config/monitor.yaml`
- `docs/events.md`（新）、`docs/monitor.md`、`docs/tasks.md`

**不要改**
- `backtest/engine.py`、`strategy/` 中非事件的檔案、`execution/`、`scripts/daily.bat`、組合與風控參數
- `research/trend/fundamentals.py`、`filings.py` 可以搬進 `data/`，原檔移到 `legacy/` 並改引用

## 3. 對外介面

| 函式或檔案 | 內容 | 使用者 |
|---|---|---|
| `data.fundamentals.load(market, symbols, as_of)` | 時點正確的月營收、財報、估值、殖利率、除權息；每列帶 `available_at` | 價值策略 V（Spec B）、E1～E3 |
| `data.events.load(market, start, end)` | 事件表：`event_id`、`type`、`symbol`、`published_at`、`first_seen_at`、`source`、`fields`（JSON） | E4、LLM 複核 |
| `data/candidates/E{1-4}/{market}_{date}.parquet` | 依 [architecture.md](architecture.md) 第 4 節的統一候選格式 | 組合層（Spec B） |
| `data/review/{market}_{date}.parquet` | LLM 複核結果（第 4 節格式） | 組合層（Spec B） |

`available_at` 規則：
- 有實際公布時間就用公布時間。
- 沒有就用法定期限：月營收次月 10 日；台股財報 Q1 5/15、Q2 8/14、Q3 11/14、年報 3/31。2015 年起以實際申報日為準。
- 收盤後才取得的資料，最早只能用於次一交易日開盤。
- 介面改動要先告知使用者，並同步更新 architecture.md。

## 4. 任務

**優先順序**：依 A0 → A4 順序完成，不設硬期限。

### A0　事件收集與歷史回補

- 統一的事件存檔，供 E4 與 LLM 驗證使用：
  - 台股：公開資訊觀測站重大訊息（含條款代碼）、法說會資訊
  - 美股：SEC 8-K（含 item 代碼）
  - 新聞：現有 Google 新聞 RSS（只能取得近期，不回補）
- **歷史回補**：
  - 重大訊息與 8-K 盡量回補到 2007 年，供條款與 item 代碼的確定性回測。
  - 至少回補到 LLM 訓練截止日之前一個月，讓截止日之後的資料完整。
- 每日收盤後增量收集；時間戳轉台北時間，以網址或文件 ID 去重，保留 `published_at` 與 `first_seen_at`。回補資料的 `first_seen_at` 記為實際抓取時間，回測一律用 `published_at`。
- 提供可單獨執行的 `scripts/events.bat`；失敗不能影響其他排程。
- **驗收**：
  - 有測試涵蓋去重、時區、回補與增量不重複。
  - `docs/events.md` 寫明資料來源、各來源可回補的最早日期、需要允許的主機與存檔格式。

### A1　時點正確資料層

- 台股（FinMind）：
  - 月營收（2002 起）、財報（2000 起）、本益比／淨值比／殖利率（2005 起）、除權息結果（2003 起）
  - 2015 起的財報實際申報日，沿用 `research/trend/filings.py` 的做法
- 美股：SEC Companyfacts 的申報日與財報數字，稀釋 EPS 換算成與股價一致的拆股單位。
- 股票池依 architecture.md 第 7 節，清單由 Spec B 建在 `config/universe_core.yaml`；在對方完成前，先用 `config/indexed.yaml` 開發。
- **驗收**：
  - 測試：任何 `as_of` 都拿不到 `available_at` 晚於它的資料。
  - 抽 5 檔、10 個日期，人工核對月營收與財報的可用日。

### A2　結構化事件策略 E1～E3

先做事件研究，再輸出候選清單。

- **E1 月營收**：年增率加速（較前 3 個月平均）、單月創新高、年增率轉正等定義，各自測次一交易日開盤到第 5、20、60 日收盤的扣費報酬，相對同市場等權平均。
- **E2 財報**：以去年同季為基準的盈餘驚喜（SUE），測 20、40、60 日漂移。
- **E3 除權息**：
  - (a) 除息前 N 日進場、除息日前出場，扣除股利稅與二代健保補充保費 2.11%（單次股利 2 萬元以上）
  - (b) 除息後 20 日內填息的延續性
  - 7、8 月與其他月份分開統計
- **規則**：
  - 事件定義與門檻只用 2007–2016 選；2017–2025-12-18 只檢查。
  - 每類回報事件數、非重疊樣本數、逐年結果。
- **候選清單**：
  - 通過 architecture.md 第 7 節「策略合格」的子策略，輸出統一格式的候選清單（`thesis`、`invalidation`、`horizon_days` 必填）。
  - Spec B 提供 `run_sleeve(candidates, settings)` 後，再用它做完整的資金曲線回測。
- **驗收**：`docs/events.md` 有每個子策略的事件研究表、選定門檻、樣本外結果與是否合格，負面結果照實保留。

### A3　LLM 用戶端、萃取與複核

- `llm/client.py`：
  - 只實作一種後端：OpenAI 相容的 `/v1/chat/completions`。
  - 讀 `config/llm.yaml` 的 `base_url`、`model`、`timeout`、`max_concurrency`；`temperature: 0`。
  - 要求 JSON 格式輸出並以 schema 驗證，驗證失敗重試一次，再失敗記錄錯誤。
  - 端點連不上時略過並記錄，不讓其他排程失敗。
- 每筆輸出記錄 `model`、模型版本或檔案雜湊、量化格式、`prompt_version`、`cutoff`（訓練截止日，由使用者在 `config/llm.yaml` 填寫）。
- 現有 `monitor/language.py`（行程內載入 Qwen2.5-1.5B）改用同一個用戶端；行程內載入的程式移到 `legacy/`。
- **萃取**：把事件文字轉成固定格式，包括事件類型、涉及代號、方向、指引變化、數字、信心度；同一事件同一 `prompt_version` 不重複呼叫。

- 對每日所有候選與持股，提供 LLM 備忘的輸入：策略理由、`invalidation` 狀態、近 72 小時相關事件、基本面摘要。
- 輸出 `verdict`：`keep`／`reduce`／`veto`。
  - `reason_code` 為固定選項。
  - 缺漏、矛盾、拒答或 API 失敗，一律視為 `keep`，並記錄錯誤；不得因此擋單或加碼。
- 每日持股備忘（為何持有、何時出場）存成 Markdown，供使用者閱讀。
- **驗收**：
  - 用假 LLM 的測試涵蓋格式錯誤、逾時、重複呼叫。
  - 文件寫明複核結果怎麼做前瞻評估：被否決 vs 未否決的後續報酬。

### A4　E4 與 LLM 的樣本外評估

- **E4 確定性部分**：重大訊息條款代碼、8-K item 代碼，依 A2 的規則用 2007–2016 選、2017 起檢查。
- **LLM 部分**：只用 `cutoff` 之後的回補與每日資料，評估萃取方向、複核否決與實際報酬的關係。
- 每月更新 `reports/events/forward.csv`：每類事件、每種 LLM 判斷的實際報酬與筆數。
- 樣本外每類事件至少 20 筆、涵蓋至少 6 個月前，不得把 LLM 判斷接入加碼；在那之前只能否決或減碼。
- 換模型或改提示時，新的 `cutoff` 與 `prompt_version` 分開統計，不與舊版合併。

## 5. 工作規則

- 直接在 `main` 作業，每完成一個任務就 commit 並 push，回報驗收結果。
- 不要用 `rm`；要丟的檔案移到 `legacy/`，程式不得引用 `legacy/`。
- Clean code、KISS；文件用繁體中文，不加多餘說明。
- 不要 commit `data/`、`reports/`、`.env`、`FINMIND_TOKEN`、模型檔。
- LLM 訓練截止日之前的歷史，只用確定性特徵回測；推論時關閉聯網與工具。
- 執行環境需允許的主機（依實際使用）：`api.finmindtrade.com`、`mops.twse.com.tw`、`openapi.twse.com.tw`、`www.tpex.org.tw`、`data.sec.gov`、`www.sec.gov`、`news.google.com`。LLM 端點在使用者本機，雲端環境連不到，開發時用假模型。被擋時回報使用者，不要改用未經同意的來源。
