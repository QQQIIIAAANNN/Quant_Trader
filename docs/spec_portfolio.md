# Spec B：價值、動能、組合層與模擬盤

給 Codex 的工作說明。先讀 [architecture.md](architecture.md)，它是兩位 agent 共同遵守的目標架構與評估標準。另一位 agent 依 [spec_event.md](spec_event.md) 負責事件策略、時點正確資料與 LLM。

## 1. 角色

你負責：

1. **動能策略 M、價值策略 V**：輸出統一格式的候選清單。
2. **組合層 P**：接收三策略的候選與 LLM 複核，決定最終部位。
3. **回測引擎、策略選拔、模擬盤**：包括版本管理。
4. **研究線收斂**：與三策略無關的研究移到 `legacy/`。

基本面與事件資料由 Spec A 提供，你只透過它的介面讀取。

## 2. 範圍

**可以改或新增**
- `src/quant_trader/backtest/`（引擎、成本、指標、報表）
- `src/quant_trader/strategy/`：新增 `momentum.py`、`value.py`；`event.py` 除外
- `src/quant_trader/portfolio/`（新）：風險預算、合併、上限、回撤煞車
- `src/quant_trader/execution/`：`paper`、`practice`、`briefing`
- `config/`：新增 `universe_core.yaml`、`portfolio.yaml`、`settings_paper.yaml`、各 `sweep_*.yaml`
- `research/`：Spec A 的 `research/events/` 除外
- `scripts/daily.bat`
- `docs/backtest_*.md`、`strategy.md`、`practice.md`、`strategy_selection.md`（新）、`README.md`、`tasks.md`

**不要改**
- `data/fundamentals.py`、`data/filings.py`、`data/events.py`、`llm/`、`strategy/event.py`、`monitor/`

## 3. 對外介面

- 你提供 `backtest.sleeve.run_sleeve(candidates, settings) -> Result`：
  - 依統一候選格式回測單一策略。
  - 出場依 `horizon_days` 與 `invalidation`。
  - 指標用 `backtest/metrics.py`。
  - 這是 Spec A 做事件策略完整回測的工具，請在 B1 先完成。
- 你讀取：
  - `data.fundamentals.load(...)`
  - `data/candidates/E*/...`
  - `data/review/...`
  - 格式見 [architecture.md](architecture.md) 第 4 節。
  - 對方完成前，用同格式的假資料寫測試。
- LLM 複核的處理：
  - `veto` 不開新倉。
  - `reduce` 把該檔目標部位減半。
  - `keep` 或缺檔照常。
  - 不得因複核加碼。

## 4. 任務

**優先順序**：B0、B1 必須在模擬盤開始前完成；B2～B4 在開始後 4 週內完成；B5 在 2027-02 月營收季後完成。

### B0　研究線收斂（模擬盤開始前）

- 以下移到 `legacy/research/`，文件連結一併更新（不要用 `rm`）：
  - `research/kronos/`、`research/joint/`、`research/indexed/`
  - `research/broad/` 的輪動與擴池掃描
  - `research/swing.py` 中非月動能的部分
- 動能策略要用到的月動能邏輯，搬進 `strategy/momentum.py`。
- 移除產業鏈加分與門檻（`supply_chain`），以及排序中的 `sentiment` 權重；先確認對現行回測的影響，並寫進報告。
- Kronos 只保留波動預測的影子紀錄：
  - 若現有程式能每日輸出 `vol20`，保留一支獨立腳本，不放進 `daily.bat`。
  - 不能就整個移到 `legacy/`。
- **驗收**：`python -m pytest -q tests research` 全部通過；`README.md` 只列出三策略、組合層與模擬盤相關的文件。

### B1　動能策略、組合層與模擬盤 v1（模擬盤開始前）

- **動能策略 M**：
  - 候選：現行個股（MACD 前提＋5×ATR 移動停損＋總經濾網）、月動能（120／240 日、前 8 檔、月初換股）。
  - 依 architecture.md 第 7 節，只用樣本內選一個，在 `config/universe_core.yaml` 的股票池上回測。
- **組合層 P**：
  - 目標波動配置、總經曝險上限、跨策略單檔上限、產業上限、組合回撤煞車（減半、停止新倉兩段）。
  - 參數放在 `config/portfolio.yaml`，只用樣本內選。
- **`run_sleeve`**：完成並提供給 Spec A。
- **模擬盤 v1**：
  - 動能策略＋組合層，寫成 `config/settings_paper.yaml`，標 `version: 1`。
  - 正式模擬盤只留一條程式路徑，必須和回測同一套 `step_day`。`paper` 與 `practice` 擇一，另一條標為非正式或移到 `legacy/`。
  - 更新 `scripts/daily.bat`，並提供單一啟動指令。
  - 事件、價值、LLM 這時只記錄、不影響下單。
- **驗收**：
  - `docs/strategy_selection.md` 有動能候選與組合層參數的指標表、選拔理由。
  - 用 v1 對最近 20 個交易日跑模擬，結果與同期間回測逐筆一致。
  - 交接說明寫明舊模擬帳戶的處理方式，由使用者決定保留或重來。

### B2　股票池

- `config/universe_core.yaml`：
  - 台股：上市櫃市值前 200 檔（排除 ETF、存託憑證）。
  - 美股：S&P 100。
  - 名單附取得日期與來源。
- 行情用現有 `data/market.py` 從 2003 年起快取，固定快照 `2003-01-01_2026-11-30`。
- 名單是目前成分回溯，報告須註明存活者偏差；若能取得歷史成分，另存並說明差異。

### B3　價值策略 V

- 從 `data.fundamentals.load` 讀資料，計算：
  - 本益比、淨值比相對自身 5 年歷史的百分位
  - 殖利率
  - ROE 穩定度
  - 自由現金流
  - 負債比
  - 品質分數（F-score 類，定義寫進文件）
- 每季財報法定期限後的第一個交易日重新評估，持有至少一季。
- 出場：估值百分位回到設定值以上、品質分數轉差，或最長 12 個月。
- 價值陷阱防護：價格低於 MA200 且月營收年增率連續 3 個月為負時不買。
- **驗收**：`docs/backtest_value.md`（新）有單獨回測、逐年報酬、陷阱防護開關的對照，並寫明是否通過「策略合格」。

### B4　多策略回測

- 引擎支援多個策略同時持倉：每筆部位標記 `sleeve`，依各自規則出場。
- 組合層依風險預算合併；某策略沒有候選時，額度留現金。
- **驗收**：有測試涵蓋同一檔兩策略同時持有、一方出場另一方續抱、單檔上限合計。

### B5　組合選拔與模擬盤 v2（2027-02 月營收季後）

- 依 architecture.md 第 7 節，對 M、V、E1～E3 做選拔與逐項拆解。
- 拆解項目：
  - 拿掉每個策略
  - 拿掉價值陷阱防護
  - 拿掉組合回撤煞車
  - LLM 複核：只用前瞻資料
- 通過者寫成 `settings_paper.yaml` `version: 2`，換版日期與理由記在 `docs/strategy_selection.md`；v1 的模擬結果保留。
- **驗收**：`docs/strategy_selection.md` 有完整的選拔表、拆解表與上線決定；未通過的策略照實列出。

## 5. 工作規則

- 直接在 `main` 作業，每完成一個任務就 commit 並 push，回報驗收結果，包括負面結果。
- 不要用 `rm`；要丟的檔案移到 `legacy/`，程式不得引用 `legacy/`。
- Clean code、KISS；文件用繁體中文，不加多餘說明。
- 不要 commit `data/`、`reports/`、`.env`、金鑰。
- 回測規則不可破壞：
  - 固定快照、跨日比價用 `signals/prices.py` 的 `above()`。
  - 只用樣本內選參，樣本外只檢查。
  - 選拔規則在跑結果前已固定，跑完不改。
- 模擬盤開始後，不在版本內途中改參數；要改就升版本號並記錄。
