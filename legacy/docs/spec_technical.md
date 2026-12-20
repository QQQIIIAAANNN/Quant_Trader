# Spec A：技術分析模型預測

給 Codex 的下一階段工作說明。另一位 agent 依 [spec_decision.md](spec_decision.md) 負責消息、基本面與風控決策；兩邊只透過第 3 節的檔案介面交接。

## 1. 角色與目標

你只負責**價格序列的預測**：輸出每日每檔的排名、方向機率與波動預測，**不產生買賣指令**，也不讀基本面或消息。

本階段的目標是**收斂研究線**，並在模擬盤開始前，把技術模型的歷史輸出交給策略選拔（[evaluation.md](evaluation.md)）。之後模型以影子模式前瞻累積，不再開新的研究線。

| 現況（2026-12-20 評估） | 本階段要做的 |
|---|---|
| Kronos 零樣本的方向、機率、區間都無效 | 不再測零樣本 |
| 微調後方向預測等同一律猜漲 | 方向機率保留輸出，但標明 `prior_only` 比例，決策層不得當主訊號 |
| 微調後波動預測比 20 日歷史波動 MAE 少 6–8%，是唯一一致的正面結果 | 列為本階段主產出，完成前瞻驗證 |
| 月末排名 Rank IC 0.02–0.09，區間含零，測試年已被多次檢視 | 凍結模型，只做前瞻累積，不再調參 |
| 研究線共 7 條（kronos、trend、joint、indexed、broad、swing、ablation），股票池、期間、成本各不同 | 收斂成一條正式管線 |

## 2. 範圍

**可以改**
- `research/joint/`（正式技術模型所在）、`research/kronos/`
- 新增 `src/quant_trader/signals/technical_model.py`（只做讀寫介面與驗證，不含 torch）
- `config/technical.yaml`、`config/joint.yaml`
- `docs/backtest_kronos.md`、`docs/forecast.md`、`docs/tasks.md`

**不要改**
- `src/quant_trader/strategy/`、`execution/`、`backtest/engine.py`、`scripts/daily.bat`、每日 `paper` 的任何行為
- `execution/briefing.py`、`practice.py`（屬 Spec B）
- 不新增股票池；沿用 `config/indexed.yaml` 台美各 24 檔

## 3. 對外介面（兩邊共用，改動需雙方同意）

每個市場每個收盤日一個檔：`reports/joint_technical/technical/{TW|US}_{YYYY-MM-DD}.csv`，旁邊放同輪權重的 `lock.json`。

| 欄位 | 型別 | 說明 |
|---|---|---|
| `symbol` | str | yfinance 代號 |
| `day` | date | 資料截止的收盤日 |
| `score` | float | 個股 20 日相對報酬排名分數 |
| `percentile` | float | `score` 在同市場同日的百分位（0–1） |
| `stock_up5`／`stock_up20`／`stock_up60` | float | 校準後上漲機率 |
| `index_up5`／`index_up20`／`index_up60` | float | 大盤校準後上漲機率 |
| `vol5`／`vol20` | float | **新增**：預測未來 5／20 日的日報酬標準差（小數，非百分比） |
| `hist_vol20` | float | **新增**：近 20 日實現日波動，作為同列對照 |
| `prior_only` | str | 方向機率中完全回到歷史比例的期別 |
| `model` | str | 權重版本（`lock.json` 的 sha256） |

規則：
- 同一檔必須是完整 24 檔、單一模型版本、正確收盤日，否則不輸出（Spec B 會拒收）。
- 只用 `day` 當日收盤以前的資料。
- `src/quant_trader/signals/technical_model.py` 提供 `load_technical(market, day) -> DataFrame` 與 `validate(df) -> list[str]`（回傳錯誤訊息），Spec B 只透過這兩個函式讀取。

## 4. 任務

**優先順序**：A0 → A1 → A2 必須在模擬盤開始前完成；A3、A4 可在模擬盤開始後接續。

### A0　交付選拔用的歷史輸出（最優先）

- 以現有凍結權重，依第 3 節格式輸出保留期 2025-12-19 ~ 2026-11-30 每個交易日的檔案（`vol5`、`vol20`、`hist_vol20` 若 A2 尚未完成可先空白）。
- 再用同一批輸出，依 [evaluation.md](evaluation.md) 的成本與成交規則，算出 S1（月末排名前 8、等權、月初開盤換股）的權益曲線，指標用 `backtest/metrics.py`。
- **驗收**：`load_technical` 能讀每一天；S1 的指標表交給 Spec B 併入 `docs/strategy_selection.md`。


### A1　收斂研究線

- 正式管線只留 `research/joint/`（單一 Kronos-base＋rank 4 微調）。
- `research/trend/`、`research/indexed/`、`research/kronos/` 中仍被 joint 引用的程式搬進 `research/joint/`；其餘整個資料夾移到 `legacy/research/`（不要用 `rm`），文件中的連結改指向 legacy 或刪除段落。
- `research/broad/`、`research/swing.py`、`research/ablation.py` 屬於 Spec B，不要動。
- **驗收**：`python -m pytest -q tests research` 全部通過；`python -m research.joint.live --market TW --technical-only` 輸出與收斂前同一日、同一權重的結果逐欄一致（容差 1e-6）。

### A2　波動預測輸出與驗證

- 在 `--technical-only` 輸出加上 `vol5`、`vol20`、`hist_vol20`。
- 歷史驗證（五折＋2025-12-19 起一年測試，沿用既有切分，不重新選參）：
  - 比較 `vol20` 與 `hist_vol20`、ATR14／收盤 對未來 20 日實現日波動的 MAE、QLIKE、逐檔 Spearman 相關。
  - 另算「用該波動做目標波動配置」時，組合實現波動與目標的偏差（每檔權重 = 目標波動 ÷ 預測波動，上限 12.5%）。
- **驗收**：`docs/backtest_kronos.md` 新增一節，列出三種波動來源的表格與結論；明確寫出 Spec B 的部位計算該用 `vol20` 還是 ATR。

### A3　前瞻紀錄與到期核對

- 每日收盤後產出第 3 節的檔案，並把同一份複製到 `data/forecast/published/`（不可事後覆寫；同日重跑若內容不同要另存並記錄差異）。
- 到期後自動核對：排名 Rank IC、方向 Brier、波動 MAE／QLIKE，按市場與月份彙總到 `reports/joint_technical/forward.csv`。
- 提供 Windows 可單獨執行的 `scripts/technical.bat`，**不要**加進 `daily.bat`；失敗不能影響其他排程。
- **驗收**：用假模型的測試涵蓋「缺檔、版本不一致、收盤日錯誤」三種拒絕情況；文件寫明 2026-12-28 起每月更新一次前瞻表。

### A4　凍結規則

- 權重與 `config/technical.yaml`、`config/joint.yaml` 在本階段**不可再訓練或調參**。若必須修 bug，要升版本號、保留舊權重、前瞻表分版本統計。
- 文件寫明：前瞻累積 6 個月（約 120 個交易日、6 次月調倉）前，不得宣稱排名有效。
- 模擬盤期間，S1 只以影子模式記錄每月排名與假想持股，不下單。

## 5. 工作規則

- 直接在 `main` 作業，每完成一個任務 commit 並 push。
- 不要用 `rm`；要丟的檔案移到 `legacy/`，程式不得引用 `legacy/`。
- Clean code、KISS；文件用繁體中文，不加多餘說明。
- 不要 commit `data/`、`reports/`、權重檔、金鑰。
- 任何評估只能用 Kronos 公開日（2025-08）之後、且本專案未用來選參的期間當作樣本外；看過的期間要在報告中標明。
- 負面結果照實保留。
