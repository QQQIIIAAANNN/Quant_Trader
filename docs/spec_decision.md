# Spec B：消息、基本面與風控決策

給 Codex 的下一階段工作說明。另一位 agent 依 [spec_technical.md](spec_technical.md) 負責技術模型預測；兩邊只透過該文件第 3 節的檔案介面交接。

## 1. 角色與目標

你負責**把技術預測、基本面、消息合成持倉決策，並控制組合風險**。技術模型的程式與權重不歸你管，你只讀它的輸出。

**本階段最重要的產出**：模擬盤開始前，依 [evaluation.md](evaluation.md) 用同一套標準比較候選策略，選出正式模擬盤的設定並鎖定。

| 現況（2026-12-20 評估） | 本階段要做的 |
|---|---|
| 個股樣本外最大回撤台股 25.7%、美股 22.3%，超過 20% 門檻（H4 未做） | 組合層風控是第一優先 |
| 固定 8% 停損只把回撤從 43.8% 降到 43.4% | 不再以單檔停損為主要風控 |
| 總經濾網是唯一被證明有效的風控（拿掉後回撤擴大到 30–31%） | 保留並沿用 |
| 台股估值濾網降低 20 日大跌率（18.9% → 13.9%），美股財報篩選無效 | 基本面只當否決條件，不當加分 |
| 事件前瞻樣本 0 筆；新聞情緒 `sentiment.enabled: false`；LLM 複核沒跑過真 API | 先累積、驗證，不接入下單 |
| ETF 排序權重 `sentiment: 0.36`，但情緒未驗證 | 改為 0，驗證後再議 |
| 三方訊號各自獨立，沒有綜合決策層 | 建一個簡單、可拆解的決策層 |

## 2. 範圍

**可以改**
- `src/quant_trader/execution/briefing.py`、`backtest/practice.py`、`strategy/`（新增檔案為主）、`signals/sentiment.py`、`monitor/`
- `research/broad/`、`research/swing.py`、`research/ablation.py`
- `config/settings*.yaml`、`config/monitor.yaml`、新增 `config/decision.yaml`、`config/sweep_stocks_risk.yaml`
- `docs/backtest_stocks.md`、`backtest_broad.md`、`practice.md`、`monitor.md`、`swing.md`、`strategy.md`、`tasks.md`

**不要改**
- `research/joint/`、`research/kronos/` 與技術模型權重（屬 Spec A）
- 每日 `paper` 的既有規則：除非該任務的驗收明確要求，且樣本內選參通過

## 3. 讀取技術預測

- 只用 `quant_trader.signals.technical_model.load_technical(market, day)` 與 `validate(df)` 讀取（由 Spec A 提供；在對方完成前，先以同欄位的假資料寫測試）。
- `validate` 回傳任何錯誤、或檔案不存在時：當日**不用技術排名**，回退到月動能排序，並在決策紀錄寫明原因。
- 方向機率（`stock_up*`、`index_up*`）**不得**當主要選股或擇時訊號；只可顯示。主要使用 `percentile` 與 `vol20`。

## 4. 任務

**優先順序**：B1 → B0 必須在模擬盤開始前完成；B2、B3、B4 在模擬盤開始後接續。B2 的決策層若無法在開盤前完成，模擬盤先用選出的策略原樣執行。

### B0　策略選拔與模擬盤鎖定（模擬盤開始前）

- 依 [evaluation.md](evaluation.md) 的共同條件，跑完 C0–C5 在兩個市場、三個期間的指標表與逐年報酬；S1 由 Spec A 提供。
- 所有數字只用 `backtest/metrics.py` 計算；研究線各自的指標不再併列。
- 依第 4 節的選拔規則每市場選一個策略，寫成 `config/settings_paper.yaml`。
- 正式模擬盤要和選出策略的回測走同一條程式路徑。`paper` 與 `practice` 只留一條當正式模擬盤，另一條標為非正式或移到 `legacy/`，並在 `docs/practice.md` 或 `README.md` 寫明。
- 提供使用者在 Windows 啟動模擬盤的單一指令，並更新 `scripts/daily.bat`。
- **驗收**：
  - `docs/strategy_selection.md` 完成，選拔理由可由表格直接看出。
  - 用 `settings_paper.yaml` 對最近 20 個交易日跑一次模擬，結果與同期間回測逐筆一致。
  - 交接說明寫清楚舊模擬帳戶的處理方式，由使用者決定保留或重來。


### B1　組合層風控（原 H4，第一優先）

- 在回測引擎加入可設定的**目標波動配置**：每檔部位 = 目標年化波動 ÷ 該檔預測年化波動 × 權益，上限沿用 `max_position_pct`；總曝險再受總經狀態上限限制。
  - 波動來源可設定：`atr`（預設，現有）、`hist20`、`technical`（Spec A 的 `vol20`，僅 2025-12-19 後可用）。
- 加入組合回撤煞車：權益從高點回落達設定值時，新倉部位減半；達第二門檻時停止新倉。用參數表示，預設關閉以保持原行為。
- 新增 `config/sweep_stocks_risk.yaml`，掃 `risk.risk_per_trade`、`risk.max_positions`、目標波動、回撤煞車門檻。**只用 2007–2016 樣本內選參**，期間切分依 [evaluation.md](evaluation.md)。
- 同一套風控也要能套在月動能（C3 → C4）。
- **驗收**：
  - `docs/backtest_stocks.md` 新增一節：樣本外回撤 ≤ 20% 的組合中，Sharpe 損失最小者；列出與現行設定的差異。
  - 若找不到 ≤ 20% 的組合，照實寫出最接近的結果，不改設定。
  - B1 只產出 C2、C4 的設定，不直接改 `settings_stocks.yaml`；是否採用由 B0 的選拔決定。

### B2　簡單、可拆解的決策層

- 新增 `strategy/decision.py`，月末對每檔依序套用（每一步都可在 `config/decision.yaml` 開關）：
  1. **流動性**：沿用現有 20 日成交值門檻
  2. **排名**：技術 `percentile`（或回退的月動能）
  3. **基本面否決**：台股估值濾網；美股財報條件預設關閉（已證無效）
  4. **事件否決**：具名個股重大負面事件（停產、違約等關鍵字，沿用 practice 規則）
  5. **部位**：B1 的目標波動配置與產業上限
- 每次決策寫一列紀錄：輸入資料時點、每一步是否通過、最終權重。
- 不用梯度提升或其他擬合模型；等前瞻樣本足夠（見 B4）再評估。
- **驗收**：
  - 用 `research/ablation.py` 的方式比較「全開」與「逐一關掉每一步」，在原 18 檔、固定快照上輸出表格。
  - 虛擬帳戶（`practice`）改用此決策層，行為以既有測試為基準不退化。

### B3　消息與基本面的資料品質

- ETF 的 `scoring.weights.sentiment` 改為 0，權重改寫成可讀的比例（例如 `relative_strength: 1.0`）。
- T22：公開資訊觀測站重大訊息、SEC 8-K 加入新聞來源，時間戳統一為台北時間，與 RSS 以網址去重。
- 事件到期核對自動化：每日 `monitor` 後更新 `reports/monitor/forward.csv`（事件類型 × 重要性 × 方向的前瞻實際報酬）。
- **驗收**：前瞻表格式寫進 `docs/monitor.md`；新聞來源有去重與時間戳測試。

### B4　前瞻驗證計畫

- `docs/practice.md` 寫明驗證時程：虛擬帳戶首次月調倉後，每月底更新一次「帳戶 vs 0050／SPY」與 B2 各步驟的拆解。
- 決策層要求的前瞻門檻：至少 6 次月調倉、事件前瞻樣本每類至少 20 筆，才可討論讓消息或 LLM 影響部位。
- LLM 複核維持預設關閉；若使用者提供 `ANTHROPIC_API_KEY` 再開，且只能否決、不能加碼。

## 5. 工作規則

- 直接在 `main` 作業，每完成一個任務 commit 並 push。
- 不要用 `rm`；要丟的檔案移到 `legacy/`，程式不得引用 `legacy/`。
- Clean code、KISS；文件用繁體中文，不加多餘說明。
- 不要 commit `data/`、`reports/`、`.env`、`FINMIND_TOKEN`、`ANTHROPIC_API_KEY`。
- 回測規則不可破壞：固定快照 `2003-01-01_2026-11-30`、跨日比價用 `signals/prices.py` 的 `above()`、樣本內選參、樣本外只檢查。
- 財報與消息只能用當時已公開、已取得的資料；負面結果照實保留。
