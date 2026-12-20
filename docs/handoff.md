# 工作交接

給接手的 agent（Codex）。**2026-12-20 起以 [architecture.md](architecture.md) 為準**：事件、價值、動能三策略加 LLM 複核，分工見 [spec_event.md](spec_event.md)、[spec_portfolio.md](spec_portfolio.md)。本文件第 4 節的 H1～H4 已由新 spec 取代，只留作歷史紀錄。

## 1. 專案現況

新增[前瞻虛擬帳戶](practice.md)。與每日 `paper`、歷史重播及單檔停損試算分開。台美各自啟動，保留 `data/practice.sqlite`。盤前快照用 `python -m quant_trader.execution.briefing` 更新，預設規則模式，可指定純技術預測與 LLM 複核。

[交易總覽](live.md)使用 SQLite。先建立固定 broad 行情，再用 `python -m quant_trader.cli refresh-db` 和 `python -m quant_trader.cli serve`。新研究名單 `config/etf_pool.yaml` 不影響模擬盤。交易頁與原 21 檔預測的資料時點和範圍不同。

[量化儀表板](forecast.md)入口為 `reports/dashboard.html`。兩組樣本外 `compare` 完成後可用 `python -m quant_trader.cli dashboard` 離線整合報表。先備妥基本面研究快照、`monitor` 與下述 K 線即可同時查看盤後判讀、個股估值、回測與預測驗證。各頁保留資料時點，僅供研究。

用 `python -m research.kronos.chart` 產生 [日、週、月 K 預測與歷史回放](forecast.md)。預測專用資料與固定回測快照分開。每次會同步更新 `reports/accuracy.html`，保留 `data/forecast/published/` 才能持續核對前瞻預測。多期回放已驗證，見 [Kronos 第 9 節](backtest_kronos.md#9-多期回放與收盤區間校準)。原始路徑及校準區間皆未用於風控。

已修正停牌、開盤價與最低費用，最新績效以[同期間每日比較](backtest_etf.md#每日樣本外實測)和[訊號拆解](backtest_stocks.md#成交修正與個股訊號拆解)為準。早期選參報告保留原始數字。

目前的趨勢訓練與預測統一使用 [Kronos-base](../research/trend/README.md)。另有獨立的 [市場觀察器](monitor.md)，用 `monitor` 更新事件與上市櫃成交排行。它不會改變交易池、情緒分數或買賣。Windows 每日腳本在模擬盤後執行一次。

台美股量化交易研究專案，只做回測與模擬盤，不接券商下單。

- **架構**：五層訊號。
  - L1 總經環境
  - L2 產業鏈：美股龍頭帶台股供應鏈
  - L3 技術面
  - L4 籌碼：FinMind 三大法人
  - L5 新聞情緒：Claude 打分
- **設定組合**：
  - `config/settings.yaml` 是基底，`settings_etf.yaml`、`settings_stocks.yaml` 只寫覆寫的部分。
  - 用 `--profile etf|stocks` 選擇。獨立研究另有 `--profile broad`。
- **指令**：`python -m quant_trader.cli --profile <p> <command>`。
  - command 有 `fetch`、`backtest`、`scan`、`sweep --grid <檔名>`、`paper`、`news`。
- **測試**：`pytest -q`，完整測試用 `python -m pytest -q tests research`。
- **使用者的 Windows**：每天由 `scripts/daily.bat` 跑兩個設定組合的 `news` 與 `paper`。改到這兩條路徑要特別小心。

### 已完成的回測結論

| 項目 | 結論 | 文件 |
|---|---|---|
| ETF（0050、SPY、QQQ） | 進場改為「趨勢成立即進場」，均線改用 MA50／MA200。20 年 Sharpe 台股 0.74、美股 0.76。MACD／布林／KD／K 線都沒有改善 | [backtest_etf.md](backtest_etf.md) |
| 個股（18 檔 AI 供應鏈） | 用 MACD 取代均線當趨勢前提。出場改為移動停損 5×ATR，取消趨勢破壞與時間停損。20 年 Sharpe 台股 0.99、美股 1.03。所有訊號出場都會變差 | [backtest_stocks.md](backtest_stocks.md) |
| Kronos 零樣本預測 | 在模型沒看過的 2025-08 ~ 2026-11，台股方向相反，美股不顯著，選股能力為 0。沒有接入策略 | [backtest_kronos.md](backtest_kronos.md) |

### 已知的問題

- **存活者偏差**：個股池是今天的贏家，回測結果偏高。
- **樣本外回撤超標**：個股最大回撤台股 25.7%、美股 22.3%，超過上線門檻 20%。
- **ETF 交易次數不足**：10 年不到 100 筆，達不到原本為個股設計的門檻。

### 回測規則（不要破壞）

- **期間**：樣本內 2007–2016 用來調參，樣本外 2017–2026/11 只用來檢查。
- **選參依據**：台美股兩個市場的樣本內 Sharpe 平均。
- **單一資料快照**：所有回測與掃描都讀同一份快照 `data/cache/*_2003-01-01_2026-11-30.parquet`（見 `backtest/dataset.py` 的 `snapshot_end`）。Yahoo 的還原價每次下載有約 1e-6 的誤差，台股平盤多，重新下載會讓 Sharpe 漂移 0.01–0.03。
- **跨日價格比較**：一律用 `signals/prices.py` 的 `above()`，它會容許這個下載誤差。

## 2. 工作規則

- 直接在 `main` 作業，commit 後 push 到 `origin main`。
- **不要用 `rm` 刪檔**：要丟棄的檔案移到 `./legacy/` 由使用者處置，程式也不要引用 `legacy/` 裡的東西。
- **程式風格**：Clean code、KISS，函式小而易讀。
- **文件**：用繁體中文，不加多餘的次要說明。
- **新功能**：附測試；改到回測結果的，要同步更新對應的 `docs/backtest_*.md` 與 `docs/tasks.md`。
- **不要 commit**：`data/`、`reports/`、`.env`、`FINMIND_TOKEN`、`ANTHROPIC_API_KEY`。

## 3. 環境注意事項

- `data/` 不在 git 裡。新環境要先執行 `fetch` 或 `backtest`，才會建立快取。
  - 快照日期由設定檔的樣本外結束日決定，維持 2026-11-30 才能重現報告數字。
- **需要連線的主機**：
  - 行情與總經：`query1/query2.finance.yahoo.com`、`fc.yahoo.com`、`fred.stlouisfed.org`
  - 籌碼與新聞：`api.finmindtrade.com`、`news.google.com`
  - Kronos 模型檔：`huggingface.co`、`us.aws.cdn.hf.co`
- **FinMind**：匿名額度會間歇回傳 402，程式會略過。籌碼資料從 2012-05 開始。
- **Kronos**：
  - 原始碼與權重不放進 repo，用 `KRONOS_DIR`、`KRONOS_WEIGHTS` 環境變數指定。
  - 下載權重時要設 `HF_HUB_DISABLE_XET=1`。
  - 步驟見 [backtest_kronos.md](backtest_kronos.md) 第 6 節。
  - CPU 推論：64 日視窗每條路徑約 0.07 秒。

## 4. 待辦任務

每個任務邊界獨立，依序編號。H3 已依使用者指定的兩地各半覆蓋目標執行第一階段。H4 仍需確認風控取捨。

### H1　Kronos 機率分佈訊號檢驗（研究，不改策略）

- **背景**：上次只測了多條取樣路徑平均後的單點預測。Kronos 能產生多條未來路徑，價值可能在機率分佈，而不是點預測。
- **範圍**：只改 `legacy/research/kronos/`、`docs/backtest_kronos.md`。
- **工作**：
  1. 修改 `forecast.py`：每次預測保留所有取樣路徑，例如 `sample_count=32`，可能要繞過 `KronosPredictor.predict_batch` 的平均，直接呼叫 `auto_regressive_inference`。輸出以下欄位：
     - 上漲機率 `p_up`：第 5 日收盤高於今日的路徑比例
     - 報酬中位數 `median_ret`
     - 報酬的 10%／90% 分位數
     - 路徑報酬標準差 `pred_vol`
  2. 修改 `evaluate.py`：
     - 每個機率訊號都算 Rank IC 與命中率。
     - 檢驗 `pred_vol` 和實際 5 日已實現波動的相關，並跟 ATR、20 日歷史波動比較，看能不能取代 ATR 決定部位大小。
  3. 只用 2025-08-01 ~ 2026-11-20 的資料（模型發布之後），視窗 64 日。
- **驗收**：
  - 報告新增一節，列出各訊號的 ic、rank_ic、命中率，以及波動預測相關與 ATR 的對照。
  - 明確寫出結論：值不值得做 H2。

### H2　模擬盤加入 Kronos 記錄器（H1 有正面結果才做）

- **背景**：乾淨的樣本外只有 16 個月，最可信的驗證是往後累積模擬盤資料，再做「拿掉 Kronos 差多少」的比較。
- **範圍**：新增 `signals/kronos.py`（或 `data/kronos.py`）；`cli.py` 新增一個可獨立執行的指令；`scripts/daily.bat` 加一行。
- **工作**：
  - 每日盤後，對股票池每檔存下 H1 證明有用的分佈欄位，存到 `data/kronos/YYYY-MM-DD.parquet`，同日重跑時覆寫。
  - **只記錄、不影響下單**。
  - 沒有安裝 torch 或 Kronos 時要優雅略過，不可讓 `paper` 失敗。
  - torch 放在 `pyproject.toml` 的 optional extra，不要列為必要依賴。
- **驗收**：
  - 有測試（模型用假物件替代）。
  - `daily.bat` 單獨失敗時不影響 `news`／`paper`。
  - 文件寫明累積 3 個月後如何做對照。

### H3　擴大股票池（已完成第一階段）

選入台股 1,118 檔、美股 3,126 檔。使用 2024 年起行情，另存最新資料供盤後掃描。已完成同期間原始 18 檔與擴大池對照、族群輪動、事件回看及原 18 檔量價籌碼微調與財報過濾。見[研究報告](backtest_broad.md)和[操作說明](../legacy/research/broad/README.md)。新頁在執行 report 後重建 dashboard 即可內嵌。每日模擬盤未擴池。

長期仍需各期成分股、下市資訊和更早的還原行情，才能用 2007–2016 校正、2017 年起驗證。事件前瞻尚待到期。

### H4　個股回撤控制（需使用者確認可接受的報酬代價）

- **背景**：樣本外最大回撤超過 20% 門檻。
- **工作**：用 `sweep` 掃 `risk.risk_per_trade`（目前 0.01）與 `risk.max_positions`，找出樣本外回撤 ≤ 20% 時 Sharpe 損失最小的組合。
  - 仍然以樣本內選參，樣本外只檢查。
- **範圍**：新增 `config/sweep_stocks_risk.yaml`；必要時修改 `settings_stocks.yaml`；更新 `backtest_stocks.md`。

## 5. 長期架構方向（使用者提出，尚未排程）

- **Kronos**：只輸出價格序列的機率分佈與 embedding 特徵，不直接產生買賣指令。
- **LLM**：把新聞、財報、法說會萃取成帶時間戳的結構化特徵，例如事件類型、情緒、方向、信心度。現有 L5 是起點，但新聞存檔從最近才開始，不能做歷史回測。
- **簡單模型**：用梯度提升或邏輯迴歸，合併 Kronos 特徵、LLM 特徵與傳統因子，預測風險調整後報酬。
- **組合與風控層**：因子中性化、換手率懲罰、單一標的上限、最大回撤停損。
- **評估**：Rank IC、扣成本後 Sharpe、換手率、最大回撤、跨年份與市場狀態的穩定性，以及拿掉各元件後的差異（ablation）。ablation 最重要。
- **防污染**：預訓練模型（Kronos、LLM）只能用其訓練截止日之後的資料做樣本外驗證。
