已不使用、待處置的檔案。程式不引用這個資料夾。

- `docs/spec_technical.md`、`docs/spec_decision.md`、`docs/evaluation.md`：2026-12-20 被 `docs/architecture.md`、`spec_event.md`、`spec_portfolio.md` 取代。
- 2026-12-22 指標實測（`docs/indicators.md`）後移入，年化都輸給 ETF 或已無用途：
  - `src/signals/candles.py`、`config/sweep_*`：KD、布林、K 線型態與訊號出場。
  - 舊架構：`src/backtest/sleeve.py`、`src/backtest/core.py`、`src/portfolio/`、`src/execution/paper_core.py`、`src/strategy/{momentum,value,event,candidates}.py`、`src/llm/{review,memo}.py`。
  - 舊架構研究與測試：`research/{select_momentum,select_portfolio,replay_paper,backtest_value,core_snapshot}.py`、`research/events/`、`tests/test_{sleeve,momentum,value,portfolio_selection,core_snapshot}.py`。
  - 設定：`config/{portfolio,sweep_portfolio,settings_paper}.yaml`。
  - 文件：`docs/{architecture,spec_event,spec_portfolio,strategy_selection,backtest_value,handoff}.md`。
- 2026-12-23 專案目標改為微調 Kronos 預測 K 線與趨勢，不再選股與交易，因此移入：
  - 程式：`src/{backtest,execution,llm,monitor,signals,strategy}/`、`src/data/`（籌碼、事件、財報、總經、新聞）、`src/cli.py`、`src/models.py`。
  - 研究：`research/` 其餘全部；其中 `kronos`、`indexed`、`joint`、`trend` 是先前的 Kronos 實驗，結論留在 `docs/kronos_history.md`。
  - 排程與設定：`scripts/{daily,events,monitor_news}.bat`、`config/` 其餘全部。
  - 文件：策略、回測、模擬盤、事件與舊任務清單。
- 2026-12-24 `src/data/flows.py`：三大法人買賣超，2023 年之後對預測幾乎沒有幫助，不再當輸入。
- 模擬盤帳戶 `data/paper/` 原地保留（不在 git）。
