已不使用、待處置的檔案。程式不引用這個資料夾。

- `docs/spec_technical.md`、`docs/spec_decision.md`、`docs/evaluation.md`：2026-12-20 被 `docs/architecture.md`、`spec_event.md`、`spec_portfolio.md` 取代。
- 2026-12-22 指標實測（`docs/indicators.md`）後移入，年化都輸給 ETF 或已無用途：
  - `src/signals/candles.py`、`config/sweep_*`：KD、布林、K 線型態與訊號出場。
  - 舊架構：`src/backtest/sleeve.py`、`src/backtest/core.py`、`src/portfolio/`、`src/execution/paper_core.py`、`src/strategy/{momentum,value,event,candidates}.py`、`src/llm/{review,memo}.py`。
  - 舊架構研究與測試：`research/{select_momentum,select_portfolio,replay_paper,backtest_value,core_snapshot}.py`、`research/events/`、`tests/test_{sleeve,momentum,value,portfolio_selection,core_snapshot}.py`。
  - 設定：`config/{portfolio,sweep_portfolio,settings_paper}.yaml`。
  - 文件：`docs/{architecture,spec_event,spec_portfolio,strategy_selection,backtest_value,handoff}.md`。
- 模擬盤 v1、v2 帳戶 `data/paper/core/` 原地保留（不在 git）。
