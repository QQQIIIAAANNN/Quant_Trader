# quant_trader

台美股跨市場波段量化交易：用美股龍頭與總經環境判斷方向，用 K 線決定台美股個股的進出場時點。

- 策略規則：[docs/strategy.md](docs/strategy.md)
- 實作任務：[docs/tasks.md](docs/tasks.md)
- 回測結果：[ETF](docs/backtest_etf.md)、[個股](docs/backtest_stocks.md)、[Kronos 評估](docs/backtest_kronos.md)
- 目標架構：[architecture.md](docs/architecture.md)；分工 [事件與 LLM](docs/spec_event.md)、[價值、動能與組合](docs/spec_portfolio.md)；交接 [handoff.md](docs/handoff.md)
- [量化儀表板、Kronos-base K 線預測與前瞻驗證](docs/forecast.md)
- [政策、公司事件與台股成交觀察](docs/monitor.md)
- [個股動能與 Kronos-base 趨勢微調](research/trend/README.md)
- 參數：`config/settings.yaml`（覆寫：ETF `config/settings_etf.yaml`、個股 `config/settings_stocks.yaml`）；掃描範圍 `config/sweep_*.yaml`
- 股票池：`config/universe.yaml`（個股）、`config/universe_etf.yaml`（市值型 ETF）

## 交易儀表板

[SQLite 交易研究與逐日回看](docs/live.md)可查台美股原個股、擴大個股、原 ETF 與多元 ETF。可追查訊號日、買賣換股、每日持倉及逐檔損益，點選成交可定位到歷史 K 線。先備妥固定批次，再更新資料庫。

```bash
python -m research.broad.snapshot
python -m quant_trader.cli refresh-db
python -m quant_trader.cli serve
```

開啟 [http://127.0.0.1:3000/](http://127.0.0.1:3000/)。有資料庫時只要執行 `serve`。交易頁直接查詢資料庫，右上角連到已有的研究報表。

### 前瞻虛擬帳戶

先在已備妥交易總覽資料庫的環境執行 `python -m quant_trader.execution.briefing`，再用 `serve` 開啟 [本機虛擬帳戶](http://127.0.0.1:3000/practice)。台股 100 萬台幣、美股 3 萬美元，分開啟動。詳細的[盤前排程、財報、消息來源、技術模型、選用 LLM 與獨立停損](docs/practice.md)均限模擬。用 `python scripts/package_practice.py` 打包已備妥的交易總覽、月調倉研究和盤前資料。

### 月調倉與停損

有原個股及擴大池快照時執行 `python -m research.swing`。交易總覽右上角可查[月調倉、建倉時機與停損對照](docs/swing.md)。盤中報價頁提供[持股異常與停損模擬](docs/live.md#波段持股觀察)。只做多，與每日模擬帳戶分開。

### 盤中報價

`serve` 啟動後可在「盤中報價」搜尋上市、上櫃和美股的個股或 ETF。預設每 30 秒查詢 Yahoo Finance 最近成交與一分鐘分時，可能延遲。可選用 Fugle 或 Alpaca IEX，詳見[連線、權限及延遲說明](docs/live.md#盤中報價)。行情與歷史帳戶分開。

## 擴大池研究

[完整實測](docs/backtest_broad.md) · [重跑方式](research/broad/README.md)

新增獨立的 broad 設定，涵蓋 1,118 檔台股與 3,126 檔美股。固定歷史比較與最新盤後資料分開。從專案根目錄執行以下指令可建立股票名單查詢與族群排行。

```bash
python -m research.broad.snapshot --latest
python -m research.broad.rotation --latest
python -m quant_trader.cli --profile broad scan --latest
python -m research.broad.report --latest
```

開啟 `reports/broad/research_latest.html`。若已完成原本兩組樣本外 compare，重跑 dashboard 即可在「族群與擴大池」檢視。固定回測、事件驗證、Kronos 微調與基本面比較需分別執行，報表會依現有結果載入。原預測頁與模擬盤仍使用原股票池。

## 結構

```
config/            參數與股票池
docs/              策略規則、任務切分
src/quant_trader/
  models.py        共用資料模型
  config.py        設定載入
  data/            行情、總經、籌碼、新聞、快取
  signals/         L1 總經環境、L2 產業鏈、L3 技術、L4 籌碼、L5 消息
  strategy/        候選篩選、評分、部位大小、出場規則、盤後掃描
  backtest/        資料組裝、單日交易流程與回測、交易成本、績效、報表（含 HTML）
  execution/       模擬交易
  cli.py           命令列入口
scripts/           Windows 安裝與每日排程腳本
tests/
```

## 安裝

需要 Python 3.11 以上。

Windows：

```bat
scripts\setup.bat
```

macOS / Linux：

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## 指令

預設 `--profile etf`（市值型 ETF），個股用 `--profile stocks`。

```bash
python -m quant_trader.cli compare --period oos     # 主動 ETF 與 ETF／現金配置
python -m quant_trader.cli --profile stocks compare # 主動個股與 ETF／現金配置
python -m quant_trader.cli --profile stocks flows   # 台股三大法人短期訊號研究
python -m quant_trader.cli monitor                 # 產生 reports/monitor.html，盤中可加 --news-only
python -m research.ablation                       # 個股七組訊號拆解
python -m research.kronos.validation              # 選用，固定快照多期回放，需另備模型權重
python -m research.kronos.chart                   # 預測和驗證頁，需另備模型權重
python -m research.kronos.accuracy                # 僅用本機留存資料重算驗證
python -m quant_trader.cli dashboard               # 離線整合既有報表為單檔 HTML
python research/annual_comparison.py                # 離線重算報告內的完整樣本外年度
python -m quant_trader.cli backtest --period all     # 回測：is | oos | all
python -m quant_trader.cli sweep --grid sweep_etf_exits --period is   # 參數掃描（config/<grid>.yaml）
python -m quant_trader.cli scan                      # 盤後候選標的
python -m quant_trader.cli news                      # 收集 Google 新聞；啟用 sentiment 時再用 Claude 打分
python -m quant_trader.cli paper                     # 模擬交易：接續上次進度，處理到最新已收盤的交易日
python -m quant_trader.cli paper --start 2026-01-02  # 首次執行時從指定日回補
```

| 輸出 | 位置 |
|---|---|
| 交易總覽 | `data/dashboard.sqlite`，用 `serve` 查詢 |
| 量化研究快照 | `reports/dashboard.html`，單檔可離線開啟 |
| K 線與驗證 | `reports/forecast.html`、`reports/accuracy.html`、`reports/validation/*.csv` |
| 回測報表 | `reports/<profile>_<period>.html`（互動圖表）、`_summary.md`、`_equity.csv`、`_trades.csv` |
| 模擬帳戶 | `data/paper/<profile>_<market>.json`（移走即重新開始）、報表 `reports/paper_<profile>.html` |
| 新聞與評分 | `data/news/<日期>.csv`、`data/news_scores/<日期>.csv` |
| 行情快取 | `data/cache/` |

完成 etf 和 stocks 的 `compare --period oos` 後，執行 `python -m quant_trader.cli dashboard`。用瀏覽器開啟 [量化儀表板](docs/forecast.md) `reports/dashboard.html`，只需攜帶這個檔案。

- **量化總覽**可切換台美股，對照主動個股與 0050、SPY 的年化報酬、最大回撤、扣費交易勝率及逐月勝出比例。「回測結論」列出主動 ETF、現金配置及已完成的訊號實驗。
- **盤後篩選**與**個股基本面**使用 `research.kronos.chart` 的同批資料。點選標的顯示篩選依據，可再切換 K 線預測或市場觀察。基本面需先依[研究說明](research/trend/README.md)準備本機資料。
- **策略比較**提供淨值、回撤與各項研究明細。已產生的 K 線、[市場觀察](docs/monitor.md)和預測驗證會一併內嵌。缺少選用資料時仍可讀取回測。

`data/`、`reports/`、`logs/` 不進版控。

## 每日排程（Windows）

`scripts\daily.bat` 依序對 etf、stocks 執行 `news` 與 `paper`，最後執行一次 `monitor`，輸出記錄在 `logs\daily.log`。
美股收盤是台灣清晨 5 點，建議週二到週六 06:30 執行（路徑換成你的專案位置）：

```bat
schtasks /create /tn "quant_trader daily" /tr "\"C:\path\to\quant_trader\scripts\daily.bat\"" /sc weekly /d TUE,WED,THU,FRI,SAT /st 06:30
```

## 選用設定

- **新聞情緒（L5）**：在 `config/settings.yaml` 設 `sentiment.enabled: true`，並準備 Claude API 憑證：

  ```bash
  ant auth login   # 或設定 ANTHROPIC_API_KEY
  ```

  每批 40 則標題呼叫一次 `claude-opus-5-5`，已評分的新聞不會重複送出。已開啟 server-side refusal fallback：若請求被拒，API 會自動改用 Anthropic 建議的備援模型重試。
- **籌碼（L4）**：FinMind 匿名額度有限，額度用完時該檔籌碼分數為 0。到 FinMind 註冊後設定環境變數 `FINMIND_TOKEN` 可提高額度。

## 連線網域

`query1.finance.yahoo.com`、`query2.finance.yahoo.com`、`fc.yahoo.com`（行情）、`fred.stlouisfed.org`（利率）、`api.finmindtrade.com`（籌碼）、`news.google.com`（新聞）、`api.anthropic.com`（情緒打分）。
