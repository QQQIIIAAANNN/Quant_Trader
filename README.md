# quant_trader

台美股跨市場波段量化交易：用美股龍頭與總經環境判斷方向，用 K 線決定台美股個股的進出場時點。

- 策略規則：[docs/strategy.md](docs/strategy.md)
- 實作任務：[docs/tasks.md](docs/tasks.md)
- ETF 回測結果：[docs/backtest_etf.md](docs/backtest_etf.md)
- 參數：`config/settings.yaml`（ETF 覆寫 `config/settings_etf.yaml`）
- 股票池：`config/universe.yaml`（個股）、`config/universe_etf.yaml`（市值型 ETF）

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
  backtest/        資料組裝、回測引擎、交易成本、績效、報表
  execution/       券商介面
  cli.py           fetch / backtest / scan
tests/
```

## 開始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest

python -m quant_trader.cli backtest --period all   # is | oos | all，預設 --profile etf
python -m quant_trader.cli --profile stocks backtest --period is
python -m quant_trader.cli scan                    # 盤後候選標的
python -m quant_trader.cli sweep --period is       # 參數掃描（config/sweep_<profile>.yaml）
```

報表輸出到 `reports/`，資料快取在 `data/cache/`（兩者皆不進版控）。

需要連線的網域：`query1.finance.yahoo.com`、`query2.finance.yahoo.com`、`fc.yahoo.com`、`fred.stlouisfed.org`。
