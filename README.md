# quant_trader

台美股跨市場波段量化交易：用美股龍頭與總經環境判斷方向，用 K 線決定台美股個股的進出場時點。

- 策略規則：[docs/strategy.md](docs/strategy.md)
- 實作任務：[docs/tasks.md](docs/tasks.md)
- 參數：`config/settings.yaml`
- 股票池與產業鏈：`config/universe.yaml`

## 結構

```
config/            參數與股票池
docs/              策略規則、任務切分
src/quant_trader/
  models.py        共用資料模型
  config.py        設定載入
  data/            行情、總經、籌碼、新聞、快取
  signals/         L1 總經環境、L2 產業鏈、L3 技術、L4 籌碼、L5 消息
  strategy/        評分、部位大小、出場規則
  backtest/        回測引擎、交易成本、績效
  execution/       券商介面
  cli.py           fetch / backtest / scan
tests/
```

## 開始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
