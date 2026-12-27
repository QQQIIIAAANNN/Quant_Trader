# 台美股 K 線與趨勢預測

- [方法與結果](docs/forecast.md)
- [任務與下一步](docs/tasks.md)
- [微調 Kronos 的實驗紀錄](docs/kronos_finetune.md)、[更早的 Kronos 實驗](docs/kronos_history.md)
- 選股、交易策略與模擬盤已停止，程式與文件在 [legacy/](legacy/README.md)

## 預測平台

Windows 安裝 Python 3.11 以上後，雙擊 `scripts\dashboard.bat`。第一次會安裝看盤需要的套件。只看行情或匯入預測不需要顯示卡。

- 日、週、月 K 線與歷史分布，台美股共用本機 SQLite。
- 「模型管理」可執行本機模型，或讀取另一台電腦匯出的 JSON。切換版本時會保留各次產生時間、基準價與盤前報價。
- 「預測驗證」追蹤第 1、5、20 日實績，排除開盤後才入庫的預測。
- [操作說明、換模型、預測檔格式與現股盤前記錄](docs/dashboard.md)

## 完整安裝與訓練環境

Windows，需要 NVIDIA 顯示卡。

```bash
scripts\setup.bat
```

## 預測

```bash
.venv\Scripts\activate
python -m quant_trader.forecast.predict 2330.TW AAPL
python -m quant_trader.forecast.predict 0050.TW SPY QQQ
python -m quant_trader.forecast.predict 2330.TW AAPL --export reports/outbox
```

越接近開盤越準，開盤前的報價最有幫助（台北時間）：

- **美股**：開盤前 1～5 分鐘執行最準，夏令 21:25～21:29、冬令 22:25～22:29。
- **台股**：08:45～09:00 執行最準；08:30 起先用期貨試撮價。

報價會自動抓取，美股是盤前與盤後價，台股是台指期與成交活絡的個股期貨。沒有期貨的台股可以自己填試撮價的漲跌幅（%）：

```bash
python -m quant_trader.forecast.predict 2330.TW 8299.TWO --quotes 8299.TWO=1.5
```

更早也能預測，前一天晚上就可以，只是較不準：其他市場還沒走完時，開盤的預測區間會放寬。台股 08:20 以後、美股 18:15 以後，其他市場的走勢已經齊全。

開盤後可以再預測一次，改從實際開盤價出發，當天高低收更準。美股開盤後即可，台股約 09:20 以後（Yahoo 的台股行情晚 20 分鐘）：

```bash
python -m quant_trader.forecast.predict AAPL --run opened
```

## 訓練

```bash
python -m quant_trader.forecast.download
python -m quant_trader.forecast.panel
python -m quant_trader.forecast.train features opened
python -m quant_trader.forecast.evaluate features opened
python -m quant_trader.forecast.chart features
```

- `download`：行情、財報、報價，與台股的處置公告和籌碼，可中斷，重跑會接續。第一次會另外讀取美股與台股的分鐘行情，各約 2.4 GB。已下市的台股、期貨與籌碼來自 FinMind，請設定環境變數 `FINMIND_TOKEN`；籌碼受每小時 600 次的額度限制，第一次約 6 小時，之後只補新日期。
- `panel`：整理成訓練樣本。
- `train`：`features` 是開盤前的版本，`opened` 是開盤後的版本，每段期間各訓練一次；`--periods live` 只更新預測指令用的模型。
- `evaluate`：各段期間的精準度；加 `--before quotes` 是還沒有開盤前報價時的成績，`--before closes` 是前一天晚上的成績，`--funds` 是 ETF 的成績。
- `chart`：損失曲線。

要納入新行情，先更新 `config/forecast.yaml` 的 `end` 與 `live` 期間。行情、權重與輸出放在 `data/`、`reports/`，不進 git。

另一台電腦只要預測，不必下載訓練資料，也不必重新訓練。把這六個檔案複製到相同的位置就能執行，共約 35 MB：

- `reports/forecast/features/live/model.pt`、`reports/forecast/opened/live/model.pt`
- `data/forecast/` 的 `TW_gaps.parquet`、`US_gaps.parquet`、`TW_live.npz`、`US_live.npz`
