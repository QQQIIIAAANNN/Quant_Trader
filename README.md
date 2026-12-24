# 台美股 K 線與趨勢預測

- [方法與結果](docs/forecast.md)
- [任務與下一步](docs/tasks.md)
- [微調 Kronos 的實驗紀錄](docs/kronos_finetune.md)、[更早的 Kronos 實驗](docs/kronos_history.md)
- 選股、交易策略與模擬盤已停止，程式與文件在 [legacy/](legacy/README.md)

## 安裝

Windows，需要 NVIDIA 顯示卡。

```bash
scripts\setup.bat
```

## 預測

```bash
.venv\Scripts\activate
python -m quant_trader.forecast.predict 2330.TW AAPL
```

越接近開盤越準，開盤前的報價最有幫助（台北時間）：

- **美股**：開盤前 15 分鐘執行最準，夏令 21:15～21:30、冬令 22:15～22:30。盤前與盤後價會自動抓取。
- **台股**：08:45～09:00，自己填台指期與個股試撮的漲跌幅（%），`TX` 是台指期：

```bash
python -m quant_trader.forecast.predict 2330.TW 2317.TW --quotes TX=0.8 2330.TW=1.2 2454.TW=0.9
```

不預測的股票也可以填：同類股常一起跳空，填得越多，沒填的股票也越準。

沒有報價也能預測：台股 08:20 以後，美股 18:15 以後，其他市場的走勢已經齊全。

## 訓練

```bash
python -m quant_trader.forecast.download
python -m quant_trader.forecast.panel
python -m quant_trader.forecast.train features
python -m quant_trader.forecast.evaluate features
python -m quant_trader.forecast.chart features
```

- `download`：行情、報價與美股財報日，可中斷，重跑會接續。第一次會另外讀取約 2.4 GB 的美股分鐘行情。已下市的台股與期貨來自 FinMind，設定環境變數 `FINMIND_TOKEN` 會快很多。
- `panel`：整理成訓練樣本。
- `train`：每段期間各訓練一次；`--periods live` 只更新預測指令用的模型。
- `evaluate`：各段期間的精準度；加 `--early` 是還沒有開盤前報價時的成績。
- `chart`：損失曲線。

要納入新行情，先更新 `config/forecast.yaml` 的 `end` 與 `live` 期間。行情、權重與輸出放在 `data/`、`reports/`，不進 git。
