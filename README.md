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

越接近開盤越準（台北時間）：

- 台股：08:20～09:00，美股已收盤、日韓已開盤。
- 美股：18:15 到美股開盤前，亞股已收盤、歐股已開盤。

## 訓練

```bash
python -m quant_trader.forecast.download
python -m quant_trader.forecast.panel
python -m quant_trader.forecast.train features
python -m quant_trader.forecast.evaluate features
python -m quant_trader.forecast.chart features
```

- `download`：行情與美股財報日，可中斷，重跑會接續。已下市的台股來自 FinMind，設定環境變數 `FINMIND_TOKEN` 會快很多。
- `panel`：整理成訓練樣本。
- `train`：每段期間各訓練一次；`--periods live` 只更新預測指令用的模型。
- `evaluate`：各段期間的精準度。
- `chart`：損失曲線。

要納入新行情，先更新 `config/forecast.yaml` 的 `end` 與 `live` 期間。行情、權重與輸出放在 `data/`、`reports/`，不進 git。
