# 微調 Kronos 預測台美股 K 線與趨勢

- [方法與結果](docs/forecast.md)
- [任務與下一步](docs/tasks.md)
- [Kronos 先前實驗紀錄](docs/kronos_history.md)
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

起點是最近一個已收盤的交易日。台股在美股收盤後、美股在台股收盤後執行，都要在該市場開盤前，下一根才最準。

## 訓練

```bash
python -m quant_trader.data.universe download
python -m quant_trader.forecast.panel
python -m quant_trader.forecast.train features generative adapted
python -m quant_trader.forecast.evaluate val features adapted
```

- `universe download`：下載行情，可中斷，重跑會接續；台股下市股票需要環境變數 `FINMIND_TOKEN`。
- `panel`：把日 K 整理成訓練樣本。
- `train`：依序訓練；中斷後重跑同一指令會接續。
- `evaluate`：驗證期 `val` 用來選模型；測試期 `test` 只在模型選定後評估。

資料切分、預測天數與各訓練版本都在 `config/forecast.yaml`。行情、權重與輸出放在 `data/`、`reports/`，不進 git。
