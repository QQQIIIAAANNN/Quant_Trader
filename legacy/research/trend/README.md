# 流動性動能與 Kronos 趨勢實驗

從專案根目錄執行，需先依主 README 安裝 Python 環境。只產生研究資料和報表，不寫入模擬帳戶。

1. 跑過兩個 profile 的 `compare --period oos`，保留原本行情、籌碼、總經快照。依 [Kronos 環境說明](../../docs/backtest_kronos.md) 安裝 torch、einops、safetensors、huggingface_hub。上游 [Kronos](https://github.com/shiyu-coder/Kronos) 採版本 `67b630e67f6a18c9e9be918d9b4337c960db1e9a`。
2. 設定 `KRONOS_DIR` 指向程式碼，`KRONOS_WEIGHTS` 指向權重上層目錄。設定 `HF_HUB_DISABLE_XET=1` 後下載 MIT 模型。以下 Python 可在 Windows 或 Linux 執行。

```python
from pathlib import Path
import os
from huggingface_hub import snapshot_download
for name, revision in {
    "Kronos-Tokenizer-base": "0e0117387f39004a9016484a186a908917e22426",
    "Kronos-base": "2b554741eca47781b64468546e77fef3e85130e6",
}.items():
    snapshot_download("NeoQuasar/" + name, revision=revision,
                      local_dir=Path(os.environ["KRONOS_WEIGHTS"]) / name,
                      allow_patterns=["config.json", "model.safetensors"])
```

3. 依序執行研究。雲端 CPU 使用 OMP_NUM_THREADS=4。若 CUDA 可用會自動選用，未驗證 GPU 數值一致性。

```bash
python -m research.trend.fundamentals
python -m research.trend.long_term
python -m research.trend.stability
python -m research.trend.sensitivity
python -m research.trend.tune
python -m research.trend.evaluate
python -m quant_trader.cli dashboard
python -m pytest -q tests research/kronos research/trend
```

`data/trend/<快照終日>` 保存 FinMind 與 SEC Companyfacts 原始回應和整理過的表。原始 SEC 檔可含較新申報，處理時依 filed 截止。網路失敗時先確認來源狀態，重跑只下載尚未保存的檔案。新下載的歷史資料可能已被供應商更正。

`reports/trend/` 內的 predictions.csv 是逐筆預測與淨報酬，calibration.csv 是全體合格樣本的分類正確率、Brier 分數與高分覆蓋率，summary.csv 是獨立組合結果。各個 pt 檔只含分類頭、正規化及選用的低秩矩陣，須搭配原始權重。`r0` 只訓練分類頭，`r4` 同時調整最後一層前饋網路的輸出投影，`_70` 要求模型分數至少 70%，`_fund` 額外套用基本面篩選。重跑會更新同名檔案，變更設定或資料時請重新訓練。股票池和報酬期間見 [研究結果](../../docs/backtest_stocks.md)。

## 量價、籌碼與基本面延伸

[聯合微調、單日重播及財報檢驗](../broad/README.md)使用原 18 檔和獨立資料夾。只在訓練期估算額外特徵的尺度，保留缺籌碼旗標。原本的 tune 和 evaluate 指令仍可獨立執行。
