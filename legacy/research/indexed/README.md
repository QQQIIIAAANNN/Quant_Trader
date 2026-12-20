# Kronos-base 與大盤

[已跑完的數字](../../docs/backtest_kronos.md#11-個股與大盤的二十年回放)　·　[固定設定](../../config/indexed.yaml)

## 在既有 K 線預測啟用

在專案根目錄解開實驗輸出包，讓 `reports/indexed/` 直接含有 `TW.pt`、`US.pt`、`lock.json`。兩個小權重檔僅含低秩更新、方向頭與迴歸係數。仍需原版 Kronos-base 和 Kronos-Tokenizer-base。使用自行產生或可信來源的權重，載入時會核對鎖定檔、設定和市場。權重、報表和原始行情不進版控。

```powershell
python -m research.kronos.chart
python -m quant_trader.cli dashboard
```

- `chart` 的最新預測與歷史回放分別以該日收盤為界，取得台灣加權指數或 S&P 500。美股另取 Nasdaq 100。每期顯示個股版與大盤版上漲機率、日波動和下行 β。沒有鎖定檔時沿用原報表。指數日期不符、視窗不足或回放日早於權重鎖定日，該期不提供大盤機率。
- 原本的價格分位數、32 條抽樣 K 線及模擬交易保持獨立。預測頁沿用原 21 檔。ETF 共用對應市場權重，屬延伸推論，未列入 48 檔的成績。
- 一併保存的前瞻機率必須在下一次開盤前留存。保留 `data/forecast/published/`，之後更新 K 線，預測驗證頁會比較同時有兩種機率、已到期且有行情的共同樣本。
- 先備妥兩組 compare 輸出再建 dashboard。單獨查看 48 檔的最近預測與實驗可直接開啟 `reports/indexed/index.html`。

## 完整重跑

在專案根目錄執行。依[原模型環境](../../docs/backtest_kronos.md#6-重跑)安裝 Kronos 原始碼和權重並設定 `KRONOS_DIR`、`KRONOS_WEIGHTS`。本次使用上游版本 `67b630e67f6a18c9e9be918d9b4337c960db1e9a`。需要數 GB 可用磁碟。原始行情、編碼與模型輸出彼此獨立。

```powershell
python -m pip install -e ".[dev,forecast]"
python -m research.indexed.encode
python -m research.indexed.train train
python -m research.indexed.train test
python -m research.indexed.evaluate
python -m research.indexed.report
python -m pytest -q tests research
```

1. 編碼從 2000 年開始。美股沿用 broad 的固定版行情與現金股息再投資，台股與指數採 Yahoo 還原價。下載限流時可隔一段時間重跑，已有快照會保留。重現原值需保留 `data/indexed/`，行情供應商的歷史價格可能修訂。更換預訓練權重須另存舊編碼再重新產生。
2. 訓練在建立標籤前先截掉最近一年。各折只使用 60 日標籤已到期的樣本，訓練每 3 個交易日取樣，驗證和測試逐日推論。五折分別計算方向 Brier 與波動 QLIKE，跨折等權選擇懲罰係數。所有版本使用相同的起點與標籤。`lock.json` 留存訓練筆數、標籤末日、參數索引與權重摘要。
3. 測試僅載入鎖定參數。停牌、缺價或價格斷點跨過預測期間時不評分，未到期的預測仍保留。若要改研究設計，另存舊結果並保留新的前瞻資料作驗證。
4. `summary.csv` 為方向、`risk.csv` 為日波動、`annual.csv` 按起點年彙整、`paired.csv` 為加入大盤減個股的差異區間。各市場 `*_forecasts.csv` 保留最近一年逐筆預測，`latest.csv` 是末日 48 檔的 5、20、60 日結果。報表日期與說明對應這次固定實驗。

### 訊號解讀

`known_shock` 只用已知行情，`future_drop` 是事後指數跌幅分組，絕不輸入模型。`nonoverlap` 每隔一個預測期取一次。方向目標為期末還原收盤高於起點收盤，容許誤差 1e-5，平盤歸未漲。`fall_recall` 是實際下跌的樣本中有多少預測機率低於 50%。平均命中率應與一律看漲、平衡準確率及 Brier 一起判讀。

此版本隔離大盤資訊的增益，未把較短的法人資料補入 20 年回放。與舊版扣費後的開盤進場模型使用不同標籤，不直接比較。
