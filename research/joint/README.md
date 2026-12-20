# 單一 Kronos-base 技術模型與月調倉

[模型實測](../../docs/backtest_kronos.md#12-單一模型的波段月調倉)　·　[指標設定](../../config/joint.yaml)　·　[股票池與分段](../../config/indexed.yaml)

## 查看與使用

直接開啟 `reports/joint_technical/index.html`。若使用實驗輸出包，從專案根目錄解壓並保留 `reports/joint_technical/` 目錄。程式只讀一份 `joint.pt` 及其 `lock.json`，兩者須來自同一輪訓練。鎖定檔會核對權重摘要與設定。訓練資料、權重與報表不納入 Git。

使用推論指令需要[原始 Kronos 與環境設定](../indexed/README.md)。共用模型使用 Kronos-base 與 Kronos-Tokenizer-base，不需要前一版 TW.pt 或 US.pt。要查看收盤研究名單，可執行下列指令。

```powershell
python -m research.joint.live --market TW
python -m research.joint.live --market US
python -m research.kronos.chart --joint
python -m quant_trader.cli dashboard
```

- 前兩行各自讀取最近已完成的當地交易日，也可加 `--as-of 2026-11-30`。輸出每市場 24 檔的強度排名、個股與指數上漲機率及可用籌碼。月末才會標示前 8 檔。資料不足以推論完整名單時停止輸出。請在下次開盤前確認實際收盤日及資料。程式不會下單。
- 第三行將研究分數加入原 21 檔 K 線頁的最新與回放畫面，也會另記前瞻方向。ETF 屬延伸推論，未納入訓練與 48 檔績效。原始模擬 K 線價格不變。無 `--joint` 時維持原有流程。此選項會讀取技術模型所需的籌碼。
- 最後一行需要既有兩組 compare 輸出，於儀表板內嵌「月調倉研究」。此頁不連動交易、監控或每日模擬盤。
- 只有權重的環境會從行情與籌碼來源重新查詢，歷史還原價、可用日期或籌碼可能修訂。查詢不到籌碼會標記可用組別，缺少的輸入在標準化後給零。缺少同期大盤收盤時不提供方向。

## 從資料重跑

```powershell
python -m pip install -e ".[dev,forecast]"
python -m research.indexed.encode
python -m research.joint.chips
python -m research.joint.run train
python -m research.joint.run test
python -m research.joint.monthly
python -m research.joint.evaluate
python -m pytest -q tests research
```

已有相同權重和行情版本的 indexed 編碼可直接重用。請先保存歷史結果再重新訓練。此版本用 CPU、PyTorch 2.8、OMP_NUM_THREADS=1。FinMind 支援環境變數 FINMIND_TOKEN。下載時按資料集及標的快取至 data/joint。若遇限流可稍後續抓，融資券也可由本機 broad 固定壓縮檔的官方短期快照補足。有短期快照時不會自動覆蓋，想改用完整歷史須另存原檔再下載。缺漏台股日期不能回填，美股不套台股交易類別。資料欄位見 [FinMind](https://finmind.github.io/tutor/TaiwanMarket/Chip/)。

### 一份權重的四項輸出

同一個低秩投影與輸出層處理個股、台灣加權指數與 S&P 500。美股另輸入 Nasdaq 100 的相對變化。指數標籤每天每市場只有一筆，不隨股票檔數重複。指數用自身的 Kronos 輸出，個股用自身和大盤輸出平均，再加標準化的個股與指數特徵。台美、個股與指數四種樣本類型對方向損失等權。

- 三個方向輸出預測 5、20、60 日後還原收盤是否上漲。以歷史五折共同決定各期機率向訓練上漲率縮減的強度。縮減為零時只保留歷史比例。
- 另一個輸出只對股票計分，學習次日開盤至第 21 個交易日開盤的同市場相對報酬百分位。它用於排序，無須先猜對大盤漲跌。實際持有期依日曆調整。
- 訓練時隨機保留基礎、技術、法人或完整欄位。比較時固定權重，依次開啟或單獨遮掉一組訊號。量能遮罩保留原始 K 線編碼及基礎量比。法人遮罩同時包含個股與市場整體。若特徵互有關聯，遮罩影響不可直接相加。

### 輸出檔案

| 檔案 | 內容 |
|---|---|
| performance.csv、months.csv | 淨報酬、年化、最大回撤、月均雙邊換手及逐月持股。complete 為否時期末仍持有。skipped 表示當期樣本不足，維持原部位。 |
| orders.csv、curves.parquet | 完整排名投組的成交金額、費用和各策略日終淨值。買入金額為正、賣出為負。 |
| stability.csv | 每個完整持有期配對比較，另列重疊 12 期視窗及去掉最有利兩期的敏感度。 |
| predictions.csv、latest.csv | 最後一年逐日回放與末日研究快照。rank_full 為個股 20 日排序分數，full 為當期方向機率。 |
| direction.csv | 全部、法人齊全、法人和融資券皆齊全的配對樣本。歷史驗證保留未縮減值，測試使用校準後值。 |
