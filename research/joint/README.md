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

## 收盤技術預測（獨立驗收）

保留月調倉版，另將單一共用模型以收盤標籤重新訓練。新輸出只包含指標、分數和方向機率，無選股門檻、下單或持倉控制。模型與產物位於 `reports/joint_technical/technical/`。解壓這輪輸出後，可直接開啟該目錄的 `index.html`。

```powershell
python -m research.joint.live --market TW --technical-only
python -m research.joint.live --market US --technical-only
```

日期可加 `--as-of 2026-12-18`。推論需原始 Kronos 與行情環境，讀取新目錄的 joint.pt 和 lock.json。score 是 20 日相對強弱分數，percentile 是同日同市場的分數百分位，兩者均不可解讀為上漲機率。stock_up 與 index_up 後方數字代表交易日數。prior_only 是完全退回歷史上漲率的期限。flows 僅標示當日可用資料，實際保留量見 weights.csv。輸出無 selected 欄位。

### 重現本輪實驗

先完成上方 indexed 編碼、籌碼快取與原版 train、test，保留其 validation.parquet 和 test.parquet 供同日原版比較。使用相同快照與環境，設 OMP_NUM_THREADS=1。

```powershell
python -m research.joint.technical train
python -m research.joint.technical test
python -m research.joint.accuracy
```

- train 只用保留期之前的資料。每段先用更早已到期的預測擬合權重，再把該段預測記錄加入下一段訓練。沒有歷史的第一段只保留基礎分數，方向退回各類樣本的歷史比例。日期與樣本數見 weights.csv。
- 附加指標分成十組。每組對排名 logit 的貢獻等於全欄位與遮掉該組後的 logit 差。使用 sigmoid 中點的線性近似，把每日各股貢獻與目標百分位減去同日均值，按折、市場、日期依序等權。以有界嶺迴歸最小化排名百分位平方誤差，懲罰項按組內變異縮放，保留比例限於 0 到 1。保留量直接乘入同一輸出層的排名列，無額外推論模型。絕對漲跌使用原方向頭，按期限獨立校準。
- test 用鎖定檔重播最近一年。unscaled.npy 只保存未調權排名列供對照，正式推論不讀。兩段檔案的 rank_full 同為收盤標籤未調權分數，rank_base 為同一權重關閉額外特徵的分數，strength 為調權後分數，probability 為校準方向。未到期列不納入評分。
- accuracy 核對同日同檔標籤，輸出每日排名相關 daily.csv、分段 accuracy.csv、方向 direction.csv 及離線報告。weak、firm 按預測日已知的大盤過去 20 日漲跌分組，down 按未來 20 日實際下跌事後診斷。同期日資料高度重疊，配對差區間僅描述本次樣本，不涵蓋選股及反覆實驗的偏差。
