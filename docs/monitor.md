# 政策、公司事件與台股成交觀察

這個觀察器只寫本機研究資料，與個股池、買賣條件、模擬帳戶分離。價格趨勢實驗只用 Kronos-base。既有的 `news` 指令仍然用 Google 新聞逐檔搜尋，選用 Claude 評分，預設停用評分。以下的 `monitor` 不需要該憑證。

## 使用方式

在專案根目錄、已安裝專案的虛擬環境執行。

```bash
python -m quant_trader.cli monitor
python -m quant_trader.cli monitor --news-only --days 3
```

開啟 `reports/monitor.html`，可以切換產業、個股、主題及事件類型。先產生觀察報表再執行 `dashboard`，量化儀表板會將觀察頁內嵌至「市場觀察」。兩份 HTML 可離線查看，更新需重跑。新聞來源的超連結需要網路。

完整更新讀取最近一個共同交易日的日報。Windows 的 `scripts/daily.bat` 會在兩個模擬帳戶執行完畢後更新一次。盤中可另排 `scripts/monitor_news.bat`，例如每 15 分鐘執行一次，避開每日批次並禁止重疊。它只更新事件，保留上次完整收盤行情與擷取時間。未安裝任何常駐程式。RSS 和公告可能延遲或只提供最近一批，無法保證即時或回補完整歷史。預設 14 日是顯示與擷取上限。

## 選用本機語言模型

標題經規則篩選後，可用 Qwen2.5-1.5B-Instruct 將部分公司及媒體標題分為優先與次要。權重約 3 GB，CPU 執行另需記憶體。先安裝符合平台的 PyTorch，再於虛擬環境執行以下指令。

```bash
python -m pip install -e ".[news]"
python -c "from huggingface_hub import snapshot_download as download; from quant_trader.monitor.language import MODEL, REVISION; download(MODEL, revision=REVISION, local_dir='../news_weights', allow_patterns=['*.safetensors','*.json','*.txt'])"
python -m quant_trader.cli monitor --model-dir ../news_weights
```

排程可設定環境變數 `NEWS_MODEL_DIR` 為權重絕對路徑。未提供時用規則並保留既有判讀。模型無法載入時報表列出異常。推論只比較下一個 token A 與 B 的分數，不輸出漲跌預測、真假判定或信心機率。相同標題、發布日及來源類型合併，保留第一次判讀。不同標題報導相同事件仍可能重複，不能把則數當成獨立事件數。

## 事件的可用時間

- `config/monitor.yaml` 設定主題、事件、雜訊、傳聞和優先保留詞，另從個股設定讀取台股公司。可觀察的公司多於可交易公司。
- 央行、政府、公司發布與申報標示「公告」，媒體標示「報導」，命中傳聞字詞另列「待核實」。媒體標題有否認、澄清等字眼時，優先顯示為「澄清報導」，避免只看見原始說法。標題無法識別全部傳言。央行決議只擷取可核對的原文片段，沒有原文時不推測升降方向。
- 「重點」排除待核實。出口管制、財報、資本支出等關鍵事件即使模型判為次要仍會保留。試跑時模型曾低估出口管制及資本支出的重要性。可切換「全部」檢查漏判。
- `data/monitor/events.json` 記錄台北時間。研究時標題最早可用時間為 `seen`，使用補抓原文或模型結果時還要分別等到 `evidence_seen` 或 `reviewed`。首次抓到較早發布的事件不可用 `published` 回填訊號。首次執行不適合估計發布到收集的正常延遲。
- 來源包括 Fed 貨幣政策、白宮行政措施、台灣央行、國庫署、上市櫃重訊、NVIDIA 與 AMD 新聞稿、SpaceX 的 SEC 重大與定期申報、中央社財經／國際／科技。臺灣重訊連結指向滾動清單。這些來源無法涵蓋所有政策談話、社群貼文與突發事件。

## 產業成交集中度

合併證交所與櫃買中心的日行情及公司基本資料，依公司代號配對、排除存託憑證和無成交個股，使用交易所產業分類。日期不一致、缺一市場或公司行情配對率低於 95% 時不發布混合排行。台北時間 14 時前不接受當日資料。每次更新寫入 `data/monitor/<交易日>/stocks.csv` 和 `sectors.csv`，最近成功結果留在 `market.json`。同日重跑會更新當日檔案。

- 榜內占比為該產業入榜個股成交額除以全體前 50 檔成交額。全市場占比則使用該產業全部合格股票與兩市合格股票的成交額。
- 以交易所漲跌額除以收盤價扣除漲跌額後的參考價。無法解析漲跌額者保留成交值，但不計入漲跌統計。
- 暫定廣度條件為產業漲跌有效比例至少 90%、過半上漲、漲跌中位數為正、最大個股占族群成交額低於 50%，同時前 50 名至少兩檔上漲且日高大於日低。一價成交仍列在成交排行。門檻是觀察假設，尚未驗證能預測下一日報酬。
- 高成交值反映交易集中，無法推論淨買超或趨勢持續。後續可用每日留存資料檢查成交占比相對自身歷史的變化、法人淨買超與隔日後報酬。盤後統計不可用於當日收盤前的決策。

## 連線網域

`openapi.twse.com.tw`、`www.tpex.org.tw`、`www.federalreserve.gov`、`www.whitehouse.gov`、`www.cbc.gov.tw`、`www.nta.gov.tw`、`nvidianews.nvidia.com`、`ir.amd.com`、`data.sec.gov`、`feeds.feedburner.com` 及其 RSS 重新導向主機。選用模型下載另需 Hugging Face 與其 CDN。
