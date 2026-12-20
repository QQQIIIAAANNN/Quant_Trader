# 事件資料與前瞻驗證

## A0 每日收集

在專案根目錄安裝專案依賴後，Windows 工作排程器獨立執行 `scripts/events.bat`，建議台北每日 06:30、18:00（含週末）。其他系統執行 `python -m quant_trader.data.events`。部分來源失敗仍保存成功的資料，批次回傳非零，查 `logs/events.log`。不呼叫交易排程。

| 來源 | HTTPS 主機 | 保留內容 |
|---|---|---|
| 公開資訊觀測站上市櫃重訊 | openapi.twse.com.tw、www.tpex.org.tw | 完整公告，從主旨辨識法說會公告，不涵蓋未發重訊的場次 |
| SEC 公司代號與 submissions | www.sec.gov、data.sec.gov | 近七天 8-K、8-K/A 申報原始摘要、item、文件連結，依 accession 去重。建議設定 SEC_USER_AGENT 含聯絡信箱 |
| Google 新聞 RSS | news.google.com | 近七天標題、媒體與連結，依網址去重，限個人非商業使用 |

使用 `python -m quant_trader.data.events --backfill` 依 config/events.yaml 從 2007 年開始遍歷 SEC 歷史分頁，最早日受公司上市與申報涵蓋期間限制。Google RSS 無歷史回補。上市櫃即時來源只保證當次快照。mops.twse.com.tw 歷史查詢實測回傳安全性拒絕頁，無法確認最早日。可加 `--mops 檔名.csv` 匯入公開資訊觀測站歷史資料，UTF-8，欄位為來源（上市重訊或上櫃重訊）、公司代號、發言日期（民國七碼）、發言時間（HHMMSS）、主旨、符合條款、說明。需檢查樣本是否涵蓋模型截止日前一個月。

`data/events/archive.sqlite` 的 raw 保留首次原文，links 記錄市場與代號，facts 存萃取時間及 JSON，calls 存模型、費用預留及錯誤。重訊以代號、發言時間與主旨識別。時間統一為台北時間，無時區輸入視為台北時間。`data.events.load(market,start,end)` 依首次觀測時間閉區間讀取，回傳 event_id、type、symbol、published_at、first_seen_at、source、fields。fields 是原文 JSON，僅併入截止時已完成的 facts（含 model、prompt_version）。相同文件可對應多個代號。

回補保留實際抓取時間，歷史研究以 published_at 對齊，前瞻只讀當時已取得的內容。

## A1 基本面

執行 `python -m quant_trader.data.fundamentals TW` 或 `US`，可在市場後列出代號。預設讀 universe_core.yaml，缺檔時讀 indexed.yaml。FinMind（api.finmindtrade.com）月營收自 2002、三表自 2000、PER／PBR／殖利率自 2005、除權息結果自 2003 請求。402 或 429 停止，保留已成功快取。SEC Companyfacts 按 accession 保存原申報與更正版本，submissions 有時間時用實際時間，僅有日期時取紐約日末。

`data.fundamentals.load(market,symbols,as_of)` 讀取 data/fundamentals/{市場}/{代號}，以台北時間戳閉區間篩選。每列含 symbol、kind、period、available_at、source_id 及來源數字。無時區視為台北時間，日期代表零時。月營收以所屬月份次月 10 日日末、估值與除權息結果以當日日末可用。2015 年前財報採 5/15、8/14、11/14、次年 3/31 日末。2015 起讀 data/fundamentals/{代碼}_{年度}_filings.html 電子書原始快取，缺件、時間衝突或更正即排除。FinMind 歷史修訂前原值無法保證可還原。

美股以同目錄 splits.csv（effective_at 為含時區生效時間、ratio 為新股數／舊股數）換算稀釋 EPS，使用與股價相同基準日。無拆股帳本時 split_verified 為假，禁止將未核對的 EPS 用於跨期比較。未引入額外資料源。

實測 2330、2382、3231、6669、3017 月營收皆回 402，財報前三檔有回應，後兩檔 402。電子書無本機快取，5 檔 × 10 日人工核對未通過。時間邊界測試不代替人工核對。
