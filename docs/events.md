# 事件資料與前瞻驗證

## A0 每日收集

在專案根目錄安裝專案依賴後，Windows 工作排程器獨立執行 `scripts/events.bat`，建議台北每日 06:30、18:00（含週末）。其他系統執行 `python -m quant_trader.data.events`。部分來源失敗仍保存成功的資料，批次回傳非零，查 `logs/events.log`。不呼叫交易排程。

| 來源 | HTTPS 主機 | 保留內容 |
|---|---|---|
| 公開資訊觀測站上市櫃重訊 | openapi.twse.com.tw、www.tpex.org.tw | 完整公告，從主旨辨識法說會公告，不涵蓋未發重訊的場次 |
| SEC 公司代號與 submissions | www.sec.gov、data.sec.gov | 近七天 8-K、8-K/A 申報原始摘要、item、文件連結，依 accession 去重。建議設定 SEC_USER_AGENT 含聯絡信箱 |
| Google 新聞 RSS | news.google.com | 近七天標題、媒體與連結，依網址去重，限個人非商業使用 |

使用 `python -m quant_trader.data.events --backfill` 依 config/events.yaml 從 2007 年開始遍歷 SEC 歷史分頁，最早日受公司上市與申報涵蓋期間限制。Google RSS 無歷史回補。上市櫃即時來源只保證當次快照。mops.twse.com.tw 歷史查詢實測回傳安全性拒絕頁，無法確認最早日。可加 `--mops 檔名.csv` 匯入公開資訊觀測站歷史資料，UTF-8，欄位為來源（上市重訊或上櫃重訊）、公司代號、發言日期（民國七碼）、發言時間（HHMMSS）、主旨、符合條款、說明。需檢查樣本是否涵蓋模型截止日前一個月。

`data/events/archive.sqlite` 的 raw 保留首次原文，links 記錄市場與代號，facts 存萃取時間及 JSON，inference 存模型、版本、輸出及錯誤。重訊以代號、發言時間與主旨識別。時間統一為台北時間，無時區輸入視為台北時間。`data.events.load(market,start,end)` 依首次觀測時間閉區間讀取，回傳 event_id、type、symbol、published_at、first_seen_at、source、fields。fields 是原文 JSON，僅併入截止時已完成的 facts（含 model、prompt_version）。相同文件可對應多個代號。

回補保留實際抓取時間，歷史研究以 published_at 對齊，前瞻只讀當時已取得的內容。

## A1 基本面

執行 `python -m quant_trader.data.fundamentals TW` 或 `US`，可在市場後列出代號。預設讀 universe_core.yaml，缺檔時讀 indexed.yaml。FinMind（api.finmindtrade.com）月營收自 2002、三表自 2000、PER／PBR／殖利率自 2005、除權息結果自 2003 請求。402 或 429 停止，保留已成功快取。SEC Companyfacts 按 accession 保存原申報與更正版本，submissions 有時間時用實際時間，僅有日期時取紐約日末。

`data.fundamentals.load(market,symbols,as_of)` 讀取 data/fundamentals/{市場}/{代號}，以台北時間戳閉區間篩選。每列含 symbol、kind、period、available_at、source_id 及來源數字。無時區視為台北時間，日期代表零時。月營收以所屬月份次月 10 日日末、估值與除權息結果以當日日末可用。2015 年前財報採 5/15、8/14、11/14、次年 3/31 日末。2015 起讀 data/fundamentals/{代碼}_{年度}_filings.html 電子書原始快取，缺件、時間衝突或更正即排除。FinMind 歷史修訂前原值無法保證可還原。

美股以同目錄 splits.csv（effective_at 為含時區生效時間、ratio 為新股數／舊股數）換算稀釋 EPS，使用與股價相同基準日。無拆股帳本時 split_verified 為假，禁止將未核對的 EPS 用於跨期比較。未引入額外資料源。

實測 2330、2382、3231、6669、3017 月營收皆回 402，財報前三檔有回應，後兩檔 402。電子書無本機快取，5 檔 × 10 日人工核對未通過。時間邊界測試不代替人工核對。

## A2 結構化事件

`python -m research.events.study` 使用核心池行情快取，缺任一檔即停止該市場選拔。以目前成分回溯，有存活者偏差。2026-12-20 實測台股 0/200、美股 0/101 有快取，無法獨立重跑。下列績效取自 [B5 選拔紀錄](strategy_selection.md) 的 ff41496 版本。缺樣本不代表報酬為零。

| 規則 | 預先定義與交易日 | 樣本內事件／非重疊 | 樣本外扣費報酬／Sharpe | 結論 |
|---|---|---|---|---|
| E1 加速 | 年增高於前三月平均，5/20/60 | — | — | 待驗 |
| E1 新高 | 超過至少 12 個月的全部已知歷史，5/20/60 | — | — | 待驗 |
| E1 轉正 | 前月非正、本月正，5/20/60，入選 5 日 | 未列 | 年化 2.54%／0.6294 | v1 入選，僅 52/200 檔 |
| E2 | 同季 EPS 差除以前八季差值標準差，至少四筆，SUE ≥ 1，20/40/60，選 40 日 | 未列 | 台股 0 筆，美股缺拆股表 | 未通過 |
| E3 除息前 | 需獨立事前公告時間 announced_at，前 5/10/20 日開盤進、前一日收盤出 | — | — | 結果表不足，禁用 |
| E3 填息 | 未還原 raw_close 於 20 日內首次回到前收，5/20/60 | — | — | 待驗 |

事件研究採次交易日開盤到第 N 日收盤，按 settings.yaml 單市場初始本金估算股數與雙邊費稅、滑價，減同區間可交易股票等權扣費報酬。除息前離場未領息，股利稅與補充保費為零。領息成本函式依傳入稅率及單次 2 萬元起 2.11% 計算。引擎到期在次日開盤賣出，E3 前置策略無法等同除息前收盤離場，排除資金曲線與發布。

reports/events 下的 study 表依市場、規則、期間、年度與 7–8 月／其他月份分組，同檔逐筆排除重疊另計筆數。跨樣本區間剔除。只以 2007–2016 正平均超額最高者選擇，2017 至 2025-12-18 檢查。run_sleeve 分期計算資金曲線，僅樣本外 Sharpe 達樣本內七成且年化正報酬才輸出。保留期只檢查。

## A3 本機萃取與複核

把 `config/llm.local.example.yaml` 複製成 `config/llm.local.yaml`（不入版控），填 base_url（含 /v1）、api_key（伺服器要求時）、model、version（版本或雜湊）、quantization、cutoff（日期，不明時採公開日），再執行 `python -m quant_trader.llm.check` 確認連線、可用模型與 JSON 回覆。伺服器停用連網與工具。程式只連回環位址或 llm.local.yaml 指定的主機，禁止重新導向，不帶工具，temperature 固定為零。設定留白或離線時略過，格式錯誤只重試一次。SQLite inference 以任務、識別碼、模型與提示版本去重，保留失敗狀態。原始模型檔不入庫。

收集後執行 `python -m quant_trader.llm.extract`，數字須逐字出現在原文。以 `llm.review.daily(market,as_of,candidates,holdings)` 傳入當日候選與持股 DataFrame。提供 thesis、invalidation、horizon_days 及已知的 invalidation_status，搭配近 72 小時發布且已取得的事件與最新各類基本面。輸出 data/review/{市場}_{日期}.parquet 與 reports/events/{市場}_{日期}.md。未接入下單。

intact、uncertain 對應 keep，adverse 對應 reduce，invalidated 對應 veto。缺漏、拒答、逾時、矛盾與截止日以前皆為 unavailable／keep，排除績效比較。只用截止日之後的樣本，按模型版本與提示分開，以相同進出時點比較 veto、reduce 與 keep 的後續扣費報酬。未成交的否決案保留假設入場價格以免選擇偏差。

## A4 每月底樣本外評估

每月底收盤後在專案根目錄執行 `python -m research.events.forward`，重算 reports/events/forward.csv。E4 將符合條款與 8-K item 去重後，按發布時間做 5/20/60 交易日確定性研究，沿用 A2 的分期與資格判斷。無行情時只報事件數。

模型結果僅限所屬市場日期晚於 cutoff。歷史萃取以發布日回播，前瞻採發布、首次取得、完成推論三者最晚者，超過 72 小時不列為前瞻。複核按完成時間。取訊號日後第一個交易日開盤至第 20 日收盤扣費報酬，按出場月歸檔，排除尚未結束的當地交易日。依市場、回播或前瞻、任務、事件類型或策略、方向或判斷、模型、版本、量化、提示版本及截止日分組。count 計代號觀測，distinct_events 累計去重，同一文件涉及多檔只計一次。至少 20 個獨立事件且首尾相隔 6 個月才標示 sample_ready，永不自動放寬權限。空表代表尚無可評估樣本。

歷史複核傳入同一日當時已知的候選、持股與 `replay=True`，僅按發布時間讀取近 72 小時公告原文，不回填 RSS，不寫每日複核檔或持股備忘。推論另留稽核紀錄，在月報中與即時複核隔離。

### 與共用回測的交接

通過資格後用共用 publish 寫出每交易日檔案（含空表）。E1 後續年增為負、E2 後續 SUE 不大於零時傳 exit，同日失效優先。研究表保留固定持有期，資金曲線才套用提前失效。保留期訊號一併讀入，選參仍只使用樣本內。

同一網址對應多檔時，linked_at 個別保存代號首次關聯的時間，查詢不得提前顯示後來關聯的股票。舊資料未記錄關聯時間者沿用文件首次取得時間。具明確發布時間的財報更正版本分列，只有日期時保守採當地日末。

部分實測：FinMind 2330、2382、3231 各取 2012 Q3 至 2014 Q4，共 30 筆財報。逐一比對 11/14、次年 3/31、5/15、8/14 的規格日期，並查核日末前一秒不可見、日末可見，30 筆均符合。此項只驗證法定日分支。2015 年起實際申報日及月營收仍待核對。

### 獨立執行

`scripts/events.bat` 收集後會在台北月底及次月 1 日執行 `python -m research.events.forward --month-end`。此模式只讀本機資料更新影子月報，不執行策略選拔或寫候選。工作排程器仍需在存放資料的電腦啟用。

收盤後候選與當日持股就緒時，另執行 `python -m quant_trader.llm.review US --snapshot 帳戶快照.json`（台股用 TW）。只讀取指定市場當日的六類候選及 JSON 的 positions，未指定快照只複核候選，快照末日不符即停止。加 `--replay-at 2025-12-01T17:00:00-05:00` 做歷史複核，不覆寫即時檔案。

## 2026-12-20 驗收紀錄

- 核心池 101 檔美股均有 SEC 文件。依 accession 去重後，8-K 28,256 份、8-K/A 525 份，最早為台北 2007-01-04 03:15:04。全部有非空 item。展開代碼與代號後共 54,381 筆，含同文件多代碼或多股別，不代表獨立樣本數。
- 101 檔 Companyfacts 合計 6,428 筆申報版本，最早可用日 2009-05-08。抽查 2007 至 2026 的十個截止點，沒有讀到較晚版本。XOM 僅兩筆，不能據此推定全期涵蓋。尚無核對過的拆股帳本。
- 台股重訊快照共 8 筆（含 1 筆法說），最早為 2026-12-19，核心池對應 1 筆條款事件。歷史查詢受阻。Google RSS 最早為 2026-12-13，不回填到舊訊號。
- 本工作區缺 301 檔行情快照，無法重現 B5 對 E1 的驗收。forward.csv 無已實現分組，不推論複核效果。B5 在另一工作區啟用台股 E1，未採用 LLM。
- `python -m pytest -q tests research` 在 4d8a0c6 通過 208 項，另有一項 anyio 引用 pytest 舊型別的警告。已用固定測例實際串接候選發布、讀取、run_sleeve 失效出場與 read_reviews，未連接使用者的本機模型。


## B5 交接與負面結果

B5 使用同一候選介面，台股 E1 樣本內資金曲線年化 −1.43%、Sharpe −0.4033，樣本外年化 2.54%、Sharpe 0.6294、最大回撤 −9.38%。原門檻允許負樣本內 Sharpe。固定 5 日的樣本外事件平均扣費 −0.19%，相對市場 +0.08 個百分點，與引擎次日開盤出場的資金曲線口徑不同。E2 樣本內年化 −0.57%、Sharpe −0.1549，樣本外無交易。逐年資金報酬見 [B5](strategy_selection.md)，未取得原始事件數、非重疊筆數及逐年事件表，無法獨立驗收。

v1 原候選止於 2026-11-30。台北收盤後至下一交易日開盤前，於既有模擬盤排程前獨立執行 `python -m research.events.daily`。建議 06:30，法定日採 23:59:59，當日傍晚還看不到。若需向 FinMind 更新月營收，另加 `--refresh`。只用 v1 已選定的年增轉正 5 日，年增為負送失效，不重選參。無月營收即保留既有檔並回傳非零。此命令不讀寫帳戶，不啟動模擬盤。

最終整合測試含 B5 與盤前 E1 共 214 項通過，1 項 anyio 棄用警告。台股實跑因本機無月營收未發布。首批 RSS 5 檔查詢失敗，原來源重試後核心池 301 檔皆有新聞關聯，共 14,811 個不同網址。
