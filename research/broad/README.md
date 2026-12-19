# 擴大股票池與族群研究

[研究方法與結果](../../docs/backtest_broad.md)｜[模型環境](../trend/README.md)｜[本機消息模型](../../docs/monitor.md)

從專案根目錄執行。使用既有的 Python 3.11 以上環境。基礎研究只需安裝專案，新聞判讀、事件日曆和模型微調才需額外套件。

## 載入固定名單

```bash
python -m pip install -e ".[dev]"
python -m research.broad.snapshot
python -m research.broad.rotation
python -m research.broad.compare
python -m quant_trader.cli --profile broad backtest --period oos
python -m research.broad.report
```

開啟 `reports/broad/research.html`。有擴大池行情和輪動結果就能產生，其他項目依現有報表載入。要看交易明細與淨值，另開 `reports/broad/broad_oos.html`。既有兩組樣本外 compare 齊備後，執行 `python -m quant_trader.cli dashboard` 也會把研究頁嵌入單檔儀表板，優先採用 research_latest.html。

- `config/universe_broad.yaml` 已含 4,244 檔。重現本次結果不必重新抓名單。若要換成新一期成分，執行 `python -m research.broad.universe` 會覆寫該設定，再重跑上述步驟。資料源不齊、來源日期差距超過 7 日、兩地任一市場不足設定比例時停止。更換成分前保留舊版，避免把今日成分當作過去持股。
- `config/broad.yaml` 固定第三方版本與 SHA-256。首次下載壓縮資料約 550 MB，另需整理後的行情、總經和報表空間。請使用 64 位元 Python。兩個市場使用獨立股票池與本地交易日。台灣採原始成交值，美股採成交額近似值。
- `coverage.csv` 列出各市場母體、選入、有報價、最近同價基準至少 200 日且期末有報價的檔數。`discontinuities.csv` 供檢查價格斷點。`TW_rotation.csv`、`US_rotation.csv` 有每日排名、名次變化及事後標籤。預測時不可讀取 `return_*` 或 `count_*`。統計及錯開起算日結果見 `rotation.csv`。相同成本下的股票池對照在 `pool_comparison.csv`。
- broad 的 `--period all` 只跑可比較期間，`is` 缺行情會明確報錯。擴大池不執行原本的 news 或 paper。原本的兩個 profile 與排程不變。

## 更新行情、觀察與到期核對

```bash
python -m research.broad.snapshot --latest
python -m research.broad.rotation --latest
python -m quant_trader.cli --profile broad scan --latest
python -m research.broad.report --latest
```

最新批次與固定回測分開，沿用同一份股票名單。新行情寫入 `data/broad/latest`，保留來源版本與雜湊。盤後掃描會核對兩地指數截止日，列出採用的實際快照日期。行情落後、休市或兩地交易日不同時，以各市場資料為準。總經為 FRED DGS2，連線失敗時改用美國財政部每日 2 年期殖利率。掃描輸出在 `reports/broad/latest`，沒有候選時可能是風險狀態限制。未加 `--latest` 的掃描只用固定快照。

安裝 `python -m pip install -e ".[forecast,news]"` 並依上方連結下載 Qwen。累積事件後再以最新行情核對，保留 `data/monitor/events.json` 以免遺失首次判讀時間。新聞擷取無法重建歷史首見時間。

```bash
python -m quant_trader.cli monitor --news-only --days 365 --model-dir ../news_weights
python -m research.broad.events --panel-dir data/broad/latest
python -m research.broad.report --latest
```

`reports/broad/event_details.csv` 逐筆保留發布、首見、判讀與到期狀態，`events.csv` 只統計已結算資料。未指定 `--panel-dir` 時用固定來源包所含的行情，該包可晚於交易回測截止日。最新報表的每日排名與覆蓋率採最新行情，歷史比較仍用固定日期。

## 原 18 檔的微調與財報實驗

先依 [趨勢實驗](../trend/README.md) 準備股票、籌碼和 Kronos-base，並完成固定批次行情下載。所有訓練與申報資料均留在本機。

```bash
python -m research.trend.fundamentals
python -m research.trend.filings
python -m research.trend.fusion
python -m research.trend.multitask
python -m research.trend.predict_joint --as-of 2026-11-30
python -m research.broad.report --latest
python -m pytest -q tests research
```

只建固定報表時，最後的 report 去掉 `--latest`。財報取自 FinMind、SEC Companyfacts 與公開資訊觀測站財報電子書上傳日。台股按公司、年度逐筆節流查詢，失敗可續跑。先確認缺申報清單，資料不齊會減少樣本。個股及各條件結果在 `reports/trend/fusion`。微調輸出在 `reports/trend/multitask`，包含各組模型頭、訓練期統計、校準參數、逐筆預測及指標。重播只讀訊號日以前的固定快照，預設載入 patterns_chips.pt，可用 `--checkpoint` 指向 patterns.pt。重播須保留相同 Kronos-base 與 tokenizer 版本。

額外連線主機包括 openapi.twse.com.tw、www.tpex.org.tw、www.nasdaqtrader.com、www.ishares.com、github.com、api.github.com、Hugging Face 與下載 CDN、doc.twse.com.tw、data.sec.gov、fred.stlouisfed.org 及 home.treasury.gov。
