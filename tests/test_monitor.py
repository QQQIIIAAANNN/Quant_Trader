"""公開資訊的時間界線、主題與盤後排行。"""
from datetime import datetime, timedelta
import json

import pytest

from quant_trader.config import CONFIG_DIR, load_yaml
from quant_trader.monitor import TAIPEI
from quant_trader.monitor import run as monitor
from quant_trader.monitor.events import api_items, candidates, classify, decision, merge, rss_items
from quant_trader.monitor.turnover import rank

NOW = datetime(2026, 12, 19, 15, tzinfo=TAIPEI)
CFG = load_yaml(CONFIG_DIR / "monitor.yaml")


def quotes():
    data = {"上市公司": [], "上櫃公司": [], "上市行情": [], "上櫃行情": []}
    for i in range(4):
        code = str(2000 + i)
        data["上市公司"].append({"公司代號": code, "產業別": "24", "出表日期": "1151218"})
        data["上市行情"].append(dict(Date="1151218", Code=code, Name=code, HighestPrice="11",
                                  LowestPrice="9", ClosingPrice="10", Change="1", TradeValue="1000"))
    data["上市行情"].append(dict(data["上市行情"][0], Code="0050", TradeValue="99999"))
    data["上櫃公司"].append(dict(Date="1151218", SecuritiesCompanyCode="3000", SecuritiesIndustryCode="28"))
    data["上櫃行情"].append(dict(Date="1151218", SecuritiesCompanyCode="3000", CompanyName="測試",
                              High="11", Low="9", Close="10", Change="-1 ", TransactionAmount="1500"))
    return data


def test_rank_includes_both_boards_excludes_funds_and_accounts_for_sign():
    s, groups = rank(quotes(), 3)
    assert s.Code.tolist() == ["3000", "2000", "2001", "2002", "2003"]
    assert s.ret.iloc[0] == pytest.approx(-1/11)
    assert groups.iloc[0].top_share == pytest.approx(2000/3500)
    assert groups.iloc[0].share == pytest.approx(4000/5500)
    assert groups.strong.tolist() == [True, False]


@pytest.mark.parametrize("mode", ["dominant", "weak", "locked", "missing"])
def test_active_sector_requires_breadth_and_multiple_liquid_risers(mode):
    data = quotes()
    for i, row in enumerate(data["上市行情"][:4]):
        if mode == "dominant" and not i:
            row["TradeValue"] = "9000"
        if mode == "weak" and i > 1:
            row["Change"] = "-1"
        if mode == "locked":
            row["HighestPrice"] = row["LowestPrice"] = "10"
        if mode == "missing" and i == 0:
            row["Change"] = "---"
    assert not rank(data)[1].strong.any()


def test_reject_mixed_snapshots():
    data = quotes()
    data["上櫃行情"][0]["Date"] = data["上櫃公司"][0]["Date"] = "1151217"
    with pytest.raises(ValueError, match="日期"):
        rank(data)


@pytest.mark.parametrize(("title", "topic"), [
    ("傳國安基金進場護盤", "台灣政策"), ("川普簽署晶片出口管制行政命令", "美國政策"),
    ("SpaceX 發射事故", "SpaceX"), ("聯準會宣布降息", "聯準會"), ("輝達公布財報", "NVIDIA"),
])
def test_classify(title, topic):
    assert topic in classify("中央社", title, CFG)


def test_filter_and_extract_only_quoted_decisions():
    assert not classify("中央社", "輝達概念股調升目標價", CFG)
    assert not classify("上市重訊", "董事會決議捐贈", CFG)
    assert not classify("中央銀行", "央行理監事會議預定日期", CFG)
    assert not decision("Fed", "Federal Reserve issues FOMC statement")
    assert "maintain" in decision("Fed", "The Committee decided to maintain the target range "
                                  "for the federal funds rate at 3 to 3-1/4 percent.")
    assert "不變" in decision("中央銀行", "<p>本行理事會一致決議維持政策利率不變</p>")


def test_timestamps_duplicates_and_rumors():
    xml = """<rss><channel><item><pubDate>Fri, 18 Dec 2026 22:00:00 GMT</pubDate>
       <title>傳國安基金進場護盤</title><link>https://example.org/test</link></item></channel></rss>"""
    records = list(rss_items(xml))
    for when, link in [(NOW + timedelta(seconds=1), "https://example.org"), (NOW, "javascript:alert(1)")]:
        records.append((when, "輝達公布財報", link, ""))
    items = list(candidates("中央社", records, CFG, NOW - timedelta(days=1), NOW))
    assert len(items) == 1 and items[0]["status"] == "待核實"
    assert items[0]["published"] == "2026-12-19T06:00:00+08:00"
    again = dict(items[0], seen=(NOW + timedelta(hours=1)).isoformat())
    assert merge(items, [again]) == items


def test_otc_uses_publication_not_effective_time():
    row = {"發言日期": "1151218", "發言時間": "75742", "事實發生日": "1151201", "主旨": "公布財報",
           "CompanyName": "測試", "SecuritiesCompanyCode": "3105"}
    record, = api_items("上櫃重訊", [row], {"3105"})
    assert record[0].isoformat() == "2026-12-18T07:57:42+08:00"


def test_offline_news_refresh_retains_market_and_escapes_html(tmp_path, monkeypatch):
    event = dict(source="中央社", title="</script>輝達公布財報", url="https://example.org", evidence="",
                 published=datetime.now(TAIPEI).isoformat(), status="報導", topics=["NVIDIA"], seen=NOW.isoformat())
    monkeypatch.setattr(monitor, "collect", lambda *a: ([event], {}, {"中央社": "1 則入選"}))
    path = tmp_path / "market.json"
    path.write_text(json.dumps({"day": "2026-12-18"}))
    monitor.run(tmp_path, tmp_path, news_only=True)
    html = (tmp_path / "monitor.html").read_text(encoding="utf-8")
    assert "2026-12-18" in html and "</script>輝達" not in html
    assert len(json.loads((tmp_path / "events.json").read_text(encoding="utf-8"))) == 1


def test_critical_policy_survives_low_llm_priority_but_rumor_does_not():
    from quant_trader.monitor.events import priority

    row = dict(source="中央社", title="美國擴大出口管制", status="報導", review="次要")
    assert priority(row, CFG) == "關鍵事件"
    assert priority(dict(row, status="待核實"), CFG) == "待核實"


def test_denial_is_visible_even_when_original_claim_is_speculative():
    from quant_trader.monitor.events import priority, status_for

    title = "傳SpaceX與博通研發晶片，執行長否認"
    status = status_for("中央社科技", title, CFG)
    assert status == "澄清報導"
    assert priority(dict(status=status, review="次要"), CFG) == "關鍵事件"
    assert status_for("中央社科技", "SpaceX擬委託台積電代工", CFG) == "待核實"


def test_unavailable_market_is_visible_and_never_falls_back_to_old_day(tmp_path, monkeypatch):
    (tmp_path / "market.json").write_text('{"day":"2020-01-01"}')
    monkeypatch.setattr(monitor, "collect", lambda *a: ([], {}, {"中央社": "0 則入選"}))
    with pytest.raises(SystemExit):
        monitor.run(tmp_path, tmp_path)
    html = (tmp_path / "monitor.html").read_text(encoding="utf-8")
    assert "2020-01-01" not in html and "失敗" in html


def test_no_model_needed_when_every_headline_already_reviewed():
    from quant_trader.monitor.language import screen

    screen([dict(source="中央社", review="次要", status="報導"),
            dict(source="Fed", status="公告")], "/missing")


def test_partial_source_outage_does_not_drop_other_feeds(monkeypatch):
    from requests import HTTPError

    def mock_fetch(url):
        if url != monitor.RSS["中央社"]:
            raise HTTPError()
        return b"<rss><channel><item><title>Test</title></item></channel></rss>"

    monkeypatch.setattr(monitor, "fetch", mock_fetch)
    _, quotes, status = monitor.collect(1, True, CFG, set())
    assert not quotes and status["Fed"].startswith("失敗")
    assert status["中央社"] == "0 則入選"
