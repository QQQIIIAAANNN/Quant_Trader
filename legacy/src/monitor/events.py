"""只保存符合主題的標題、出處和可核對的決議原文片段。"""
import html
import re
import unicodedata
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

from . import TAIPEI, roc_date

RSS = {
    "Fed": "https://www.federalreserve.gov/feeds/press_monetary.xml",
    "白宮": "https://www.whitehouse.gov/presidential-actions/feed/",
    "中央銀行": "https://www.cbc.gov.tw/tw/rss-302-1.xml",
    "國庫署": "https://www.nta.gov.tw/Rss/238",
    "NVIDIA": "https://nvidianews.nvidia.com/releases.xml",
    "AMD": "https://ir.amd.com/news-events/press-releases/rss",
    "中央社": "https://feeds.feedburner.com/rsscna/finance",
    "中央社科技": "https://feeds.feedburner.com/rsscna/technology",
    "中央社國際": "https://feeds.feedburner.com/rsscna/intworld",
}
API = {
    "上市重訊": "https://openapi.twse.com.tw/v1/opendata/t187ap04_L",
    "上櫃重訊": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap04_O",
    "SEC": "https://data.sec.gov/submissions/CIK0001181412.json",
}
MEDIA = {"中央社", "中央社科技", "中央社國際"}


def plain(text):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", text)).split())


def decision(source, body):
    patterns = {
        "Fed": r"(?:Committee decided to|Committee voted to) (?:raise|lower|maintain|keep) the target range for the federal funds rate [^,;]{1,105}?percent\b",
        "中央銀行": r"本行理事(?:會)?(?:一致|多數)?(?:同意|決議)(?:調升|調降|維持)(?:本行)?政策利率(?:不變|[\d.]+個百分點)",
    }
    if source in patterns:
        found = re.search(patterns[source], plain(body), re.I)
        if found:
            return found[0]
    return ""


def classify(source, title, cfg):
    def matches(key):
        return re.search(cfg[key], title, re.I)

    if matches("noise"):
        return []
    if source == "Fed":
        return ["聯準會"] if re.search("FOMC statement|economic projections|minutes of the Federal Open Market", title, re.I) else []
    if source == "白宮":
        return ["美國政策"] if matches("policy") else []
    if source == "中央銀行":
        return ["台灣政策"] if re.search("理監事聯席會議決議|重貼現率|信用管制|調整.*利率", title) else []
    if source == "國庫署":
        return ["台灣政策"] if re.search("安定基金|國安基金|護盤", title) else []
    if source == "SEC":
        return ["SpaceX"]
    if source in ("上市重訊", "上櫃重訊", "AMD", "NVIDIA"):
        return [source if source == "NVIDIA" else "AI 供應鏈"] if matches("business") or re.search("出口管制|禁令|制裁", title) else []
    if not (matches("policy") or matches("business")):
        return []
    return [key for key, pattern in cfg["topics"].items() if re.search(pattern, title, re.I)]


def rss_items(content):
    nodes = ET.fromstring(content).findall(".//item")
    if not nodes:
        raise ValueError("來源沒有 RSS 項目")
    for node in nodes:
        try:
            published = parsedate_to_datetime(node.findtext("pubDate") or "")
        except (TypeError, ValueError):
            continue
        if published.tzinfo is not None:
            yield (published, plain(node.findtext("title") or ""), (node.findtext("link") or "").strip(),
                   node.findtext("description") or "")


def api_items(source, data, watch):
    if source == "SEC":
        recent = data["filings"]["recent"]
        for i, form in enumerate(recent["form"]):
            if form in {"8-K", "10-Q", "10-K", "8-K/A", "10-Q/A", "10-K/A"}:
                number = recent["accessionNumber"][i].replace("-", "")
                link = f'https://www.sec.gov/Archives/edgar/data/1181412/{number}/{recent["primaryDocument"][i]}'
                title = f'SpaceX (SPCX) · {form} {recent["items"][i]} · {recent["filingDate"][i]}'
                yield datetime.fromisoformat(recent["acceptanceDateTime"][i]), title, link, ""
        return
    for item in data:
        code = item.get("公司代號") or item["SecuritiesCompanyCode"]
        if code not in watch:
            continue
        day = roc_date(item["發言日期"])
        stamp = datetime.strptime(str(item["發言時間"]).zfill(6), "%H%M%S").time()
        subject = item.get("主旨 ") or item["主旨"]
        title = f'{code} {item.get("公司名稱") or item["CompanyName"]} · {plain(subject)}'
        yield datetime.combine(day, stamp, TAIPEI), title, API[source], ""


def status_for(source, title, cfg):
    if source not in MEDIA:
        return "公告"
    if re.search(cfg["correction"], title, re.I):
        return "澄清報導"
    if re.search(cfg["uncertain"], title, re.I):
        return "待核實"
    return "報導"


def candidates(source, items, cfg, start, now):
    for published, title, url, body in items:
        if not title or not start <= published <= now:
            continue
        topics = classify(source, title, cfg)
        if not topics:
            continue
        if urlsplit(url).scheme not in ("https", "http") or not urlsplit(url).hostname:
            continue
        status = status_for(source, title, cfg)
        yield dict(source=source, title=title, url=url, topics=topics, status=status,
                   evidence=decision(source, body), published=published.astimezone(TAIPEI).isoformat(),
                   seen=now.isoformat())


def merge(previous, incoming):
    """同日相同標題合併，保留原始觀測時間。不同日重複的央行標題要分開。"""
    rows = {}
    for row in [*previous, *incoming]:
        title = unicodedata.normalize("NFKC", row["title"]).casefold()
        key = (row["published"][:10], re.sub(r"\W+", "", title), row["source"] in MEDIA)
        if key not in rows:
            rows[key] = row
        elif row["evidence"] and not rows[key]["evidence"]:
            rows[key].update(evidence=row["evidence"], evidence_seen=row["seen"])
    return sorted(rows.values(), key=lambda r: r["published"], reverse=True)


def priority(row, cfg):
    if row["status"] == "澄清報導":
        return "關鍵事件"
    if row["status"] == "待核實":
        return "待核實"
    if row["source"] in {"Fed", "中央銀行", "國庫署", "白宮", "SEC"} or re.search(
        cfg["critical"], row["title"], re.I
    ):
        return "關鍵事件"
    return row.get("review", "規則入選")
