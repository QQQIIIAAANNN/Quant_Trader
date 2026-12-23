"""命令列入口：python -m quant_trader.cli [--profile etf|stocks|broad] <command>"""

import argparse
import json
import logging
import os
from datetime import date, datetime, timezone

import anthropic
import pandas as pd
import requests

from quant_trader.backtest.allocation import compare
from quant_trader.backtest.dashboard import write_dashboard
from quant_trader.backtest.dataset import build_dataset, load_dataset, load_raw, snapshot_end
from quant_trader.backtest.engine import run_backtest
from quant_trader.backtest.flows import study_flows
from quant_trader.backtest.html_report import write_html_report
from quant_trader.backtest.report import summary_markdown, write_report
from quant_trader.backtest.sweep import run_sweep
from quant_trader.config import CONFIG_DIR, load_profile, load_yaml, resolve_path, tradable_tickers
from quant_trader.data.news import fetch_news, news_query, save_news
from quant_trader.execution.paper import (
    closed_calendar,
    describe_account,
    load_account,
    paper_result,
    run_paper,
    save_account,
)
from quant_trader.models import Market
from quant_trader.signals.sentiment import score_news
from quant_trader.strategy.scan import scan_market

log = logging.getLogger("quant_trader")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="quant_trader")
    parser.add_argument("--profile", default="etf", help="etf、stocks 或 broad（研究用大型股票池）")
    commands = parser.add_subparsers(dest="command", required=True)
    monitor = commands.add_parser("monitor", help="獨立觀察政策、公司公告及台股產業成交值")
    monitor.add_argument("--days", type=int, default=14)
    monitor.add_argument("--news-only", action="store_true", help="只更新事件，行情保留上次日期")
    monitor.add_argument("--model-dir", default=os.getenv("NEWS_MODEL_DIR"), help="本機新聞語言模型目錄")
    commands.add_parser("refresh-db", help="重播各組回測，更新交易儀表板資料庫")
    web = commands.add_parser("serve", help="啟動 SQLite 交易儀表板")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=3000)
    commands.add_parser("dashboard", help="離線整合台美股樣本外回測結果")
    commands.add_parser("fetch", help="下載並快取行情與總經資料")
    backtest = commands.add_parser("backtest", help="執行回測")
    backtest.add_argument("--period", choices=["is", "oos", "all"], default="all")
    for name, description in [("compare", "主動策略與 ETF／現金配置"), ("flows", "台股三大法人短期研究")]:
        command = commands.add_parser(name, help=description)
        command.add_argument("--period", choices=["is", "oos", "all"], default="oos")
    scanner = commands.add_parser("scan", help="盤後掃描候選標的")
    scanner.add_argument("--latest", action="store_true", help="broad 掃描另存的最新批次")
    sweep = commands.add_parser("sweep", help="參數掃描（讀取 config/<grid>.yaml）")
    sweep.add_argument("--period", choices=["is", "oos", "all"], default="is")
    sweep.add_argument("--grid", required=True, help="config/ 下的掃描檔名（不含 .yaml），例如 sweep_etf_exits")
    paper = commands.add_parser("paper", help="模擬交易：每日收盤後執行，接續上次進度")
    paper.add_argument("--start", type=date.fromisoformat, help="首次執行時從此日開始回補（YYYY-MM-DD）")
    news = commands.add_parser("news", help="收集 Google 新聞，啟用 sentiment 時再用 Claude 打分")
    news.add_argument("--days", type=int, default=3, help="抓最近幾天的新聞")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("yfinance").setLevel(logging.ERROR)
    if args.command == "refresh-db":
        from quant_trader.backtest.ledger import rebuild
        rebuild()
        return
    if args.command == "serve":
        from quant_trader.backtest.server import serve
        serve(resolve_path("data/dashboard.sqlite"), resolve_path("reports/dashboard.html"), args.host, args.port)
        return
    settings, universe = load_profile(args.profile)
    if getattr(args, "latest", False) and not settings["data"].get("panel_dir"):
        parser.error("只有 broad 需要 --latest，其他設定預設已使用當日資料")
    if settings["data"].get("panel_dir"):
        if args.command == "scan":
            from quant_trader.data.broad import scan_settings

            settings = scan_settings(settings, args.latest)
        if args.command not in {"fetch", "scan", "backtest", "compare", "sweep"}:
            parser.error("broad 是研究快照，只支援 fetch、scan、backtest、compare 和 sweep")
        if getattr(args, "period", None) == "all":
            args.period = "oos"
        if getattr(args, "period", None) == "is":
            parser.error("批次資料始於 2024 年，無法覆蓋 2007–2016 樣本內期間")
        log.info("大型研究池批次快照，最後日期 %s", snapshot_end(settings))
    if args.command == "monitor":
        from quant_trader.monitor.run import run
        if args.days < 1:
            parser.error("--days 至少為 1")
        run(resolve_path("data/monitor"), resolve_path(settings["data"]["reports_dir"]),
            args.days, args.news_only, args.model_dir)
        return
    if args.command == "dashboard":
        try:
            print(write_dashboard(resolve_path(settings["data"]["reports_dir"])))
        except FileNotFoundError as error:
            raise SystemExit(f"缺少 {error.filename}，請先對 etf 和 stocks 執行 compare --period oos") from error
        return
    commands_by_name = {
        "fetch": fetch,
        "compare": research_command,
        "flows": research_command,
        "backtest": backtest_command,
        "scan": scan,
        "sweep": sweep_command,
        "paper": paper_command,
        "news": news_command,
    }
    commands_by_name[args.command](args, settings, universe)


def research_command(args, settings: dict, universe: dict) -> None:
    if args.command == "flows" and args.profile != "stocks":
        raise SystemExit("請使用 --profile stocks flows，ETF 股票池只有一檔台股")
    start, end = period_range(settings["backtest"], args.period)
    raw = load_raw(settings, universe, snapshot_end(settings))
    dataset = build_dataset(raw, settings, universe)
    directory = resolve_path(settings["data"]["reports_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.profile}_{args.period}_{args.command}"
    if args.command == "flows":
        table = study_flows(dataset[Market.TW], raw.flows, settings["research"], start, end)
    else:
        tables = []
        for market, data in dataset.items():
            symbol = settings["backtest"]["benchmarks"][market.value]
            stats, curves = compare(data, raw.bars[symbol], settings, start, end)
            curves.to_csv(directory / f"{prefix}_{market.value}_equity.csv", index_label="date")
            tables.append(stats.assign(market=market.value, benchmark=symbol))
        table = pd.concat(tables)
    path = directory / f"{prefix}.csv"
    table.to_csv(path, index=False)
    print(table.round(4).to_string(index=False))
    print(f"完整結果：{path}")


def fetch(args, settings: dict, universe: dict) -> None:
    for market, data in load_dataset(settings, universe, date.today()).items():
        print(f"{market.value}: {len(data.calendar)} 個交易日，{len(data.bars)} 檔標的")


def backtest_command(args, settings: dict, universe: dict) -> None:
    start, end = period_range(settings["backtest"], args.period)
    result = run_backtest(settings, universe, start, end)
    name = f"{args.profile}_{args.period}"
    reports_dir = resolve_path(settings["data"]["reports_dir"])
    path = write_report(result, reports_dir, name, settings["backtest"]["benchmarks"])
    print(summary_markdown(result, name))
    print(f"報表：{path}")


def scan(args, settings: dict, universe: dict) -> None:
    out_dir = resolve_path(settings["data"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    summary = {}
    for market, data in load_dataset(settings, universe, date.today()).items():
        day = closed_calendar(data.calendar, market, now)[-1]
        equity = settings["capital"][market.value.lower()]["initial"]
        table = scan_market(data, day, settings, equity)
        print(f"\n[{market.value}] {day.date()} {data.regime[day].value}")
        print(table.to_string(index=False) if not table.empty else "無候選標的")
        if settings["data"].get("panel_dir"):
            summary[market.value] = dict(day=str(day.date()), regime=data.regime[day].value,
                                         count=len(table))
            if table.empty:
                table = pd.DataFrame(columns=["date", "ticker", "setup", "score", "close", "stop", "shares", "regime"])
        table.to_csv(out_dir / f"scan_{market.value.lower()}_{day.date()}.csv", index=False)
    if summary:
        (out_dir / "scan_summary.json").write_text(json.dumps(summary), encoding="utf-8")


def paper_command(args, settings: dict, universe: dict) -> None:
    paper_dir = resolve_path(settings["data"]["paper_dir"])
    now = datetime.now(timezone.utc)
    dataset = load_dataset(settings, universe, date.today())
    accounts = {}
    for market, data in dataset.items():
        path = paper_dir / f"{args.profile}_{market.value.lower()}.json"
        account = load_account(path, market, settings["capital"][market.value.lower()]["initial"])
        fills = run_paper(account, data, settings, now, args.start)
        save_account(account, path)
        accounts[market] = account
        print(describe_account(account, fills, data))

    result = paper_result(accounts, dataset)
    if len(result.accounts) == len(accounts) and all(len(a.history) > 1 for a in accounts.values()):
        reports_dir = resolve_path(settings["data"]["reports_dir"])
        reports_dir.mkdir(parents=True, exist_ok=True)
        path = write_html_report(
            result, reports_dir / f"paper_{args.profile}.html", f"模擬交易：{args.profile}", settings["backtest"]["benchmarks"]
        )
        print(f"\n報表：{path}")
    else:
        print("\n模擬帳戶累積兩個交易日以上後才會產生報表")


def news_command(args, settings: dict, universe: dict) -> None:
    tickers = tradable_tickers(universe)
    items = []
    for ticker in tickers:
        try:
            items += fetch_news(ticker, news_query(ticker, universe), args.days)
        except requests.RequestException as error:
            log.warning("%s 新聞抓取失敗：%s", ticker, error)
    path = save_news(items, resolve_path(settings["data"]["news_dir"]), date.today())
    print(f"新聞 {len(items)} 則：{path}")

    if not settings["sentiment"]["enabled"]:
        print("sentiment.enabled 為 false，未打分")
        return
    names = {t: news_query(t, universe) for t in tickers}
    try:
        scores = score_news(items, resolve_path(settings["data"]["news_scores_dir"]), settings["sentiment"], names)
    except anthropic.APIError as error:
        print(f"打分失敗：{error}")
        return
    except TypeError as error:  # SDK 找不到憑證時拋出 TypeError
        if "authentication" not in str(error):
            raise
        print("找不到 Claude API 憑證：請執行 ant auth login，或設定 ANTHROPIC_API_KEY")
        return
    if scores.empty:
        print("沒有新的新聞需要打分")
        return
    summary = scores.groupby("ticker")["sentiment"].agg(["count", "mean"]).round(2)
    print(summary.to_string())


def sweep_command(args, settings: dict, universe: dict) -> None:
    start, end = period_range(settings["backtest"], args.period)
    grid = load_yaml(CONFIG_DIR / f"{args.grid}.yaml")
    raw = load_raw(settings, universe, snapshot_end(settings))
    table = run_sweep(raw, settings, universe, grid, pd.Timestamp(start), pd.Timestamp(end))
    out_dir = resolve_path(settings["data"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.grid}_{args.period}.csv"
    table.to_csv(path, index=False)
    print(table.head(10).round(3).to_string(index=False))
    print(f"完整結果：{path}")


def period_range(params: dict, period: str) -> tuple[date, date]:
    in_sample, out_of_sample = params["in_sample"], params["out_of_sample"]
    start, end = {
        "is": in_sample,
        "oos": out_of_sample,
        "all": (in_sample[0], out_of_sample[1]),
    }[period]
    return pd.Timestamp(start).date(), pd.Timestamp(end).date()


if __name__ == "__main__":
    main()
