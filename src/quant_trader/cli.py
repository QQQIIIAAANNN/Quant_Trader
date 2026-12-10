"""命令列入口：python -m quant_trader.cli <command> [--profile etf|stocks]"""

import argparse
import logging
from datetime import date, datetime, timezone

import pandas as pd

from quant_trader.backtest.dataset import load_dataset
from quant_trader.backtest.html_report import write_html_report
from quant_trader.backtest.engine import run_backtest
from quant_trader.backtest.report import summary_markdown, write_report
from quant_trader.backtest.sweep import run_sweep
from quant_trader.config import CONFIG_DIR, load_profile, load_yaml, resolve_path
from quant_trader.execution.paper import (
    closed_calendar,
    describe_account,
    load_account,
    paper_result,
    run_paper,
    save_account,
)
from quant_trader.strategy.scan import scan_market


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="quant_trader")
    parser.add_argument("--profile", default="etf", help="etf 或 stocks")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="下載並快取行情與總經資料")
    backtest = commands.add_parser("backtest", help="執行回測")
    backtest.add_argument("--period", choices=["is", "oos", "all"], default="all")
    commands.add_parser("scan", help="盤後掃描候選標的")
    sweep = commands.add_parser("sweep", help="參數掃描（讀取 config/sweep_<profile>.yaml）")
    sweep.add_argument("--period", choices=["is", "oos", "all"], default="is")
    paper = commands.add_parser("paper", help="模擬交易：每日收盤後執行，接續上次進度")
    paper.add_argument("--start", type=date.fromisoformat, help="首次執行時從此日開始回補（YYYY-MM-DD）")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("yfinance").setLevel(logging.ERROR)
    settings, universe = load_profile(args.profile)
    commands_by_name = {
        "fetch": fetch,
        "backtest": backtest_command,
        "scan": scan,
        "sweep": sweep_command,
        "paper": paper_command,
    }
    commands_by_name[args.command](args, settings, universe)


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
    for market, data in load_dataset(settings, universe, date.today()).items():
        day = closed_calendar(data.calendar, market, now)[-1]
        equity = settings["capital"][market.value.lower()]["initial"]
        table = scan_market(data, day, settings, equity)
        print(f"\n[{market.value}] {day.date()} {data.regime[day].value}")
        print(table.to_string(index=False) if not table.empty else "無候選標的")
        table.to_csv(out_dir / f"scan_{market.value.lower()}_{day.date()}.csv", index=False)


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


def sweep_command(args, settings: dict, universe: dict) -> None:
    start, end = period_range(settings["backtest"], args.period)
    grid = load_yaml(CONFIG_DIR / f"sweep_{args.profile}.yaml")
    dataset = load_dataset(settings, universe, end)
    table = run_sweep(dataset, settings, grid, pd.Timestamp(start), pd.Timestamp(end))
    out_dir = resolve_path(settings["data"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"sweep_{args.profile}_{args.period}.csv"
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
