"""命令列入口：python -m quant_trader.cli <command> [--profile etf|stocks]"""

import argparse
from datetime import date

import pandas as pd

from quant_trader.backtest.dataset import load_dataset
from quant_trader.backtest.engine import run_backtest
from quant_trader.backtest.report import summary_markdown, write_report
from quant_trader.config import load_profile, resolve_path
from quant_trader.strategy.scan import scan_market


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="quant_trader")
    parser.add_argument("--profile", default="etf", help="etf 或 stocks")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="下載並快取行情與總經資料")
    backtest = commands.add_parser("backtest", help="執行回測")
    backtest.add_argument("--period", choices=["is", "oos", "all"], default="all")
    commands.add_parser("scan", help="盤後掃描候選標的")

    args = parser.parse_args(argv)
    settings, universe = load_profile(args.profile)
    {"fetch": fetch, "backtest": backtest_command, "scan": scan}[args.command](args, settings, universe)


def fetch(args, settings: dict, universe: dict) -> None:
    for market, data in load_dataset(settings, universe, date.today()).items():
        print(f"{market.value}: {len(data.calendar)} 個交易日，{len(data.bars)} 檔標的")


def backtest_command(args, settings: dict, universe: dict) -> None:
    start, end = period_range(settings["backtest"], args.period)
    result = run_backtest(settings, universe, start, end)
    name = f"{args.profile}_{args.period}"
    path = write_report(result, resolve_path(settings["data"]["reports_dir"]), name)
    print(summary_markdown(result, name))
    print(f"報表：{path}")


def scan(args, settings: dict, universe: dict) -> None:
    out_dir = resolve_path(settings["data"]["reports_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for market, data in load_dataset(settings, universe, date.today()).items():
        equity = settings["capital"][market.value.lower()]["initial"]
        table = scan_market(data, settings, equity)
        day = data.calendar[-1].date()
        print(f"\n[{market.value}] {day} {data.regime.iloc[-1].value}")
        print(table.to_string(index=False) if not table.empty else "無候選標的")
        table.to_csv(out_dir / f"scan_{market.value.lower()}_{day}.csv", index=False)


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
