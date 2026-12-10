"""命令列入口：python -m quant_trader.cli <command>"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="quant_trader")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("fetch", help="下載並快取行情與總經資料")

    backtest = commands.add_parser("backtest", help="執行回測")
    backtest.add_argument("--period", choices=["is", "oos"], default="is")

    commands.add_parser("scan", help="盤後掃描候選股")

    args = parser.parse_args()
    raise NotImplementedError(f"T13: {args.command}")


if __name__ == "__main__":
    main()
