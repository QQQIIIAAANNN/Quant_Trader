"""每日收盤技術分數。日期不符時不沿用舊指數，未公布的籌碼維持缺值。"""
import json
import logging
from datetime import timedelta
from functools import lru_cache

import pandas as pd
import requests

from quant_trader.data.store import cached
from research.indexed.encode import CFG, clean
from research.indexed.predict import benchmark, latest_state
from research.joint.chips import DATASET, MARGIN, ROOT, TOTAL, download, path
from research.joint.inputs import H, OUT, flow_features, inputs
from research.joint.network import predict
from research.joint.run import restore
from research.joint.technical import DEST, SETTINGS


def read_flow(dataset, symbol, calendar):
    target = calendar[-2]
    local = path(dataset, symbol)
    try:
        if local.exists() and target <= pd.Timestamp(CFG["end"]):
            rows = pd.read_parquet(local)
        else:
            def get():
                rows = download(dataset, symbol, target.date()-timedelta(days=80), target.date())
                if rows.date.max() != target:
                    raise ValueError("籌碼日期不足")
                return rows
            rows = cached(dataset+"_"+symbol, get, ROOT / "live" / str(target.date()))
        return flow_features(rows[rows.date <= target], calendar, dataset == MARGIN)
    except (ValueError, OSError, KeyError, requests.RequestException) as exc:
        logging.warning("%s %s 籌碼暫缺 %s", symbol, dataset, type(exc).__name__)
        return pd.DataFrame(index=calendar)


def probability(values):
    return {str(h): float(values["full"][0, i]) for i, h in enumerate(H)}


@lru_cache(maxsize=4)
def market_context(market, day, version, technical=False):
    net, params = restore(DEST, technical=SETTINGS) if technical else restore()
    cfg = CFG["markets"][market]
    idx = benchmark(cfg["index"], market, day)
    second = benchmark(cfg["secondary"], market, day) if "secondary" in cfg else None
    total = read_flow(TOTAL, cfg["index"], idx.index) if market == "TW" else None
    row = inputs(idx, idx, second, market, True, aggregate=total).loc[[day]].assign(market=market, pos=0)
    state = latest_state(idx)
    scores = predict(net, params, row, state, state)
    return net, params, idx, second, total, state, probability(scores)


def forecast(symbol, market, history, day, *, technical=False):
    if day < pd.Timestamp(CFG["holdout"]):
        raise ValueError("早於共用權重鎖定日")
    directory = DEST if technical else OUT
    version = json.loads((directory / "lock.json").read_text(encoding="utf-8"))["sha256"]
    net, params, idx, second, total, state, market_p = market_context(market, day, version, technical)
    bars = clean(history.loc[:day], market).tail(260)
    local = None
    sources = []
    if market == "TW":
        frames = [read_flow(t, symbol, idx.index) for t in (DATASET, MARGIN)]
        local = pd.concat(frames, axis=1)
        for frame, label in zip([total, *frames], ["大盤法人", "個股法人", "融資券"]):
            if not frame.empty and frame.iloc[-1].notna().all():
                sources.append(label)
    row = inputs(bars, idx, second, market, False, local, total).loc[[day]].assign(market=market, pos=0)
    result = predict(net, params, row, latest_state(bars), state)
    return dict(model=version, name=CFG["markets"][market]["name"], joint=probability(result),
                benchmark=market_p, rank=float(result["rank_full"][0]), sources=sources,
                neutral=[h for h, a in zip(H, params["shrink"]) if a == 0])


def watchlist(market, day, *, technical=False):
    """按當地收盤輸出研究排名。非月末或股票缺漏時不輸出調倉清單。"""
    from quant_trader.models import Market
    from research.indexed.encode import series
    from research.kronos.chart import calendar, closed_day, load_quotes

    venue = Market(market)
    cal = calendar(venue)
    if not cal.is_session(day) or day > closed_day(venue, pd.Timestamp.now(tz="UTC")):
        raise ValueError("請指定已收盤的交易日")
    month_end = cal.next_session(day).month != day.month
    rows = []
    for symbol in CFG["markets"][market]["symbols"]:
        archived = ROOT.parent / "indexed" / f"{symbol}.parquet"
        if day <= pd.Timestamp(CFG["end"]) and archived.exists():
            bars = series(symbol, market)
        else:
            bars = load_quotes(symbol, day)
        item = forecast(symbol, market, bars, day, technical=technical)
        if technical:
            rows.append(dict(symbol=symbol, day=day.date(), score=item["rank"], model=item["model"],
                             flows=" ".join(item["sources"]), prior_only=" ".join(map(str, item["neutral"])),
                             **{"stock_up"+h: v for h, v in item["joint"].items()},
                             **{"index_up"+h: v for h, v in item["benchmark"].items()}))
            continue
        rows.append(dict(symbol=symbol, day=day.date(), month_end=month_end, score=item["rank"],
                         stock_up=item["joint"][str(CFG["primary"])],
                         index_up=item["benchmark"][str(CFG["primary"])],
                         flows=" ".join(item["sources"]), model=item["model"]))
    table = pd.DataFrame(rows).sort_values(["score", "symbol"], ascending=[False, True]).reset_index(drop=True)
    if technical:
        table["percentile"] = table.score.rank(pct=True)
        return table
    from research.joint.monthly import LIMIT
    table["selected"] = (table.index < LIMIT) & month_end
    return table


if __name__ == "__main__":
    import argparse
    from quant_trader.models import Market
    from research.kronos.chart import closed_day

    parser = argparse.ArgumentParser()
    parser.add_argument("--market", choices=["TW", "US"], required=True)
    parser.add_argument("--as-of", type=pd.Timestamp)
    parser.add_argument("--technical-only", action="store_true", help="只輸出收盤技術指標和機率")
    args = parser.parse_args()
    date = args.as_of or closed_day(Market(args.market), pd.Timestamp.now(tz="UTC"))
    ranking = watchlist(args.market, date, technical=args.technical_only)
    target = (DEST if args.technical_only else OUT) / f"{args.market}_{date.date()}.csv"
    ranking.to_csv(target, index=False)
    print(target)
