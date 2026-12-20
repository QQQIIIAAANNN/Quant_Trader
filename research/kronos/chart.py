"""獨立的 Kronos-base 日 K 路徑與行情留存，不改動固定回測快照。"""
import argparse
from datetime import date
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from quant_trader.config import load_profile, market_of, resolve_path
from quant_trader.data.market import clean_ohlcv, fetch_ohlcv
from quant_trader.data.store import cached
from quant_trader.models import Market
from quant_trader.signals.prices import above
from research.kronos.forecast import COLUMNS, SYMBOLS, load_predictor

ROOT = resolve_path("data/forecast")
LOOKBACK, SAMPLES, HORIZON = 64, 32, 60
FREQUENCIES = {"D": "D", "W": "W-SUN", "M": "M"}
PERIODS = (5, 20, HORIZON)
Z90 = NormalDist().inv_cdf(.9)


@lru_cache
def calendar(market):
    import exchange_calendars as xc
    if market == Market.US:
        return xc.get_calendar("XNYS")

    from exchange_calendars.exchange_calendar_xtai import XTAIExchangeCalendar

    class TaipeiCalendar(XTAIExchangeCalendar):
        @property
        def adhoc_holidays(self):
            # 證交所 116 年開休市表，農曆年前兩天只辦交割。4.13.4 尚未列入。
            return super().adhoc_holidays + [date(2027, 2, 2), date(2027, 2, 3)]

    return TaipeiCalendar()


def closed_day(market, now):
    cal = calendar(market)
    day = cal.date_to_session(now.tz_convert(cal.tz).date(), direction="previous")
    if cal.session_close(day) + pd.Timedelta(minutes=30) > now:
        day = cal.previous_session(day)
    return day


def sessions(market, day, count):
    cal = calendar(market)
    start = cal.sessions.get_loc(day) + 1
    result = cal.sessions[start:start + count]
    if len(result) != count:
        raise ValueError(f"{market.value} 交易日曆未涵蓋預測區間")
    return result


def load_quotes(symbol, end):
    def download():
        frame = fetch_ohlcv(symbol, date(end.year - 10, 1, 1), end.date())
        if frame.empty or frame.index[-1] != end or frame.volume.iloc[-1] <= 0:
            raise ValueError(f"{symbol} 缺少 {end.date()} 完整收盤資料")
        return frame

    raw = cached(symbol, download, ROOT / str(end.date()))
    return raw.loc[:end].dropna().query("volume > 0")


def paths(symbol, history, dates, *, audit=False):
    """快取鍵只含當時可見的行情、日曆與模型設定。"""
    window = history[COLUMNS].tail(LOOKBACK)
    if len(window) != LOOKBACK or window.index[-1] >= dates[0]:
        raise ValueError("輸入視窗不足或與未來重疊")
    key = hashlib.sha256(window.to_csv().encode() + dates.asi8.tobytes()).hexdigest()[:16]
    folder = ROOT / "Kronos-base" / str(window.index[-1].date())
    path = folder / f"{symbol}_{SAMPLES}_{key}.npy"
    if not path.exists():
        import torch
        from research.kronos.cached import sample_bars

        predictor = load_predictor("Kronos-base")
        torch.manual_seed(42 + SYMBOLS.index(symbol))
        result = sample_bars(predictor, window, pd.Series(window.index), pd.Series(dates), SAMPLES)
        # 研究回放逐期間檢查失效點。無效資料不可寫進正式預測快取。
        if audit and (not np.isfinite(result).all() or result.min() <= 0):
            return result
        validate(result, len(dates))
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, result)
        tmp.replace(path)
    result = np.load(path, allow_pickle=False)
    validate(result, len(dates))
    return result


def validate(result, size):
    if result.shape != (SAMPLES, size, 4) or not np.isfinite(result).all() or result.min() <= 0:
        raise ValueError("預測開高低收缺漏、非有限值或非正數")


def groups(index, frequency):
    keys = index.to_period(FREQUENCIES[frequency])
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    return zip(starts, [*starts[1:], len(index)])


def historical(frame, frequency):
    """週、月採第一筆開、最高、最低、最後一筆收與成交股數總和。"""
    frame = frame[COLUMNS]
    grouped = frame.groupby(frame.index.to_period(FREQUENCIES[frequency]))
    prices = grouped.agg(dict(open="first", high="max", low="min", close="last", volume="sum"))
    dates = frame.index.to_series().groupby(frame.index.to_period(FREQUENCIES[frequency]))
    result = prices.assign(start=dates.first().dt.strftime("%Y-%m-%d"), end=dates.last().dt.strftime("%Y-%m-%d"))
    return result.tail(210).round(5).to_dict("records")


def projected(bars, dates, frequency, last, daily_vol=0.):
    """逐路徑聚合，週月跨越截止日的部分只列尚未發生的交易日。"""
    rows = []
    for i, j in groups(dates, frequency):
        segment = bars[:, i:j]
        # 解碼器無 OHLC 約束，高低價必須包住同一條路徑的所有價格。
        close = segment[:, -1, 3]
        lo, mid, hi = np.quantile(close, [.1, .5, .9])
        width = Z90 * daily_vol * np.sqrt(j)
        rows.append(dict(start=str(dates[i].date()), end=str(dates[j-1].date()),
                         hv_low=last * np.exp(-width), hv_high=last * np.exp(width),
                         open=float(np.median(segment[:, 0, 0])), close=float(mid),
                         high=float(np.median(segment.max(axis=(1, 2)))),
                         low=float(np.median(segment.min(axis=(1, 2)))),
                         p10=float(lo), p90=float(hi), up=int(above(close, last).sum())))
    return rows


def scenario(symbol, frame, day, replay, *, indexed=False, joint=False):
    from research.trend.panel import technical

    if day not in frame.index:
        raise ValueError(f"{symbol} 缺少 {day.date()} 行情")
    market = market_of(symbol)
    history = clean_ohlcv(frame.loc[:day])
    dates = sessions(market, day, HORIZON)
    bars = paths(symbol, history, dates)
    last = float(history.close.iloc[-1])
    daily_vol = np.log(history.close.tail(21)).diff().std()
    signal = technical(history, market).iloc[-1]
    output = dict(day=str(day.date()), last=last, change=last / float(history.close.iloc[-2])-1,
                  trend=bool(signal.trend), liquid=bool(signal.liquid),
                  momentum=float(history.close.pct_change(126).iloc[-1]))
    for freq in FREQUENCIES:
        periods = {"history": historical(history, freq)}
        for n in PERIODS:
            periods[n] = projected(bars[:, :n], dates[:n], freq, last, daily_vol)
        output[freq] = periods
    if joint:
        from research.joint.live import forecast
        try:
            output["direction"] = forecast(symbol, market.value, history, day)
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            print(f"{symbol} 共用方向暫缺：{exc}", flush=True)
            output["direction"] = {"unavailable": True}
    elif indexed:
        from research.indexed.predict import predict

        try:
            output["direction"] = predict(market.value, history, day)
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            print(f"{symbol} 大盤方向暫缺：{exc}", flush=True)
            output["direction"] = {"unavailable": True}
    if replay:
        output["actual"] = {str(d.date()): float(x) for d, x in frame.loc[dates[0]:dates[-1], "close"].items()}
    return output


def replay_summary(entries):
    """各市場單一截止日的橫斷面對照，漲跌平分三類，缺價排除。"""
    summary = {}
    for market in {item["market"] for item in entries.values()}:
        summary[market] = {}
        for n in PERIODS:
            count = hits = inside = 0
            for item in entries.values():
                if item["market"] != market:
                    continue
                prior = item["replay"]
                point = prior["D"][n][-1]
                actual = prior["actual"].get(point["end"])
                if actual is None:
                    continue
                last = prior["last"]

                def direction(price):
                    return int(above(price, last)) - int(above(last, price))

                count += 1
                hits += int(direction(point["close"]) == direction(actual))
                inside += int(point["p10"] <= actual <= point["p90"])
            summary[market][n] = dict(count=count, hits=hits, inside=inside)
    return summary


def build(symbols, now, *, context=True, joint=False):
    from research.kronos.context import flows_for, rotation
    from research.kronos.screen import screen
    from research.trend.fundamentals import UNIVERSE, snapshot
    from quant_trader.config import tradable_tickers

    names = {}
    for profile in ("stocks", "etf"):
        names.update(load_profile(profile)[1]["news_queries"])
    dates = {market: closed_day(market, now) for market in set(map(market_of, symbols))}
    sectors = rotation(dates[Market.TW]) if context and Market.TW in dates else {}
    stocks = set(tradable_tickers(UNIVERSE))
    indexed = (resolve_path("reports/indexed") / "lock.json").exists()
    entries, frames, flows = {}, {}, {}
    for symbol in symbols:
        market = market_of(symbol)
        end = dates[market]
        frame = load_quotes(symbol, end)
        frames[symbol] = frame
        print(symbol, end.date(), flush=True)
        item = dict(name=names[symbol], market=market.value, sector=sectors.get(symbol))
        item["live"] = scenario(symbol, frame, end, False, indexed=indexed, joint=joint)
        item["replay"] = scenario(symbol, frame, calendar(market).session_offset(end, -HORIZON), True, indexed=indexed, joint=joint)
        item["profile"] = "stocks" if symbol in stocks else "etf"
        if context and symbol in stocks:
            item["quality"] = snapshot(symbol, end)
        if context and market == Market.TW and symbol in stocks:
            flows[symbol], item["flows"] = flows_for(symbol, end)
        entries[symbol] = item
    if context:
        for symbol, signals in screen(frames, dates, ROOT, flows).items():
            entries[symbol]["signals"] = signals
    return dict(entries=entries, samples=SAMPLES, summary=replay_summary(entries),
                generated=pd.Timestamp.now(tz="Asia/Taipei").isoformat())


def save_records(payload, root, directory):
    """前瞻紀錄與事後重建分開，首次產生時間不可被日後重跑覆寫。"""
    rows = []
    for symbol, item in payload["entries"].items():
        live = item["live"]
        folder = root / live["day"]
        folder.mkdir(parents=True, exist_ok=True)
        records = []
        for n in PERIODS:
            end = live["D"][n][-1]
            records.append(dict(symbol=symbol, generated=payload["generated"], as_of=live["day"],
                                horizon=n, target=end["end"], last=live["last"], median=end["close"],
                                p10=end["p10"], p90=end["p90"], up=end["up"], samples=payload["samples"]))
        signal = live.get("direction", {})
        if "joint" in signal:
            for row in records:
                key = str(row["horizon"])
                row.update(joint_up=signal["joint"][key], benchmark_up=signal["benchmark"][key],
                           rank_score=signal["rank"], model=signal["model"])
        if "indexed" in signal:
            for row in records:
                key = str(row["horizon"])
                row.update(index_up=signal["indexed"][key], stock_up=signal["stock"][key],
                           index_name=signal["name"], model=signal["model"], index_vol=signal["v_indexed"][key])
        path = folder / f"{symbol}.csv"
        if path.exists() and pd.read_csv(path).target.tolist() != [r["target"] for r in records]:
            # 日曆更新時另存修正版，保留最初使用的到期日。
            revision = "_".join(r["target"] for r in records)
            path = folder / f"{symbol}_{revision}.csv"
        if not path.exists():
            pd.DataFrame(records).to_csv(path, index=False, mode="x")
        rows.extend(records)
    pd.DataFrame(rows).to_csv(directory / "forecast.csv", index=False)


def render(payload, directory):
    template = Path(__file__).with_name("chart.html").read_text(encoding="utf-8")
    links = [("dashboard.html", "量化總覽"), ("accuracy.html", "預測驗證"), ("monitor.html", "市場觀察")]
    nav = [f'<a href="{page}">{title} ↗</a>' for page, title in links if (directory / page).is_file()]
    template = template.replace("<!--accuracy-->", " ".join(nav))
    scores = directory / "validation" / "scores.csv"
    if scores.exists() and scores.stat().st_size > 1:
        table = pd.read_csv(scores)
        evidence = table.loc[table.source == "holdout", ["market", "horizon", "dates", "end", "raw_coverage", "hv_coverage"]]
        payload = dict(payload, evidence=evidence.to_dict("records"))
    directory.mkdir(parents=True, exist_ok=True)
    page = directory / "forecast.html"
    if "entries" in payload:
        rows, prices = [], {}
        for symbol, item in payload["entries"].items():
            live = item["live"]
            context = {k: item.get(k) for k in ("signals", "sector", "flows", "profile", "quality")}
            rows.append(dict(symbol=symbol, name=item["name"], market=item["market"], day=live["day"],
                             last=live["last"], momentum=live["momentum"], trend=live["trend"],
                             liquid=live["liquid"], **context))
            prices[symbol] = dict(name=item["name"], market=item["market"])
            for mode in ("live", "replay"):
                if mode in item:
                    prices[symbol][mode] = {k: v for k, v in item[mode].items()
                                           if k not in ("momentum", "trend", "liquid")}
        snapshot = dict(generated=payload["generated"], rows=rows)
        content = json.dumps(snapshot, ensure_ascii=False, allow_nan=False).encode()
        tmp = directory / "forecast_screen.tmp"
        tmp.write_bytes(content)
        tmp.replace(directory / "forecast_screen.json")
        payload = dict(payload, entries=prices, screen_sha256=hashlib.sha256(content).hexdigest())
    data = json.dumps(payload, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    tmp = page.with_suffix(".tmp")
    tmp.write_text(template.replace("__DATA__", data), encoding="utf-8")
    tmp.replace(page)
    return page


def main():
    parser = argparse.ArgumentParser(description="Kronos-base 盤後預測與歷史回放")
    parser.add_argument("--symbols", nargs="+", choices=SYMBOLS, default=SYMBOLS)
    parser.add_argument("--prices-only", action="store_true", help="只讀價格，略過策略、基本面、產業與法人")
    parser.add_argument("--joint", action="store_true", help="使用單一共用的技術與月排名模型")
    args = parser.parse_args()
    if args.joint:
        from research.joint.run import restore
        restore()
    data = build(args.symbols, pd.Timestamp.now(tz="UTC"), context=not args.prices_only, joint=args.joint)
    directory = resolve_path("reports")
    from research.kronos.accuracy import refresh

    directory.mkdir(parents=True, exist_ok=True)
    save_records(data, ROOT / "published", directory)
    print(refresh(directory, link_to_chart=True))
    print(render(data, directory))
    if (directory / "dashboard.html").exists() and all(
        (directory / f"{profile}_oos_compare.csv").is_file() for profile in ("etf", "stocks")
    ):
        from quant_trader.backtest.dashboard import write_dashboard
        print(write_dashboard(directory))


if __name__ == "__main__":
    main()
