"""季審只讀 Spec A 的時點資料。缺估值或財報不產生買單。"""

import pandas as pd

from quant_trader.backtest.sleeve import COLUMNS, close_time
from quant_trader.config import CONFIG_DIR, load_yaml
from quant_trader.data import fundamentals
from quant_trader.models import Market
from quant_trader.signals.prices import above


def review_days(calendar):
    for year in calendar.year.unique():
        for month, day in ((3, 31), (5, 15), (8, 14), (11, 14)):
            deadline = pd.Timestamp(year, month, day)
            i = calendar.searchsorted(deadline, side="right")
            if 0 < i < len(calendar):
                yield calendar[i]


def declining(monthly, day):
    if monthly.empty:
        return False
    series = monthly.set_index(monthly.period.dt.to_period("M")).revenue
    last = day.to_period("M") - (1 if day.day > 10 else 2)
    months = pd.period_range(end=last, periods=3, freq="M")
    return bool((series.reindex(months).to_numpy() < series.reindex(months - 12).to_numpy()).all())


def statements(data):
    """同一財季合併。台股現金流為年初至今，扣掉前季累計。"""

    def series(kind, *names):
        rows = data[data.kind.isin([kind, "SEC"])].set_index("period")
        return rows.reindex(columns=list(names)).bfill(axis=1).iloc[:, 0]

    result = pd.DataFrame(
        dict(
            income=series("FinancialStatements", "NetIncome", "IncomeAfterTaxes", "net_income"),
            equity=series("BalanceSheet", "Equity", "equity"),
            assets=series("BalanceSheet", "TotalAssets", "assets"),
            debt=series("BalanceSheet", "Liabilities", "liabilities"),
            cash=series(
                "CashFlowsStatement",
                "CashFlowsFromOperatingActivities",
                "NetCashInflowFromOperatingActivities",
                "operating_cash",
            ),
            capex=series(
                "CashFlowsStatement", "PropertyAndPlantAndEquipment", "PurchaseFixedAssets", "capex"
            ),
        )
    ).sort_index()
    if not data.kind.eq("SEC").any():
        cumulative = result[["cash", "capex"]]
        delta = cumulative.diff().where(result.index.to_series().diff().dt.days.between(75, 105), axis=0)
        result[["cash", "capex"]] = delta.where(result.index.to_series().dt.quarter != 1, cumulative, axis=0)
    return result


def factors(history, stamp, minimum):
    day = stamp.tz_localize(None).normalize()
    known = (
        history.loc[history.available_at <= stamp]
        .sort_values("available_at")
        .drop_duplicates(["kind", "period"], keep="last")
    )
    reports = known[known.kind.isin(["BalanceSheet", "CashFlowsStatement", "FinancialStatements", "SEC"])]
    quotes = known.loc[(known.kind == "PER") & (known.period > day - pd.DateOffset(years=5))].sort_values(
        "period"
    )
    if (
        reports.empty
        or len(quotes) < minimum
        or (day - reports.period.max()).days > 185
        or (day - quotes.period.iloc[-1]).days > 7
    ):
        return None
    latest = quotes.iloc[-1]
    levels = []
    for col in ["PER", "PBR"]:
        valid = quotes.loc[quotes[col] > 0, col]
        if len(valid) < minimum or not latest[col] > 0:
            return None
        levels.append(float(valid.le(latest[col]).mean()))
    q = statements(reports).tail(4)
    if len(q) < 4 or q.index.to_series().diff().dt.days.dropna().gt(105).any() or q.iloc[-1].isna().any():
        return None
    if (
        not (q.equity > 0).all()
        or q.income.isna().any()
        or not q.assets.iloc[-1] > 0
        or pd.isna(latest.dividend_yield)
    ):
        return None
    roe = q.income / q.equity
    last = q.iloc[-1]
    debt = last.debt / last.assets
    fcf = last.cash - abs(last.capex)
    score = sum(map(int, [last.income > 0, last.cash > 0, fcf > 0, debt < 0.6, roe.mean() > roe.std(ddof=0)]))
    monthly = known[known.kind == "MonthRevenue"]
    sources = pd.concat([reports.tail(16), quotes.tail(1), monthly.tail(15)])
    return dict(
        pe=levels[0],
        pb=levels[1],
        dividend_yield=float(latest.dividend_yield),
        roe_std=roe.std(ddof=0),
        fcf=fcf,
        debt=debt,
        quality=score,
        declining=declining(monthly, day),
        source_ids=sources.source_id.tolist(),
    )


def evaluate(cfg):
    market = Market(cfg["market"])
    calendar = cfg["calendar"]
    params = load_yaml(CONFIG_DIR / "sweep_value.yaml")
    rows = []
    for symbol, bars in cfg["bars"].items():
        history = fundamentals.load(market.value, [symbol], close_time(calendar[-1], market))
        if history.empty or "PER" not in history or not history.kind.eq("PER").any():
            continue
        columns = (
            "kind period available_at source_id revenue PER PBR dividend_yield NetIncome IncomeAfterTaxes "
            "net_income Equity equity TotalAssets assets Liabilities liabilities CashFlowsFromOperatingActivities "
            "NetCashInflowFromOperatingActivities operating_cash PropertyAndPlantAndEquipment PurchaseFixedAssets capex"
        )
        history = history[history.columns.intersection(columns.split())]
        endpoints = history[history.kind.isin(["BalanceSheet", "SEC"])].period
        if endpoints.empty:
            continue
        ma = bars.close.rolling(200).mean()
        for day in review_days(calendar):
            if day < endpoints.min() or day > endpoints.max() + pd.Timedelta(days=185):
                continue
            stamp = close_time(day, market)
            value = factors(history, stamp, params["min_history"])
            if value is None:
                continue
            trap = value["declining"] and above(ma.at[day], bars.close.at[day])
            rows.append(dict(date=day, market=market.value, symbol=symbol, as_of=stamp, trap=trap, **value))
    return pd.DataFrame(rows)


def candidates(features, protect=True):
    params = load_yaml(CONFIG_DIR / "sweep_value.yaml")
    rows = []
    for f in features.itertuples():
        level = max(f.pe, f.pb)
        if level >= params["exit_percentile"]:
            action, reason = "exit", "valuation_normal"
        elif f.quality < params["quality_min"]:
            action, reason = "exit", "quality_drop"
        elif level <= params["entry_percentile"] and not (protect and f.trap):
            action, reason = "enter", "value_review"
        else:
            action, reason = "hold", "value_review"
        conviction = (1 - level + f.quality / 5 + min(1, max(0, f.dividend_yield / 10))) / 3
        rows.append(
            (
                f.date,
                f.market,
                f.symbol,
                "V",
                action,
                conviction,
                252,
                "pe_pb_low",
                reason,
                f.source_ids,
                f.as_of,
            )
        )
    return pd.DataFrame(rows, columns=COLUMNS)
