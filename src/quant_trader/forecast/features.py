"""每檔股票每天的數值輸入；只用當日收盤後、下次開盤前已知的資訊。

價格與量：波動、動能、跳空、K 線形狀、扣除大盤後的漲跌、距離漲跌停的空間。
隔夜：其他市場在這段空檔的走勢，與自己收盤前後的價格，依個股過去的反應換算成預期的跳空與漲跌；
    其他市場還沒走完就預測時，另有還不知道的部分平常有多大。
報價：開盤前最後的報價和上述預期的差；還沒有報價時是 0。
開盤：實際開盤的跳空和預期的差；只給開盤後才預測的版本，用來取代報價。
財報：下次開盤前是否公布、盈餘意外與過去公布後的反應；美股另有預定的公布日。
處置：台股因漲跌或成交過熱，改成每隔幾分鐘才撮合一次的期間，與恢復正常的那天。
"""

import numpy as np
import pandas as pd

from quant_trader.config import FORECAST as CFG
from quant_trader.data.market import PRICE_COLUMNS
from quant_trader.data.quotes import quotes_for
from quant_trader.data.universe import bars_for

MIN_VOL = 0.005
MAX_GAP_DAYS = 30
MAX_JUMP = 0.5  # 單日對數變動超過此值視為資料斷點
CLIP = 8.0  # 隔夜走勢與個股反應以波動為單位，截斷在此範圍
MEMORY = 500  # 估計個股反應時，過去資料權重的半衰期（交易日）
PENALTY = 0.25
QUOTE_WEIGHT = 5  # 報價與收盤前後的價格比其他市場可靠，放大後受到的懲罰較小
STALE = 30  # 報價的最後一筆成交距今幾分鐘時，新鮮程度剩一半
MIN_HISTORY = 40
NEWS, QUOTED_NEWS = 2.0, 1.0  # 估計反應時，偏離預期的部分截斷在幾倍波動；看得到報價時預期較準，門檻較低
WEEK = 5
FADE = 20  # 盈餘意外的影響每隔幾個交易日減半
SLOWEST = 20  # 撮合間隔取對數後，以幾分鐘為 1
YEAR, SEASON = 364, (7, 28)  # 日曆天：去年同季公布日加 YEAR 推估下一次；落在 SEASON 之間算一個月內會公布
STATE = ["days_to_next", "index_return"]
QUOTES = ["quote_gap", "quote_day", "quote_market", "quote_known", "quote_own"]
OPENED = ["open_gap", "open_market", "open_known"]
OPENING = ["expected_gap", "quote_gap", "open_gap"]  # 後兩項只會看到一項；相加就是對下次開盤跳空的最佳估計
LEFT = "overnight_left"
OVERNIGHT = ["expected_gap", "expected_day", LEFT]
STAGES = ["opens", "closes"]  # 提早預測：比本市場早開盤的來源還沒開盤；連其他市場的收盤都還沒有
EARLIER = [f"{name}_before_{stage}" for stage in STAGES for name in OVERNIGHT]  # OVERNIGHT 在提早預測時的值，只在訓練與評估時使用


def clean(bars):
    """去除停牌與異常列；長期停牌或價格斷點之後另起一段，樣本不得跨段。"""
    good = (bars[PRICE_COLUMNS] > 0).all(axis=1) & (bars.volume > 0)
    good &= (bars.high >= bars[["open", "close"]].max(axis=1)) & (bars.low <= bars[["open", "close"]].min(axis=1))
    frame = bars.loc[good, [*PRICE_COLUMNS, "volume"]].astype(float)
    frame["amount"] = frame.volume * frame[PRICE_COLUMNS].mean(axis=1)
    jump = np.log(frame.close).diff().abs() > MAX_JUMP
    gap = frame.index.to_series().diff().dt.days > MAX_GAP_DAYS
    frame["segment"] = (jump | gap).cumsum()
    return frame


def opening_gap(frame):
    """每天開盤相對前一個收盤的漲跌；跨段的不算。"""
    return (np.log(frame.open) - np.log(frame.close.shift())).where(frame.segment == frame.segment.shift())


def session_move(days, following, close, lag):
    """其他市場在本市場 days 收盤後、following 開盤前走完的報酬；沒有新的收盤是 NaN。lag=1 代表它同日期的收盤落在本市場隔天。"""
    logc, shift = np.log(close.dropna()), pd.Timedelta(days=lag)
    since, until = days - shift, following - shift
    new = logc.index.searchsorted(until, side="right") > logc.index.searchsorted(since, side="right")
    return np.where(new, logc.asof(until).to_numpy() - logc.asof(since).to_numpy(), np.nan)


def opening_move(days, following, bars):
    """比本市場早開盤的來源，從 days 收盤到 following 開盤的報酬；當天沒有開盤價時只算到前一個收盤，連新的收盤都沒有是 NaN。"""
    opened = np.log(bars.open.reindex(following).to_numpy()) - np.log(bars.close.dropna()).asof(days).to_numpy()
    return np.where(np.isnan(opened), session_move(days, following - pd.Timedelta(days=1), bars.close, 0), opened)


def around_close(quotes, ret):
    """收盤前後的價格，都相對收盤價；ret：現股每日的對數漲跌。

    after：美股盤後最後一筆；before：台股收盤集合競價以前的最後一筆。
    lead：台股期貨到 13:45 結算時，比 13:30 收盤的現股多走了多少；由每日漲跌的差累計，扣掉前一週平均的價差。
    """
    quotes = quotes.reindex(ret.index)
    lead = (quotes.settle - ret).cumsum()
    lead -= lead.shift().rolling(WEEK, min_periods=2).mean()
    return pd.DataFrame(dict(after=quotes.after, before=quotes.before, lead=lead))


def market_state(market, load=bars_for, following=None, quotes=quotes_for, so_far=None):
    """到下個交易日的天數、大盤當日漲跌，大盤的報價（quote）、收盤後的走勢（after、lead）與下次開盤（open），和其他市場的隔夜走勢。

    走勢除以自己近 120 日標準差的平方根；另一半由個股的波動換算，介於同單位報酬與各自標準化之間。休市或還沒走完的是 NaN。
    load、quotes：依代號讀取日 K 與報價；following：下一個交易日，省略時取最後一天之後的平日。
    so_far：今天還沒走完的市場到現在的漲跌，只有預測指令需要。
    """
    settings = CFG["markets"][market]
    bars = load(settings["calendar"])
    close = bars.close.dropna()
    days = close.index
    following = pd.DatetimeIndex([*days[1:], following or days[-1] + pd.offsets.BDay()])
    own, seen = np.log(close).diff(), quotes(settings["calendar"])
    moves = {"quote": seen.move.reindex(following).to_numpy(), "own": own} | dict(around_close(seen, own)[["after", "lead"]])
    moves["open"] = np.log(bars.open.reindex(following).to_numpy() / close)
    moves |= {n: session_move(days, following, load(n).close, settings["close_lag"]) for n in settings["closes"]}
    moves |= {n: opening_move(days, following, load(n)) for n in settings["opens"]}
    moves = pd.DataFrame(moves, index=days)
    for name, move in (so_far or {}).items():
        moves.loc[days[-1], name] = move
    moves = moves / np.sqrt(moves.shift().rolling(120, min_periods=60).std())
    return pd.DataFrame(dict(days_to_next=(following - days).days, index_return=own), index=days).join(moves)


def moments(moves, realized):
    """每一天以前已實現的走勢之間、走勢與漲跌之間的平均乘積，越久以前權重越小；紀錄還太少時是 0，預期也就是 0。"""
    known = np.isfinite(realized)
    z, y, k = np.where(known[:, None], np.nan_to_num(moves), 0.0), np.where(known, realized, 0.0), moves.shape[1]
    products = (z[:, :, None] * z[:, None, :]).reshape(len(z), -1)
    today = np.concatenate([products, z * y[:, None], known[:, None]], axis=1)
    past, decay = np.zeros_like(today), 0.5 ** (1 / MEMORY)
    for t in range(1, len(z)):
        past[t] = decay * past[t - 1] + today[t - 1]
    count = past[:, -1:]
    mean = np.where(count < MIN_HISTORY, 0.0, past[:, :-1] / np.maximum(count, 1))
    return mean[:, : k * k].reshape(-1, k, k), mean[:, k * k :]


def ridge(past, moves):
    """依 past 的反應，由當天看得到的走勢（看不到的是 NaN）預期的漲跌，與這個預期平常的變異有多大。"""
    (gram, cross), seen = past, np.isfinite(moves)
    pairs = seen[:, :, None] & seen[:, None, :]
    weight = np.linalg.solve(gram * pairs + PENALTY * np.eye(seen.shape[1]), (cross * seen)[..., None])[..., 0]
    return (np.nan_to_num(moves) * weight).sum(axis=1), np.einsum("ti,tij,tj->t", weight, gram, weight)


def reaction(moves, realized, news):
    """過去對隔夜走勢的反應，供 ridge 使用；第 t 日只用 t 日以前已實現的結果。

    先估計一次，再把偏離預期超過 news 倍波動的漲跌拉回來重估，係數才不會被少數個股消息左右。
    """
    expected, _ = ridge(moments(moves, realized), moves)
    return moments(moves, expected + (realized - expected).clip(-news, news))


def price_features(frame, state):
    logc, logo = np.log(frame.close), np.log(frame.open)
    ret, gap, body = logc.diff(), logo - logc.shift(), logc - logo
    spread, index = np.log(frame.high / frame.low), state.index_return
    vol = {n: ret.rolling(n).std().clip(lower=MIN_VOL) for n in (5, 20, 60)}
    unit = vol[20]
    out = {f"vol{n}": np.log(v) for n, v in vol.items()}
    out |= {f"mom{n}": (logc - logc.shift(n)) / (unit * n**0.5) for n in (1, 5, 20, 60, 120)}
    out |= {f"range{n}": spread.rolling(n).mean() / unit for n in (1, 5, 20)}
    out |= {f"gap{n}": gap.abs().rolling(n).mean() / unit for n in (5, 60)}
    low, high = frame.low.rolling(120).min(), frame.high.rolling(120).max()
    out["position"] = (frame.close - low) / (high - low)

    edges, width = frame[["open", "close"]], (frame.high - frame.low).where(lambda w: w > 0)
    out["close_place"] = ((2 * frame.close - frame.high - frame.low) / width).fillna(0)
    out["upper"] = np.log(frame.high / edges.max(axis=1)) / unit
    out["lower"] = np.log(edges.min(axis=1) / frame.low) / unit
    out["gap"], out["body"], out["body_before"] = gap / unit, body / unit, (body / unit).shift()

    beta = ret.rolling(120).cov(index) / index.rolling(120).var()
    rest = ret - beta * index
    out["beta"], out["market_corr"] = beta, ret.rolling(120).corr(index)
    out |= {f"rest{n}": rest.rolling(n).sum() / (unit * n**0.5) for n in (1, 5)}
    return pd.DataFrame(out, index=frame.index)


def overnight_features(frame, state, quotes, unit, market, late=()):
    """依其他市場的隔夜走勢與自己收盤前後的價格預期的跳空與漲跌，以及開盤前報價或實際開盤價帶來的修正。

    看不到的來源（休市、還沒開市）不參與，改由看得到的推估。
    late：今天還沒走完的來源；已經有的漲跌先拿來預期，但仍算在還不知道的部分。
    沒有個股報價時由大盤與其他股票的報價推估；有的時候以個股報價為主，再依它過去的誤差與新鮮程度向推估值靠攏。
    台股的期貨報價相對的是 13:45 的結算價，還要用 before 與 lead 換算回收盤價。
    """
    logc, logo = np.log(frame.close), np.log(frame.open)
    following = frame.index + pd.to_timedelta(state.days_to_next, unit="D")
    own, peer, opened = (quotes[name].reindex(following).to_numpy() / unit.to_numpy() for name in ("move", "peer", "open"))
    moves = state.drop(columns=STATE).div(np.sqrt(unit), axis=0).clip(-CLIP, CLIP)
    around = around_close(quotes, logc.diff()).div(unit, axis=0).clip(-CLIP, CLIP)
    age = np.nan_to_num(quotes.age.reindex(following).to_numpy())
    fresh = STALE / (STALE + age)
    others = moves.drop(columns=["quote", "open"]).join(QUOTE_WEIGHT * around, rsuffix="_own")
    closes, opens, coming = (others.columns.isin(names) for names in (*map(CFG["markets"][market].get, ("closes", "opens")), late))
    hidden = {"": coming, "_before_opens": opens, "_before_closes": opens | closes}
    others = others.to_numpy()
    quoted = np.column_stack([moves.quote, peer.clip(-CLIP, CLIP)])
    has_own = np.isfinite(own)
    known = has_own | np.isfinite(quoted).any(axis=1)
    same, out = frame.segment == frame.segment.shift(-1), {}
    for name, move in dict(gap=logo - logc.shift(), day=logc.diff()).items():
        realized = (move.shift(-1) / unit).where(same).clip(-CLIP, CLIP).to_numpy()
        past = reaction(others, realized, NEWS)
        _, whole = ridge(past, np.where(coming, np.nan_to_num(others), others))
        for stage, unseen in hidden.items():
            out[f"expected_{name}{stage}"], size = ridge(past, np.where(unseen, np.nan, others))
            if name == "gap":
                out[f"{LEFT}{stage}"] = np.sqrt((whole - size).clip(0))
        expected, _ = ridge(past, others)
        out[f"expected_{name}"] = expected
        wider = np.column_stack([others, QUOTE_WEIGHT * quoted])
        inferred, _ = ridge(reaction(wider, realized, QUOTED_NEWS), wider)
        ahead = np.where(has_own, own - inferred, 0)
        doubts = QUOTE_WEIGHT * np.column_stack([ahead, ahead * (1 - fresh), around[["before", "lead"]].fillna(0).mul(has_own, axis=0)])
        corrected = own + ridge(reaction(doubts, realized - own, QUOTED_NEWS), doubts)[0]
        out[f"quote_{name}"] = np.where(known, np.where(has_own, corrected, inferred) - expected, 0)
    out |= dict(quote_market=moves.quote.fillna(0), quote_known=known, quote_own=has_own * fresh)
    started = np.isfinite(opened) & moves.open.notna().to_numpy()
    out["open_gap"] = np.where(started, opened - out["expected_gap"], 0)
    out |= dict(open_market=np.where(started, moves.open, 0), open_known=started)
    return pd.DataFrame(out, index=frame.index, dtype=float)


def limit_features(frame, market, unit):
    """台股漲跌停：距離上限的空間、當日鎖住漲停（1）或跌停（−1）、近 20 日觸及的比例。"""
    names = ["limit_room", "limit_locked", "limit_share"]
    if market != "TW":
        return pd.DataFrame(0.0, index=frame.index, columns=names)
    cap = pd.Series(np.where(frame.index >= "2015-06-01", 0.10, 0.07), index=frame.index)
    change = frame.close.pct_change()
    touched = change.abs() > 0.97 * cap
    at_edge = np.isclose(frame.close, frame.high.where(change > 0, frame.low), rtol=1e-4)
    return pd.DataFrame(
        dict(zip(names, [np.log(cap / unit), (touched & at_edge) * np.sign(change), touched.rolling(20).mean()]))
    )


def reactions(reports, days, market):
    """每次財報影響到的第一個交易日在 days 的位置（at）、是否在前一晚就公布（early）、壓縮後的盈餘意外（surprise）。

    美股收盤後公布的算下一個交易日。台股的公布時間不夠準，一律等當天結束才算知道。
    """
    local = reports.time.dt.tz_convert(CFG["markets"][market]["zone"]).dt.tz_localize(None)
    early = (local.dt.hour >= 16) | (market == "TW")
    at = days.searchsorted(local.dt.normalize() + pd.to_timedelta(early.astype(int), unit="D"))
    surprise = np.sign(reports.surprise) * np.log1p(reports.surprise.abs() / 10)
    table = pd.DataFrame(dict(at=at, early=early, surprise=surprise.fillna(0)))
    return table[table["at"].between(1, len(days) - 1)].drop_duplicates("at", keep="last")


def report_features(reports, frame, unit, market, following):
    """財報：下一個交易日、一週內或一個月內是否公布、過去公布後的平均幅度、是否剛公布，與最近兩次的盈餘意外。

    台股只有「下次開盤前已經公布」算下一個交易日；歷史資料看不出當時排定的日期，不看更早的。
    following：下一個交易日；排定的財報可能落在行情終點之後。
    """
    ahead = pd.bdate_range(following, periods=WEEK)
    events, today = reactions(reports, frame.index.append(ahead), market), np.arange(len(frame))
    at, scheduled = events["at"].to_numpy(), market != "TW"
    after = np.searchsorted(at, today, side="right")
    until, since = np.append(at, 10**6)[after] - today, today - np.append(-(10**6), at)[after]
    move, past = (np.log(frame.close).diff() / unit).abs().to_numpy(), at[at < len(frame)]
    size = pd.Series(move[past], index=past).rolling(8, min_periods=2).mean().reindex(today).ffill()
    size = np.log(size.fillna(2.0).clip(0.3, 15)).to_numpy()
    soon, week = until == 1, scheduled & (until > 1) & (until <= WEEK)
    day, near, far = frame.index, *(pd.Timedelta(days=d) for d in SEASON)
    guess = frame.index[past] + pd.Timedelta(days=YEAR)
    guess = guess.append(pd.DatetimeIndex(["2200-01-01"]))[np.searchsorted(guess, day + near, side="right")]
    month = scheduled & (guess <= day + far) & (since > far.days)
    coming, last = np.append(events.surprise * events.early, 0)[after], np.append(0, events.surprise)[after]
    return pd.DataFrame(
        dict(
            report_next=soon, report_next_size=soon * size, report_week=week, report_week_size=week * size,
            report_month=month, report_month_size=month * size,
            report_today=since == 0, report_recent=(since > 0) & (since <= WEEK),
            surprise_next=soon * coming, surprise_last=last * 0.5 ** (since / FADE),
        ), index=frame.index, dtype=float,
    )  # fmt: skip


def disposition_features(held, days, following):
    """台股處置：下一個交易日撮合間隔多久（held_next）、還剩幾天（held_left）、是否剛要恢復正常（held_ends），與今天、近 20 日是否在處置。

    只用當天已公布的處置；沒有處置時都是 0。
    """
    ahead, today, left = np.zeros((3, len(days)))
    for case in held.itertuples():
        size = np.log1p(case.minutes) / np.log1p(SLOWEST)
        known = (days >= case.announced) & (following >= case.start) & (following <= case.end)
        ahead[known] = size
        left[known] = np.busday_count(following[known].to_numpy("datetime64[D]"), np.datetime64(case.end, "D")) + 1
        today[(days >= case.start) & (days <= case.end)] = size
    now = pd.Series(today > 0, days, dtype=float)
    share = now.rolling(20, min_periods=1).mean()
    return pd.DataFrame(dict(held_next=ahead, held_left=left / 10, held_ends=today * (ahead == 0), held_now=now, held_share=share))


def features(frame, state, market, reports, quotes, held, late=()):
    """所有數值輸入；兩個市場的欄位相同。

    reports：歷來財報的公布時間（time，UTC）與盈餘意外（surprise，%）。
    held：台股的處置紀錄，由先公布的到後公布的；美股是空表。
    quotes：自己的報價（move）與距今時間（age）、收盤前後的價格（before、after、settle）、
        其他股票報價推估的跳空（peer）、實際開盤的跳空（open）。
    late：今天還沒走完的其他市場，只有預測指令需要。
    """
    state = state.reindex(frame.index)
    price = price_features(frame, state)
    unit = np.exp(price.vol20)
    following = frame.index + pd.to_timedelta(state.days_to_next.fillna(1).to_numpy(), unit="D")
    parts = [
        state[["days_to_next"]], price, limit_features(frame, market, unit), disposition_features(held, frame.index, following),
        report_features(reports, frame, unit, market, following[-1]), overnight_features(frame, state, quotes, unit, market, late),
    ]  # fmt: skip
    return pd.concat(parts, axis=1)
