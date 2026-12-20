import math

from research.select_portfolio import decide, improves, qualifies


def stats(sharpe, calmar, drawdown):
    return {
        "IS": dict(sharpe=sharpe, calmar=calmar),
        "OOS": dict(sharpe=0.7, cagr=0.1, max_drawdown=drawdown),
    }


def test_gate_and_calmar_fallback():
    a, b = ("M",), ("M", "E1")
    first = stats(1.0, 0.5, -0.2)
    second = stats(1.2, 0.8, -0.21)
    assert qualifies(first) and not qualifies(second)
    assert decide({a: first, b: second}) == (a, True)
    first["OOS"]["max_drawdown"] = -0.23
    assert decide({a: first, b: second}) == (b, False)
    first["OOS"]["sharpe"] = math.nan
    assert not qualifies(first)
    assert decide({}) == ((), False)


def test_two_points_exact_and_no_oos_ranking():
    old = dict(sharpe=0.5, max_drawdown=-0.18)
    assert improves(old, dict(sharpe=0.4, max_drawdown=-0.16))
    assert not improves(old, dict(sharpe=0.5, max_drawdown=-0.161))
    a, b = ("M",), ("E1",)
    first = stats(1.0, 0.5, -0.2)
    second = stats(0.8, 0.6, -0.10)
    second["OOS"]["sharpe"] = 10
    assert decide({a: first, b: second}) == (a, True)
