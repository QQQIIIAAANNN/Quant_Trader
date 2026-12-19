import pandas as pd

from research.ablation import choose_ranking


def test_ranking_selection_only_uses_both_training_markets():
    rows = []
    for name, scores in {"full": (1., 1.), "no_chain_score": (.9, 3.), "no_chips": (1., 1.), "rs_only": (.7, .7)}.items():
        for market, score in zip(("TW", "US"), scores):
            rows.append(dict(period="in_sample", market=market, variant=name, sharpe=score))
            rows.append(dict(period="out_of_sample", market=market, variant=name, sharpe=50 if name == "rs_only" else 0))
    assert choose_ranking(pd.DataFrame(rows)) == "no_chips"
