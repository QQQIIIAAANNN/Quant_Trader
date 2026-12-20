def test_low_rank_adapter_updates_only_trainable_weights():
    torch = pytest.importorskip("torch")
    from research.trend.tune import fit
    torch.manual_seed(19)
    norm = torch.nn.LayerNorm(8)
    weights = norm.weight.detach().clone()
    y, g = torch.randn(64, 8), torch.randn(64, 16)
    head = fit(norm, y, g, (y[:, 0] > 0).float(), 4)
    assert torch.equal(weights, norm.weight)
    assert torch.count_nonzero(head.adapter[-1].weight) > 0
    assert torch.isfinite(head(y, g)).all()
