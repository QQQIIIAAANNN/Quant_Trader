from quant_trader.llm import client


def test_local_override_allows_its_host_and_key(tmp_path, monkeypatch):
    local = tmp_path / "llm.local.yaml"
    local.write_text("base_url: http://lan-host:8080/v1\napi_key: k\nmodel: m\n", encoding="utf-8")
    monkeypatch.setattr(client, "LOCAL", local)
    cfg = client.load_config()
    assert cfg["model"] == "m"
    assert "lan-host" in cfg["allowed_hosts"]
    assert client.headers(cfg) == {"Authorization": "Bearer k"}


def test_committed_config_is_loopback_only(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "LOCAL", tmp_path / "missing.yaml")
    cfg = client.load_config()
    assert cfg["allowed_hosts"] == client.LOOPBACK
    assert client.headers(cfg) == {}


def test_remote_host_refused_without_local_override():
    cfg = dict(base_url="http://elsewhere:8080/v1", timeout=1, max_concurrency=1)
    try:
        client.Client(cfg).post({})
    except ValueError as exc:
        assert "允許" in str(exc)
    else:
        raise AssertionError("應拒絕未允許的主機")


def test_strip_reasoning_block_and_fence():
    text = "<think>先想一下\n{}</think>\n```json\n{\"a\": 1}\n```"
    assert client.strip_reasoning(text) == '{"a": 1}'
    assert client.strip_reasoning('{"a": 1}') == '{"a": 1}'
