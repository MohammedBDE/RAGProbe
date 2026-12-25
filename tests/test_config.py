import json

import pytest

from ragprobe.config import CommandAdapterConfig, Pricing, load_target, redact
from ragprobe.errors import ConfigError

MINIMAL = "name: app\nadapter: {type: http, url: 'http://x/ask'}\n"


def write(tmp_path, text):
    path = tmp_path / "target.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_minimal_config_gets_defaults(tmp_path):
    config = load_target(write(tmp_path, MINIMAL)).config
    assert config.adapter.type == "http"
    assert config.launch is None
    assert config.k == 5
    assert config.execution.concurrency == 4


def test_adapter_type_selects_the_schema(tmp_path):
    text = "name: app\nadapter: {type: command, command: python cli.py}\n"
    assert isinstance(load_target(write(tmp_path, text)).config.adapter, CommandAdapterConfig)


def test_env_variables_are_expanded_but_never_stored(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_HOST", "private-host")
    loaded = load_target(
        write(tmp_path, "name: app\nadapter: {type: http, url: 'http://${APP_HOST}/ask'}\n")
    )
    assert loaded.config.adapter.url == "http://private-host/ask"
    assert "private-host" not in json.dumps(loaded.snapshot)


def test_missing_env_variable_is_named(tmp_path, monkeypatch):
    monkeypatch.delenv("NOPE", raising=False)
    path = write(tmp_path, "name: app\nadapter: {type: http, url: '${NOPE}'}\n")
    with pytest.raises(ConfigError, match="NOPE"):
        load_target(path)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("name: app\n", "adapter"),
        ("- a list\n", "mapping"),
        ("name: [unclosed\n", "Invalid YAML"),
        (MINIMAL + "typo: 1\n", "typo"),
        (MINIMAL.replace("name: app", "name: ../escape"), "name"),
    ],
)
def test_invalid_configs_are_explained(tmp_path, text, message):
    with pytest.raises(ConfigError, match=message):
        load_target(write(tmp_path, text))


def test_redact_hides_secrets_and_keeps_ordinary_settings():
    snapshot = redact(
        {
            "adapter": {"headers": {"X-Custom": "s1"}, "url": "https://user:s2@host/ask"},
            "launch": {"env": {"ANYTHING": "s3"}},
            "metadata": {"api_key": "s4", "max_tokens": 500, "model": "m"},
        }
    )
    text = json.dumps(snapshot)
    assert not any(secret in text for secret in ("s1", "s2", "s3", "s4"))
    assert snapshot["metadata"]["max_tokens"] == 500
    assert snapshot["metadata"]["model"] == "m"


def test_pricing_is_per_million_tokens():
    assert Pricing(input_per_mtok=2, output_per_mtok=10).cost(500_000, 100_000) == 2.0
