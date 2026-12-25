import sys

import httpx
import pytest

from ragprobe.adapters import (
    CommandAdapter,
    HttpAdapter,
    PythonAdapter,
    create_adapter,
    parse_response,
)
from ragprobe.config import CommandAdapterConfig, HttpAdapterConfig, PythonAdapterConfig
from ragprobe.errors import AdapterError, ConfigError

URL = "http://app/ask"


def http_adapter(handler):
    return HttpAdapter(HttpAdapterConfig(type="http", url=URL), httpx.MockTransport(handler))


def command_adapter(tmp_path, code, timeout=30):
    script = tmp_path / "tool.py"
    script.write_text(code, encoding="utf-8")
    config = CommandAdapterConfig(
        type="command", command=[sys.executable, str(script)], timeout=timeout
    )
    return CommandAdapter(config)


def test_http_posts_the_question():
    def handler(request):
        return httpx.Response(200, json={"answer": request.read().decode()})

    assert "مرحبا" in http_adapter(handler).ask("مرحبا")["answer"]


@pytest.mark.parametrize(("status", "retryable"), [(500, True), (429, True), (404, False)])
def test_http_errors_say_whether_to_retry(status, retryable):
    with pytest.raises(AdapterError, match=str(status)) as caught:
        http_adapter(lambda request: httpx.Response(status, text="nope")).ask("q")
    assert caught.value.retryable is retryable


def test_http_timeout_and_connection_errors_are_retryable():
    for error in (httpx.ReadTimeout, httpx.ConnectError):

        def handler(request, error=error):
            raise error("boom")

        with pytest.raises(AdapterError) as caught:
            http_adapter(handler).ask("q")
        assert caught.value.retryable


def test_http_rejects_non_json():
    with pytest.raises(AdapterError, match="did not return JSON"):
        http_adapter(lambda request: httpx.Response(200, text="<html>")).ask("q")


def test_python_adapter_imports_from_a_path(tmp_path):
    (tmp_path / "sample_target.py").write_text(
        "def ask(q):\n    if q == 'bad': raise ValueError('no')\n    return {'answer': q}\n"
    )
    adapter = PythonAdapter(
        PythonAdapterConfig(type="python", target="sample_target:ask", path=str(tmp_path))
    )
    assert adapter.ask("hi") == {"answer": "hi"}
    with pytest.raises(AdapterError, match="ValueError: no"):
        adapter.ask("bad")


@pytest.mark.parametrize(
    "target", ["json", "json:", "missing_module_x:ask", "json:nope", "sys:path"]
)
def test_python_adapter_rejects_bad_targets(target):
    with pytest.raises(ConfigError):
        PythonAdapter(PythonAdapterConfig(type="python", target=target))


def test_command_round_trips_unicode(tmp_path):
    adapter = command_adapter(
        tmp_path,
        "import sys, json\n"
        "q = sys.stdin.buffer.read().decode('utf-8')\n"
        "print(json.dumps({'answer': q}, ensure_ascii=False))",
    )
    assert adapter.ask("שלום مرحبا") == {"answer": "שלום مرحبا"}


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("import sys; sys.exit('broken')", "code 1: broken"),
        ("print('not json')", "did not print JSON"),
    ],
)
def test_command_failures_are_explained(tmp_path, code, message):
    with pytest.raises(AdapterError, match=message):
        command_adapter(tmp_path, code).ask("q")


def test_command_timeout_is_retryable(tmp_path):
    with pytest.raises(AdapterError, match="did not finish") as caught:
        command_adapter(tmp_path, "import time; time.sleep(30)", timeout=0.5).ask("q")
    assert caught.value.retryable


def test_create_adapter_matches_the_config(tmp_path):
    config = PythonAdapterConfig(type="python", target="json:loads")
    assert isinstance(create_adapter(config), PythonAdapter)
    assert isinstance(create_adapter(HttpAdapterConfig(type="http", url=URL)), HttpAdapter)


def test_parse_response_ignores_extras_and_reports_missing_answer():
    response = parse_response({"answer": "a", "debug": 1, "contexts": [{"text": "t", "page": "3"}]})
    assert response.contexts[0].page == 3
    with pytest.raises(AdapterError, match="answer"):
        parse_response({"contexts": []})
