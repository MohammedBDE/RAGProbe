"""The Claude provider against a scripted HTTP transport. Nothing leaves the process."""

import json

import anthropic
import httpx2
import pytest

from ragprobe.config import JudgeConfig, Pricing
from ragprobe.errors import ConfigError, JudgeError
from ragprobe.judge import create_judge
from ragprobe.judge.claude import ClaudeProvider
from ragprobe.judge.prompts import CorrectnessVerdict

GOOD = '{"reason": "same", "verdict": "correct"}'


def message(text=GOOD, stop_reason="end_turn"):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 7},
    }


@pytest.fixture
def make_provider():
    requests = []

    def build(*replies):
        queue = list(replies)

        def handler(request):
            requests.append(request)
            status, body = queue.pop(0)
            return httpx2.Response(status, json=body)

        client = anthropic.Anthropic(
            api_key="test",
            max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        )
        return ClaudeProvider("claude-opus-5-6", "low", client)

    build.requests = requests
    return build


def test_requests_a_schema_constrained_verdict(make_provider):
    reply = make_provider((200, message())).complete("rules", "input", CorrectnessVerdict)
    assert reply.verdict.verdict == "correct"
    assert (reply.input_tokens, reply.output_tokens) == (12, 7)

    body = json.loads(make_provider.requests[0].content)
    assert body["model"] == "claude-opus-5-6"
    assert body["system"] == "rules"
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"


def test_malformed_reply_is_asked_again_once(make_provider):
    provider = make_provider((200, message("{oops")), (200, message()))
    assert provider.complete("s", "u", CorrectnessVerdict).verdict.verdict == "correct"

    provider = make_provider((200, message("{oops")), (200, message("{oops")))
    with pytest.raises(JudgeError, match="schema"):
        provider.complete("s", "u", CorrectnessVerdict)


def test_refusal_is_an_error_not_a_score(make_provider):
    with pytest.raises(JudgeError, match="refusal"):
        make_provider((200, message(stop_reason="refusal"))).complete("s", "u", CorrectnessVerdict)


def test_api_errors_become_judge_errors(make_provider):
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    with pytest.raises(JudgeError, match="529"):
        make_provider((529, error)).complete("s", "u", CorrectnessVerdict)


@pytest.mark.parametrize(("status", "text"), [(401, "ANTHROPIC_API_KEY"), (404, "not found")])
def test_check_explains_setup_problems(make_provider, status, text):
    error = {"type": "error", "error": {"type": "x", "message": "no"}}
    with pytest.raises(ConfigError, match=text):
        make_provider((status, error)).check()


def test_prices_follow_the_model_unless_configured(storage, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    custom = Pricing(input_per_mtok=1, output_per_mtok=1)
    assert create_judge(JudgeConfig(), storage).pricing.output_per_mtok == 20
    assert create_judge(JudgeConfig(pricing=custom), storage).pricing == custom
    assert create_judge(JudgeConfig(model="unknown-model"), storage).pricing is None
