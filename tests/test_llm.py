"""The LLM client (row 2.1): request shape, retries, errors that never leak the key, .env parsing, provider switch. A local fake server stands in."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from smartarm.llm import LLMClient, LLMError, Provider, StubClient, load_env, provider_from_config

KEY = "sk-test-0123456789abcdef0123456789abcd"


class Server:
    """A fake chat endpoint: records requests, answers from a script of (status, body) pairs (the last one repeats)."""

    def __init__(self, script):
        self.script, self.seen = list(script), []
        outer = self

        class H(BaseHTTPRequestHandler):
            def _answer(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n)) if n else None
                outer.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body, "method": self.command})
                status, payload = outer.script[min(len(outer.seen) - 1, len(outer.script) - 1)]
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _answer

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def ok(text="hello"):
    return 200, {"model": "m1", "choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 10, "completion_tokens": 4}}


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", KEY)


def client(srv, **kw):
    prov = Provider("fake", srv.url, "m1", key_env="TEST_LLM_KEY", extra_body={"thinking": {"type": "disabled"}}, price_per_mtok=(1.0, 2.0))
    return LLMClient(prov, backoff=0.01, **kw)


def test_chat_sends_the_right_request_and_reads_the_reply(key):
    s = Server([ok("hi")])
    try:
        r = client(s).chat([{"role": "user", "content": "x"}], json_mode=True)
    finally:
        s.close()
    q = s.seen[0]
    assert q["path"] == "/v1/chat/completions" and q["auth"] == f"Bearer {KEY}"
    assert q["body"]["model"] == "m1" and q["body"]["response_format"] == {"type": "json_object"} and q["body"]["thinking"] == {"type": "disabled"}
    assert q["body"]["temperature"] == 0.0 and q["body"]["stream"] is False
    assert r.text == "hi" and (r.prompt_tokens, r.completion_tokens) == (10, 4) and abs(r.cost_usd - 18e-6) < 1e-12


def test_extra_body_can_be_switched_off_per_call(key):
    s = Server([ok()])
    try:
        client(s).chat([{"role": "user", "content": "x"}], extra_body={})
    finally:
        s.close()
    assert "thinking" not in s.seen[0]["body"]


def test_retries_rate_limits_and_server_errors_then_succeeds(key):
    s = Server([(429, {"error": "slow down"}), (503, {"error": "busy"}), ok("finally")])
    try:
        assert client(s).chat([{"role": "user", "content": "x"}]).text == "finally"
    finally:
        s.close()
    assert len(s.seen) == 3


def test_gives_up_after_the_retries(key):
    s = Server([(500, {"error": "down"})])
    try:
        with pytest.raises(LLMError) as e:
            client(s, retries=2).chat([{"role": "user", "content": "x"}])
    finally:
        s.close()
    assert e.value.status == 500 and len(s.seen) == 3


@pytest.mark.parametrize("status", [400, 401, 402])
def test_client_errors_are_not_retried_and_keep_their_status(key, status):
    s = Server([(status, {"error": {"message": "nope"}})])
    try:
        with pytest.raises(LLMError) as e:
            client(s).chat([{"role": "user", "content": "x"}])
    finally:
        s.close()
    assert e.value.status == status and len(s.seen) == 1


def test_the_key_never_appears_in_errors_or_repr(key):
    s = Server([(401, {"error": f"bad key {KEY}"})])
    try:
        c = client(s)
        with pytest.raises(LLMError) as e:
            c.chat([{"role": "user", "content": "x"}])
    finally:
        s.close()
    assert KEY not in str(e.value) and KEY not in repr(c) and "***" in str(e.value)


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    s = Server([ok()])
    try:
        with pytest.raises(LLMError, match="TEST_LLM_KEY"):
            client(s).chat([{"role": "user", "content": "x"}])
    finally:
        s.close()
    assert s.seen == []                                   # nothing was sent


def test_unreachable_server_is_an_llm_error():
    prov = Provider("down", "http://127.0.0.1:1/v1", "m", timeout=2)
    with pytest.raises(LLMError, match="cannot reach"):
        LLMClient(prov, retries=0).chat([{"role": "user", "content": "x"}])


def test_no_key_provider_sends_no_auth_header(monkeypatch):
    s = Server([ok()])
    try:
        LLMClient(Provider("local", s.url, "m1")).chat([{"role": "user", "content": "x"}])
    finally:
        s.close()
    assert s.seen[0]["auth"] is None


def test_model_list(key):
    s = Server([(200, {"data": [{"id": "a"}, {"id": "b"}]})])
    try:
        assert client(s).models() == ["a", "b"]
    finally:
        s.close()
    assert s.seen[0]["method"] == "GET" and s.seen[0]["path"] == "/v1/models"


def test_malformed_reply_is_an_error(key):
    s = Server([(200, {"oops": 1})])
    try:
        with pytest.raises(LLMError, match="without a message"):
            client(s).chat([{"role": "user", "content": "x"}])
    finally:
        s.close()


# ---- .env and config -------------------------------------------------------------------------
def test_env_file_quotes_comments_and_no_override(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# comment\nA_KEY="quoted"\nexport B_KEY=plain\n\nC_KEY=\'single\'\nD_KEY=pre-set\n', encoding="utf-8")
    monkeypatch.setenv("D_KEY", "from-shell")
    for k in ("A_KEY", "B_KEY", "C_KEY"):
        monkeypatch.delenv(k, raising=False)
    got = load_env(f)
    import os
    assert got["A_KEY"] == "quoted" and got["B_KEY"] == "plain" and got["C_KEY"] == "single"
    assert os.environ["A_KEY"] == "quoted" and os.environ["D_KEY"] == "from-shell"
    for k in ("A_KEY", "B_KEY", "C_KEY"):
        monkeypatch.delenv(k, raising=False)


def test_config_has_two_providers_and_the_switch_works(monkeypatch):
    monkeypatch.delenv("HEED_LLM_PROVIDER", raising=False)
    d = provider_from_config()
    assert d.name == "deepseek" and d.key_env == "DEEPSEEK_API_KEY" and d.base_url.startswith("https://")
    monkeypatch.setenv("HEED_LLM_PROVIDER", "ollama")
    o = provider_from_config()
    assert o.name == "ollama" and o.key_env == "" and "11434" in o.base_url
    assert provider_from_config(name="deepseek").name == "deepseek"                    # an explicit name beats the environment
    with pytest.raises(LLMError, match="unknown LLM provider"):
        provider_from_config(name="nope")


def test_stub_client_replays_and_records():
    s = StubClient(["one", "two"])
    assert [s.chat([{"role": "user", "content": str(i)}]).text for i in range(3)] == ["one", "two", "two"]
    assert len(s.calls) == 3
    with pytest.raises(LLMError):
        StubClient(LLMError("boom")).chat([])
