import httpx
import pytest

from ui.client import ApiError, ChatClient


def _client(handler) -> ChatClient:
    return ChatClient("http://api", transport=httpx.MockTransport(handler))


def test_chat_sends_session_message_and_provider():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"], seen["body"] = request.url.path, request.read().decode()
        return httpx.Response(200, json={"answer": "hi", "intent": "static"})

    assert _client(handler).chat("s1", "hello", "gemini")["answer"] == "hi"
    assert seen["path"] == "/chat" and '"provider":"gemini"' in seen["body"].replace(" ", "")


def test_errors_are_reported_clearly():
    with pytest.raises(ApiError, match="API error 400: no key"):
        _client(lambda r: httpx.Response(400, json={"detail": "no key"})).chat("s", "m")

    def down(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ApiError, match="not reachable"):
        _client(down).health()


def test_admin_calls_send_the_token_and_parse_results():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers.get("x-admin-token"), request.url.query))
        if request.url.path == "/admin/approvals":
            return httpx.Response(200, json={"requests": [{"reference": "DP-000001"}]})
        if request.url.path.endswith("/decision"):
            return httpx.Response(200, json={"message": "DP-000001 approved."})
        if request.url.path == "/admin/agent":
            return httpx.Response(200, json={"answer": "1 request waiting"})
        return httpx.Response(200, json={"notifications": ["approved"]})

    c = _client(handler)
    assert c.approvals("tok", "pending") == [{"reference": "DP-000001"}]
    assert c.decide("tok", "DP-000001", "approve")["message"] == "DP-000001 approved."
    assert c.admin_chat("tok", "a", "list") == "1 request waiting"
    assert c.notifications("s1") == ["approved"]
    assert seen[0] == ("GET", "/admin/approvals", "tok", b"status=pending")
    assert seen[1][:3] == ("POST", "/admin/approvals/DP-000001/decision", "tok")


def test_admin_errors_are_reported():
    with pytest.raises(ApiError, match="401: Invalid admin token"):
        _client(lambda r: httpx.Response(401, json={"detail": "Invalid admin token"})).approvals("bad")
