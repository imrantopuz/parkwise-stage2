"""Thin HTTP client for the FastAPI backend (kept free of Streamlit so it can be unit-tested)."""
from __future__ import annotations

import httpx


class ApiError(RuntimeError):
    pass


class ChatClient:
    def __init__(self, base_url: str, timeout: float = 300.0, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            r = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(f"API not reachable at {self.base_url}: {exc}") from exc
        if r.status_code >= 400:
            detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
            raise ApiError(f"API error {r.status_code}: {detail}")
        return r.json()

    def health(self) -> dict:
        return self._request("GET", "/health")

    def chat(self, session_id: str, message: str, provider: str | None = None) -> dict:
        payload = {"session_id": session_id, "message": message}
        if provider:
            payload["provider"] = provider
        return self._request("POST", "/chat", json=payload)

    def notifications(self, session_id: str) -> list[str]:
        """Administrator decisions for this chat session that arrived since the last call."""
        return self._request("GET", f"/chat/{session_id}/notifications", timeout=10)["notifications"]

    # ------------------------------------------------------------ administrator
    def approvals(self, token: str, status: str | None = None) -> list[dict]:
        params = {"status": status} if status else {}
        return self._request("GET", "/admin/approvals", params=params, headers={"X-Admin-Token": token})["requests"]

    def decide(self, token: str, reference: str, action: str, reason: str | None = None) -> dict:
        return self._request("POST", f"/admin/approvals/{reference}/decision", headers={"X-Admin-Token": token},
                             json={"action": action, "reason": reason or None})

    def admin_chat(self, token: str, session_id: str, message: str) -> str:
        return self._request("POST", "/admin/agent", headers={"X-Admin-Token": token},
                             json={"session_id": session_id, "message": message})["answer"]
