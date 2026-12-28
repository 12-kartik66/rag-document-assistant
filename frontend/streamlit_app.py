"""Web interface for the API. Start with: streamlit run frontend/streamlit_app.py"""

import json
import os
from urllib.parse import quote

import requests
import streamlit as st
from ui import TITLE, BackendError, render

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")


class ApiBackend:
    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        try:
            response = requests.request(method, f"{API_URL}{path}", **kwargs)
        except requests.RequestException as e:
            raise BackendError(f"Could not reach the API at {API_URL}. Is it running?") from e
        if not response.ok:
            try:
                detail = response.json()["detail"]
            except (ValueError, KeyError, TypeError):
                detail = None
            raise BackendError(
                detail if isinstance(detail, str) else f"The API returned error {response.status_code}."
            )
        return response

    def documents(self) -> list[str]:
        documents = self._request("GET", "/documents", timeout=30).json()["documents"]
        return [document["name"] for document in documents]

    def ingest(self, name: str, data: bytes) -> int:
        files = {"file": (name, data)}
        return self._request("POST", "/documents", files=files, timeout=900).json()["chunks"]

    def delete(self, name: str):
        self._request("DELETE", f"/documents/{quote(name, safe='')}", timeout=60)

    def stream(self, question: str, k: int, sources: list[str] | None):
        body = {"question": question, "k": k, "sources": sources}
        with self._request("POST", "/ask/stream", json=body, stream=True, timeout=300) as response:
            try:
                for line in response.iter_lines():
                    if not line.startswith(b"data: "):
                        continue
                    event = json.loads(line[6:])
                    if event["type"] == "error":
                        raise BackendError(event["message"])
                    yield event
            except requests.RequestException as e:
                raise BackendError("The connection to the API was lost.") from e


if __name__ == "__main__":
    st.set_page_config(page_title=TITLE, layout="wide")
    render(ApiBackend())
