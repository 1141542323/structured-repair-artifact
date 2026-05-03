# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests


@dataclass
class ServiceResult:
    output_text: str
    latency_sec: float
    raw_response: Dict[str, Any]
    ok: bool
    error: Optional[str] = None


class OpenAIServiceBackend:
    def __init__(
        self,
        base_url: str,
        endpoint: str,
        model_name: str,
        temperature: float = 0.0,
        max_tokens: int = 256,
        timeout: int = 600,
    ):
        self.base_url = base_url.rstrip("/")
        self.endpoint = endpoint
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def _build_completion_payload(self, prompt: str) -> Dict[str, Any]:
        return {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

    def _build_chat_payload(self, prompt: str) -> Dict[str, Any]:
        return {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

    def generate(self, prompt: str) -> ServiceResult:
        """Generate text via an OpenAI-compatible service endpoint.

        The backend supports both ``/completions`` and
        ``/chat/completions`` request/response schemas and will retry on
        a 404 by switching to the sibling endpoint.

        Args:
            prompt: User prompt sent to the backend service.

        Returns:
            The service result, including the selected endpoint in the
            raw response on success.
        """
        t0 = time.time()
        errors = []
        try:
            endpoints = self._candidate_endpoints()
            for endpoint in endpoints:
                url = self.base_url + endpoint
                payload = (
                    self._build_chat_payload(prompt)
                    if endpoint.endswith("/chat/completions")
                    else self._build_completion_payload(prompt)
                )
                try:
                    resp = requests.post(url, json=payload, timeout=self.timeout)
                    resp.raise_for_status()
                    data = resp.json()
                    choices = data.get("choices", [])
                    if not choices:
                        raise RuntimeError(f"No choices returned: {data}")
                    data["_used_endpoint"] = endpoint
                    return ServiceResult(
                        output_text=self._extract_text(data),
                        latency_sec=time.time() - t0,
                        raw_response=data,
                        ok=True,
                    )
                except requests.HTTPError as e:
                    errors.append(repr(e))
                    if e.response is None or e.response.status_code != 404:
                        break
                except Exception as e:
                    errors.append(repr(e))
                    break
        except Exception as e:  # pragma: no cover - network/service errors
            errors.append(repr(e))
        return ServiceResult(
            output_text="",
            latency_sec=time.time() - t0,
            raw_response={},
            ok=False,
            error="; ".join(errors),
        )

    def _candidate_endpoints(self) -> list[str]:
        endpoints = [self.endpoint]
        if self.endpoint.endswith("/chat/completions"):
            endpoints.append(self.endpoint[: -len("/chat/completions")] + "/completions")
        elif self.endpoint.endswith("/completions"):
            endpoints.append(self.endpoint[: -len("/completions")] + "/chat/completions")
        return endpoints

    @staticmethod
    def _extract_text(data: Dict[str, Any]) -> str:
        choices = data.get("choices", [])
        if not choices:
            return ""
        first = choices[0]
        if "text" in first:
            return first.get("text", "")
        message = first.get("message") or {}
        return message.get("content", "")
