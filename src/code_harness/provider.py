"""Small Chat Completions transport; credentials only come from environment."""
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, build_opener, HTTPRedirectHandler
from .budget import output_budget
from .stream_transport import json_response


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class ChatProvider:
    def __init__(self, config):
        self.config = config
        self.base = config["base_url"].rstrip("/")
        url = urlparse(self.base)
        if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("Model endpoint must be an HTTPS URL without credentials/query/fragment")
        self.key = os.environ.get(config.get("api_key_env", "SWISSAI_API_KEY"))
        if not self.key:
            raise ValueError("Set the API key environment variable named by api_key_env")
        self.opener = build_opener(NoRedirect())

    def _request(self, suffix, payload=None, deadline=None):
        deadline = deadline or time.monotonic() + 120
        for attempt in range(3):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Model request exceeded batch deadline")
            data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
            req = Request(self.base + suffix, data=data, headers={"Authorization": "Bearer " + self.key,
                          "Content-Type": "application/json"})
            try:
                return json_response(self.opener,req,deadline,self.config)
            except HTTPError as error:
                # Do not print provider bodies, request data, or Authorization headers.
                if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise RuntimeError("Model HTTP error " + str(error.code)) from None
                delay = min(2 ** attempt, max(0, deadline - time.monotonic()))
                time.sleep(delay)
            except URLError:
                raise RuntimeError("Model endpoint connection failed") from None
        raise RuntimeError("Model retries exhausted")

    def models(self):
        return [r["id"] for r in self._request("/models").get("data", [])]

    def completion_request(self, request, deadline):
        """Resolve the output budget locally, then issue exactly one generation.

        The estimate is a conservative heuristic, not a server token count.
        """
        if self.config.get("chat_template_kwargs"):
            request = dict(request, chat_template_kwargs=self.config["chat_template_kwargs"])
        cap,metadata=output_budget(request,self.config)
        self.last_output_budget=metadata
        actual={k:v for k,v in request.items() if not k.startswith('_harness_')}
        actual['max_tokens']=cap
        result = self._request("/chat/completions", actual, deadline)
        result["_harness_output_budget"] = metadata
        return result

    def complete(self, messages, tools, deadline):
        request = {"model": self.config["model"], "messages": messages,
                   "max_tokens": self.config.get("max_tokens", 4096),
                   "temperature": self.config.get("temperature", 0), "stream": False}
        if tools:
            request.update(tools=tools, tool_choice="auto")
        last = messages[-1] if messages else {}
        if (not tools and self.config.get("json_mode_on_repair", False) and last.get("role") == "user"
                and isinstance(last.get("content"), str)
                and last["content"].startswith("Your previous response did not satisfy the JSON action protocol.")):
            request["response_format"] = {"type": "json_object"}
        result = self.completion_request(request, deadline)
        choice = result["choices"][0]
        return {"message": choice["message"], "finish_reason": choice.get("finish_reason"),
                "usage": result.get("usage", {}), "model": result.get("model", self.config["model"]),
                "output_budget": result.get("_harness_output_budget"),
                "transport_timing": result.get("_harness_transport_timing")}
