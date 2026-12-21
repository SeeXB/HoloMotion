"""Keep SDK credentials and raw provider responses out of logs."""

import asyncio
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from typing import Literal

from dotenv import dotenv_values
from openai import AsyncOpenAI
from pydantic import ValidationError

from holomotion.src.agent.io import append, encoded
from holomotion.src.agent.policy import Strict


class Probe(Strict):
    status: Literal["ready"]
    check: int


class ServiceError(Exception):
    pass


def settings(repo):
    cfg = {}
    for path in (repo / ".env", repo / ".env.v11"):
        if path.exists():
            cfg.update(
                {
                    k: v
                    for k, v in dotenv_values(path, interpolate=False).items()
                    if v and k.startswith(("OPENAI_", "LLM_"))
                }
            )
    cfg.update(
        {
            k: v
            for k, v in os.environ.items()
            if v and k.startswith(("OPENAI_", "LLM_"))
        }
    )
    for suffix in ("API_KEY", "BASE_URL", "MODEL"):
        k = "LLM_" + suffix
        cfg[k] = cfg.get(k) or cfg.get("OPENAI_" + suffix)
        if not cfg[k]:
            raise ValueError("Missing " + k)
    return cfg


def parse(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    return json.loads(
        re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", text)
    )


class Client:
    def __init__(self, repo, log):
        for key in ("openai", "httpx", "httpcore", "dotenv.main"):
            logging.getLogger(key).disabled = True
        c = settings(repo)
        self.model = c["LLM_MODEL"]
        self.provider = c.get("LLM_PROVIDER", "qwen")
        self.log = log
        self.key = c["LLM_API_KEY"]
        self.timeout = float(c.get("LLM_TIMEOUT_SECONDS", 60))
        self.retries = int(c.get("LLM_MAX_RETRIES", 2))
        self.native = c.get("LLM_TOOL_MODE", "auto") != "json"
        self.structured = c.get("LLM_RESPONSE_FORMAT", "auto") != "text"
        self.temperature = float(c.get("LLM_TEMPERATURE", 0.2))
        self.limit = int(c.get("LLM_MAX_OUTPUT_TOKENS", 4096))
        self.extra = json.loads(c.get("LLM_EXTRA_BODY", "{}"))
        if set(self.extra) - {
            "enable_thinking",
            "thinking",
            "thinking_budget",
            "chat_template_kwargs",
            "reasoning_effort",
        }:
            raise ValueError("Unsupported provider extension")
        self.sdk = AsyncOpenAI(
            base_url=c["LLM_BASE_URL"]
            .rstrip("/")
            .removesuffix("/chat/completions"),
            api_key=self.key,
            timeout=self.timeout,
            max_retries=0,
        )

    async def close(self):
        await self.sdk.close()

    async def request(
        self, messages, *, tools=None, step=0, round_id=0, context=None
    ):
        for attempt in range(self.retries + 3):
            mode = (
                "native"
                if tools and self.native
                else "json"
                if self.structured
                else "text"
            )
            msgs = messages
            if tools and not self.native:
                msgs = [
                    dict(
                        role="system",
                        content=(
                            "Use ONE JSON object "
                            '{"tool":"name","arguments":{...}} per call. '
                            "Available tools: "
                        )
                        + encoded(tools),
                    )
                ] + messages
            args = dict(
                model=self.model,
                messages=msgs,
                temperature=self.temperature,
                max_tokens=self.limit,
                extra_body=self.extra,
            )
            if mode == "native":
                args.update(tools=tools, tool_choice="auto")
            elif mode == "json":
                args.update(response_format=dict(type="json_object"))
            if self.key in encoded(args):
                raise ServiceError("RedactionGuard")
            if context and len(encoded(args)) > context:
                raise ServiceError("ContextLimit")
            t = time.monotonic()
            event = dict(
                model=self.model,
                provider=self.provider,
                step=step,
                round=round_id,
                attempt=attempt,
                requested_at=datetime.now(timezone.utc).isoformat(),
                protocol=mode,
                schema="no_response",
            )
            try:
                raw = await asyncio.wait_for(
                    self.sdk.chat.completions.create(**args), self.timeout
                )
                usage = raw.usage
                event.update(
                    latency_s=round(time.monotonic() - t, 3),
                    input_tokens=getattr(usage, "prompt_tokens", None),
                    output_tokens=getattr(usage, "completion_tokens", None),
                )
                m = raw.choices[0].message
                if self.key in m.model_dump_json():
                    raise ServiceError("RedactionGuard")
                return m, event
            except Exception as exc:
                code = getattr(exc, "status_code", None)
                event.update(
                    latency_s=round(time.monotonic() - t, 3),
                    error=type(exc).__name__,
                    status=code,
                )
                append(self.log, event)
                if code in (400, 404, 422, 501) and mode == "native":
                    self.native = False
                elif code in (400, 404, 422, 501) and mode == "json":
                    self.structured = False
                elif (
                    code in (400, 401, 403, 404, 422)
                    or isinstance(exc, ServiceError)
                    or attempt >= self.retries
                ):
                    raise ServiceError(
                        f"{type(exc).__name__} HTTP {code}"
                    ) from None
                else:
                    await asyncio.sleep(min(5, 2**attempt))
        raise ServiceError("ProtocolUnavailable")

    async def probe(self):
        m, e = await self.request(
            [
                dict(
                    role="user",
                    content=(
                        "API connectivity test. Return only JSON with "
                        'status "ready" and check equal to 17 + 3 (integer).'
                    ),
                )
            ]
        )
        try:
            value = Probe.model_validate(parse(m.content))
            if value.check != 20:
                raise ValueError
            e["schema"] = "ok"
        except (ValueError, TypeError):
            e["schema"] = "invalid"
            raise ServiceError("Connection returned invalid JSON") from None
        finally:
            append(self.log, e)
        return e

    async def decide(self, box):
        messages = box.prompt()
        defs = box.schemas()
        left = box.cfg["max_tool_calls"]
        for i in range(box.cfg["max_rounds"]):
            if left <= 0:
                break
            m, e = await self.request(
                messages,
                tools=defs,
                step=box.step,
                round_id=i,
                context=box.cfg["max_context_chars"],
            )
            calls = m.tool_calls or []
            e["tools"] = []
            try:
                if calls:
                    entries = [
                        (call.id, call.function.name, call.function.arguments)
                        for call in calls
                    ]
                else:
                    raw = parse(m.content)
                    if not isinstance(raw, dict):
                        raise ValueError
                    if "decision_id" in raw:
                        raw = dict(tool="apply_transfer_policy", arguments=raw)
                    entries = [(None, raw["tool"], encoded(raw["arguments"]))]
                if not entries or len(entries) > left:
                    raise ValueError
                left -= len(entries)
                if calls:
                    messages.append(
                        dict(
                            role="assistant",
                            content=None,
                            tool_calls=[
                                dict(
                                    id=uid,
                                    type="function",
                                    function=dict(name=name, arguments=args),
                                )
                                for uid, name, args in entries
                            ],
                        )
                    )
                if (
                    any(name in box.actions for _, name, _ in entries)
                    and len(entries) > 1
                ):
                    raise ValueError("Call action separately")
                for uid, name, args in entries:
                    log = {
                        "name": name
                        if isinstance(name, str) and name in box.registry
                        else "invalid"
                    }
                    e["tools"].append(log)
                    try:
                        payload = json.loads(args)
                        answer = box.call(name, payload)
                        log["ok"] = True
                        log["input"] = payload
                        if name in box.actions:
                            e["schema"] = "ok"
                            e["decision"] = answer.model_dump()
                            return answer
                        result = encoded(answer.model_dump())
                        if len(result) > box.cfg["max_tool_chars"]:
                            result = encoded(
                                {
                                    "error": (
                                        "Too long. Narrow filters or lower "
                                        "limit."
                                    )
                                }
                            )
                    except (ValueError, KeyError, TypeError) as exc:
                        log["ok"] = False
                        if isinstance(exc, ValidationError):
                            error = [
                                (x["loc"], x["msg"])
                                for x in exc.errors(include_input=False)[:5]
                            ]
                        elif type(exc) is ValueError:
                            error = str(exc)[:180]
                        else:
                            error = "Invalid tool or arguments"
                        log["validation_error"] = error
                        result = encoded(dict(error=error))
                    if uid:
                        messages.append(
                            dict(role="tool", tool_call_id=uid, content=result)
                        )
                    else:
                        messages.extend(
                            [
                                dict(role="assistant", content=encoded(raw)),
                                dict(
                                    role="user",
                                    content="Tool result " + result,
                                ),
                            ]
                        )
                e["schema"] = (
                    "ok" if all(t["ok"] for t in e["tools"]) else "rejected"
                )
                if i >= box.cfg["max_rounds"] - 3 or left <= 2:
                    messages.append(
                        dict(
                            role="user",
                            content="Submit one complete valid action now.",
                        )
                    )
            except (ValueError, TypeError, KeyError):
                e["schema"] = "invalid"
                # Do not leave unmatched calls in the chat protocol.
                if calls and messages[-1].get("tool_calls"):
                    messages.pop()
                if not calls:
                    self.native = False
                messages.append(
                    dict(
                        role="user",
                        content=(
                            "Invalid output. Make one legal tool call, "
                            "separating queries from the final action."
                        ),
                    )
                )
            finally:
                append(self.log, e)
        raise ServiceError("NoValidAction")
