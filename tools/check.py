#!/usr/bin/env python3
"""Smoke tests against a running server: the key is enforced (if one is set), the model is listed, it answers,
reasoning lands in its own field, tool calls parse (also when streamed), images are read, and a rough
single-request decode speed. Python standard library only.

Usage: tools/check.py URL MODEL   (from the environment: API_KEY if the server has one, VISION=off to skip the image)
"""
import base64, json, os, struct, sys, time, urllib.error, urllib.request, zlib

URL, MODEL = sys.argv[1].rstrip("/"), sys.argv[2]
KEY = os.environ.get("API_KEY", "")
VISION = os.environ.get("VISION", "on") == "on"
failed = 0


def request(path, body=None, key=KEY):
    return urllib.request.Request(URL + path, method="POST" if body else "GET",
                                  data=json.dumps(body).encode() if body else None,
                                  headers={"Content-Type": "application/json",
                                           **({"Authorization": f"Bearer {key}"} if key else {})})


def call(path, body=None, timeout=600):
    with urllib.request.urlopen(request(path, body), timeout=timeout) as r:
        return json.load(r)


def chat(messages, effort="none", **extra):
    body = {"model": MODEL, "messages": messages, "max_tokens": 4096, "temperature": 0,
            "reasoning_effort": effort, **extra}
    return call("/v1/chat/completions", body)


def result(name, ok, detail=""):
    global failed
    failed += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f"  ({detail})" if detail else ""))


def red_png(size=32):
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * size for _ in range(size))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)) \
        + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def run(name, fn):
    try:
        fn()
    except urllib.error.HTTPError as e:
        result(name, False, f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}")
    except Exception as e:  # report and keep going
        result(name, False, repr(e))


def key():
    if not KEY:
        return  # no key set: start.sh only allows that on 127.0.0.1
    try:
        urllib.request.urlopen(request("/v1/models", key=""), timeout=30)
        result("key enforced", False, "a request without the key was answered")
    except urllib.error.HTTPError as e:
        result("key enforced", e.code == 401, f"HTTP {e.code} without the key")


def models():
    ids = [m["id"] for m in call("/v1/models")["data"]]
    result("model listed", MODEL in ids, ", ".join(ids))


def efforts():
    # A sum with carries, so that every effort but none has something to think about.
    question = "What is 4817 + 2596 + 1389? Answer with the number only."
    for effort in ("none", "low", "high", "xhigh"):
        m = chat([{"role": "user", "content": question}], effort)
        msg = m["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        # Qwen4 wraps thinking in <think> ... </think>. If the reasoning parser fails, those tags land in the
        # answer and the reasoning field stays empty. Effort none (the template's "off") must not think at all.
        clean = "8802" in content.replace(",", "") and "think>" not in content
        if effort == "none":
            result("effort none: answers 8802, no thinking", clean and not reasoning,
                   f"answer {content.strip()[:40]!r}, reasoning {len(reasoning)} chars")
        else:
            result(f"effort {effort}: answers 8802, reasoning in its own field", clean and bool(reasoning),
                   f"answer {content.strip()[:40]!r}, reasoning {len(reasoning)} chars")


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather forecast for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def tools():
    m = chat([{"role": "user", "content": "What's the weather in Brisbane?"}], tools=[WEATHER], tool_choice="auto")
    calls = m["choices"][0]["message"].get("tool_calls") or []
    args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
    result("tool call parsed", bool(calls) and calls[0]["function"]["name"] == "get_weather"
           and "brisbane" in str(args.get("city", "")).lower(), json.dumps(args))


def streamed_tool():
    body = {"model": MODEL, "max_tokens": 4096, "temperature": 0, "stream": True,
            "reasoning_effort": "high", "tools": [WEATHER], "tool_choice": "auto",
            "messages": [{"role": "user", "content": "What's the weather in Brisbane?"}]}
    reasoning, content, name, args = "", "", "", ""
    with urllib.request.urlopen(request("/v1/chat/completions", body), timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            for choice in json.loads(line[6:]).get("choices", []):
                d = choice.get("delta") or {}
                reasoning += d.get("reasoning") or d.get("reasoning_content") or ""
                content += d.get("content") or ""
                for tc in d.get("tool_calls") or []:
                    name += (tc.get("function") or {}).get("name") or ""
                    args += (tc.get("function") or {}).get("arguments") or ""
    parsed = json.loads(args) if args else {}
    result("streamed: reasoning, then a tool call whose pieces join into valid JSON",
           bool(reasoning) and "think>" not in content and name == "get_weather"
           and "brisbane" in str(parsed.get("city", "")).lower(),
           f"reasoning {len(reasoning)} chars, {name}({args})")


def image():
    url = "data:image/png;base64," + base64.b64encode(red_png()).decode()
    m = chat([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What single colour fills this image? One word."}]}])
    content = (m["choices"][0]["message"].get("content") or "").strip()
    result("image read", "red" in content.lower(), repr(content[:40]))


def speed():
    t = time.time()
    m = chat([{"role": "user", "content": "Write a Python function that merges two sorted lists. Code only."}],
             max_tokens=400, temperature=0)
    n = m["usage"]["completion_tokens"]
    result("decode speed, one request (rough, includes time to first token)", n > 0,
           f"{n / (time.time() - t):.0f} tok/s over {n} tokens")


checks = [("key", key), ("models", models), ("efforts", efforts), ("tools", tools),
          ("streamed tool", streamed_tool), ("image", image), ("speed", speed)]
for name, fn in checks:
    if name == "image" and not VISION:
        print("skip image read  (VISION=off: the server was started text-only)")
        continue
    run(name, fn)
sys.exit(1 if failed else 0)
