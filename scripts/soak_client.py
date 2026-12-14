#!/usr/bin/env python3
"""Soak client for the torch-server soak window: stdlib only. Tests the OpenAI-compatible surface
(streaming, tool calls, multi-turn), then loops a short request every 30s for 30 minutes, logging
errors and tok/s. Writes soak-results.json."""
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8080/v1"
RESULTS = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tests": [], "loop": [], "errors": 0}


def post(path, payload, stream=False):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=300)


def chat(msgs, tools=None, max_tokens=128):
    p = {"model": "torch", "messages": msgs, "max_tokens": max_tokens, "temperature": 0}
    if tools:
        p["tools"] = tools
    return post("/chat/completions", p)


def test_stream():
    t0 = time.time()
    r = chat([{"role": "user", "content": "Write a detailed explanation of what a mixture-of-experts layer does."}])
    n, first = 0, None
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if body == "[DONE]":
            break
        d = json.loads(body)
        delta = (d.get("choices") or [{}])[0].get("delta", {})
        if delta.get("content"):
            n += 1
            if first is None:
                first = time.time()
    dt = time.time() - t0
    RESULTS["tests"].append({"name": "stream", "tokens": n, "tok_s": round(n / max(dt, 1e-9), 2),
                             "wall_s": round(dt, 1)})


def test_tools():
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "weather now",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    r = chat([{"role": "user", "content": "What is the weather in Oslo? Use the tool."}], tools=tools)
    d = json.loads(r.read())
    tc = ((d.get("choices") or [{}])[0].get("message") or {}).get("tool_calls")
    RESULTS["tests"].append({"name": "tools", "tool_calls": bool(tc)})


def test_multi_turn():
    r = chat([{"role": "user", "content": "Remember the word PINEAPPLE."},
              {"role": "assistant", "content": "Noted."},
              {"role": "user", "content": "What word did I ask you to remember? One word only."}], max_tokens=16)
    d = json.loads(r.read())
    txt = ((d.get("choices") or [{}])[0].get("message") or {}).get("content", "")
    RESULTS["tests"].append({"name": "multi_turn", "answer": txt.strip()[:40], "ok": "PINEAPPLE" in txt.upper()})


def main():
    test_stream()
    test_tools()
    test_multi_turn()
    end = time.time() + 30 * 60
    while time.time() < end:
        try:
            t0 = time.time()
            r = chat([{"role": "user", "content": "Say ok."}], max_tokens=8)
            d = json.loads(r.read())
            RESULTS["loop"].append({"at": time.strftime("%H:%M:%S", time.gmtime()),
                                    "wall_s": round(time.time() - t0, 2),
                                    "text": ((d.get("choices") or [{}])[0].get("message") or {}).get("content", "")[:20]})
        except Exception as exc:  # noqa: BLE001
            RESULTS["errors"] += 1
            RESULTS["loop"].append({"at": time.strftime("%H:%M:%S", time.gmtime()), "error": str(exc)[:120]})
        time.sleep(30)
    RESULTS["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open("soak-results.json", "w") as fh:
        json.dump(RESULTS, fh, indent=1)
    print(f"soak done: {len(RESULTS['loop'])} loop requests, {RESULTS['errors']} errors; "
          f"stream {RESULTS['tests'][0].get('tok_s','?')} tok/s; tools={RESULTS['tests'][1].get('tool_calls')}; "
          f"multi_turn={RESULTS['tests'][2].get('ok')}")


if __name__ == "__main__":
    main()