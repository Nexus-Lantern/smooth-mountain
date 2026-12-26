"""ask_server.py sets/FILE.jsonl OUT.jsonl  ·  asks any model you run yourself, one puzzle per fresh request

It talks to an OpenAI-style server (llama.cpp's llama-server, Ollama, vLLM, LM Studio):
    python ask_server.py sets/moved.jsonl runs/mine.jsonl --kind middle --level 10 --url http://127.0.0.1:8080/v1
    python score.py sets/moved.jsonl runs/mine.jsonl
--extra takes anything the server understands, as JSON: '{"temperature": 1, "seed": 1, "chat_template_kwargs": {"enable_thinking": true}}'
It stops and starts where you left it: what's in OUT.jsonl isn't asked again.
"""
import argparse, json, os, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ASK = "Answer the logic puzzle with exactly one word: True or False. Do not provide an explanation."      # the words from Sophontic's own test

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("questions"); a.add_argument("out"); a.add_argument("--url", default="http://127.0.0.1:8080/v1"); a.add_argument("--model", default="")
    a.add_argument("--kind", default=""); a.add_argument("--level", type=int, default=0); a.add_argument("--at-once", type=int, default=4)
    a.add_argument("--most", type=int, default=10000, help="tokens it may write, thinking included"); a.add_argument("--extra", type=json.loads, default={}); a = a.parse_args()
    rows = [r for r in map(json.loads, open(a.questions)) if (not a.kind or r["set"] == a.kind) and (not a.level or r["level"] == a.level)]
    if os.path.dirname(a.out): os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = {json.loads(l)["prompt"] for l in open(a.out)} if os.path.exists(a.out) else set()
    todo = [p for p in dict.fromkeys(r[k] for r in rows for k in "ab") if p not in done]; lock, n, t0 = threading.Lock(), [0, 0], time.time()
    print(f"{len(rows)} pairs, {len(todo)} puzzles still to ask", flush=True)

    def one(p):
        body = {"messages": [{"role": "system", "content": ASK}, {"role": "user", "content": p}], "temperature": 0, "max_tokens": a.most, **({"model": a.model} if a.model else {}), **a.extra}
        head = {"Content-Type": "application/json", **({"Authorization": "Bearer " + os.environ["API_KEY"]} if os.environ.get("API_KEY") else {})}
        r = json.load(urllib.request.urlopen(urllib.request.Request(a.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), head), timeout=3600))
        m = r["choices"][0]; used = r.get("usage", {}).get("completion_tokens", 0)
        with lock:
            with open(a.out, "a") as f: f.write(json.dumps({"prompt": p, "output": m["message"].get("content"), "finish": m.get("finish_reason"), "tokens": used}) + "\n")
            n[0] += 1; n[1] += used
            if n[0] % 25 == 0: print(f"{n[0]} of {len(todo)} · {time.time() - t0:.0f} s · {n[1]} tokens", flush=True)

    with ThreadPoolExecutor(a.at_once) as ex: list(ex.map(one, todo))
    print(f"done · {time.time() - t0:.0f} s")
