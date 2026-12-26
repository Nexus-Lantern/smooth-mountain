"""ask124m.py sets/FILE.jsonl OUT.jsonl [--few N]  ·  asks the winner exactly the way Sophontic's own script does

Their loader, their batches, their forward pass, their pick over the whole vocabulary. --few N asks N rows of each kind.
Then: python score.py sets/FILE.jsonl OUT.jsonl
"""
import argparse, collections, json, os, time, torch
from get import WINNER
from net import _load_model, _predict_batch, device

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("questions"); a.add_argument("out"); a.add_argument("--few", type=int, default=0); a = a.parse_args()
    rows = [json.loads(l) for l in open(a.questions)]
    if a.few:
        size, nth, some = collections.Counter(r["set"] for r in rows), collections.Counter(), []
        for r in rows:                                                 # evenly spread, so every length is in it
            s = r["set"]; k = nth[s]; nth[s] += 1
            if k * a.few // size[s] != (k - 1) * a.few // size[s]: some.append(r)
        rows = some
    prompts = sorted({r[k] for r in rows for k in "ab"}, key=len); dev = device(); m, tok, most = _load_model(WINNER, dev)
    if os.path.dirname(a.out): os.makedirs(os.path.dirname(a.out), exist_ok=True)
    t0 = time.time()
    with open(a.out, "w") as f:
        for i in range(0, len(prompts), 16):
            b = prompts[i:i + 16]
            for p, o in zip(b, _predict_batch(m, tok, b, most, dev)): f.write(json.dumps({"prompt": p, "output": o}) + "\n")
    print(f"{len(prompts)} puzzles in {time.time() - t0:.0f} s on {torch.cuda.get_device_name() if dev.type == 'cuda' else dev}")
