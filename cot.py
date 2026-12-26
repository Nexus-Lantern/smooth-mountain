"""cot.py [--few N]  ·  the one that lost. Sophontic also released a 124M that writes its steps before it answers; it got 739 of
their 3,000 pairs where the winner got them all. Move a link in the middle and open its walks: which link does it step onto?
"""
import argparse, collections, json, os, re
from get import REPO
from net import device, load_cot, said, speak
from solver import parse, rules

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__); a.add_argument("--few", type=int, default=0); a = a.parse_args(); dev = device(); m, tok = load_cot(dev)
    known = [json.loads(l) for l in open(REPO / "demo/models/mlx/fixtures/expected/cot-terminal.raw.jsonl")]
    if a.few: known = known[:a.few]
    got = speak(m, tok, [e["prompt"] for e in known], dev, most=256)
    print("does my reading of it match their own recording?", sum(said(got[e["prompt"]]) == said(e["output"].replace("<|endoftext|>", "")) for e in known), "of", len(known), "answers")
    rows = [r for r in map(json.loads, open("sets/moved.jsonl")) if r["set"] == "middle"]
    if a.few: rows = rows[::len(rows) // a.few][:a.few]
    out = speak(m, tok, [r[k] for r in rows for k in "ab"], dev, most=256); os.makedirs("runs/cot", exist_ok=True)
    with open("runs/cot/said.jsonl", "w") as f: f.writelines(json.dumps(dict(pair_id=r["pair_id"], a=out[r["a"]], b=out[r["b"]])) + "\n" for r in rows)
    print("one link moved, both sides right:", sum(all(said(out[r[k]]) == r[k + "_ans"] for k in "ab") for r in rows), "of", len(rows)); c = collections.Counter()
    for r in rows:                                                     # the side where the link was moved
        old, new = (parse(x.strip()) for x in r["note"].split(" | ")[0].split(" -> ")); text = out[r["b"]]; steps = []
        lines = [l for l in text.split("\n") if l and not l.startswith(("The answer", "###"))]
        if len(lines) < 2: c["answers at once, no walk"] += 1; continue
        for s in (s for l in lines for s in re.split(r"(?<=\.)\s+", l) if s):
            try: steps.append(parse(s))
            except ValueError: pass
        c["steps onto the moved link" if new in steps else "walks as if nothing had moved" if old in steps else "stops or strays before it"] += 1
        c["(uses a rule that isn't in the puzzle)"] += any(s[0] in ("isa", "prop") and s not in rules(r["b"])[0] for s in steps)
    for what, n in c.most_common(): print(f"{n:5d}  {what}")
