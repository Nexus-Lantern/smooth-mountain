"""test.py ARM [--sets smooth,middle] [--few N]  ·  one arm, or "winner", on the test sets. A pair counts only when both sides are right.

  smooth     500 new pairs of my own, 1 to 10 links          newwords   500 more in nonsense words no practice ever used
  rough      500 with the giveaway in them                   middle     Sophontic's own 500, one link moved
  last-fact, hold-loaded   the controls for middle           fresh      1,200 new ones from Sophontic's generator

An answer arm answers after its four hidden steps. A walk arm writes its steps, and what stands after ### counts.
-> runs/ARM/test.json (the counts) and runs/ARM/said.jsonl (every single answer, for opening later: read_walks.py, forks.py)
"""
import argparse, collections, json, os, time, torch
from net import answers, device, direct, load, said, speak, think

FILES = {"smooth": "smooth-new", "newwords": "smooth-newwords", "rough": "rough-new", "middle": "moved", "last-fact": "moved",
         "hold-loaded": "moved", "fresh": "fresh"}


def rows_of(name, few=0):
    path = f"sets/{FILES[name]}.jsonl"
    if not os.path.isfile(path): raise SystemExit(f"{path} isn't there. Run gen.py, build_sets.py and fresh.py first.")
    rows = [json.loads(l) for l in open(path)]
    if FILES[name] == "moved": rows = [r for r in rows if r["set"] == name]
    return rows[::max(1, len(rows) // few)][:few] if few else rows


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("arm"); a.add_argument("--sets", default=",".join(FILES)); a.add_argument("--few", type=int, default=0)
    a.add_argument("--batch", type=int, default=48); a = a.parse_args(); out = f"runs/{a.arm}"; os.makedirs(out, exist_ok=True)
    how = json.load(open(f"{out}/how.json")) if os.path.exists(f"{out}/how.json") else {}; walks = how.get("teach") == "walk"
    way = direct if how.get("direct") else think; dev = device(); m, tok, _ = load(a.arm, dev); counts = {}
    with open(f"{out}/said.jsonl", "w") as f:
        for name in a.sets.split(","):
            rows, t0 = rows_of(name, a.few), time.time(); P = [r[k] for r in rows for k in "ab"]
            raw = speak(m, tok, P, dev, bs=a.batch) if walks else answers(m, tok, P, dev, bs=a.batch, way=way)
            word = {p: said(t) if walks else t for p, t in raw.items()}; right, of = collections.Counter(), collections.Counter(); single = same = 0
            for r in rows:
                key = r["set"] if name == "fresh" else r["level"]; ok = [word[r[k]] == r[k + "_ans"] for k in "ab"]
                of[key] += 1; right[key] += all(ok); single += sum(ok); same += word[r["a"]] == word[r["b"]]
                f.write(json.dumps(dict(set=name, pair_id=r.get("pair_id"), level=r["level"], ok=ok, a=raw[r["a"]], b=raw[r["b"]])) + "\n")
            counts[name] = dict(pairs=sum(right.values()), of=len(rows), single_answers_right=single, same_answer_to_both=same,
                                no_answer=sum(t not in ("True", "False") for t in word.values()), by={str(k): f"{right[k]}/{of[k]}" for k in sorted(of)})
            print(f"{a.arm} · {name}: {counts[name]['pairs']} of {len(rows)} pairs ({time.time() - t0:.0f} s)", counts[name]["by"], flush=True)
            json.dump(counts, open(f"{out}/test.json", "w"), indent=1)
    if dev.type == "cuda": print(f"most of the card's memory it ever used: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
