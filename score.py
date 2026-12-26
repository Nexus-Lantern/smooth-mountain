"""score.py sets/FILE.jsonl ANSWERS.jsonl  ·  a pair counts only when both sides are right, which is Sophontic's own strict rule"""
import collections, json, sys


def word(text):
    """the last True or False in an answer"""
    hits = [t for t in (x.strip("*.,:!#").lower() for x in (text or "").split()) if t in ("true", "false")]
    return hits[-1].capitalize() if hits else None


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]
    said = {r["prompt"]: word(r["output"]) for r in map(json.loads, open(sys.argv[2]))}
    n, both, first, second, same = (collections.Counter() for _ in range(5))
    for r in rows:
        if r["a"] not in said or r["b"] not in said: continue
        s, x, y = r["set"], said[r["a"]] == r["a_ans"], said[r["b"]] == r["b_ans"]
        n[s] += 1; both[s] += x and y; first[s] += x; second[s] += y; same[s] += said[r["a"]] == said[r["b"]]
    for s in n:
        print(f"{s:14s} both right {both[s]:4d} of {n[s]:<4d}  first side {first[s]:4d} · second side {second[s]:4d} · same answer to both {same[s]:4d}")
