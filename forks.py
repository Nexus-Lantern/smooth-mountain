"""forks.py ARM  ·  the same question on Sophontic's puzzles with one link moved, where a class often has two or three ways out

Which walks stay on a road that can still reach the asked word? And when one doesn't, what does it write at the end?
"""
import collections, json, re, sys
from solver import parse


def read(s):
    try: return parse(s)
    except ValueError: return ("unread", s)


if __name__ == "__main__":
    arm = sys.argv[1]; rows = {r["pair_id"]: r for r in map(json.loads, open("sets/moved.jsonl")) if r["set"] == "middle"}; c = collections.Counter()
    for d in map(json.loads, open(f"runs/{arm}/said.jsonl")):
        if d["set"] != "middle": continue
        for i, k in enumerate("ab"):
            body, q = rows[d["pair_id"]][k].split(" True or false: "); rs = [read(s) for s in re.split(r"(?<=\.) ", body)]
            who, asked = q.split()[0], q.rstrip(".").split()[-1]; ways = collections.defaultdict(list)
            for r in rs:
                if r[0] == "isa": ways[r[1]].append(r[2])
            good = {r[1] for r in rs if r[0] == "prop" and r[3] == asked}                 # classes that can still get there
            while new := {x for x in ways if x not in good and any(y in good for y in ways[x])}: good |= new
            stood = re.findall(who + r" is an? (\w+)\.", d[k]); ok = d["ok"][i]; c["walks"] += 1; c["right answers"] += ok
            met = any(len(ways[x]) > 1 for x in stood) or sum(r[0] == "ent" and r[1] == who for r in rs) > 1
            c["met a fork" if met else "no fork on its way"] += 1; c["   met a fork, right" if met else "   no fork, right"] += ok
            last = [s for s in re.split(r"(?<=\.)\s+", d[k]) if asked in s and not s.startswith(who)]
            made_up = bool(last) and read(last[-1]) not in rs; lost = any(x not in good for x in stood)
            where = "took a road that can't get there" if lost else "stayed on a road that can get there"
            c[where] += 1; c[f"   {'lost' if lost else 'on it'}, right"] += ok; c[f"   {'lost' if lost else 'on it'}, last sentence isn't in the puzzle"] += made_up
    if not c: sys.exit(f"no answers on the middle set yet: python test.py {arm} --sets middle")
    for what in ("walks", "right answers", "no fork on its way", "   no fork, right", "met a fork", "   met a fork, right", "stayed on a road that can get there", "   on it, right",
                 "   on it, last sentence isn't in the puzzle", "took a road that can't get there", "   lost, right", "   lost, last sentence isn't in the puzzle"): print(f"{c[what]:5d}  {what}")
