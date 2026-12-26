"""read_walks.py ARM [--show N]  ·  opens every walk an arm wrote on my puzzles: where does it leave the page?

A number says how often it was right. This says why. A walk is a list of lines like "Sam is a vork. Vorks are nurks."
Did it stand on every right class, in order, to the last one? And did it then read the last sentence as it stands, or
write it with the "not" put in or taken out?
"""
import argparse, collections, json
from solver import parse

FILES = {"smooth": "smooth-new", "newwords": "smooth-newwords", "rough": "rough-new"}


def meaning(s):
    """"Zerks are floral." and "Every zerk is floral." say the same thing: ("prop", "zerk", True, "floral")"""
    try: return parse(s)
    except ValueError: return ("unread", s)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("arm"); a.add_argument("--show", type=int, default=3, help="print this many walks that went wrong"); a = a.parse_args()
    puzzles = {}
    said = [d for d in map(json.loads, open(f"runs/{a.arm}/said.jsonl")) if d["set"] in FILES]
    for n in {d["set"] for d in said}: puzzles.update(((n, r["pair_id"]), r) for r in map(json.loads, open(f"sets/{FILES[n]}.jsonl")))
    count, wrong = collections.defaultdict(collections.Counter), []
    for d in said:
        r = puzzles[d["set"], d["pair_id"]]; h = r["links"]; c = count[d["set"]]
        for i, k in enumerate("ab"):
            wrote = [x.split(". ", 1) for x in d[k].split("\n") if x.strip()][:h + 1]; true = [x.split(". ", 1) for x in r[k + "_walk"].split("\n") if x][:h + 1]
            c["walks"] += 1; c["right answers"] += d["ok"][i]
            if not d["ok"][i]: wrong.append((d["set"], h, r[k], d[k], r[k + "_walk"]))
            if len(wrote) <= h or any(len(x) < 2 for x in wrote) or [x[0] for x in wrote] != [x[0] for x in true]: c["left the road somewhere"] += 1; continue
            c["stood on every right class, to the last"] += 1; last, want = meaning(wrote[h][1]), meaning(true[h][1])
            if last == want: c["   and read the last sentence as it stands"] += 1
            elif last[:2] == want[:2] and last[3:] == want[3:]: c['   and put a "not" in' if want[2] else '   and dropped its "not"'] += 1
            else: c["   and wrote some other last sentence"] += 1
    for s, c in count.items(): print(f"\n{a.arm} on {s}"); [print(f"  {n:5d}  {what}") for what, n in c.items()]
    for s, h, puzzle, wrote, true in wrong[::max(1, len(wrong) // max(1, a.show))][:a.show]:
        print(f"\n--- wrong, {s}, {h} links\n{puzzle}\n\nit wrote:\n{wrote}\n\nthe right walk:\n{true}")
