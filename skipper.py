"""skipper.py  ·  answers every puzzle in Sophontic's test and never follows a single link.

One prompt in, one answer out. It isn't told the family, the level, the answer or the other side of the pair.
ThePlasticPotato showed first that something like this exists (their issue #4, 2026-12-12). I wrote this one fresh,
so I'd know what it looks at and what it doesn't.
"""
import re


def answer(prompt):
    body, question = prompt.split("True or false: ")
    sentences = re.split(r"(?<=\.)\s+", body.strip())
    if " than " in question:                                   # "Alex is taller than Max": is Alex's class ever on the left?
        who = question.split()[0]
        cls = next(s for s in sentences if s.startswith(who + " is ")).rstrip(".").split()[-1]
        starts = {s.split(" are ")[0].lower() for s in sentences if " than " in s}
        return "True" if cls + "s" in starts or cls + "es" in starts else "False"
    word = question.rstrip(".").split()[-1]                    # "Alex is not red": find the sentence that ends in "red"
    hits = [s for s in sentences if s.rstrip(".").split()[-1] == word]
    hits = [s for s in hits if " both " in s] or hits
    return "True" if (" not " in hits[0]) == (" not " in question) else "False"


if __name__ == "__main__":
    import collections
    from solver import curriculum
    right, total = collections.Counter(), collections.Counter()
    for r in curriculum():
        total[r["family"]] += 1
        right[r["family"]] += all(answer(r[s]["prompt"]) == r[s]["answer"] for s in ("original", "perturbed"))
    print(f"both sides right: {sum(right.values())} of {sum(total.values())} pairs")
    for f in sorted(total): print(f"  {f}  {right[f]}/{total[f]}")
