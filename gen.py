"""gen.py  ·  my own puzzles for the practice, made from Sophontic's published word lists. None of their puzzles is in here.

A pair is two sides that hold the same words with opposite answers. h = how many links there are to walk.

  rough   one chain ends in the asked word, the other in some other word. Side b flips that last sentence.
          The sentence with the asked word gives the answer away, like in the test the winner aced.
  smooth  both chains end in the asked word, one of them with "not". Side b crosses the two chains at one link.
          No single sentence tells you anything. You have to walk.
  forks   smooth, plus side roads: about half the classes have one or two more ways out, all of them dead ends.

Each side comes with its walk: the steps a careful reader would write down.
python gen.py writes the test sets (500 pairs each, 1 to 10 links) and checks every answer with solver.py.
"""
import random
from get import vocabulary

_v = vocabulary(); ADJS, NAMES = _v.ALL_PROPERTIES, _v.ENTITY_NAMES
TYPES = {f: v["types"] for f, v in _v.VOCAB_FAMILIES.items()}
PRACTICE, KEPT_BACK = "ABCE", "D"                              # family D's nonsense words never appear in any practice


def plural(w): return w + "es" if w.endswith("pus") else w + "s"
def an(w): return ("an " if w[0] in "aeiou" else "a ") + w
def link(rng, a, b): return rng.choice([f"{plural(a).capitalize()} are {plural(b)}.", f"Every {a} is {an(b)}.", f"Each {a} is {an(b)}."])


def prop(rng, a, yes, word):
    n = "" if yes else "not "
    return rng.choice([f"{plural(a).capitalize()} are {n}{word}.", f"Every {a} is {n}{word}."])


def relink(sentence, old, new):
    was, now = (plural(old), plural(new)) if " are " in sentence else (an(old), an(new))
    assert sentence.endswith(f" {was}."), (sentence, old)
    return sentence[:-len(was) - 1] + now + "."


def make(rng, h, kind, families=PRACTICE):
    if kind == "forks": return forks(rng, h, families)
    pool = TYPES[rng.choice(families)]; nodes = rng.sample(pool, 2 * (h + 1)); X, Y = nodes[:h + 1], nodes[h + 1:]    # two roads
    asked, *spare = rng.sample(ADJS, 2 * (h + 1) + 2); yes = rng.random() < .5; who, other = rng.sample(NAMES, 2)
    s = {}                                                     # key -> sentence, so both sides share wording and order
    for i in range(h): s["x", i] = link(rng, X[i], X[i + 1]); s["y", i] = link(rng, Y[i], Y[i + 1])
    s["x end"] = prop(rng, X[h], yes, asked)
    s["y end"] = prop(rng, Y[h], not yes, asked) if kind == "smooth" else prop(rng, Y[h], rng.random() < .5, spare.pop())
    for n in nodes:
        if rng.random() < .12: s["extra", n] = prop(rng, n, rng.random() < .5, spare.pop())
    order = list(s); rng.shuffle(order); people = [(who, X[0]), (other, Y[0])]; rng.shuffle(people)
    plain = rng.random() < .5; question = f"{who} is {'' if plain else 'not '}{asked}."

    def side(s, road, yes, people):
        text = " ".join([s[k] for k in order] + [f"{w} is {an(t)}." for w, t in people]) + " True or false: " + question
        walk = [f"{who} is {an(cls)}. {s[key]}" for cls, key in road] + [f"{who} is {'' if yes else 'not '}{asked}.", f"The answer is {yes == plain}."]
        return text, str(yes == plain), "\n".join(walk) + "\n"

    road = [(X[i], ("x", i)) for i in range(h)] + [(X[h], "x end")]; cross, t = None, dict(s); a = side(s, road, yes, people)
    if kind == "smooth" and h == 0:                            # no link at all: the two people trade places
        cross = 0; b = side(s, [(Y[0], "y end")], not yes, [(w, Y[0] if w == who else X[0]) for w, _ in people])
    elif kind == "smooth":                                     # cross the two roads at one link
        c = cross = rng.randrange(h)
        t["x", c], t["y", c] = relink(s["x", c], X[c + 1], Y[c + 1]), relink(s["y", c], Y[c + 1], X[c + 1])
        b = side(t, [(X[i], ("x", i)) for i in range(c + 1)] + [(Y[i], ("y", i)) for i in range(c + 1, h)] + [(Y[h], "y end")], not yes, people)
    else:                                                      # flip the giveaway
        t["x end"] = s["x end"].replace(f" {asked}.", f" not {asked}.") if yes else s["x end"].replace(" not ", " ")
        b = side(t, road, not yes, people)
    return dict(links=h, kind=kind, cross=cross, a=a[0], a_ans=a[1], a_walk=a[2], b=b[0], b_ans=b[1], b_walk=b[2])


def forks(rng, h, families=PRACTICE):
    """each side road is one to three links long and never mentions the asked word"""
    base = make(rng, h, "smooth", families); (A, q), B = base["a"].split(" True or false:"), base["b"].split(" True or false:")[0]
    A, B = A.split(". "), B.split(". "); used = {w for s in A for w in s.replace(".", "").lower().split()}
    here = lambda t: t in used or plural(t) in used
    family = TYPES[next(f for f in families if any(here(t) for t in TYPES[f]))]
    free = [t for t in family if not here(t)]; rng.shuffle(free); on_road = [t for t in family if here(t)]
    who, asked = q.split()[0], q.strip().rstrip(".").split()[-1]
    truth = {a: rng.random() < .5 for a in ADJS}; words = [a for a in ADJS if a != asked and a not in used]; new = []

    def side_road(frm):
        for _ in range(rng.choice((1, 1, 2, 3))):
            if not free: return
            t = free.pop(); new.append(link(rng, frm, t) if frm != who else f"{who} is {an(t)}."); w = rng.choice(words)
            if rng.random() < .8: new.append(prop(rng, t, truth[w], w))
            frm = t

    for t in on_road:
        for _ in range(rng.choice((0, 0, 1, 1, 2) if len(on_road) < 14 else (0, 0, 1, 1))): side_road(t)
    if rng.random() < .5: side_road(who)
    dot = lambda sentences: [s.rstrip(".") + "." for s in sentences]; person = lambda s: s.split()[0] in NAMES
    both = list(zip(dot(A), dot(B)))
    rest = [x for x in both if not person(x[0])] + [(s, s) for s in new if not person(s)]
    people = [x for x in both if person(x[0])] + [(s, s) for s in new if person(s)]
    if rng.random() < .3: people = [x for x in people if x[0].split()[0] == who]          # sometimes nobody stands on the other road
    rng.shuffle(rest); rng.shuffle(people); every = rest + people
    return dict(base, kind="forks", a=" ".join(x[0] for x in every) + " True or false:" + q, b=" ".join(x[1] for x in every) + " True or false:" + q)


if __name__ == "__main__":
    import json, os
    from skipper import answer as skip
    from solver import answers
    os.makedirs("sets", exist_ok=True)
    for name, families, kind, seed in (("smooth-new", PRACTICE, "smooth", 71), ("smooth-newwords", KEPT_BACK, "smooth", 72), ("rough-new", PRACTICE, "rough", 73)):
        rng = random.Random(seed); rows = [make(rng, h, kind, families) for h in range(1, 11) for _ in range(50)]
        for r in rows:
            assert r["a_ans"] != r["b_ans"] and all(answers(r[k]) == {r[k + "_ans"]} for k in "ab"), r
        with open(f"sets/{name}.jsonl", "w") as f:
            for i, r in enumerate(rows): f.write(json.dumps(dict(r, set=name, level=r["links"], pair_id=f"{name}-{i:04d}")) + "\n")
        print(f"sets/{name}.jsonl  {len(rows)} pairs · the Skipper, which never follows a link, gets {sum(all(skip(r[k]) == r[k + '_ans'] for k in 'ab') for r in rows)}")
    for h, kind in ((3, "smooth"), (1, "rough")):
        r = make(random.Random(5), h, kind)
        for k in "ab": print(f"\n{kind}, {h} link{'s' * (h > 1)}, side {k}: {r[k]}\n\n    " + r[k + "_walk"].strip().replace("\n", "\n    "))
