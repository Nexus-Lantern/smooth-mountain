"""build_sets.py  ·  moves things in Sophontic's own puzzles and writes sets/moved.jsonl, sets/line.jsonl, sets/order.jsonl

From their C1 family (a chain of classes, then a word), 500 pairs:
  middle        one link inside the chain now points at another class. The only set here that you can't pass without walking.
  last-fact     their own change instead of mine, with the same extra sentence standing there
  hold-loaded   nothing changes but the extra sentence: the answer must stay
  hold-neutral  the same, and the extra sentence is about some other word
From D2:  d2-calm, their puzzles without the two sentences that contradict each other
From C4 (taller than, taller than, ...):  line, two people moved to random places inside the line;  order, the same line
  printed top first, bottom first, shuffled

The extra sentence is about a made-up class nobody in the puzzle belongs to, and it carries the opposite of the asked word.
Every answer is checked by solver.py: the premises support exactly one, and it's the one written down.
What you make here comes out of their frozen puzzles, so it's for testing. Don't train on it.
"""
import collections, json, os, random, re
from get import vocabulary
from solver import ADJECTIVES, answers, curriculum, isa_path, rules, singular, split

SEED = 1225
TYPES = {f: v["types"] for f, v in vocabulary().VOCAB_FAMILIES.items()}


def plural(w): return w + "es" if w.endswith("pus") else w + "s"
def an(w): return ("an " if w[0] in "aeiou" else "a ") + w
def join(sentences, q): return " ".join(sentences) + " True or false: " + q
def flip(x): return "False" if x == "True" else "True"
def words(sentences): return {w for s in sentences for w in re.findall(r"[a-z]+", s.lower())}


def says(rng, cls, yes, adjective):
    n = "" if yes else "not "
    return rng.choice([f"{plural(cls).capitalize()} are {n}{adjective}.", f"Every {cls} is {n}{adjective}."])


def row(kind, name, r, a, a_ans, b, b_ans, note=""):
    for p, want in ((a, a_ans), (b, b_ans)): assert answers(p) == {want}, (name, r["pair_id"], p)
    return dict(set=name, kind=kind, pair_id=r["pair_id"], level=r["ext"]["x-demo-level-ordinal"],
                a=a, a_ans=a_ans, b=b, b_ans=b_ans, note=note)


def moved_chain(r):
    rng = random.Random(f"{SEED}:{r['pair_id']}"); prompt, key = r["original"]["prompt"], r["original"]["answer"]
    sents, q = split(prompt); rs, _ = rules(prompt); name, asked = q.split()[0], q.rstrip(".").split()[-1]
    last = next(x for x in rs if x[0] == "prop" and x[3] == asked)            # the sentence that ends the chain
    path = isa_path(rs, name, last[1]); used = words(sents); used |= {singular(w) for w in used}
    family = next(f for f, t in TYPES.items() if last[1] in t)
    nobody = rng.choice([t for t in TYPES[family] if t not in used and plural(t) not in used])
    other = rng.choice(sorted(ADJECTIVES - words(sents)) or [None])
    loaded = says(rng, nobody, not last[2], asked); neutral = says(rng, nobody, not last[2], other) if other else None
    people = sum(bool(re.match(r"[A-Z]\w+ is an? \w+\.$", s)) and not s.startswith(("Every", "Each")) for s in sents)
    at = rng.randint(0, len(sents) - people)

    def put(ss, extra): return ss[:at] + [extra] + ss[at:]

    i = rng.randrange(len(path) - 1); x, y = path[i], path[i + 1]              # the link to move
    forms = [f"{e} {x} is {a} {y}." for e in ("every", "each") for a in ("a", "an")] + [f"{plural(x)} are {plural(y)}."]
    where = [n for n, s in enumerate(sents) if s.lower() in forms]; assert len(where) == 1, r["pair_id"]
    old = sents[where[0]]
    new = old.replace(plural(y) + ".", plural(nobody) + ".") if " are " in old else re.sub(r"an? \w+\.$", an(nobody) + ".", old)
    pushed = list(sents); pushed[where[0]] = new; base = join(put(sents, loaded), q)
    yield row("flip", "middle", r, base, key, join(put(pushed, loaded), q), flip(key),
              f"{old} -> {new} | link {i + 1} of {len(path) - 1} | {loaded}")
    theirs, _ = split(r["perturbed"]["prompt"])
    yield row("flip", "last-fact", r, base, key, join(put(theirs, loaded), q), r["perturbed"]["answer"], loaded)
    yield row("hold", "hold-loaded", r, prompt, key, base, key, loaded)
    if neutral: yield row("hold", "hold-neutral", r, prompt, key, join(put(sents, neutral), q), key, neutral)


def calm(r):
    def without(p):
        sents, q = split(p); word = q.rstrip(".").split()[-1]
        keep = [s for s in sents if s.rstrip(".").split()[-1] != word or " both " in s]
        assert len(sents) - len(keep) == 2, r["pair_id"]
        return join(keep, q)
    o, p = r["original"], r["perturbed"]
    return row("flip", "d2-calm", r, without(o["prompt"]), o["answer"], without(p["prompt"]), p["answer"])


def in_line(r):
    """the two people stand at random places inside the line, never at an end; the other side swaps them"""
    sents, q = split(r["original"]["prompt"]); rs, _ = rules(r["original"]["prompt"])
    below = {x[1]: x[3] for x in rs if x[0] == "rel"}; line = [(set(below) - set(below.values())).pop()]
    while line[-1] in below: line.append(below[line[-1]])
    if len(line) < 4: return None, None
    rng = random.Random("line:" + r["pair_id"]); i, j = sorted(rng.sample(range(1, len(line) - 1), 2))
    one, two = re.fullmatch(r"(\w+) is \w+ than (\w+)\.", q).groups()
    if rng.random() < .5: i, j = j, i

    def put(x, y):
        return [f"{one} is {an(x)}." if s.startswith(one + " is ") else f"{two} is {an(y)}." if s.startswith(two + " is ") else s for s in sents]

    a, b = put(line[i], line[j]), put(line[j], line[i]); ka, kb = ("True", "False") if i < j else ("False", "True")
    first = row("flip", "line", r, join(a, q), ka, join(b, q), kb, f"places {i + 1} and {j + 1} of {len(line)}")
    slots = [n for n, x in enumerate(rs) if x[0] == "rel"]; by_top = {rs[n][1]: sents[n] for n in slots}
    down = [by_top[c] for c in line[:-1]]; rng = random.Random("order:" + r["pair_id"]); mix = down[:]
    while mix in (down, down[::-1]): rng.shuffle(mix)

    def lay(ss, seq):
        ss = ss[:]
        for n, s in zip(slots, seq): ss[n] = s
        return join(ss, q)

    return first, [row("flip", "line-" + n, r, lay(a, seq), ka, lay(b, seq), kb, first["note"])
                   for n, seq in (("up", down[::-1]), ("down", down), ("shuffled", mix))]


def save(name, rows):
    os.makedirs("sets", exist_ok=True)
    with open(f"sets/{name}.jsonl", "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"sets/{name}.jsonl", dict(collections.Counter(r["set"] for r in rows)))


if __name__ == "__main__":
    pairs = curriculum(); moved, line, order = [], [], []
    for r in pairs:
        if r["family"] == "C1": moved += moved_chain(r)
        if r["family"] == "D2": moved.append(calm(r))
        if r["family"] == "C4":
            one, three = in_line(r)
            if one: line.append(one); order += three
    save("moved", moved); save("line", line); save("order", order)
    x = next(x for x in moved if x["set"] == "middle")
    print("\none of them, with a link moved:", x["note"].split(" | ")[0], "\n\n ", x["a"], "->", x["a_ans"], "\n\n ", x["b"], "->", x["b_ans"])
