"""solver.py  ·  reads a puzzle and applies every rule until nothing new appears.

Written from the sentences themselves and not from Sophontic's verifier, so it is able to disagree with their answer key.
answers(prompt) returns the SET of answers the premises support: {"True"}, {"False"}, both (the premises contradict
each other) or empty (nothing decides it).
"""
import collections, json, re, sys

ADJECTIVES = set("""aggressive angry bitter blue bright brown cold dull earthy feisty floral fruity happy hot kind large
liquid luminous mean metallic nervous opaque orange red shy small sour spicy sweet temperate transparent wooden""".split())


def curriculum():
    """Sophontic's 3,000 frozen pairs: to check and to score, never to train on (their LICENSE, part III)"""
    from get import CURRICULUM
    if not CURRICULUM.is_file(): sys.exit("Their test isn't here yet. Run: python get.py")
    return [json.loads(l) for l in open(CURRICULUM)]


def singular(w):
    w = w.lower()
    if w.endswith("puses"): return w[:-2]
    return w[:-1] if w.endswith("s") else w


def split(prompt):
    body, q = prompt.split("True or false: ")
    return [s.strip() for s in re.split(r"(?<=\.)\s+", body.strip()) if s.strip()], q.strip()


def parse(sentence):
    """one sentence -> one rule:  isa A B · prop A yes/no word · both A B yes/no word · cond A word B · rel A word B · ent name A"""
    s = sentence.rstrip(".")
    m = re.fullmatch(r"(?:Every thing that is both an? (\w+) and an? (\w+) is|Things that are both (\w+) and (\w+) are) (not )?(\w+)", s)
    if m:
        a, b = (m[1], m[2]) if m[1] else (singular(m[3]), singular(m[4]))
        return ("both", a, b, not m[5], m[6])
    m = re.fullmatch(r"If an? (\w+) is (\w+) then it is an? (\w+)", s)
    if m: return ("cond", m[1], m[2], m[3])
    m = re.fullmatch(r"(?:Every|Each) (\w+) (\w+) is an? (\w+)", s)
    if m: return ("cond", m[2], m[1], m[3])
    m = re.fullmatch(r"(?:Every|Each) (\w+) is an? (\w+)", s)
    if m: return ("isa", m[1], m[2])
    m = re.fullmatch(r"(?:Every|Each) (\w+) is (not )?(\w+)", s)
    if m: return ("prop", m[1], not m[2], m[3])
    m = re.fullmatch(r"(\w+) are (\w+) than (\w+)", s)
    if m: return ("rel", singular(m[1]), m[2], singular(m[3]))
    m = re.fullmatch(r"(\w+) are (not )?(\w+)", s)
    if m: return ("prop", singular(m[1]), not m[2], m[3]) if m[3] in ADJECTIVES else ("isa", singular(m[1]), singular(m[3]))
    m = re.fullmatch(r"(\w+) is an? (\w+)", s)
    if m: return ("ent", m[1], m[2])
    raise ValueError("I can't read this sentence: " + sentence)


def rules(prompt):
    sentences, q = split(prompt); out = [parse(s) for s in sentences]
    for r, s in zip(out, sentences):
        if r[0] == "prop" and r[3] not in ADJECTIVES: raise ValueError("an adjective I don't know: " + s)
    return out, q


def closure(rs, name):
    """everything that follows for one person: the classes they belong to, and the words that are (or are not) true of them"""
    types = {r[2] for r in rs if r[0] == "ent" and r[1] == name}; props = set()
    while True:
        before = len(types), len(props)
        for r in rs:
            if r[0] == "isa" and r[1] in types: types.add(r[2])
            elif r[0] == "prop" and r[1] in types: props.add((r[3], r[2]))
            elif r[0] == "cond" and r[1] in types and (r[2], True) in props: types.add(r[3])
            elif r[0] == "both" and r[1] in types and r[2] in types: props.add((r[4], r[3]))
        if before == (len(types), len(props)): return types, props


def answers(prompt):
    rs, q = rules(prompt); out = set()
    m = re.fullmatch(r"(\w+) is (\w+) than (\w+)\.", q)
    if m:
        above = collections.defaultdict(set)
        for r in rs:
            if r[0] == "rel" and r[2] == m[2]: above[r[1]].add(r[3])

        def reach(a):
            seen, todo = set(), [a]
            while todo:
                for y in above[todo.pop()]:
                    if y not in seen: seen.add(y); todo.append(y)
            return seen

        ta, tb = closure(rs, m[1])[0], closure(rs, m[3])[0]
        if any(b in reach(a) for a in ta for b in tb): out.add("True")
        if any(a in reach(b) for a in ta for b in tb): out.add("False")
        return out
    m = re.fullmatch(r"(\w+) is (not )?(\w+)\.", q); want = not m[2]; props = closure(rs, m[1])[1]
    if (m[3], want) in props: out.add("True")
    if (m[3], not want) in props: out.add("False")
    return out


def isa_path(rs, name, target):
    """the shortest chain of classes from a person's own class to the target"""
    prev = {r[2]: None for r in rs if r[0] == "ent" and r[1] == name}; todo = collections.deque(prev)
    while todo:
        t = todo.popleft()
        if t == target:
            path = []
            while t is not None: path.append(t); t = prev[t]
            return path[::-1]
        for r in rs:
            if r[0] == "isa" and r[1] == t and r[2] not in prev: prev[r[2]] = t; todo.append(r[2])
    return None


if __name__ == "__main__":
    count = collections.Counter()
    for r in curriculum():
        for side in ("original", "perturbed"):
            got, key = answers(r[side]["prompt"]), r[side]["answer"]
            kind = "their key is right" if got == {key} else "the premises prove BOTH answers" if len(got) == 2 else \
                   "nothing decides it" if not got else "their key is WRONG"
            count[r["family"], kind] += 1
    print("their 6,000 puzzles, by family:")
    for (family, kind), n in sorted(count.items()): print(f"  {family}  {n:5d}  {kind}")
