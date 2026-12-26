"""tiny.py ARM  ·  grow a mind of 355 thousand numbers from nothing, on a processor, in four minutes

ARM is one of   smooth-walk   smooth-answer   rough-walk   rough-answer
  smooth: two chains in every puzzle, and side b crosses one link. No single sentence gives the answer away.
  rough:  one chain, and side b flips the last sentence. Reading that sentence is enough, the way it is in Sophontic's test.
  walk:   it practises writing every step, then the answer.    answer: it practises only True or False.
Here one word is one token and the words are my own, so this needs nothing from get.py. It practises 1 to 6 links and is asked up to 8.
"""
import argparse, random, time, torch, torch.nn as nn, torch.nn.functional as F

SIGNS = [".", "?", "not", "True", "False"]; NOT, TRUE, FALSE = 2, 3, 4
KINDS = [a + b for a in ("br", "d", "fl", "g", "kr", "m", "n", "pl", "sk", "v") for b in ("ab", "een", "isp", "omble")]                       # 40 made-up classes
TRAITS = "brave calm clever cold gentle happy kind loud patient quick shy warm".split(); PEOPLE = "Ada Ben Cleo Dov Edda Finn Gus Hana Ivo June Kit Lou".split()
WORDS = SIGNS + KINDS + TRAITS + PEOPLE; K0 = len(SIGNS); T0 = K0 + len(KINDS); P0 = T0 + len(TRAITS); ROOM = 128


def pair(n, rough, walk):
    """two puzzles of n links that differ in one place -> [(question, what it should write, the true answer), ...]"""
    c = random.sample(range(K0, T0), 2 * n); x, y = c[:n], c[n:]; who, trait, yes = random.randrange(P0, len(WORDS)), random.randrange(T0, P0), random.random() < .5
    order = list(range(2 * n + (0 if rough else 1))); random.shuffle(order); cross = random.randrange(n); out = []
    for b in (False, True):
        first, step = x[0], {**dict(zip(x, x[1:])), **dict(zip(y, y[1:]))}
        ends = {x[-1]: yes != b} if rough else {x[-1]: yes, y[-1]: not yes}
        if b and not rough:                                                        # the two chains trade their next step at one random place
            if cross == 0: first = y[0]
            else: step[x[cross - 1]], step[y[cross - 1]] = y[cross], x[cross]
        said = [[who, first]] + [list(s) for s in step.items()] + [[k, trait] if v else [k, NOT, trait] for k, v in ends.items()]
        at, path = first, [who, first]
        while at in step: at = step[at]; path.append(at)
        right = ends[at]; tell = path + ([trait] if right else [NOT, trait]) if walk else []
        out.append(([t for k in order for t in said[k] + [0]] + [who, trait, 1], tell + [TRUE if right else FALSE], right))
    return out


class Mind(nn.Module):
    def __init__(s, wide, deep):
        super().__init__(); s.word, s.place = nn.Embedding(len(WORDS), wide), nn.Embedding(ROOM, wide); s.last = nn.LayerNorm(wide)
        s.floors = nn.ModuleList(nn.ModuleDict(dict(a=nn.LayerNorm(wide), qkv=nn.Linear(wide, 3 * wide), o=nn.Linear(wide, wide), b=nn.LayerNorm(wide), f=nn.Sequential(nn.Linear(wide, 4 * wide), nn.GELU(), nn.Linear(4 * wide, wide)))) for _ in range(deep))
        for w in s.parameters():
            if w.dim() > 1: nn.init.normal_(w, 0, .02)

    def forward(s, ids):
        B, L = ids.shape; h = s.word(ids) + s.place(torch.arange(L))
        for f in s.floors:
            q, k, v = f["qkv"](f["a"](h)).view(B, L, 3, 4, -1).permute(2, 0, 3, 1, 4)
            h = h + f["o"](F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, L, -1)); h = h + f["f"](f["b"](h))
        return s.last(h) @ s.word.weight.T


@torch.no_grad()
def write(mind, asks, most):
    """what it writes for each question, one word at a time, until it says True or False"""
    out = [None] * len(asks)
    for size in {len(q) for q in asks}:
        who = [k for k, q in enumerate(asks) if len(q) == size]; ids = torch.tensor([asks[k] for k in who])
        for _ in range(min(most, ROOM - size)): ids = torch.cat([ids, mind(ids)[:, -1].argmax(-1)[:, None]], 1)
        for k, row in zip(who, ids[:, size:].tolist()):
            stop = next((j for j, t in enumerate(row) if t in (TRUE, FALSE)), None); out[k] = row if stop is None else row[:stop + 1]
    return out


def test(mind, n, rough, walk, pairs=200):
    P = [pair(n, rough, walk) for _ in range(pairs)]; said = write(mind, [q for p in P for q, _, _ in p], n + 6)
    return sum(all(said[2 * k + j][-1:] == [TRUE if p[j][2] else FALSE] for j in (0, 1)) for k, p in enumerate(P))


def words(ids): return " ".join(WORDS[t] for t in ids).replace(" .", ".")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("arm", choices=[f"{x}-{y}" for x in ("smooth", "rough") for y in ("walk", "answer")]); a.add_argument("--seconds", type=float, default=240)
    a.add_argument("--links", type=int, default=6); a.add_argument("--wide", type=int, default=96); a.add_argument("--deep", type=int, default=3); a.add_argument("--threads", type=int, default=6); a.add_argument("--seed", type=int, default=1); a = a.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed); torch.set_num_threads(a.threads); rough, walk = a.arm.startswith("rough"), a.arm.endswith("walk")
    mind = Mind(a.wide, a.deep); opt = torch.optim.AdamW(mind.parameters(), 3e-3, betas=(.9, .95), weight_decay=.01); t0, n, spent = time.time(), 0, 0.0
    print(f"{a.arm} · {sum(p.numel() for p in mind.parameters()):,} numbers, all of them random", flush=True)
    while (spent := (time.time() - t0) / a.seconds) < 1:
        rows = [s for _ in range(32) for s in pair(random.randint(1, min(a.links, 1 + n // 150)), rough, walk)]; long = max(len(q) + len(t) for q, t, _ in rows)
        ids, aim = torch.zeros(len(rows), long, dtype=torch.long), torch.full((len(rows), long), -100)
        for k, (q, t, _) in enumerate(rows): ids[k, :len(q + t)] = torch.tensor(q + t); aim[k, len(q) - 1:len(q + t) - 1] = torch.tensor(t)
        for g in opt.param_groups: g["lr"] = 3e-3 * min(1, (n + 1) / 100) * max(.1, 1 - spent)
        loss = F.cross_entropy(mind(ids).flatten(0, 1), aim.flatten(), ignore_index=-100); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(mind.parameters(), 1.0); opt.step(); n += 1
        if n % 500 == 0: print(f"  {time.time() - t0:4.0f} s · {n * 64:7,} puzzles · {test(mind, 3, False, walk, 100):3d} of 100 new smooth pairs, three links", flush=True)
    print(f"done, {n * 64:,} puzzles in {time.time() - t0:.0f} s. New pairs of 200, a coin gets about 50:")
    for name, r in (("no shortcut", False), ("shortcut left in", True)): print(f"  {name:17s}", " · ".join(f"{k} links {test(mind, k, r, walk)}" for k in (1, 2, 3, 4, 5, 6, 7, 8)), flush=True)
    print("\nOne pair, and what it writes:")
    for q, t, right in pair(3, False, walk): print("  " + words(q[:-3]) + f"\n    {WORDS[q[-3]]}, {WORDS[q[-2]]}?   it writes: {words(write(mind, [q], 12)[0])}   (true answer: {right})")
