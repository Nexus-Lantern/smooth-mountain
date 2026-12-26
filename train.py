"""train.py KIND TEACH [options]  ·  one more practice for the little model

  KIND    rough | smooth | forks      what the puzzles are like (see gen.py)
  TEACH   answer | walk               told only True or False, or shown every step and then the answer

The four arms of the film, and the one after it:
  python train.py smooth answer
  python train.py rough walk
  python train.py smooth walk
  python train.py forks walk --start smooth-walk
Each is 5,000 batches of 32 pairs, both sides, 1 to 6 links, AdamW at 5e-5 with warmup and cosine, one seed.
Try it small first:  python train.py smooth walk --batches 20 --exam 2 --name try

Writes runs/NAME/last.pt, log.jsonl and how.json. Then: python test.py NAME
"""
import argparse, json, math, os, random, time, torch, torch.nn.functional as F
from gen import make
from net import FALSE, HASH, SPACE, TRUE, answers, device, direct, half, load, pad, run, said, speak, think

ORDER = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ORDER.add_argument("kind", choices=("rough", "smooth", "forks")); ORDER.add_argument("teach", choices=("answer", "walk"))
ORDER.add_argument("--name", help="the folder in runs/ (default: KIND-TEACH)")
ORDER.add_argument("--start", default="winner", help="winner, an arm you already have, or a path (from_gpt2.py makes one)")
ORDER.add_argument("--batches", type=int, default=5000)
ORDER.add_argument("--pairs", type=int, default=32, help="pairs in a batch; fewer needs less memory and is a different practice")
ORDER.add_argument("--parts", type=int, help="walk only: a batch goes through in this many pieces, same sum, less memory (default: 4 when there are more than 8 pairs)")
ORDER.add_argument("--links", type=int, default=6, help="the longest walk it practises")
ORDER.add_argument("--least", type=int, default=1, help="the shortest; 0 = no link at all")
ORDER.add_argument("--rate", type=float, default=5e-5)
ORDER.add_argument("--ladder", action="store_true", help="answer only: starts at --least, one link more once 9 of 10 are right")
ORDER.add_argument("--direct", action="store_true", help="answer only: without the winner's four hidden steps")
ORDER.add_argument("--swapped", action="store_true", help="answer only: True means False. A check that the trainer can teach anything at all")
ORDER.add_argument("--exam", type=int, default=24, help="pairs of each length in the small exam every 500 batches")


def practice(o, top):
    """batches without end, the same ones for the answer arm and the walk arm. top[0] is the longest walk right now"""
    rng = random.Random(f"{o.kind}:ladder:1225" if o.ladder else f"{o.kind}:0:1225")
    while o.ladder: yield [make(rng, top[0] if rng.random() < .5 else rng.randint(o.least, top[0]), o.kind) for _ in range(o.pairs)]
    while True:                                                       # eight batches at a time, sorted by length so little is padding
        ps = sorted((make(rng, rng.randint(o.least, o.links), o.kind) for _ in range(o.pairs * 8)), key=lambda p: len(p["a"]))
        batches = [ps[i:i + o.pairs] for i in range(0, len(ps), o.pairs)]; rng.shuffle(batches); yield from batches


def learn_answer(o, m, tok, rows, dev):
    """told only True or False. Returns the loss and which ones it got"""
    y = torch.tensor([TRUE if (ans == "True") != o.swapped else FALSE for _, ans, _ in rows], device=dev)
    with half(dev): out = (direct if o.direct else think)(m, tok, [p for p, _, _ in rows], dev).float(); loss = F.cross_entropy(out, y)
    loss.backward(); return loss.detach(), out.argmax(-1) == y


def learn_walk(o, m, tok, rows, dev):
    """shown the walk and then the answer. Only what it should write counts, not the puzzle"""
    asks = [tok.encode_question(p) for p, _, _ in rows]; total = 0.0
    tells = [tok.encode_plain(walk + "### " + ans) + [tok.eos_token_id] for _, ans, walk in rows]; words = sum(map(len, tells))
    for z in range(o.parts):
        A, T = asks[z::o.parts], tells[z::o.parts]
        with half(dev):
            ids, n = pad([a + t for a, t in zip(A, T)], dev); pos = torch.arange(ids.shape[1], device=dev)
            h, _ = run(m, m.token_embedding(ids) + m.position_embedding(pos), causal=True)
            begin = torch.tensor([len(a) for a in A], device=dev)[:, None]; on = (pos[None, :-1] >= begin - 1) & (pos[None, :-1] < n[:, None] - 1)
            loss = F.cross_entropy(m.lm_head(h[:, :-1][on]).float(), ids[:, 1:][on], reduction="sum") / words
        loss.backward(); total = total + loss.detach()
    return total, None


def exam(o, m, tok, pairs, dev):
    m.eval(); P = [r[k] for r in pairs for k in "ab"]
    if o.teach == "answer": a = answers(m, tok, P, dev, way=direct if o.direct else think)
    else: a = {p: said(t) for p, t in speak(m, tok, P, dev, most=420, bs=24).items()}
    m.train(); right = {}
    for r in pairs: right[r["links"]] = right.get(r["links"], 0) + all(a[r[k]] == r[k + "_ans"] for k in "ab")
    return right


def main(o):
    o.name = o.name or f"{o.kind}-{o.teach}"; o.parts = o.parts or (4 if o.pairs > 8 else 1); out = f"runs/{o.name}"
    if os.path.exists(f"{out}/last.pt"): raise SystemExit(f"{out} is already there. Move it, or give this one another --name.")
    if o.ladder and o.teach != "answer": raise SystemExit("--ladder is for the answer arms")
    os.makedirs(out, exist_ok=True); json.dump(vars(o), open(f"{out}/how.json", "w"), indent=1)
    torch.manual_seed(1225); dev = device(); m, tok, _ = load(o.start, dev); m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=o.rate, weight_decay=.01, betas=(.9, .95), fused=dev.type == "cuda")
    val = [make(random.Random(f"val:{h}:{i}"), h, "forks" if o.kind == "forks" else "smooth") for h in range(o.least, 9) for i in range(o.exam)]
    print(f"{o.name}: {o.batches} batches of {o.pairs} pairs on {dev}, starting from {o.start}", flush=True)
    top = [o.least if o.ladder else o.links]; batches = practice(o, top); losses, t0 = [], time.time(); hit = seen = 0
    log = open(f"{out}/log.jsonl", "w")
    for step in range(1, o.batches + 1):
        for g in opt.param_groups: g["lr"] = o.rate * min(1, step / 200) * (.05 + .95 * .5 * (1 + math.cos(math.pi * step / o.batches)))
        pairs = next(batches); rows = [(p[k], p[k + "_ans"], p[k + "_walk"]) for p in pairs for k in "ab"]; opt.zero_grad(set_to_none=True)
        loss, ok = (learn_answer if o.teach == "answer" else learn_walk)(o, m, tok, rows, dev)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); losses.append(loss)
        if o.ladder:                                                  # the puzzles are always new, so the practice itself is the exam
            at = torch.tensor([p["links"] == top[0] for p in pairs for _ in "ab"], device=dev); hit += (ok & at).sum().item(); seen += at.sum().item()
            if step % 40 == 0:
                if hit > .9 * seen and top[0] < o.links: top[0] += 1; print(f"batch {step}: {hit} of {seen} right, now up to {top[0]} links", flush=True)
                elif step % 200 == 0: print(f"batch {step}: {hit} of {seen} right at {top[0]} links", flush=True)
                hit = seen = 0
        if step in (10, 50, 100, 200) or step == o.batches and o.batches < 500:
            print(f"batch {step}: loss {torch.stack(losses[-20:]).mean().item():.4f}, {(time.time() - t0) / step:.2f} s a batch", flush=True)
        if step % 500 == 0 or step == o.batches:
            rec = dict(batch=step, seconds=round(time.time() - t0), loss=round(torch.stack(losses).mean().item(), 4)); losses = []
            rec[f"right_of_{o.exam}_by_links"] = exam(o, m, tok, val, dev); torch.cuda.empty_cache()
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            torch.save({k: v.half() for k, v in m.state_dict().items()}, f"{out}/now.pt")
    os.replace(f"{out}/now.pt", f"{out}/last.pt"); print("done:", f"{out}/last.pt")
    if dev.type == "cuda": print(f"most of the card's memory it ever used: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__": main(ORDER.parse_args())
