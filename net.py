"""net.py  ·  Sophontic's 124M: same weights, same layout, same answers as their forward, but the puzzle is read once and
remembered (a KV cache) instead of five times. python net.py compares the two on real puzzles.

Three ways to ask it:
  answers()  the way the winner answers: four hidden steps, then one word
  speak()    it writes its steps, and what stands after "###" counts
  direct()   read the puzzle, say the word. No hidden steps
"""
import json, os, sys, torch, torch.nn.functional as F
import fixnorm  # noqa: F401  the gradient fix, see there
from get import COT, REPO, WINNER

if not REPO.is_dir(): sys.exit("Their model code isn't here yet. Run: python get.py")
sys.path.insert(0, str(REPO / "demo/models/pytorch"))
from sophontic_geometric_reasoning import _load_model, _predict_batch  # noqa: E402

HASH, SPACE, TRUE, FALSE = 21017, 220, 17821, 25101                    # GPT-2's tokens for "###", " ", "True", "False"
if torch.cuda.is_available() and os.environ.get("MEM"):               # MEM=0.5 keeps half the card free for your desktop
    torch.cuda.set_per_process_memory_fraction(float(os.environ["MEM"]))


def device():
    """a card if there is one. Apple's mps is untried, so it's yours to ask for: DEVICE=mps"""
    return torch.device(os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))


def half(dev):
    """16-bit on a card that can, 32-bit everywhere else"""
    return torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda" and torch.cuda.is_bf16_supported())


def load(arm, dev):
    """"winner", or an arm you practised (runs/ARM/last.pt), or a path to weights in the same layout"""
    if not WINNER.is_file(): sys.exit("The winner isn't here yet. Run: python get.py")
    m, tok, most = _load_model(WINNER, dev)
    if arm != "winner":
        path = arm if os.path.isfile(arm) else f"runs/{arm}/last.pt"
        m.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu").items()})
    return m.to(dev).eval(), tok, most


def load_cot(dev):
    """their chain-of-thought model, the one that lost"""
    if not COT.is_file(): sys.exit("The chain-of-thought model isn't here yet. Run: python get.py cot")
    from safetensors.torch import load_file
    from holodiff.gpt2 import GPT2CoconutConfig, GPT2CoconutModel
    from holodiff.tokenizer import build_gpt2_coconut_tokenizer
    tok = build_gpt2_coconut_tokenizer(); s = load_file(str(COT)); words, wide = s["token_embedding.weight"].shape
    m = GPT2CoconutModel(GPT2CoconutConfig(words, s["position_embedding.weight"].shape[0], 12, 12, wide), latent_token_id=tok.latent_token_id)
    odd = m.load_state_dict(s, strict=False); assert not odd.missing_keys, odd
    return m.to(dev).eval(), tok


def block(b, x, kv, mask, causal):
    B, T, D = x.shape; at = b.attn
    q, k, v = (t.view(B, T, at.num_heads, at.head_dim).transpose(1, 2) for t in at.c_attn(b.ln_1(x)).chunk(3, -1))
    if kv is not None: k, v = torch.cat([kv[0], k], 2), torch.cat([kv[1], v], 2)
    if mask is None: y = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    else: y = ((q @ k.transpose(-1, -2)) / at.head_dim ** .5).masked_fill(~mask, -1e9).softmax(-1) @ v    # the built-in one gave me NaN gradients here
    x = x + at.c_proj(y.transpose(1, 2).reshape(B, T, D))
    return x + b.mlp.c_proj(F.gelu(b.mlp.c_fc(b.ln_2(x)), approximate="tanh")), (k, v)


def run(m, x, cache=None, mask=None, causal=False):
    if mask is not None and torch.is_autocast_enabled("cuda"):         # the short masked passes stay in 32-bit: on my card the 16-bit
        with torch.autocast("cuda", enabled=False):                    # matrix kernel read outside its own memory on these shapes
            return run(m, x.float(), [(k.float(), v.float()) for k, v in cache], mask, causal)
    new = []
    for i, b in enumerate(m.blocks):
        x, kv = block(b, x, None if cache is None else cache[i], mask, causal); new.append(kv)
    return m.ln_f(x), new


def pad(seqs, dev, fill=50256):
    longest = max(map(len, seqs))
    return torch.tensor([s + [fill] * (longest - len(s)) for s in seqs], device=dev), torch.tensor([len(s) for s in seqs], device=dev)


def think(m, tok, prompts, dev):
    """what it wants to say at the answer slot, after the winner's four hidden steps"""
    ids, n = pad([tok.encode_question(p) + [tok.start_latent_token_id] for p in prompts], dev); B, T = ids.shape
    row, pos = torch.arange(B, device=dev), torch.arange(T, device=dev)
    h, kv = run(m, m.token_embedding(ids) + m.position_embedding(pos), causal=True)
    see = pos[None] < n[:, None]                                       # which remembered places are real and not padding
    x = h[row, n - 1]
    for _ in range(3):                                                 # hidden steps 1 to 3, one at a time; the 4th rides with the tail
        see = torch.cat([see, see.new_ones(B, 1)], 1)
        h, kv = run(m, x[:, None], kv, see[:, None, None]); x = h[:, 0]
    tail = torch.tensor([tok.end_latent_token_id, HASH, SPACE], device=dev)
    e = m.token_embedding(tail)[None] + m.position_embedding(n[:, None] + 4 + torch.arange(3, device=dev)[None])
    e = torch.cat([x[:, None], e], 1); C = see.shape[1]
    tri = torch.ones(4, 4, dtype=torch.bool, device=dev).tril()[None].expand(B, 4, 4)
    h, _ = run(m, e, kv, torch.cat([see[:, None, :].expand(B, 4, C), tri], 2)[:, None])
    return m.lm_head(h[:, 3])


def direct(m, tok, prompts, dev):
    ids, n = pad([tok.encode_question(p) + [HASH, SPACE] for p in prompts], dev)
    h, _ = run(m, m.token_embedding(ids) + m.position_embedding(torch.arange(ids.shape[1], device=dev)), causal=True)
    return m.lm_head(h[torch.arange(len(prompts), device=dev), n - 1])


@torch.no_grad()
def answers(m, tok, prompts, dev, bs=48, way=think):
    out, todo = {}, sorted(set(prompts), key=len)
    for i in range(0, len(todo), bs):
        b = todo[i:i + bs]
        with half(dev): best = way(m, tok, b, dev).float().argmax(-1).tolist()
        out.update((p, tok.decode([t]).strip()) for p, t in zip(b, best))
    return out


@torch.no_grad()
def speak(m, tok, prompts, dev, most=640, bs=48):
    """always takes the likeliest next word, stops at the end of the text"""
    out, todo = {}, sorted(set(prompts), key=len)
    for i in range(0, len(todo), bs):
        b = todo[i:i + bs]
        with half(dev):
            ids, n = pad([tok.encode_question(p) for p in b], dev); B, T = ids.shape; pos = torch.arange(T, device=dev)
            h, kv = run(m, m.token_embedding(ids) + m.position_embedding(pos), causal=True)
            see = pos[None] < n[:, None]; nxt = m.lm_head(h[torch.arange(B, device=dev), n - 1]).argmax(-1)
            got, done = [nxt], nxt == tok.eos_token_id
            for k in range(min(most, 1023 - T)):
                if done.all(): break
                see = torch.cat([see, see.new_ones(B, 1)], 1)
                h, kv = run(m, (m.token_embedding(nxt) + m.position_embedding(n + k))[:, None], kv, see[:, None, None])
                nxt = m.lm_head(h[:, 0]).argmax(-1); got.append(nxt); done |= nxt == tok.eos_token_id
        for p, row in zip(b, torch.stack(got, 1).tolist()):
            if tok.eos_token_id in row: row = row[:row.index(tok.eos_token_id)]
            out[p] = tok.decode(row)
    return out


def said(text):
    """their own rule for a written answer: what stands after the last "###" """
    t = text.rsplit("###", 1)[-1].strip() if "###" in text else ""
    return t if t in ("True", "False") else "?"


if __name__ == "__main__":
    dev = device(); m, tok, most = load("winner", dev)
    ps = [r[k] for r in map(json.loads, open("sets/moved.jsonl")) if r["set"] == "middle" for k in "ab"][::13]
    mine = answers(m, tok, ps, dev); theirs = {}
    for i in range(0, len(ps), 8): theirs.update(zip(ps[i:i + 8], _predict_batch(m, tok, ps[i:i + 8], most, dev)))
    print(f"{len(theirs)} puzzles on {dev}; same answer from their forward and mine: {sum(mine[p] == theirs[p] for p in theirs)}")
