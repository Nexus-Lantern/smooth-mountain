"""shape.py [--steps 12000] [--x 0.15 --a 0.6]  ·  a map that grows inside

A network of 201,000 numbers reads an endless stream of A, B and C and only ever guesses the next letter. The stream comes from a
small hidden machine with three rooms. What can be known about which room it's in, given the letters so far, is a point in a
triangle, and all those points together make a fractal. Nobody shows the network that map. Does it grow inside anyway?

After Shai, Marzen, Teixeira, Gietelink Oldenziel and Riechers, 2024, arXiv 2405.15943, rebuilt from their description.
-> runs/shape.png: the exact map, the network before any practice, the network after. runs/shape.npz: the points.
A second machine to try: --x 0.05 --a 0.85
"""
import argparse, math, os, struct, time, zlib
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import fixnorm  # noqa: F401  see there

LETTERS, WIDE = 10, 64
FLAT = np.array([[1 / 2 ** .5, 1 / 6 ** .5], [-1 / 2 ** .5, 1 / 6 ** .5], [0, -2 / 6 ** .5]])        # the triangle laid flat


def machine(x, a):
    """T[letter][room now][room next]: the "Mess3" process"""
    b, y = (1 - a) / 2, 1 - 2 * x; ay, bx, by, ax = a * y, b * x, b * y, a * x
    T = np.array([[[ay, bx, bx], [ax, by, bx], [ax, bx, by]], [[by, ax, bx], [bx, ay, bx], [bx, ax, by]], [[by, bx, ax], [bx, by, ax], [bx, bx, ay]]])
    assert np.allclose(T.sum(0).sum(1), 1); return T


def exact_map(T):
    """all 59,049 streams of ten letters, how likely each is, and what can be known after reading it"""
    seqs, know, p = np.zeros((1, 0), int), np.ones((1, 3)) / 3, np.ones(1)
    for _ in range(LETTERS):
        nxt = np.einsum("ni,kij->nkj", know, T); q = nxt.sum(-1); know = (nxt / q[..., None]).reshape(-1, 3); p = (p[:, None] * q).reshape(-1)
        seqs = np.concatenate([np.repeat(seqs, 3, 0), np.tile(np.arange(3), len(seqs))[:, None]], 1)
    return seqs, know, p


class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.a, s.b = nn.LayerNorm(WIDE), nn.LayerNorm(WIDE); s.q, s.o = nn.Linear(WIDE, 3 * WIDE), nn.Linear(WIDE, WIDE)
        s.f = nn.Sequential(nn.Linear(WIDE, 256), nn.GELU(), nn.Linear(256, WIDE))

    def forward(s, x):
        B, N, _ = x.shape; q, k, v = (t.view(B, N, 4, WIDE // 4).transpose(1, 2) for t in s.q(s.a(x)).chunk(3, -1))
        later = torch.ones(N, N, dtype=torch.bool, device=x.device).triu(1)
        w = (q @ k.transpose(-1, -2) / (WIDE // 4) ** .5).masked_fill(later, -1e9).softmax(-1)
        x = x + s.o((w @ v).transpose(1, 2).reshape(B, N, WIDE)); return x + s.f(s.b(x))


class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.e, s.p = nn.Embedding(3, WIDE), nn.Embedding(LETTERS, WIDE); s.bl = nn.Sequential(*[Block() for _ in range(4)])
        s.n = nn.LayerNorm(WIDE); s.u = nn.Linear(WIDE, 3, bias=False)

    def forward(s, i): return s.n(s.bl(s.e(i) + s.p.weight[None, :i.shape[1]]))


def look(net, S, know, p):
    """How much of the map is in there? Twice.
    fitted  the best straight-line readout of its insides, which is told what to look for
    plain   the two directions its insides vary most in, then only turned and sized onto the triangle. Nobody tells it anything"""
    with torch.no_grad(): H = torch.cat([net(S[i:i + 8192])[:, -1] for i in range(0, len(S), 8192)]).double().cpu().numpy()
    w = np.sqrt(p)[:, None]; pw = p[:, None]; mean = (pw * know).sum(0)
    Z = np.concatenate([H, np.ones((len(H), 1))], 1); fit = Z @ np.linalg.lstsq(Z * w, know * w, rcond=None)[0]
    fitted = 1 - (pw * (fit - know) ** 2).sum() / (pw * (know - mean) ** 2).sum()
    H = H - (pw * H).sum(0); _, V = np.linalg.eigh(H.T @ (H * pw)); two = H @ V[:, ::-1][:, :2]; true = (know - mean) @ FLAT
    U, sv, Vt = np.linalg.svd((two * pw).T @ true); laid = sv.sum() / (pw * two ** 2).sum() * two @ (U @ Vt)
    return fitted, 1 - (pw * (laid - true) ** 2).sum() / (pw * true ** 2).sum(), laid


def picture(path, clouds, know, size=640):
    """points of light on black, coloured by the corner of the triangle they lean to"""
    lean = know ** 3 / (know ** 3).sum(1, keepdims=True); colour = lean @ np.array([[1, .62, .15], [1, .22, .55], [.15, .85, .80]]); panels = []
    for xy in clouds:
        at = np.round(xy * size * .9 + [size / 2, size * .62]).astype(int); ok = ((at >= 0) & (at < size)).all(1); i = at[ok, 1] * size + at[ok, 0]
        many = np.bincount(i, minlength=size * size)[:, None]; light = np.stack([np.bincount(i, colour[ok, c], size * size) for c in range(3)], 1)
        panels.append((light / np.maximum(many, 1) * (1 - np.exp(-many * .5))).reshape(size, size, 3))
    im = (np.concatenate(panels, 1) * 255).astype(np.uint8); raw = b"".join(b"\0" + line.tobytes() for line in im)
    chunk = lambda name, data: struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    with open(path, "wb") as f: f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", im.shape[1], size, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--steps", type=int, default=12000); a.add_argument("--x", type=float, default=.15); a.add_argument("--a", type=float, default=.6); a = a.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); T = machine(a.x, a.a); seqs, know, p = exact_map(T)
    torch.manual_seed(1225); g = torch.Generator(dev).manual_seed(1225); net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0)
    flat = torch.tensor(T, dtype=torch.float32, device=dev).permute(1, 0, 2).reshape(3, 9); S = torch.tensor(seqs, device=dev)

    def streams(n):
        room, out = torch.randint(0, 3, (n,), generator=g, device=dev), []
        for _ in range(LETTERS + 1): k = torch.multinomial(flat[room], 1, generator=g)[:, 0]; out.append(k // 3); room = k % 3
        return torch.stack(out, 1)

    print(sum(q.numel() for q in net.parameters()), "numbers, on", dev); fitted, plain, before = look(net, S, know, p); t0, losses = time.time(), []
    print(f"before any practice   fitted {fitted:.4f} · plain {plain:.4f}   (1 = the whole map)", flush=True)
    marks = {round(a.steps * k / 10) for k in range(1, 11)} | {min(100, a.steps), min(1000, a.steps)}
    for step in range(1, a.steps + 1):
        for o in opt.param_groups: o["lr"] = 1e-3 * min(1, step / 100) * (.03 + .97 * .5 * (1 + math.cos(math.pi * step / a.steps)))
        s = streams(1024); loss = F.cross_entropy(net.u(net(s[:, :-1])).reshape(-1, 3), s[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.detach())
        if step in marks:
            fitted, plain, after = look(net, S, know, p)
            print(f"{step:6d} batches in  fitted {fitted:.4f} · plain {plain:.4f}   loss {torch.stack(losses[-200:]).mean().item():.4f}, {time.time() - t0:.0f} s", flush=True)
    os.makedirs("runs", exist_ok=True); true = (know - (p[:, None] * know).sum(0)) @ FLAT; picture("runs/shape.png", (true, before, after), know)
    np.savez_compressed("runs/shape.npz", know=know.astype(np.float32), likely=p, before=before.astype(np.float32), after=after.astype(np.float32))
    print("-> runs/shape.png  the exact map · before · after")
