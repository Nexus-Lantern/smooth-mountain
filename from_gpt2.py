"""from_gpt2.py  ·  plain GPT-2 124M (OpenAI, 2019) in the layout of Sophontic's model: a mind of the same size that never saw
one of these puzzles. The three added tokens start near the average of the others. -> theirs/gpt2-start.pt

  python get.py winner gpt2 && python from_gpt2.py
  python train.py smooth answer --ladder --least 0 --start theirs/gpt2-start.pt --name gpt2-ladder
"""
import sys, torch
from safetensors.torch import load_file
from get import GPT2, HOME
from net import load, run

if __name__ == "__main__":
    if not GPT2.is_file(): sys.exit("Plain GPT-2 isn't here yet. Run: python get.py winner gpt2")
    m, tok, _ = load("winner", torch.device("cpu")); have = m.state_dict(); plain = load_file(str(GPT2)); torch.manual_seed(1225)
    e = plain["wte.weight"]; words = torch.cat([e, e.mean(0) + .02 * torch.randn(3, e.shape[1])]); new = {}
    for k, old in have.items():
        if k in ("token_embedding.weight", "lm_head.weight"): v = words
        elif k == "position_embedding.weight": v = plain["wpe.weight"]
        else:
            n = k.replace("blocks.", "h."); v = plain[n]
            if n.endswith("weight") and v.ndim == 2: v = v.t()                  # GPT-2 keeps its matrices lying on their side
        assert v.shape == old.shape, (k, v.shape, old.shape); new[k] = v.contiguous().clone()
    m.load_state_dict(new); to = HOME / "gpt2-start.pt"; torch.save(new, to); print("->", to)
    ids = torch.tensor([tok.encode_plain("The capital of France is the city of")])
    with torch.no_grad():
        for _ in range(12):
            h, _c = run(m, m.token_embedding(ids) + m.position_embedding(torch.arange(ids.shape[1])), causal=True)
            ids = torch.cat([ids, m.lm_head(h[:, -1]).argmax(-1, keepdim=True)], 1)
    print("does it still talk like GPT-2?", tok.decode(ids[0].tolist()))
