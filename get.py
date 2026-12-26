"""get.py [winner] [cot] [gpt2]  ·  fetches what this repo uses and doesn't ship, and checks every file's hash.

  always    Sophontic's repository at one fixed commit        10 MB   their word lists, their loader, their test
  winner    the 124M that scored 3,000 of 3,000              652 MB   (what you get if you name nothing)
  cot       their other 124M, the one that writes its steps  655 MB
  gpt2      plain GPT-2 of the same size, OpenAI 2019        548 MB   only for from_gpt2.py

Everything lands in ./theirs (or wherever SMOOTH_HOME points). Their files keep their own license: see NOTICE.
"""
import hashlib, importlib.util, os, sys, tarfile, tempfile, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path(os.environ.get("SMOOTH_HOME", HERE / "theirs"))
COMMIT = "df9caf53b5a0f43f6fa61e9fd96b1a74fd497b60"          # 2026-12-11, the commit all my numbers come from
REPO = HOME / f"Geometric-Reasoner-124M-{COMMIT}"
CURRICULUM = REPO / "demo/data/curriculum/test-curriculum.jsonl"
CURRICULUM_SHA = "ac390874bf76eda7c0c8c6d16e87d2954ac51eabce885818e59e46412bdec7b4"

RELEASE = "https://github.com/SophonticAI/Geometric-Reasoner-124M/releases/download/v1.0.0/"
GPT2_AT = "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/"
WEIGHTS = {                                                  # name: (where from, file name here, sha256)
    "winner": (RELEASE + "sophontic-reasoner-phase4b-step1000.safetensors", "winner.safetensors",
               "07ec2e4489b3bfdfaf5aa19e5b39221908ae73eae186ea2b7148fb35c78ce843"),
    "cot": (RELEASE + "cot-terminal-step01000.safetensors", "cot.safetensors",
            "456c96e0a376b0618279cbb1152dfe59842b052f89adace6207956c3afdbad6d"),
    "gpt2": (GPT2_AT + "model.safetensors", "gpt2.safetensors",
             "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"),
}
WINNER, COT, GPT2 = (HOME / WEIGHTS[k][1] for k in ("winner", "cot", "gpt2"))


def vocabulary():
    """their published word lists (nonsense classes, adjectives, names), read straight from the one file that holds them"""
    path = REPO / "qsd_generators/minibench/vocabulary.py"
    if not path.is_file(): sys.exit("Their word lists aren't here yet. Run: python get.py")
    spec = importlib.util.spec_from_file_location("vocabulary", path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 23), b""): h.update(chunk)
    return h.hexdigest()


def fetch(url, to):
    part = to.with_suffix(".part"); done = 0
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        for chunk in iter(lambda: r.read(1 << 20), b""):
            f.write(chunk); done += len(chunk)
            if total and sys.stdout.isatty(): print(f"\r  {done >> 20} of {total >> 20} MB", end="", flush=True)
    if total and sys.stdout.isatty(): print()
    part.replace(to)


def main(names):
    unknown = [n for n in names if n not in WEIGHTS]
    if unknown: sys.exit(f"I don't know {unknown}. Pick from {list(WEIGHTS)}.")
    HOME.mkdir(parents=True, exist_ok=True)
    if not CURRICULUM.is_file():
        print("Sophontic's repository, commit", COMMIT[:7])
        with tempfile.TemporaryDirectory(dir=HOME) as tmp:
            ball = Path(tmp) / "repo.tar.gz"
            fetch(f"https://codeload.github.com/SophonticAI/Geometric-Reasoner-124M/tar.gz/{COMMIT}", ball)
            with tarfile.open(ball) as t: t.extractall(HOME, filter="data")
    if sha256(CURRICULUM) != CURRICULUM_SHA: sys.exit("Their test isn't the file I used. Delete it and run me again.")
    print("ok   their repository and their 3,000 pairs")
    for n in names:
        url, name, want = WEIGHTS[n]; to = HOME / name
        if not to.is_file(): print(n, url); fetch(url, to)
        if sha256(to) != want: sys.exit(f"{to} has the wrong hash. Delete it and run me again.")
        print("ok  ", n, "->", to)


if __name__ == "__main__": main(sys.argv[1:] or ["winner"])
