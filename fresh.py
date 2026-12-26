"""fresh.py  ·  1,200 new puzzles out of Sophontic's own generator (seed 122511), for the question "or did it learn its test by heart?"

Writes sets/fresh.jsonl. Single answers, so both sides of a row are the same puzzle. Any prompt that also stands in their
frozen test is dropped. Their two package files that import halves of the repository which weren't published are stepped over.
"""
import collections, json, os, sys, types
from get import REPO
from solver import curriculum

for name in ("qsd_generators", "qsd_generators.minibench"):
    module = types.ModuleType(name); module.__path__ = [str(REPO / name.replace(".", "/"))]; sys.modules[name] = module
from qsd_generators.minibench.generate import ALL_TASKS, generate_dataset

if __name__ == "__main__":
    seen = {r[s]["prompt"] for r in curriculum() for s in ("original", "perturbed")}
    made = [p.to_eval_record() for p in generate_dataset(1200, ALL_TASKS, ["L1", "L2", "L3", "L4", "L5"], split="test",
                                                         base_seed=122511, d1_include_both_queries=True)]
    new = [r for r in made if r["prompt"] not in seen]; os.makedirs("sets", exist_ok=True)
    with open("sets/fresh.jsonl", "w") as f:
        for r in new:
            m = r["metadata"]
            f.write(json.dumps(dict(set="fresh-" + m["task_type"], level=int(m["difficulty"][1]), a=r["prompt"], a_ans=r["expected"],
                                    b=r["prompt"], b_ans=r["expected"])) + "\n")
    print(len(made), "made,", len(new), "not in their test:", dict(collections.Counter(r["metadata"]["task_type"] for r in new)))
