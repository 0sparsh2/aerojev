"""Gate 1 evaluation (eval/eval_general.py).

  python tests/test_eval_general.py

  - Aerospace questions reach the general model with exactly the instructions and options eval/jev.py sent Jev, in
    all three variants.
  - A tiny random model of each arm runs tier A on gold (scored by aerojev.metrics.summarize, compared with Jev 1.14
    from results/jev-plain, plus the shuffled-option check) and tier C on two stand-in tasks (benchmarks.load is
    replaced, so no download), one with 30 options, which arm B answers in grouped passes. Published systems are
    scored on the same rows.
  - The Gate 1 verdict: either route passes it; it is complete only for the plain variant, no --limit, both tiers.
No download; well under a minute on a laptop CPU.
"""

import contextlib
import io
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # for test_train_general (not "tests.": see there)

from aerojev.prompt import materialize
from eval import eval_general as eg
from eval.evaluate import ALLQ
from eval.jev import RULES, to_jev
from general import benchmarks, contract
from test_train_general import tiny_mlm
from train import train_general as tg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def check_same_inputs(records):
    for variant in RULES:
        for r in records:
            for q in ALLQ:
                qd, keys = materialize(q)
                e, j = eg.aerospace_example(r, qd, variant), to_jev(qd, variant)
                assert e["question"]["instructions"] == j["instructions"] and e["question"]["type"] == j["type"]
                opts = e["question"]["options"]
                assert [o["key"] for o in opts] == keys and e["label"] == r["labels"][qd["id"]]
                if j["type"] == "choice":
                    assert {o["key"]: o["description"] for o in opts} == j["criteria"]
                elif j["type"] == "score":
                    assert [o["description"] for o in opts] == j["criteria"]
                else:
                    assert keys == ["yes", "no"]


def fake_tasks():
    """Two stand-ins for general/benchmarks.py tasks: a 3-option system-one task and a 30-option elcronos task."""
    words = ["alpha", "beta", "gamma", "delta", "omega"]
    s1 = [benchmarks.example("s1/fake", i, f"the {words[i % 5]} item number {i}", "Which sort of item is this?",
                             [("a", "first sort"), ("b", "second sort"), ("c", "third sort")], "abc"[i % 3],
                             {"jev": {"pred": "abc"[i % 3] if i % 4 else "a", "conf": 0.9},
                              "kev-0.8b": {"pred": "a", "conf": None}})
          for i in range(12)]
    opts = [(f"t{k}", f"topic {k}") for k in range(30)]
    el = [benchmarks.example("el/wide", i, f"a note about {words[i % 5]}", "Which single topic is this?", opts,
                             f"t{i % 30}", {"jev-1.13": {"pred": f"t{i % 30}" if i % 2 else None, "conf": 0.5}})
          for i in range(8)]
    return {"s1/fake": s1, "el/wide": el}


def run(argv):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        eg.main(argv)
    return out.getvalue()


def main():
    gold = [json.loads(l) for l in open(os.path.join(ROOT, "data/processed/gold.jsonl"))]
    check_same_inputs(gold[:5])

    tasks = fake_tasks()
    benchmarks.load = lambda task, cache=None: tasks[task]
    benchmarks.TASKS = list(tasks)
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "tiny")
        texts = []
        for variant in ("plain", "playbook"):
            for r in gold:
                for seed in (None, 1):
                    rng = __import__("random").Random(f"{seed}-{r['id']}") if seed is not None else None
                    for q in ALLQ:
                        qd, _ = materialize(q, rng=rng, shuffle=seed is not None)
                        e = eg.aerospace_example(r, qd, variant)
                        texts += [contract.markers(e), contract.letters(e)]
        for ex in tasks.values():
            for e in ex:
                texts.append(contract.markers(e))
                for i in range(0, 30, 15):
                    texts.append(contract.letters(dict(e, question={**e["question"],
                                                                    "options": e["question"]["options"][i:i + 15]})))
        tiny_mlm(base, texts)

        for arm in tg.ARMS:
            tok = tg.AutoTokenizer.from_pretrained(base)
            model = tg.GeneralDecider(base, arm, tok)
            mdir = os.path.join(tmp, arm, "model")
            tg.save_decider(model, tok, mdir, base, 1024)

            out_dir = os.path.join(tmp, arm, "eval")
            log = run(["--model", mdir, "--out", out_dir, "--aero-sets", "gold", "--device", "cpu"])
            m = json.load(open(os.path.join(out_dir, "metrics.json")))
            g = m["aerospace"]["sets"]["gold"]
            assert g["records"] == 80 and g["unsupported"] == 0, g
            assert len(open(os.path.join(out_dir, "preds_aerospace_gold.jsonl")).readlines()) == 80 * len(ALLQ)
            assert set(g["holdout_questions"]) == {"supplier_region", "mentions_new_date", "military_program"}
            assert g["jev"]["core_mean_accuracy"] == json.load(open(os.path.join(
                ROOT, "results/jev-plain/metrics.json")))["sets"]["gold"]["raw"]["core_mean_accuracy"]
            assert set(m["aerospace"]["gold_permutation"]) == {"choice_agreement_with_canonical",
                                                               "choice_accuracy_shuffled"}

            b = m["bench"]
            assert set(b) == {"s1/fake", "el/wide"} and b["el/wide"]["unsupported"] == 0
            assert b["el/wide"]["passes_max"] == (1 if arm == "markers" else 3), b["el/wide"]
            assert b["s1/fake"]["refs"]["jev"]["accuracy"] == round(10 / 12, 4)  # answers a on rows 4, 8 (truth b, c)
            assert b["s1/fake"]["refs"]["kev-0.8b"]["accuracy"] == round(4 / 12, 4)
            assert b["el/wide"]["refs"]["jev-1.13"]["accuracy"] == 0.5  # failed calls count as wrong
            for name in ("s1__fake", "el__wide"):
                for p in map(json.loads, open(os.path.join(out_dir, f"preds_bench_{name}.jsonl"))):
                    assert len(p["probs"]) == len(p["keys"]) and abs(sum(p["probs"]) - 1) < 1e-3

            gate = m["gate1"]
            c = gate["routes"]["tier_c_mean"]
            assert c["tasks"] == 2 and c["jev"] == round((round(10 / 12, 4) + 0.5) / 2, 4), c
            assert gate["complete"] and "Gate 1:" in log, gate

            limited = run(["--model", mdir, "--out", os.path.join(tmp, arm, "lim"), "--tiers", "aerospace",
                           "--aero-sets", "gold", "--limit", "3", "--variant", "playbook", "--device", "cpu"])
            gl = json.load(open(os.path.join(tmp, arm, "lim", "metrics.json")))
            assert gl["aerospace"]["sets"]["gold"]["records"] == 3 and not gl["gate1"]["complete"]
            assert "incomplete" in limited

            # nothing fits in 20 tokens: every answer is unsupported and counts as wrong
            run(["--model", mdir, "--out", os.path.join(tmp, arm, "short"), "--tiers", "aerospace", "--aero-sets",
                 "gold", "--limit", "2", "--eval-max-len", "20", "--device", "cpu"])
            gs = json.load(open(os.path.join(tmp, arm, "short", "metrics.json")))["aerospace"]["sets"]["gold"]
            assert gs["unsupported"] == 2 * len(ALLQ) and gs["raw"]["core_mean_accuracy"] == 0.0, gs["raw"]

    class A:
        variant, limit = "plain", None
    near = {"aerospace": {"sets": {"gold": {"raw": {"core_mean_accuracy": 0.83}, "jev": {"core_mean_accuracy": 0.869}}}},
            "bench": {"s1/x": {"accuracy": 0.5, "jev_ref": "jev", "refs": {"jev": {"accuracy": 0.9}}}}}
    g = eg.gate1(near, A)
    assert g["routes"]["aerospace_gold"]["within"] and not g["routes"]["tier_c_mean"]["within"] and g["pass"]
    near["aerospace"]["sets"]["gold"]["raw"]["core_mean_accuracy"] = 0.80
    assert not eg.gate1(near, A)["pass"]
    print("OK eval general: same inputs as Jev; tiers A and C on both arms; Gate 1 verdict")


if __name__ == "__main__":
    main()
