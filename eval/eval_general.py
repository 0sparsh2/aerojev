"""Gate 1 evaluation of a general decision model (docs/GENERAL_DECISION_PLAN.md, sections 7.1 and 10).

  python -m eval.eval_general --model runs/gen-a/model --out results/gen-a
  python -m eval.eval_general --model runs/gen-a/model --out results/gen-a-playbook --tiers aerospace --variant playbook

--model is a model/ directory written by train/train_general.py (GeneralDecider.load reads it).

Tier A, aerospace, which is never in general training: every record of data/processed/{val,test,gold,injection}.jsonl
with all 12 catalogue questions. Each question is built exactly as eval/jev.py asked Jev (aerojev.prompt.materialize,
plus the playbook text of --variant), then rendered through general/contract.py like every general example.
Predictions are scored by aerojev.metrics.summarize, the code behind results/jev-*/metrics.json, so the numbers
compare directly with Jev 1.14's. Also: the 3 held-out questions, and gold with shuffled options (the same shuffle
as eval/jev.py). A prediction the model cannot make (too long) counts as wrong.

Tier C: the 16 reused tasks of general/benchmarks.py, fetched at run time from pinned commits into --bench-cache.
Scored by benchmarks.score, next to every published system on the same rows.

Gate 1, fixed before the pilot: pass if the model is within 5 points of Jev on aerospace gold (mean accuracy over the
9 core questions, plain variant, Jev 1.14) or on the mean accuracy over the tier C tasks (Jev 1.13). The verdict is
only "complete" for the plain variant, all of gold and all 16 tasks without --limit.

Writes <out>/metrics.json, <out>/preds_aerospace_<set>.jsonl and <out>/preds_bench_<source>__<task>.jsonl.
"""

import argparse
import json
import math
import os
import random
import time

import torch

from aerojev import schema
from aerojev.metrics import summarize
from aerojev.prompt import materialize
from eval.evaluate import ALLQ, CORE, permutation_consistency
from eval.jev import RULES
from general import benchmarks
from train.train_general import GeneralDecider, predict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TYPES = {"yesno": "noul", "score": "score", "choice": "choice"}
JEV_REF = {"s1": "jev", "el": "jev-1.13"}  # Jev's name among each benchmark's published systems
MARGIN = 0.05


def aerospace_example(r, qd, variant):
    """One aerospace record and materialized question as a general example: the instructions and options eval/jev.py
    sent Jev (to_jev), in general/compose.py's format."""
    text = qd["text"]
    if qd["id"] in RULES[variant]:
        text = f"{text}\n{RULES[variant][qd['id']]}"
    if qd["type"] == "yesno":
        options = [{"key": "yes", "description": "yes"}, {"key": "no", "description": "no"}]
    else:
        options = [{"key": o["key"], "description": o["description"]} for o in qd["options"]]
    return {"id": f"aerospace:{r['id']}:{qd['id']}", "domain": "aerospace", "split": r.get("split"), "rid": r["id"],
            "state": r["state"], "format": r.get("format"), "injected": False,
            "question": {"id": qd["id"], "type": TYPES[qd["type"]], "instructions": text, "options": options},
            "label": r["labels"][qd["id"]], "rule": None, "rule_in_text": False, "pair": None, "facts": {}}


def aerospace_rows(model, tok, arm, records, variant, max_len, device, batch, shuffle_seed=None):
    """-> prediction rows in eval/jev.py's format (logits = log-probabilities), and the unsupported count."""
    items = []
    for r in records:
        rng = random.Random(f"{shuffle_seed}-{r['id']}") if shuffle_seed is not None else None
        for q in ALLQ:  # in catalogue order, one rng per record: the same shuffles as eval/jev.py
            qd, keys = materialize(q, rng=rng, shuffle=shuffle_seed is not None)
            items.append((r, qd, keys))
    preds = predict(model, tok, [aerospace_example(r, qd, variant) for r, qd, _ in items], arm, max_len, device, batch)
    rows, unsupported = [], 0
    for (r, qd, keys), p in zip(items, preds):
        assert p["keys"] == keys, (p["keys"], keys)
        gold = r["labels"][qd["id"]]
        if p["probs"] is None:  # counts as wrong: all mass off the gold answer
            unsupported += 1
            g = keys.index(gold)
            probs = [1e-6 if i == g else (1 - 1e-6) / (len(keys) - 1) for i in range(len(keys))]
        else:
            probs = p["probs"]
        rows.append({"rid": r["id"], "qid": qd["id"], "type": qd["type"], "keys": keys,
                     "logits": [round(math.log(max(x, 1e-6)), 4) for x in probs], "gold": gold,
                     "format": r.get("format"), "unsupported": p["unsupported"]})
    return rows, unsupported


def tier_a(model, tok, arm, args, max_len):
    out = {"variant": args.variant, "sets": {}}
    jev_path = os.path.join(ROOT, "results", f"jev-{args.variant.replace('_', '-')}", "metrics.json")
    jev = json.load(open(jev_path)) if os.path.exists(jev_path) else None
    gold_rows = None
    for name in args.aero_sets.split(","):
        records = [json.loads(l) for l in open(os.path.join(ROOT, args.aero_data, f"{name}.jsonl"))]
        records = records[:args.limit] if args.limit else records
        t = time.time()
        rows, unsupported = aerospace_rows(model, tok, arm, records, args.variant, max_len, args.device, args.batch)
        spr = (time.time() - t) / len(records)
        with open(os.path.join(args.out, f"preds_aerospace_{name}.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        raw = summarize(rows, CORE)
        holdout = summarize([r for r in rows if r["qid"] not in CORE],
                            [q.id for q in schema.HOLDOUT_QUESTIONS])["per_question"]
        s = {"records": len(records), "raw": raw, "holdout_questions": holdout, "unsupported": unsupported,
             "sec_per_record": round(spr, 4)}
        if jev and name in jev["sets"]:
            j = jev["sets"][name]["raw"]
            s["jev"] = {"model": ",".join(jev.get("api", {}).get("served_by", [])) or "jev",
                        "core_mean_accuracy": j["core_mean_accuracy"], "core_mean_macro_f1": j["core_mean_macro_f1"],
                        "core_ece": j["core_ece"]}
        out["sets"][name] = s
        if name == "gold":
            gold_rows, gold_records = rows, records
        print(f"== aerospace/{name}: core acc {raw['core_mean_accuracy']:.3f}  macro-F1 {raw['core_mean_macro_f1']:.3f}"
              f"  ECE {raw['core_ece']:.3f}  unsupported {unsupported}"
              + (f"  | Jev {s['jev']['core_mean_accuracy']:.3f}" if "jev" in s else ""), flush=True)
    if gold_rows is not None:
        perm, _ = aerospace_rows(model, tok, arm, gold_records, args.variant, max_len, args.device, args.batch,
                                 shuffle_seed=1)
        out["gold_permutation"] = permutation_consistency(gold_rows, perm)
        if jev and "gold_permutation" in jev:
            out["gold_permutation_jev"] = jev["gold_permutation"]
        print(f"   gold, shuffled options: {out['gold_permutation']}", flush=True)
    return out


def tier_c(model, tok, arm, args, max_len):
    out = {}
    tasks = benchmarks.TASKS if args.bench_tasks == "all" else args.bench_tasks.split(",")
    for task in tasks:
        ex = benchmarks.load(task, args.bench_cache)
        if args.limit and len(ex) > args.limit:
            ex = random.Random(0).sample(ex, args.limit)
        t = time.time()
        preds = predict(model, tok, ex, arm, max_len, args.device, args.batch)
        spe = (time.time() - t) / len(ex)
        with open(os.path.join(args.out, f"preds_bench_{task.replace('/', '__')}.jsonl"), "w") as f:
            f.writelines(json.dumps(p) + "\n" for p in preds)
        top = lambda p: (p["keys"][max(range(len(p["probs"])), key=p["probs"].__getitem__)], max(p["probs"]))
        ours = benchmarks.score(ex, {p["id"]: top(p) for p in preds if p["probs"] is not None})
        refs = {s: benchmarks.score(ex, {e["id"]: (e["refs"][s]["pred"], e["refs"][s]["conf"]) for e in ex})
                for s in sorted(ex[0]["refs"])}
        jev = JEV_REF[task.split("/")[0]]
        out[task] = {**ours, "options": len(ex[0]["question"]["options"]), "jev_ref": jev,
                     "unsupported": sum(p["probs"] is None for p in preds),
                     "passes_max": max(p["passes"] for p in preds), "sec_per_example": round(spe, 4), "refs": refs}
        print(f"== {task:20s} n {ours['n']:5d}  acc {ours['accuracy']:.3f}  macro-F1 {ours['macro_f1']:.3f}  "
              f"ECE {ours['ece']}  | Jev {refs[jev]['accuracy']:.3f}", flush=True)
    return out


def gate1(results, args):
    """The Gate 1 verdict from whatever tiers ran."""
    g = {"margin": MARGIN, "routes": {}}
    a = results.get("aerospace", {}).get("sets", {}).get("gold")
    if a and "jev" in a:
        ours, jev = a["raw"]["core_mean_accuracy"], a["jev"]["core_mean_accuracy"]
        g["routes"]["aerospace_gold"] = {"ours": round(ours, 4), "jev": round(jev, 4), "gap": round(jev - ours, 4),
                                         "within": jev - ours <= MARGIN}
    c = results.get("bench")
    if c:
        ours = sum(t["accuracy"] for t in c.values()) / len(c)
        jev = sum(t["refs"][t["jev_ref"]]["accuracy"] for t in c.values()) / len(c)
        g["routes"]["tier_c_mean"] = {"tasks": len(c), "ours": round(ours, 4), "jev": round(jev, 4),
                                      "gap": round(jev - ours, 4), "within": jev - ours <= MARGIN}
    g["pass"] = any(r["within"] for r in g["routes"].values())
    g["complete"] = (args.variant == "plain" and not args.limit and "aerospace_gold" in g["routes"]
                     and "tier_c_mean" in g["routes"] and g["routes"]["tier_c_mean"]["tasks"] == len(benchmarks.TASKS))
    return g


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a model/ directory from train/train_general.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiers", default="aerospace,bench")
    ap.add_argument("--variant", choices=list(RULES), default="plain", help="aerospace instructions, as eval/jev.py")
    ap.add_argument("--aero-data", default="data/processed", help="the records Jev was asked (eval/jev.py)")
    ap.add_argument("--aero-sets", default="val,test,gold,injection")
    ap.add_argument("--bench-tasks", default="all", help="comma-separated general/benchmarks.py tasks, or all")
    ap.add_argument("--bench-cache", default=benchmarks.CACHE)
    ap.add_argument("--limit", type=int, help="records per aerospace set / a seeded sample per task (smoke runs)")
    ap.add_argument("--eval-max-len", type=int, help="default: the backbone's position limit")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    model, tok = GeneralDecider.load(args.model)
    model.to(args.device)
    max_len = args.eval_max_len or model.backbone.config.max_position_embeddings
    meta = json.load(open(os.path.join(args.model, "decider.json")))
    results = {"model": args.model, "base": meta.get("base"), "arm": model.arm, "eval_max_len": max_len,
               "device": torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device}
    tiers = args.tiers.split(",")
    if "aerospace" in tiers:
        results["aerospace"] = tier_a(model, tok, model.arm, args, max_len)
    if "bench" in tiers:
        results["bench"] = tier_c(model, tok, model.arm, args, max_len)
    results["gate1"] = gate1(results, args)
    json.dump(results, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    for name, r in results["gate1"]["routes"].items():
        print(f"Gate 1, {name}: ours {r['ours']:.3f}  Jev {r['jev']:.3f}  gap {r['gap']:+.3f}  "
              f"{'within' if r['within'] else 'outside'} {MARGIN:.2f}", flush=True)
    g = results["gate1"]
    print(f"Gate 1: {'PASS' if g['pass'] else 'FAIL'}" + ("" if g["complete"] else " (incomplete: not the full gate)"))


if __name__ == "__main__":
    main()
