"""General decision models: arm A (option markers) and arm B (masked-word letters) on general/ examples.

  python -m train.train_general --arm markers --model jhu-clsp/ettin-encoder-150m \
      --data data/general/v0,data/general/public --out runs/gen-a --results results/gen-a

One example is one (record, question) pair in general/compose.py's format; general/contract.py renders it, so every
system sees the same text (docs/GENERAL_DECISION_PLAN.md, section 5.2):
  markers (arm A)  "Question: ... Options: [OPT] a [OPT] b ... Record: ..."; [OPT] is a new token. A two-layer
                   scorer reads the hidden state at each [OPT] (optionally with the mean of all token states,
                   --opt-context mean) and gives one logit per option.
  letters (arm B)  "Question: ... A) a B) b ... Record: ... Answer: [MASK]"; the backbone's own masked-word head is
                   read at the [MASK], over the letters of the shown options. Training leaves out questions with
                   more than 26 options; evaluation answers them in grouped passes (grouped_passes).
The options' logits go through a softmax over that question's options. Loss: cross-entropy against the label, or
against the annotators' shares when an example has a "target"; plus the ordinal penalty on score questions.

Training draws each example by first drawing its domain with probability proportional to n_domain^--domain-temp
(0.5: generated domains and public datasets alike), then an example of that domain. Examples longer than --max-len
tokens (1,024) are left out of training. Evaluation reads up to --eval-max-len (default: the backbone's position limit,
7,999 for Ettin); longer examples are "unsupported" and count as wrong. Nothing is ever truncated (the Jev Decision
Index's rule).

Evaluates --sets (default val, test, dev_unseen; test_unseen is scored once, at the end of the project) in every --data
directory that has them, and writes <results>/preds_<dir>_<set>.jsonl and <results>/metrics.json: accuracy (overall,
per question type, generated vs public), ECE, the rule-following rate on counterfactual pairs, unsupported counts,
token lengths and how many evaluated examples are longer than training allowed.
Writes <out>/model/ (fp16 backbone, tokenizer, scorer, decider.json; GeneralDecider.load reads it), <out>/summary.json
and <out>/train_log.jsonl. Checkpoint and resume work as in train/train_encoder.py (--time-budget, --resume; exit code
75 = paused).
"""

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from general import contract
from train.train_encoder import PAUSED, file_digest, find_ckpt, save_ckpt

ARMS = ("markers", "letters")
OPT = contract.OPT
FIXED = ("arm", "epochs", "lr", "head_lr", "batch", "max_len", "eval_max_len", "warmup_ratio", "weight_decay",
         "ordinal_weight", "domain_temp", "opt_context", "eval_every", "val_limit", "max_steps", "seed", "log_every")


def add_opt_token(tok):
    if OPT not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": [OPT]})
    return tok.convert_tokens_to_ids(OPT)


def letter_ids(tok):
    """The token each letter is after 'Answer:', which is what the [MASK] there stands for."""
    base = tok("Answer:", add_special_tokens=False).input_ids
    ids = []
    for letter in contract.LETTERS:
        t = tok(f"Answer: {letter}", add_special_tokens=False).input_ids
        if t[:len(base)] != base or len(t) != len(base) + 1:
            raise ValueError(f"letter {letter} is not one token after 'Answer:' for this tokenizer")
        ids.append(t[-1])
    assert len(set(ids)) == len(ids)
    return ids


class GeneralDecider(nn.Module):
    def __init__(self, name, arm, tok, opt_context="none", **load_kw):
        super().__init__()
        assert arm in ARMS
        load_kw.setdefault("dtype", torch.float32)
        self.arm, self.opt_context = arm, opt_context
        if arm == "markers":
            self.opt_id = add_opt_token(tok)
            self.encoder = AutoModel.from_pretrained(name, **load_kw)
            if self.opt_id >= self.encoder.get_input_embeddings().num_embeddings:
                self.encoder.resize_token_embeddings(len(tok))
            h = self.encoder.config.hidden_size
            self.scorer = nn.Sequential(nn.Linear(h * (2 if opt_context == "mean" else 1), h), nn.GELU(),
                                        nn.Linear(h, 1))
        else:
            self.mlm = AutoModelForMaskedLM.from_pretrained(name, **load_kw)
            self.mask_id = tok.mask_token_id
            self.register_buffer("letters", torch.tensor(letter_ids(tok)), persistent=False)

    @property
    def backbone(self):
        return self.encoder if self.arm == "markers" else self.mlm.base_model

    def new_params(self):
        return list(self.scorer.parameters()) if self.arm == "markers" else []

    def forward(self, input_ids, attention_mask, n_opts):
        """-> one tensor of option logits per example."""
        hs = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.arm == "markers":
            pos = input_ids == self.opt_id
            counts = pos.sum(1)
            h = hs[pos]
            if self.opt_context == "mean":
                m = attention_mask.unsqueeze(-1).to(hs.dtype)
                h = torch.cat([h, ((hs * m).sum(1) / m.sum(1)).repeat_interleave(counts, 0)], -1)
            return list(self.scorer(h).squeeze(-1).float().split(counts.tolist()))
        pos = input_ids == self.mask_id
        last = pos.shape[1] - 1 - pos.flip(1).int().argmax(1)  # the answer slot is the last [MASK]
        full = self.mlm.decoder(self.mlm.head(hs[torch.arange(len(hs), device=hs.device), last])).float()
        return [full[i, self.letters[:k]] for i, k in enumerate(n_opts)]

    @classmethod
    def load(cls, path, **load_kw):
        """A saved model/ directory -> (fp32 module in eval mode, tokenizer)."""
        meta = json.load(open(os.path.join(path, "decider.json")))
        tok = AutoTokenizer.from_pretrained(path)
        m = cls(path, meta["arm"], tok, meta.get("opt_context", "none"), **load_kw)
        if m.arm == "markers":
            m.scorer.load_state_dict({k: v.float() for k, v in
                                      torch.load(os.path.join(path, "scorer.pt"), map_location="cpu").items()})
        return m.eval(), tok


def text_of(e, arm, tok):
    return contract.markers(e) if arm == "markers" else contract.letters(e, tok.mask_token)


def tokenize(tok, examples, arm, max_len):
    """-> ([(example index, token ids)] for the examples that fit, {index: why not} for the rest,
    {index: token count} for every example that could be rendered)."""
    texts, idx, skipped = [], [], {}
    for i, e in enumerate(examples):
        try:
            texts.append(text_of(e, arm, tok))
            idx.append(i)
        except ValueError:  # arm B with more than 26 options
            skipped[i] = "options"
    ids = tok(texts, add_special_tokens=True, truncation=False)["input_ids"] if texts else []
    opt_id = tok.convert_tokens_to_ids(OPT) if arm == "markers" else None
    good = []
    for i, x in zip(idx, ids):
        k = len(examples[i]["question"]["options"])
        if len(x) > max_len:
            skipped[i] = "length"
        elif arm == "markers" and x.count(opt_id) != k:
            skipped[i] = "markers"  # e.g. a record that itself contains "[OPT]"
        elif arm == "letters" and tok.mask_token_id not in x:
            skipped[i] = "mask"
        else:
            good.append((i, x))
    return good, skipped, {i: len(x) for i, x in zip(idx, ids)}


def collate(tok, good, device):
    b = tok.pad({"input_ids": [x for _, x in good]}, return_tensors="pt")
    return b["input_ids"].to(device), b["attention_mask"].to(device)


def example_loss(logits, e, ordinal_weight):
    keys = [o["key"] for o in e["question"]["options"]]
    logp = F.log_softmax(logits, -1)
    g = keys.index(e["label"])
    t = e.get("target")
    if t:
        loss = -(torch.tensor([t.get(k, 0.0) for k in keys], device=logp.device) * logp).sum()
    else:
        loss = -logp[g]
    if e["question"]["type"] == "score" and ordinal_weight > 0 and len(keys) > 1:
        dist = (torch.arange(len(keys), device=logp.device) - g).abs().float() / (len(keys) - 1)
        loss = loss + ordinal_weight * (logp.exp() * dist).sum()
    return loss, int(logits.argmax()) == g


@torch.no_grad()
def predict(model, tok, examples, arm, max_len, device, batch=32, _round=True):
    """-> one record per example: its option keys, the probabilities (None if unsupported), why not, its length in
    tokens (the longest pass) and the number of passes. Arm B answers a question with more than 26 options in
    grouped passes (grouped_passes)."""
    was_training = model.training
    model.eval()
    out = [None] * len(examples)
    for s in range(0, len(examples), batch):
        chunk = examples[s:s + batch]
        good, skipped, lens = tokenize(tok, chunk, arm, max_len)
        probs = {}
        if good:
            ids, mask = collate(tok, good, device)
            with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
                logits = model(ids, mask, [len(chunk[i]["question"]["options"]) for i, _ in good])
            probs = {i: F.softmax(lg, -1).tolist() for (i, _), lg in zip(good, logits)}
        for i, e in enumerate(chunk):
            q = e["question"]
            out[s + i] = {"id": e["id"], "domain": e["domain"], "type": q["type"], "keys": [o["key"] for o in q["options"]],
                          "probs": probs.get(i), "unsupported": skipped.get(i), "tokens": lens.get(i), "passes": 1,
                          "label": e["label"], "pair": e.get("pair"), "rule": e.get("rule")}
    for j, p in enumerate(out):
        if p["unsupported"] == "options":
            p.update(grouped_passes(model, tok, examples[j], arm, max_len, device, batch))
    if _round:
        for p in out:
            p["probs"] = [round(x, 5) for x in p["probs"]] if p["probs"] is not None else None
    model.train(was_training)
    return out


def grouped_passes(model, tok, e, arm, max_len, device, batch):
    """Arm B on a question with more than 26 options. The options are cut, in their order, into the fewest balanced
    groups of at most 26; each group is asked as its own question, then the group winners are asked against each
    other. P(option) = P(its group's winner wins the final) x P(option within its group): every option gets a
    probability and they sum to 1, as the Jev Decision Index requires. Unsupported if any pass is.
    -> the fields predict() updates."""
    opts = e["question"]["options"]
    n = math.ceil(len(opts) / len(contract.LETTERS))
    size = math.ceil(len(opts) / n)
    groups = [opts[i:i + size] for i in range(0, len(opts), size)]
    ask = lambda options: dict(e, question={**e["question"], "options": options})
    subs = predict(model, tok, [ask(g) for g in groups], arm, max_len, device, batch, _round=False)
    passes = sum(p["passes"] for p in subs)
    tokens = max((p["tokens"] or 0) for p in subs) or None
    bad = next((p["unsupported"] for p in subs if p["probs"] is None), None)
    if bad:
        return {"probs": None, "unsupported": bad, "tokens": tokens, "passes": passes}
    winners = [g[max(range(len(g)), key=p["probs"].__getitem__)] for g, p in zip(groups, subs)]
    final = predict(model, tok, [ask(winners)], arm, max_len, device, batch, _round=False)[0]
    if final["probs"] is None:
        return {"probs": None, "unsupported": final["unsupported"], "tokens": tokens, "passes": passes + 1}
    probs = [pf * pg for pf, p in zip(final["probs"], subs) for pg in p["probs"]]
    return {"probs": probs, "unsupported": None, "tokens": max(tokens or 0, final["tokens"] or 0),
            "passes": passes + final["passes"]}


def is_right(p):
    return p["probs"] is not None and p["keys"][max(range(len(p["probs"])), key=p["probs"].__getitem__)] == p["label"]


def ece(preds, bins=10):
    pts = [(max(p["probs"]), is_right(p)) for p in preds if p["probs"] is not None]
    if not pts:
        return None
    err = 0.0
    for b in range(bins):
        inb = [(c, r) for c, r in pts if b / bins < c <= (b + 1) / bins or (b == 0 and c == 0)]
        if inb:
            err += len(inb) / len(pts) * abs(sum(c for c, _ in inb) / len(inb) - sum(r for _, r in inb) / len(inb))
    return err


def metrics(preds):
    """Accuracy with unsupported counted wrong; per type and generated vs public; ECE; rule-following rate."""
    acc = lambda ps: round(sum(map(is_right, ps)) / len(ps), 4) if ps else None
    pairs = defaultdict(list)
    for p in preds:
        if p["pair"]:
            pairs[p["pair"]].append(is_right(p))
    full = [v for v in pairs.values() if len(v) >= 2]
    e = ece(preds)
    return {"n": len(preds), "accuracy": acc(preds),
            "by_type": {t: acc([p for p in preds if p["type"] == t]) for t in ("choice", "score", "noul")
                        if any(p["type"] == t for p in preds)},
            "generated": acc([p for p in preds if not p["domain"].startswith("public/")]),
            "public": acc([p for p in preds if p["domain"].startswith("public/")]),
            "ece": round(e, 4) if e is not None else None,
            "rule_following": round(sum(all(v) for v in full) / len(full), 4) if full else None,
            "pairs": len(full),
            "unsupported": dict(sorted((r, sum(p["unsupported"] == r for p in preds))
                                       for r in {p["unsupported"] for p in preds} if r))}


def save_decider(model, tok, mdir, base, max_len):
    """Saves fp16 weights and leaves the model at the same fp16-rounded values, so the predictions made after this
    are the saved model's."""
    os.makedirs(mdir, exist_ok=True)
    model.half()
    (model.encoder if model.arm == "markers" else model.mlm).save_pretrained(mdir)
    model.float()
    tok.save_pretrained(mdir)
    if model.arm == "markers":
        torch.save({k: v.half().cpu() for k, v in model.scorer.state_dict().items()}, os.path.join(mdir, "scorer.pt"))
    json.dump({"base": base, "arm": model.arm, "opt_context": model.opt_context, "max_len": max_len,
               "letters": model.letters.tolist() if model.arm == "letters" else None},
              open(os.path.join(mdir, "decider.json"), "w"), indent=1)


def read_split(dirs, name):
    out = []
    for d in dirs:
        path = os.path.join(d, f"{name}.jsonl")
        if os.path.exists(path):
            out += [json.loads(l) for l in open(path)]
    return out


def main(argv=None):
    session_start = float(os.environ.get("AEROJEV_SESSION_START") or time.time())
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="comma-separated directories of <split>.jsonl files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-5, help="Ettin 5e-5, UltraBERT 3e-5 (plan, section 8)")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="the new scorer (arm A)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024, help="longest training example; longer ones are left out")
    ap.add_argument("--eval-max-len", type=int,
                    help="longest evaluated example (default: the backbone's position limit); longer = unsupported")
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--ordinal-weight", type=float, default=0.5)
    ap.add_argument("--domain-temp", type=float, default=0.5)
    ap.add_argument("--opt-context", choices=["none", "mean"], default="none")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--val-limit", type=int, default=400)
    ap.add_argument("--sets", default="val,test,dev_unseen")
    ap.add_argument("--eval-limit", type=int, help="score a seeded sample of N examples per set (dry runs)")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--time-budget", type=float, help="hours; past it, save <out>/ckpt and exit with code 75")
    ap.add_argument("--ckpt-every", type=int, default=0)
    ap.add_argument("--session-steps", type=int, help="pause after this many optimizer steps in this session")
    ap.add_argument("--resume", help="checkpoint (or run) directory; 'auto': <out>/ckpt if present")
    ap.add_argument("--keep-ckpt", action="store_true")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.results, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dirs = args.data.split(",")
    ckpt_dir = os.path.join(args.out, "ckpt")
    ckpt = None
    if args.resume:
        ckpt = find_ckpt(ckpt_dir if args.resume == "auto" else args.resume)
        if ckpt is None and args.resume != "auto":
            raise SystemExit(f"--resume {args.resume}: no complete checkpoint there")
        print(f"resuming from {ckpt}" if ckpt else "no checkpoint in --out: starting fresh", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = GeneralDecider(args.model, args.arm, tok, args.opt_context).to(args.device).train()

    eval_max = args.eval_max_len or model.backbone.config.max_position_embeddings
    train_all = read_split(dirs, "train")
    good, skipped, _ = tokenize(tok, train_all, args.arm, args.max_len)
    train = [train_all[i] for i, _ in good]
    by_domain = defaultdict(list)
    for j, e in enumerate(train):
        by_domain[e["domain"]].append(j)
    domains = sorted(by_domain)
    weights = [len(by_domain[d]) ** args.domain_temp for d in domains]
    val = read_split(dirs, "val")
    val = random.Random(args.seed).sample(val, min(len(val), args.val_limit))
    print(f"{args.model} ({args.arm}): {len(train)} of {len(train_all)} training examples fit "
          f"({dict(sorted((r, list(skipped.values()).count(r)) for r in set(skipped.values())))} left out), "
          f"{len(domains)} domains; {len(val)} val", flush=True)

    total_steps = args.max_steps or math.ceil(len(train) * args.epochs / args.batch)
    warmup = max(1, int(total_steps * args.warmup_ratio))
    new = {id(p) for p in model.new_params()}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in new], "lr": args.lr},
                             {"params": model.new_params(), "lr": args.head_lr}], weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    use_amp = args.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    fixed = {k: getattr(args, k) for k in FIXED}
    digest = file_digest([os.path.join(d, f"{n}.jsonl") for d in dirs for n in ("train", "val")
                          if os.path.exists(os.path.join(d, f"{n}.jsonl"))])
    log_path = os.path.join(args.out, "train_log.jsonl")
    log = open(log_path, "w")
    best, best_state, step, seen, elapsed, val_s = -1.0, None, 0, 0, 0.0, 0.0
    run_loss, run_acc, run_n, bad, sessions = 0.0, 0, 0, 0, []
    if ckpt:
        st = json.load(open(os.path.join(ckpt, "state.json")))
        diff = {k: (st["fixed"].get(k), v) for k, v in fixed.items() if st["fixed"].get(k) != v}
        if diff or st["digest"] != digest:
            raise SystemExit(f"{ckpt} was made with other settings {{name: (checkpoint, now)}}: {diff}"
                             if diff else f"{ckpt} was made from other data")
        model.load_state_dict(torch.load(os.path.join(ckpt, "model.pt"), map_location=args.device))
        if os.path.exists(os.path.join(ckpt, "best.pt")):
            best_state = torch.load(os.path.join(ckpt, "best.pt"), map_location="cpu")
        tr = torch.load(os.path.join(ckpt, "trainer.pt"), map_location="cpu")
        opt.load_state_dict(tr["opt"])
        sched.load_state_dict(tr["sched"])
        if tr["scaler"] and use_amp:
            scaler.load_state_dict(tr["scaler"])
        rng.setstate(tr["python_rng"])
        torch.set_rng_state(tr["torch_rng"])
        if tr["cuda_rng"] and torch.cuda.is_available() and len(tr["cuda_rng"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(tr["cuda_rng"])
        step, seen, best, elapsed, val_s, bad, sessions = (st[k] for k in (
            "step", "seen", "best", "elapsed", "val_s", "bad", "sessions"))
        run_loss, run_acc, run_n = st["run"]
        log.writelines(open(os.path.join(ckpt, "train_log.jsonl")).readlines())
        print(f"resumed at step {step}/{total_steps} ({len(sessions)} earlier session(s))", flush=True)
    start_step, t0 = step, time.time() - elapsed
    while step < total_steps:
        rows = [train[rng.choice(by_domain[d])] for d in rng.choices(domains, weights, k=args.batch)]
        good, _, _ = tokenize(tok, rows, args.arm, args.max_len)  # all fit: training examples were filtered above
        ids, mask = collate(tok, good, args.device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(ids, mask, [len(r["question"]["options"]) for r in rows])
        losses, correct = zip(*(example_loss(lg, r, args.ordinal_weight) for lg, r in zip(logits, rows)))
        loss = torch.stack(losses).mean()
        bad = 0 if torch.isfinite(loss) else bad + 1
        if bad >= 20:
            raise RuntimeError(f"loss not finite for {bad} steps in a row (step {step}): fp16 overflow?")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        seen += len(rows)
        run_loss += loss.item()
        run_acc += sum(correct)
        run_n += len(rows)
        if step % args.log_every == 0:
            rec = {"step": step, "records": seen, "loss": run_loss / args.log_every, "train_acc": run_acc / run_n,
                   "elapsed_s": time.time() - t0}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            run_loss, run_acc, run_n = 0.0, 0, 0
        if step % args.eval_every == 0 or step == total_steps:
            t = time.time()
            acc = metrics(predict(model, tok, val, args.arm, eval_max, args.device))["accuracy"] if val else 0.0
            val_s += time.time() - t
            log.write(json.dumps({"step": step, "val_acc": acc}) + "\n")
            print(json.dumps({"step": step, "val_acc": acc}), flush=True)
            if acc > best:
                best = acc
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        pause = step < total_steps and bool(
            args.session_steps and step - start_step >= args.session_steps
            or args.time_budget is not None and time.time() - session_start > args.time_budget * 3600)
        if pause or args.ckpt_every and step % args.ckpt_every == 0 and step < total_steps:
            log.flush()
            t = time.time()
            save_ckpt(ckpt_dir, model, best_state, {
                "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                "python_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            }, {"step": step, "total_steps": total_steps, "seen": seen, "best": best, "elapsed": t - t0,
                "val_s": val_s, "bad": bad, "run": [run_loss, run_acc, run_n],
                "sessions": sessions + [[start_step, step]], "fixed": fixed, "digest": digest, "model": args.model},
                log_path)
            t0 += time.time() - t
            print(json.dumps({"step": step, "checkpoint": ckpt_dir, "save_s": round(time.time() - t, 1)}), flush=True)
        if pause:
            log.close()
            print(f"paused at step {step}/{total_steps}; continue with --resume {ckpt_dir}", flush=True)
            sys.exit(PAUSED)
    elapsed = time.time() - t0
    sessions = sessions + [[start_step, step]]
    model.load_state_dict(best_state)
    save_decider(model, tok, os.path.join(args.out, "model"), args.model, args.max_len)

    results = {"model": args.model, "arm": args.arm, "sets": {}}
    for d in dirs:
        for name in args.sets.split(","):
            ex = read_split([d], name)
            if not ex:
                continue
            if args.eval_limit and len(ex) > args.eval_limit:  # a sample: the files are ordered by domain
                ex = random.Random(args.seed).sample(ex, args.eval_limit)
            tag = f"{os.path.basename(os.path.normpath(d))}/{name}"
            t = time.time()
            preds = predict(model, tok, ex, args.arm, eval_max, args.device)
            spe = (time.time() - t) / len(ex)
            with open(os.path.join(args.results, f"preds_{tag.replace('/', '_')}.jsonl"), "w") as f:
                f.writelines(json.dumps(p) + "\n" for p in preds)
            lens = sorted(p["tokens"] for p in preds if p["tokens"] is not None)
            results["sets"][tag] = {**metrics(preds), "sec_per_example": round(spe, 4),
                                    "tokens_median": lens[len(lens) // 2] if lens else None,
                                    "tokens_max": lens[-1] if lens else None,
                                    "over_train_len": sum(n > args.max_len for n in lens)}
            m = results["sets"][tag]
            print(f"== {tag}: acc {m['accuracy']}  by type {m['by_type']}  ece {m['ece']}  rule-following "
                  f"{m['rule_following']} ({m['pairs']} pairs)  unsupported {m['unsupported']}", flush=True)
    json.dump(results, open(os.path.join(args.results, "metrics.json"), "w"), indent=1)
    json.dump({"best_val_acc": best, "steps": step, "records": seen, "elapsed_s": elapsed, "train_s": elapsed - val_s,
               "val_s": val_s, "train_examples": len(train), "left_out": len(skipped), "domains": len(domains),
               "device": torch.cuda.get_device_name() if use_amp else args.device, "sessions": sessions,
               "args": vars(args)}, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    if not args.keep_ckpt:
        for c in (ckpt_dir, ckpt_dir + ".tmp", ckpt_dir + ".old"):
            shutil.rmtree(c, ignore_errors=True)
    print(f"done. best val acc {best:.3f}", flush=True)


if __name__ == "__main__":
    main()
