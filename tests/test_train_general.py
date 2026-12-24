"""The general trainer, both arms (train/train_general.py).

  python tests/test_train_general.py

Builds a few records per domain with general/build.py (template text, no keys) plus a fake public set with soft
targets, a 30-option question and over-long records, and trains a tiny random ModernBERT a few steps with each arm:
  - both arms finish and write a loadable model/, predictions for val, test, dev_unseen (not test_unseen) and metrics;
  - every supported prediction is a distribution over that question's options; a record over --max-len is left out
    of training but scored, one over the model's position limit is "unsupported";
  - both arms score the 30-option question; arm B in grouped passes, whose probabilities are recomputed here pass
    by pass;
  - GeneralDecider.load gives back exactly the probabilities in the predictions file;
  - arm A cut into two sessions (pause, then --resume auto) gives the same weights, scorer, log and predictions as
    one run;
  - the loss: soft targets, and the ordinal penalty on score questions.
No download; well under a minute on a laptop CPU.
"""

import contextlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import ModernBertConfig, ModernBertForMaskedLM, PreTrainedTokenizerFast

from general import contract
from train import train_general as tg
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def log_without_times(path):
    # not imported from tests/: on Kaggle an installed package named "tests" shadows that folder
    return [{k: v for k, v in json.loads(l).items() if k != "elapsed_s"} for l in open(path)]


def _run(args):
    """train_general.main in this process; returns (exit code, stdout)."""
    with contextlib.redirect_stdout(io.StringIO()) as out:
        try:
            tg.main(args)
            return 0, out.getvalue()
        except SystemExit as e:
            return e.code, out.getvalue()


def tiny_mlm(path, texts):
    ws = pre_tokenizers.Whitespace()
    words = sorted({w for t in texts for w, _ in ws.pre_tokenize_str(t)} | set(contract.LETTERS) - set(SPECIAL))
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(SPECIAL + words)}, unk_token="[UNK]"))
    tk.pre_tokenizer = ws
    PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                            sep_token="[SEP]", mask_token="[MASK]").save_pretrained(path)
    torch.manual_seed(0)
    cfg = ModernBertConfig(vocab_size=len(SPECIAL) + len(words), hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=1024, pad_token_id=0,
                           cls_token_id=2, sep_token_id=3, bos_token_id=2, eos_token_id=3, reference_compile=False)
    ModernBertForMaskedLM(cfg).save_pretrained(path)


def fake_public(gen_dir, out):
    """Generated examples relabelled as one public source: soft targets on some, plus a 30-option question (val), a
    record longer than --max-len 600 but within the model's 1,024 positions (train and val), and one longer than that
    (val)."""
    os.makedirs(out)
    for split in ("train", "val"):
        ex = [json.loads(l) for l in open(os.path.join(gen_dir, f"{split}.jsonl"))][:40 if split == "train" else 10]
        for i, e in enumerate(ex):
            e.update(domain="public/fake", id=f"public/fake:{split}:{i}", pair=None, source_label=e["label"])
            keys = [o["key"] for o in e["question"]["options"]]
            if i % 3 == 0 and len(keys) > 1:
                e["target"] = {k: (0.7 if k == e["label"] else 0.3 / (len(keys) - 1)) for k in keys}
        ex.append(dict(ex[1], id=f"public/fake:{split}:long", state=" ".join(["word"] * 900)))
        if split == "val":  # longer than the tiny model's 1,024 positions
            ex.append(dict(ex[1], id=f"public/fake:{split}:huge", state=" ".join(["word"] * 1100)))
            opts = [{"key": f"o{i}", "description": f"option {i}"} for i in range(30)]
            ex.append(dict(ex[0], id="public/fake:val:wide", target=None, label="o7",
                           question={**ex[0]["question"], "type": "choice", "options": opts}))
        open(os.path.join(out, f"{split}.jsonl"), "w").writelines(json.dumps(e) + "\n" for e in ex)


def check_loss():
    e = {"question": {"type": "choice", "options": [{"key": "a"}, {"key": "b"}, {"key": "c"}]}, "label": "b"}
    lg = torch.tensor([0.5, 1.0, -1.0])
    logp = torch.log_softmax(lg, -1)
    loss, right = tg.example_loss(lg, e, 0.5)
    assert torch.isclose(loss, -logp[1]) and right
    soft = dict(e, target={"a": 0.2, "b": 0.8})
    assert torch.isclose(tg.example_loss(lg, soft, 0.5)[0], -(0.2 * logp[0] + 0.8 * logp[1]))
    score = dict(e, question={"type": "score", "options": e["question"]["options"]}, label="a")
    p = logp.exp()
    want = -logp[0] + 0.5 * (p[1] * 0.5 + p[2] * 1.0)
    assert torch.isclose(tg.example_loss(lg, score, 0.5)[0], want)


def preds(path):
    return [json.loads(l) for l in open(path)]


def main():
    check_loss()
    with tempfile.TemporaryDirectory() as tmp:
        gen, pub, model = (os.path.join(tmp, d) for d in ("gen", "public", "tiny"))
        subprocess.run([sys.executable, "-m", "general.build", "--records", "6", "--unseen-records", "4",
                        "--out", gen], cwd=ROOT, check=True, capture_output=True)
        fake_public(gen, pub)
        texts = []
        for d in (gen, pub):
            for f in os.listdir(d):
                if f.endswith(".jsonl"):
                    for l in open(os.path.join(d, f)):
                        e = json.loads(l)
                        texts.append(contract.markers(e))
                        if len(e["question"]["options"]) <= 26:
                            texts.append(contract.letters(e))
        tiny_mlm(model, texts)

        def args(arm, out, *extra):
            return ["--arm", arm, "--model", model, "--data", f"{gen},{pub}", "--out", os.path.join(tmp, out),
                    "--results", os.path.join(tmp, out, "results"), "--batch", "4", "--max-len", "600",
                    "--max-steps", "8", "--eval-every", "3", "--log-every", "2", "--val-limit", "16",
                    "--device", "cpu", "--seed", "1", *extra]

        for arm in tg.ARMS:
            # arm A keeps its step-7 checkpoint: its best.pt must be what model/ holds
            rc, out = _run(args(arm, arm, *(["--ckpt-every", "7", "--keep-ckpt"] if arm == "markers" else [])))
            assert rc == 0, out
            run_dir = os.path.join(tmp, arm)
            res = json.load(open(os.path.join(run_dir, "results", "metrics.json")))
            assert sorted(res["sets"]) == ["gen/dev_unseen", "gen/test", "gen/val", "public/val"], res["sets"].keys()
            summary = json.load(open(os.path.join(run_dir, "summary.json")))
            assert summary["left_out"] == 1 and summary["steps"] == 8, summary
            pv = {p["id"]: p for p in preds(os.path.join(run_dir, "results", "preds_public_val.jsonl"))}
            assert pv["public/fake:val:long"]["unsupported"] is None and pv["public/fake:val:long"]["tokens"] > 600
            assert pv["public/fake:val:huge"]["unsupported"] == "length"
            wide = pv["public/fake:val:wide"]
            assert wide["unsupported"] is None and len(wide["probs"]) == 30, wide
            assert wide["passes"] == (1 if arm == "markers" else 3), wide  # arm B: 15 + 15 options, then the final
            pm = res["sets"]["public/val"]
            assert pm["unsupported"] == {"length": 1}, pm
            assert pm["over_train_len"] == 2 and pm["tokens_max"] > 1024, pm  # long and huge
            for name in ("gen_val", "gen_test", "gen_dev_unseen", "public_val"):
                for p in preds(os.path.join(run_dir, "results", f"preds_{name}.jsonl")):
                    if p["probs"] is not None:
                        assert len(p["probs"]) == len(p["keys"]) and abs(sum(p["probs"]) - 1) < 1e-3, p
            m = res["sets"]["gen/val"]
            assert m["pairs"] > 0 and m["rule_following"] is not None and m["public"] is None, m
            assert set(m["by_type"]) == {"choice", "score", "noul"}, m

            loaded, tok = tg.GeneralDecider.load(os.path.join(run_dir, "model"))
            ex = [json.loads(l) for l in open(os.path.join(gen, "val.jsonl"))]
            again = tg.predict(loaded, tok, ex, arm, 1024, "cpu")
            assert [p["probs"] for p in again] == [p["probs"] for p in preds(
                os.path.join(run_dir, "results", "preds_gen_val.jsonl"))], f"{arm}: reloaded model differs"
            if arm == "letters":  # the grouped passes, pass by pass
                q = next(e for e in tg.read_split([pub], "val") if e["id"] == "public/fake:val:wide")
                ask = lambda options: dict(q, question={**q["question"], "options": options})
                groups = [q["question"]["options"][:15], q["question"]["options"][15:]]
                sub = tg.predict(loaded, tok, [ask(g) for g in groups], arm, 1024, "cpu", _round=False)
                assert all(p["passes"] == 1 and len(p["probs"]) == 15 for p in sub)
                winners = [g[max(range(15), key=p["probs"].__getitem__)] for g, p in zip(groups, sub)]
                final = tg.predict(loaded, tok, [ask(winners)], arm, 1024, "cpu", _round=False)[0]["probs"]
                want = [final[0] * x for x in sub[0]["probs"]] + [final[1] * x for x in sub[1]["probs"]]
                assert all(abs(a - round(b, 5)) < 1e-9 for a, b in zip(wide["probs"], want)), "grouped passes"
            val = tg.read_split([gen, pub], "val")  # the sample the trainer picks its best model on
            val = random.Random(1).sample(val, 16)
            acc = tg.metrics(tg.predict(loaded, tok, val, arm, 1024, "cpu"))["accuracy"]
            assert acc == summary["best_val_acc"], (arm, acc, summary["best_val_acc"])
            log = [json.loads(l) for l in open(os.path.join(run_dir, "train_log.jsonl"))]
            print(arm, "val acc by eval:", [r["val_acc"] for r in log if "val_acc" in r], "best", acc)

        # arm A saved its best model, not its last: the val accuracy above can tie, so compare weights
        best = torch.load(os.path.join(tmp, "markers", "ckpt", "best.pt"))
        saved = load_file(os.path.join(tmp, "markers", "model", "model.safetensors"))
        scorer = torch.load(os.path.join(tmp, "markers", "model", "scorer.pt"))
        assert all(torch.equal(saved[k], best[f"encoder.{k}"].half()) for k in saved)
        assert all(torch.equal(scorer[k], best[f"scorer.{k}"].half()) for k in scorer)
        last = torch.load(os.path.join(tmp, "markers", "ckpt", "model.pt"))
        assert not all(torch.equal(best[k], last[k]) for k in best), "best == step 7: the check proves nothing"

        # arm A, two sessions == one run
        rc, out = _run(args("markers", "split", "--session-steps", "5"))
        assert rc == tg.PAUSED, (rc, out)
        rc, out = _run(args("markers", "split", "--resume", "auto"))
        assert rc == 0 and "resumed at step 5/8" in out, out
        a, b = os.path.join(tmp, "markers"), os.path.join(tmp, "split")
        assert log_without_times(f"{a}/train_log.jsonl") == log_without_times(f"{b}/train_log.jsonl")
        wa, wb = load_file(f"{a}/model/model.safetensors"), load_file(f"{b}/model/model.safetensors")
        assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)
        sa, sb = torch.load(f"{a}/model/scorer.pt"), torch.load(f"{b}/model/scorer.pt")
        assert all(torch.equal(sa[k], sb[k]) for k in sa)
        for name in ("gen_val", "gen_test", "public_val"):
            assert open(f"{a}/results/preds_{name}.jsonl").read() == open(f"{b}/results/preds_{name}.jsonl").read()
        assert json.load(open(f"{b}/summary.json"))["sessions"] == [[0, 5], [5, 8]]

        # --eval-limit samples across the set, not its first rows (the files are ordered by domain)
        rc, out = _run(args("letters", "limited", "--max-steps", "2", "--eval-limit", "12"))
        assert rc == 0, out
        lim = preds(os.path.join(tmp, "limited", "results", "preds_gen_val.jsonl"))
        head = [json.loads(l)["id"] for l in open(os.path.join(gen, "val.jsonl"))][:12]
        assert len(lim) == 12 and sorted(p["id"] for p in lim) != sorted(head), "scored the first rows"
    print("OK train general: arms A and B train, evaluate, reload; arm A resumes exactly")


if __name__ == "__main__":
    main()
