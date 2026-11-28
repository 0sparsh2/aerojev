"""Encoder training resumes exactly (train/train_encoder.py --time-budget / --resume).

  python tests/test_train_resume.py

One run of 14 steps is compared with the same run cut into three sessions:
  1. steps 0-5, paused (exit code 75) mid log window and between evaluations;
  2. resumed from session 1's checkpoint made read-only (as a previous kernel's output under /kaggle/input), into a
     new output directory; steps 5-10, paused again;
  3. resumed with --resume auto in session 2's directory (a restart on the same machine); steps 10-14, crossing an
     epoch boundary, then the final evaluation.
The weights, the training log (but for wall-clock times), the predictions and the summary must match the single run
exactly, and the finished run must delete its checkpoint. Also: a resume with a changed setting is refused, and
find_ckpt picks the newest complete checkpoint when a save was cut short.

Uses a tiny random ModernBERT and a word-level tokenizer built here, on 48 records of data/processed_v2: no download,
under a minute on a laptop CPU.
"""

import contextlib
import io
import json
import os
import stat
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

from train import train_encoder as te

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]


def tiny_encoder(path, texts):
    ws = pre_tokenizers.Whitespace()
    words = sorted({w for t in texts for w, _ in ws.pre_tokenize_str(t)} - set(SPECIAL))
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(SPECIAL + words)}, unk_token="[UNK]"))
    tk.pre_tokenizer = ws
    PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                            sep_token="[SEP]", mask_token="[MASK]").save_pretrained(path)
    torch.manual_seed(0)
    cfg = ModernBertConfig(vocab_size=len(SPECIAL) + len(words), hidden_size=32, intermediate_size=64,
                           num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=128, pad_token_id=0,
                           cls_token_id=2, sep_token_id=3, bos_token_id=2, eos_token_id=3, reference_compile=False)
    ModernBertModel(cfg).save_pretrained(path)


def run(args):
    """train_encoder.main in this process; returns its exit code (0 when it finishes)."""
    with contextlib.redirect_stdout(io.StringIO()) as out:
        try:
            te.main(args)
            return 0, out.getvalue()
        except SystemExit as e:
            return e.code, out.getvalue()


def log_without_times(path):
    return [{k: v for k, v in json.loads(l).items() if k != "elapsed_s"} for l in open(path)]


def tree_set_writable(path, writable):
    for d, dirs, files in os.walk(path):
        for n in [d] + [os.path.join(d, f) for f in files]:
            m = os.stat(n).st_mode
            os.chmod(n, m | stat.S_IWUSR if writable else m & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def test_find_ckpt(tmp):
    def fake(d, step):
        os.makedirs(d)
        json.dump({"step": step}, open(os.path.join(d, "state.json"), "w"))
    run_dir = os.path.join(tmp, "fake")
    fake(os.path.join(run_dir, "ckpt.old"), 10)
    fake(os.path.join(run_dir, "ckpt.tmp"), 20)  # complete (has state.json): the save stopped before the swap
    os.makedirs(os.path.join(run_dir, "ckpt"))     # no state.json: not a checkpoint
    assert te.find_ckpt(run_dir) == os.path.join(run_dir, "ckpt.tmp")
    assert te.find_ckpt(os.path.join(run_dir, "ckpt")) == os.path.join(run_dir, "ckpt.tmp")
    assert te.find_ckpt(os.path.join(tmp, "nothing")) is None


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_find_ckpt(tmp)

        data, model = os.path.join(tmp, "data"), os.path.join(tmp, "model")
        os.makedirs(data)
        recs = {}
        for name, n in (("train", 48), ("val", 8)):
            with open(os.path.join(ROOT, "data/processed_v2", f"{name}.jsonl")) as f:
                recs[name] = [next(f) for _ in range(n)]
            open(os.path.join(data, f"{name}.jsonl"), "w").writelines(recs[name])
        tiny_encoder(model, [json.loads(l)["state"] for l in recs["train"] + recs["val"]])

        def args(out, *extra):
            return ["--model", model, "--data", data, "--out", os.path.join(tmp, out), "--results",
                    os.path.join(tmp, out, "results"), "--batch", "4", "--max-len", "96", "--max-steps", "14",
                    "--eval-every", "4", "--log-every", "3", "--val-limit", "8", "--sets", "val", "--device", "cpu",
                    "--seed", "1", *extra]

        rc, out = run(args("whole"))
        assert rc == 0, out

        rc, out = run(args("s1", "--session-steps", "5"))
        assert rc == te.PAUSED, (rc, out)
        assert not os.path.exists(os.path.join(tmp, "s1", "summary.json"))
        ck1 = os.path.join(tmp, "s1", "ckpt")
        assert json.load(open(os.path.join(ck1, "state.json")))["step"] == 5

        tree_set_writable(ck1, False)
        try:
            rc, out = run(args("s2", "--lr", "1e-4", "--resume", ck1))
            assert rc != 0 and rc != te.PAUSED and "lr" in str(rc), rc
            rc, out = run(args("s2", "--resume", os.path.join(tmp, "s1"), "--session-steps", "5"))
            assert rc == te.PAUSED, (rc, out)
            assert "resumed at step 5/14" in out, out
        finally:
            tree_set_writable(ck1, True)

        rc, out = run(args("s2", "--resume", "auto"))
        assert rc == 0, out
        assert "resumed at step 10/14 (2 earlier session(s))" in out, out
        assert not any(os.path.exists(os.path.join(tmp, "s2", c)) for c in ("ckpt", "ckpt.tmp", "ckpt.old"))

        a, b = os.path.join(tmp, "whole"), os.path.join(tmp, "s2")
        assert log_without_times(f"{a}/train_log.jsonl") == log_without_times(f"{b}/train_log.jsonl")
        assert len(log_without_times(f"{a}/train_log.jsonl")) == 4 + 4  # loss lines at 3,6,9,12; val at 4,8,12,14
        wa, wb = load_file(f"{a}/model/model.safetensors"), load_file(f"{b}/model/model.safetensors")
        assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)
        ha, hb = torch.load(f"{a}/model/heads.pt"), torch.load(f"{b}/model/heads.pt")
        assert ha.keys() == hb.keys() and all(torch.equal(ha[k], hb[k]) for k in ha)
        assert open(f"{a}/results/preds_val.jsonl").read() == open(f"{b}/results/preds_val.jsonl").read()
        sa, sb = json.load(open(f"{a}/summary.json")), json.load(open(f"{b}/summary.json"))
        for k in ("best_val_acc", "steps", "records", "cost"):
            assert sa[k] == sb[k], (k, sa[k], sb[k])
        assert sa["sessions"] == [[0, 14]] and sb["sessions"] == [[0, 5], [5, 10], [10, 14]], sb["sessions"]

        rc, out = run(args("fresh", "--resume", "auto", "--max-steps", "2"))
        assert rc == 0 and "starting fresh" in out, out
    print("OK train resume: 3 sessions == 1 run (weights, log, predictions, summary)")


if __name__ == "__main__":
    main()
