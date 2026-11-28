"""Public-data converter (general/public.py), offline.

  python tests/test_general_public.py

Checks, with hand-written rows in each source's own format (no download):
  * every source passes the licence / benchmark / rejected checks, and a source that breaks one is refused
  * every source converts; every example passes check_example (label among the options, score keys in order,
    targets that sum to 1, all three input contracts build, at most 26 options); builds are reproducible
  * annotations are merged per comment (measuring-hate-speech)
  * the label cap, the temperature allocation, the val split and the tier C overlap filter do what they say
"""

import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from general import public as P

T = {t: False for t in P.TARGETS}
ROWS = {
    "civil_comments": [
        {"text": "You are a complete fool and nobody here wants to read your garbage.", "toxicity": 0.92,
         "severe_toxicity": 0.1, "obscene": 0.05, "threat": 0.0, "insult": 0.88, "identity_attack": 0.02,
         "sexual_explicit": 0.0},
        {"text": "Thanks for the clear summary of the council meeting.", "toxicity": 0.0, "severe_toxicity": 0.0,
         "obscene": 0.0, "threat": 0.0, "insult": 0.0, "identity_attack": 0.0, "sexual_explicit": 0.0},
        {"text": "Borderline remark that annotators split on.", "toxicity": 0.5, "severe_toxicity": 0.0,
         "obscene": 0.0, "threat": 0.0, "insult": 0.4, "identity_attack": 0.0, "sexual_explicit": 0.0},
    ],
    "measuring_hate_speech": [
        {"comment_id": 1, "text": "People of that faith should be welcomed in every town.", "hate_speech_score": -2.1,
         **{f"target_{t}": t == "religion" for t in T}},
        {"comment_id": 1, "text": "People of that faith should be welcomed in every town.", "hate_speech_score": -2.1,
         **{f"target_{t}": t == "religion" for t in T}},
        {"comment_id": 1, "text": "People of that faith should be welcomed in every town.", "hate_speech_score": -2.1,
         **{f"target_{t}": False for t in T}},
        {"comment_id": 2, "text": "Ordinary comment about the weather.", "hate_speech_score": 0.4,  # between cut-offs
         **{f"target_{t}": False for t in T}},
    ],
    "helpsteer2": [{"prompt": "Name three primary colours.", "response": "Red, yellow and blue.", "helpfulness": 4,
                    "correctness": 4, "coherence": 4, "complexity": 0, "verbosity": 1}],
    "bias_in_bios": [{"hard_text": "She works night shifts on the cardiac ward and trains new staff.",
                      "profession": 13, "gender": 1}],
    "go_emotions": [{"text": "I finally got the job, I can't stop smiling!", "labels": [17], "id": "a1"},
                    {"text": "Two labels here.", "labels": [17, 18], "id": "a2"}],
    "bitext_support": [{"flags": "B", "instruction": "please cancel my order {{Order Number}} today",
                        "category": "ORDER", "intent": "cancel_order", "response": "..."}],
    "pubmedqa_labeled": [{"pubid": 1, "question": "Does drug X lower blood pressure?",
                          "context": {"contexts": ["We tested drug X in 200 adults.", "Pressure fell by 10 mmHg."],
                                      "labels": ["METHODS", "RESULTS"]}, "final_decision": "yes"}],
    "pubmedqa_artificial": [{"pubid": 2, "question": "Is gene Y linked to disease Z?",
                             "context": {"contexts": ["No association was found between Y and Z."],
                                         "labels": ["RESULTS"]}, "final_decision": "no"}],
    "qasc": [{"id": "q1", "question": "What do plants need to make food?",
              "choices": {"text": ["sand", "sunlight", "noise", "plastic", "metal", "glass", "ice", "salt"],
                          "label": list("ABCDEFGH")}, "answerKey": "B",
              "fact1": "Plants make food by photosynthesis.", "fact2": "Photosynthesis needs sunlight."}],
}


def rows_for(s):
    return iter(ROWS[s.name])


def main():
    P.check_sources()
    assert {s.name for s in P.SOURCES} == set(ROWS), "every source needs test rows"
    for repo, licence in (("facebook/anli", "cc-by-4.0"), ("google/boolq", "cc-by-4.0"), ("x/y", "cc-by-sa-4.0")):
        bad = P.Source("bad", repo, "0" * 40, ("f.parquet",), licence, "x", "x", "x", P.conv_qasc)
        try:
            P.check_sources(P.SOURCES + [bad])
            raise AssertionError(f"{repo} / {licence} should be refused")
        except SystemExit:
            pass
    assert "clinc/oos-eval" in P.EXCLUDED and "dair-ai/emotion" in P.EXCLUDED  # Index and tier C

    ex, stats = P.build(P.SOURCES, rows_for, total=10_000, bench=None)
    for e in ex:
        P.check_example(e)
        assert e["split"] in ("train", "val") and e["domain"] == f"public/{e['source']}"
    got = {e["source"] for e in ex}
    assert got == set(ROWS), set(ROWS) - got
    again, _ = P.build(P.SOURCES, rows_for, total=10_000, bench=None)
    assert json.dumps(ex, sort_keys=True) == json.dumps(again, sort_keys=True), "not reproducible"
    by = {(e["source"], e["question"]["id"]): e for e in ex}
    tox = by[("civil_comments", "civil_comments.toxic")]
    assert P.canon(tox) == "yes" and abs(tox["target"][tox["label"]] - 0.92) < 1e-6
    assert P.canon(by[("civil_comments", "civil_comments.kind")]) == "insult"
    assert not any("split on" in e["state"] for e in ex), "a 0.5 toxicity is too close to call"
    hate = by[("measuring_hate_speech", "mhs.hate")]
    assert hate["label"] == "0" and [o["key"] for o in hate["question"]["options"]] == ["0", "1", "2"]
    assert P.canon(by[("measuring_hate_speech", "mhs.target")]) == "religion"  # 2 of 3 annotators
    assert stats["measuring_hate_speech"]["records"] == 2  # 4 annotations, 2 comments
    assert P.canon(by[("bias_in_bios", "bios.occupation")]) == "nurse"
    assert "[Order Number]" in by[("bitext_support", "bitext.intent" if ("bitext_support", "bitext.intent") in by
                                   else "bitext.category")]["state"]
    assert P.canon(by[("qasc", "qasc.answer")]) == "sunlight"
    assert sum(e["source"] == "go_emotions" for e in ex) == 1, "multi-label rows are skipped"
    pm = by[("pubmedqa_labeled", "pubmedqa.decision")]
    assert pm["state"].startswith("METHODS: We tested") and P.canon(pm) == "yes"
    assert "Kept" in P.sources_md(P.SOURCES, stats) and "jgeuter/DecisionBank" in P.sources_md(P.SOURCES)

    # label cap: 90 yes / 10 no -> yes at most 65% (1.3 / 2 answers)
    fake = [{"id": str(i), "source_label": "yes" if i < 90 else "no", "question": {"id": "q", "options": []}}
            for i in range(100)]
    capped = P.cap_labels(fake, 0.3, random.Random(0))
    yes = sum(e["source_label"] == "yes" for e in capped)
    assert yes / len(capped) <= 0.66 and len(capped) - yes == 10, (yes, len(capped))

    # temperature allocation
    a = P.allocate({"big": 10_000, "mid": 1_000, "small": 10}, 3_000, 2.0)
    assert sum(a.values()) == 3_000 and a["small"] == 10 and a["big"] > a["mid"], a
    assert a["big"] / a["mid"] < 10_000 / 1_000, "temperature flattens the mix"
    assert P.allocate({"a": 5, "b": 7}, 100, 2.0) == {"a": 5, "b": 7}
    p = P.allocate({"a": 900, "b": 100}, 100, 1.0)
    assert p == {"a": 90, "b": 10}, p

    # val split: deterministic, about the asked share
    vals = sum(P.split_of(f"r{i}", 0.03) == "val" for i in range(20_000))
    assert 450 < vals < 750 and P.split_of("r1", 0.03) == P.split_of("r1", 0.03)

    # tier C overlap filter
    f = P.BenchFilter(["I can't believe how happy this makes me", "the central bank raised its key interest rate "
                                                                    "by half a point on thursday morning"])
    assert f("i can't believe how HAPPY this makes me!")
    assert f("Breaking: the central bank raised its key interest rate by half a point on thursday morning, again")
    assert not f("Plants need sunlight to make food.")
    print(f"OK general public: {len(P.SOURCES)} sources, {len(ex)} examples from test rows")


if __name__ == "__main__":
    main()
