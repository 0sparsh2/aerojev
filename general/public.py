"""Public datasets turned into decision questions: the public part of the training mix (plan, section 6.2).

  python -m general.public --list                  # every source considered: licence, what it becomes, or why not
  python -m general.public --sample 60             # convert each source's first rows, read through the Hugging Face
                                                   #   datasets-server (no download), check them and show a few
  python -m general.public --out DIR               # the full build from pinned files (on Kaggle: kernel public-mix)

Rules, enforced here rather than left to the reader:
  * Licence. A source is used only if its own dataset card states CC0, CC BY, MIT, Apache-2.0 or CDLA-Sharing 1.0
    (whose terms leave "Results", such as a trained model, unrestricted). Share-alike, non-commercial, research-only
    and unstated licences are out, and so is text written by a model whose terms restrict training competitors.
    REJECTED records why each considered source is out.
  * No benchmark data. No source may be a dataset of tier C (general/benchmarks.py) or of the Jev Decision Index
    public suite (0.3: 37 benchmarks plus the 7 added in 0.2), or one derived from them (EXCLUDED; checked on every
    run). Records whose text matches a tier C text, or shares at least half its 8-grams with one, are dropped.
  * Balance. Within each question no answer may hold more than max(--max-label-share, 1.3 / options seen) of the
    examples; then at most --cap examples per source; then --total is spread over the sources by temperature
    sampling (share proportional to n^(1/T)).
  * Pinned. Every source is read at a fixed Hub commit. Licences and attribution go to <out>/SOURCES.md.

Writes <out>/train.jsonl and <out>/val.jsonl: examples in general/compose.py's format, with domain "public/<source>",
format "public", and four more keys: "source", "licence", "source_label" (the label under the source's own keys, as
shown keys may be opaque) and "target" (the annotators' answer shares where the source publishes them, else null). Also <out>/stats.json and <out>/SOURCES.md. There is no test split: public data
only trains; tiers A-D test.
"""

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import re
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Optional

from . import contract
from .build import ngrams

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "general", "public-src")  # git-ignored, outside the Kaggle bundle
ROWS_API = "https://datasets-server.huggingface.co/rows"


# ---------------------------------------------------------------- what may not be used

TIER_C = {  # general/benchmarks.py, plus datasets derived from them or sharing their text
    "stanfordnlp/sst2": "SST-2 (tier C)", "SetFit/sst2": "SST-2 mirror (tier C)", "stanfordnlp/sst": "SST, source of SST-2",
    "cornell-movie-review-data/rotten_tomatoes": "the reviews SST was built from",
    "CogComp/trec": "TREC (tier C)", "PolyAI/banking77": "Banking77 (tier C, Index)", "mteb/banking77": "Banking77 mirror",
    "AmazonScience/massive": "MASSIVE (tier C)", "SetFit/amazon_massive_intent_en-US": "MASSIVE mirror",
    "mteb/amazon_massive_intent": "MASSIVE mirror", "marcel-gohsen/slurp": "SLURP, source of MASSIVE",
    "xingkunliuxtracta/nlu_evaluation_data": "HWU64, source of SLURP and MASSIVE",
    "dair-ai/emotion": "emotion (tier C)", "cardiffnlp/tweet_topic_single": "tweet_topic (tier C)",
    "cardiffnlp/tweet_topic_multi": "tweet_topic (tier C)",
    "zeroshot/twitter-financial-news-topic": "fin_topic (tier C)",
    "zeroshot/twitter-financial-news-sentiment": "same finance tweets as fin_topic (tier C)",
    "li2017dailydialog/daily_dialog": "DailyDialog (tier C)", "roskoN/dailydialog": "DailyDialog mirror",
}
INDEX = {  # Jev Decision Index 0.3 public suite (apolinario/decision-index @25c6ec7, docs/suite.md), by source
    "gorilla-llm/gorilla": "BFCL", "mangopy/ToolRet-Queries": "ToolRet", "mangopy/ToolRet-Tools": "ToolRet",
    "AlibabaResearch/DAMO-ConvAI": "API-Bank", "PolyAI-LDN/task-specific-datasets": "BANKING77",
    "clinc/oos-eval": "CLINC150+OOS", "clinc/clinc_oos": "CLINC150+OOS", "withmartian/routerbench": "RouterBench",
    "google-research-datasets/dstc8-schema-guided-dialogue": "SGD/SGD-X",
    "google-research-datasets/schema_guided_dstc8": "SGD/SGD-X", "stanfordnlp/contract-nli": "ContractNLI",
    "kiddothe2b/contract-nli": "ContractNLI", "facebook/anli": "ANLI", "BPoMP": "BPoMP",
    "Humicroedit": "Humicroedit (SemEval-2020 Task 7)", "AndyWeasley2004/POP909-CL-Dataset": "POP909-CL",
    "cfcolor": "cfcolor", "cais/mmlu": "MMLU", "idavidrein/gpqa": "GPQA Diamond", "Idavidrein/gpqa": "GPQA Diamond",
    "allenai/ai2_arc": "ARC-Easy, ARC-Challenge", "allenai/winogrande": "WinoGrande", "Rowan/hellaswag": "HellaSwag",
    "openai/gsm8k": "GSM8K", "google-deepmind/searchless_chess": "ChessBench", "Zayne-sprague/MuSR": "MuSR",
    "TAUR-Lab/MuSR": "MuSR", "sata-bench/sata-bench": "SATA-Bench", "simple-bench/SimpleBench": "SimpleBench",
    "xlangai/BRIGHT": "BRIGHT", "amazon-science/esci-data": "Amazon ESCI", "tasksource/esci": "Amazon ESCI",
    "NUSTM/ACOS": "ACOS", "yixuantt/FinEntity": "FinEntity", "iabufarha/iSarcasmEval": "iSarcasmEval",
    "emilyallaway/zero-shot-stance": "VAST", "ai-systems/Task-2-SemEval-2024": "NLI4CT",
    "facebookresearch/cruxeval": "CRUXEval", "cruxeval-org/cruxeval": "CRUXEval", "causalNLP/cladder": "CLadder",
    "causal-nlp/CLadder": "CLadder", "cais/hle": "HLE", "forecastingresearch/forecastbench-datasets": "ForecastBench",
    "google-deepmind/habermas_machine": "Habermas Machine", "TIGER-Lab/MMLU-Pro": "MMLU-Pro (added in 0.2)",
    "suzgunmirac/BIG-Bench-Hard": "BBH (added in 0.2)", "lukaemon/bbh": "BBH (added in 0.2)",
    "ParticleMedia/RAGTruth": "RAGTruth (added in 0.2)", "wandb/RAGTruth-processed": "RAGTruth (added in 0.2)",
    "hover-nlp/hover": "HoVer (added in 0.2)", "nvidia/When2Call": "When2Call (added in 0.2)",
    "jmhessel/newyorker_caption_contest": "New Yorker caption matching (added in 0.2)",
    "AreLit/PhishNChips": "PhishNChips (added in 0.2)",
}
OTHER_BENCH = {  # benchmarks the plan names (tier D boards, rule-following tests) or may use later
    "jgeuter/OpenDecisions": "OpenDecisions (tier D)", "nguha/legalbench": "LegalBench (plan sources)",
    "ought/raft": "RAFT (plan sources; contains Banking77)",
}
EXCLUDED = {k.lower(): v for d in (TIER_C, INDEX, OTHER_BENCH) for k, v in d.items()}

REJECTED = {  # considered, not used: why
    "jgeuter/DecisionBank": "its card: mixed licences, 'Do not use this data commercially'; also holds tier C and "
                            "Index datasets (Banking77, CLINC, MNLI, BoolQ, ARC, MMLU, SST-2, MASSIVE, emotion) and "
                            "template siblings of OpenDecisions",
    "allenai/prosocial-dialog": "CC BY 4.0, but the dialogues were written by GPT-3, whose terms restrict training "
                                "competing models",
    "casehold/casehold": "no licence on the card",
    "ucirvine/sms_spam": "licence 'unknown' on the card",
    "google/boolq": "CC BY-SA 3.0 (share-alike)", "stanfordnlp/snli": "CC BY-SA 4.0 (share-alike)",
    "fancyzhx/dbpedia_14": "CC BY-SA 3.0 (share-alike)",
    "nyu-mll/multi_nli": "mixed licences (cc-by-3.0, cc-by-sa-3.0, mit, other)",
    "copenlu/fever_gold_evidence": "CC BY-SA 3.0 and GPL-3.0",
    "fancyzhx/ag_news": "no licence stated", "community-datasets/yahoo_answers_topics": "no licence stated",
    "SetFit/20_newsgroups": "no licence stated", "SetFit/enron_spam": "no licence stated",
    "Tobi-Bueck/customer-support-tickets": "CC BY-NC 4.0", "lmsys/toxic-chat": "CC BY-NC 4.0",
    "stanfordnlp/imdb": "IMDB terms", "Yelp/yelp_review_full": "Yelp dataset terms",
    "SetFit/amazon_reviews_multi_en": "Amazon terms (mirror)",
    "cardiffnlp/tweet_eval": "mixed licences; tweets from the group behind tier C's tweet_topic",
    "tau/commonsense_qa": "MIT, but knowledge recall rather than a decision over a given record (may be added)",
    "openlifescienceai/medmcqa": "Apache-2.0, but knowledge recall rather than a decision (may be added)",
    "google-research-datasets/paws": "card says 'other'; the upstream terms are not checked yet",
}
ALLOWED_LICENCES = ("cc0-1.0", "cc-by-4.0", "cc-by-3.0", "mit", "apache-2.0", "cdla-sharing-1.0", "cdla-permissive-2.0")


# ---------------------------------------------------------------- questions

def noul(qid, instructions, yes, target=None):
    return {"id": qid, "type": "noul", "instructions": instructions, "options": [("yes", "yes"), ("no", "no")],
            "label": "yes" if yes else "no", "target": target}


def score(qid, instructions, levels, level):
    """levels lowest first; keys become "0".."k-1" as in general/compose.py."""
    return {"id": qid, "type": "score", "instructions": instructions,
            "options": [(str(i), d) for i, d in enumerate(levels)], "label": str(level), "target": None}


def choice(qid, instructions, options, label, max_options=None, target=None):
    return {"id": qid, "type": "choice", "instructions": instructions, "options": list(options), "label": label,
            "target": target, "max_options": max_options}


def _shown(rng, q):
    """-> (options as shown, shown label, target under shown keys). Choice options are cut to max_options (the label
    stays), shuffled, and sometimes get opaque keys or lose their descriptions, as in general/compose.py."""
    opts, label, target = [{"key": k, "description": d} for k, d in q["options"]], q["label"], q.get("target")
    if q["type"] != "choice":
        return opts, label, target
    if q.get("max_options") and len(opts) > q["max_options"]:
        others = [o for o in opts if o["key"] != label]
        opts = [o for o in opts if o["key"] == label] + rng.sample(others, q["max_options"] - 1)
    rng.shuffle(opts)
    keymap = {o["key"]: o["key"] for o in opts}
    r = rng.random()
    if r < 0.15:
        keymap = {o["key"]: f"option_{i + 1}" for i, o in enumerate(opts)}
        opts = [{"key": keymap[o["key"]], "description": o["description"] or o["key"]} for o in opts]
    elif r < 0.30:
        opts = [{"key": o["key"], "description": o["key"].replace("_", " ")} for o in opts]
    if target:
        target = {keymap[k]: p for k, p in target.items() if k in keymap}
    return opts, keymap[label], target


# ---------------------------------------------------------------- sources

TOXIC_ASK = ["Is this comment toxic: rude, disrespectful or unreasonable enough to make someone leave a discussion?",
             "Would a moderator call this comment toxic (rude, disrespectful or unreasonable)?",
             "Does this comment cross the line into toxicity?"]
TOX_KINDS = {"insult": "insulting or demeaning", "threat": "threatening harm", "obscene": "obscene or profane",
             "identity_attack": "attacking a group identity", "sexual_explicit": "sexually explicit"}


def conv_civil(r, rng):
    p = float(r["toxicity"])
    if 0.4 < p < 0.6 or p < 0.5 and rng.random() > 0.15:  # too close to call; about 8% are toxic: keep 1 in 7 others
        return None
    qs = [noul("civil_comments.toxic", rng.choice(TOXIC_ASK), p >= 0.5, {"yes": p, "no": 1 - p})]
    kinds = sorted(((float(r[k]), k) for k in TOX_KINDS), reverse=True)
    if p >= 0.5 and kinds[0][0] >= 0.5 and kinds[1][0] < 0.4:
        qs.append(choice("civil_comments.kind", rng.choice(["What makes this comment toxic, mainly?",
                                                            "Which kind of toxicity is this, above all?"]),
                         TOX_KINDS.items(), kinds[0][1]))
    return r["text"], qs


HATE_LEVELS = ["supportive of a group, or counter-speech against hate", "neutral or ambiguous", "hate speech"]
TARGETS = {"race": "race or ethnicity", "religion": "religion", "origin": "national origin or immigration status",
           "gender": "gender", "sexuality": "sexual orientation", "age": "age", "disability": "disability",
           "politics": "political views"}


def prep_hate(rows):
    """One row per annotation -> one record per comment: its text, its (comment-level) hate score and the share of
    annotators who saw each target group."""
    by = defaultdict(list)
    for r in rows:
        by[r["comment_id"]].append(r)
    for cid, rs in by.items():
        yield {"comment_id": cid, "text": rs[0]["text"], "score": rs[0]["hate_speech_score"],
               "shares": {t: sum(bool(x[f"target_{t}"]) for x in rs) / len(rs) for t in TARGETS}}


def conv_hate(r, rng):
    s, qs = r["score"], []
    level = 0 if s < -1.15 else 1 if -0.85 < s < 0.35 else 2 if s > 0.65 else None  # the authors' cut-offs -1, 0.5
    if level is not None:
        qs.append(score("mhs.hate", rng.choice(["How should this comment be classed?",
                                                 "Where does this comment fall, from supportive to hateful?"]),
                        HATE_LEVELS, level))
    top = sorted(((v, t) for t, v in r["shares"].items()), reverse=True)
    if top[0][0] >= 0.5 and top[1][0] < 0.3:
        qs.append(choice("mhs.target", rng.choice(["Which group does this comment target?",
                                                    "Which group is this comment about?"]), TARGETS.items(), top[0][1]))
    return (r["text"], qs) if qs else None


HS = {  # HelpSteer2 attributes, 0-4, worded after its annotation guidelines
    "helpfulness": ("How helpful is the response to the prompt, overall?",
                    ["not helpful at all", "slightly helpful", "partly helpful", "mostly helpful",
                     "perfectly helpful"]),
    "correctness": ("Are the facts in the response right and is everything relevant included?",
                    ["wholly wrong or missing", "mostly wrong or incomplete", "partly correct",
                     "mostly correct and complete", "fully correct and complete"]),
    "coherence": ("How clear and self-consistent is the response?",
                  ["incoherent", "hard to follow", "somewhat clear", "mostly clear", "perfectly clear"]),
    "complexity": ("How much expertise does the response's language need?",
                   ["basic: a child could write it", "simple", "high-school level", "college level",
                    "expert level"]),
    "verbosity": ("How long is the response for what the prompt asked?",
                  ["very short", "short", "about right", "long", "very long"]),
}


def conv_helpsteer(r, rng):
    state = f"Prompt:\n{r['prompt']}\n\nResponse:\n{r['response']}"
    return state, [score(f"helpsteer2.{a}", HS[a][0], HS[a][1], int(r[a])) for a in rng.sample(sorted(HS), 2)]


PROFESSIONS = ["accountant", "architect", "attorney", "chiropractor", "comedian", "composer", "dentist", "dietitian",
               "dj", "filmmaker", "interior_designer", "journalist", "model", "nurse", "painter", "paralegal",
               "pastor", "personal_trainer", "photographer", "physician", "poet", "professor", "psychologist",
               "rapper", "software_engineer", "surgeon", "teacher", "yoga_teacher"]  # LabHC/bias_in_bios card order


def conv_bios(r, rng):
    ask = rng.choice(["What is this person's occupation?", "Which job does this biography describe?",
                      "Route this profile to the right occupation."])
    return r["hard_text"], [choice("bios.occupation", ask, [(p, p.replace("_", " ")) for p in PROFESSIONS],
                                   PROFESSIONS[int(r["profession"])], max_options=rng.choice([6, 8, 10, 12]))]


EMOTIONS = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
            "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
            "joy", "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness",
            "surprise", "neutral"]  # the go_emotions ClassLabel order
EKMAN = {"anger": "anger annoyance disapproval", "disgust": "disgust", "fear": "fear nervousness",
         "joy": "joy amusement approval excitement gratitude love optimism relief pride admiration desire caring",
         "sadness": "sadness disappointment embarrassment grief remorse",
         "surprise": "surprise realization confusion curiosity", "neutral": "neutral"}  # GoEmotions' own mappings
SENTIMENT = {"positive": "amusement excitement joy love desire optimism caring pride admiration gratitude relief "
                         "approval",
             "negative": "fear nervousness remorse embarrassment disappointment sadness grief disgust anger annoyance "
                         "disapproval",
             "ambiguous": "realization surprise curiosity confusion", "neutral": "neutral"}


def conv_emotions(r, rng):
    if len(r["labels"]) != 1:
        return None
    e = EMOTIONS[int(r["labels"][0])]
    kind = rng.choice(["fine", "ekman", "sentiment"])
    if kind == "fine":
        q = choice("go_emotions.emotion", rng.choice(["Which emotion does this comment express?",
                                                      "What is the writer feeling?"]),
                   [(x, "") for x in EMOTIONS], e, max_options=rng.choice([6, 8, 10]))
    else:
        groups = EKMAN if kind == "ekman" else SENTIMENT
        gold = next(g for g, members in groups.items() if e in members.split())
        q = choice(f"go_emotions.{kind}", rng.choice(["Which emotion does this comment express?",
                                                      "How does the writer feel?"] if kind == "ekman" else
                                                     ["What is the sentiment of this comment?",
                                                      "Is the writer's tone positive, negative, ambiguous or neutral?"]),
                   [(g, "") for g in groups], gold)
    return r["text"], [q]


INTENTS = ["cancel_order", "change_order", "change_shipping_address", "check_cancellation_fee", "check_invoice",
           "check_payment_methods", "check_refund_policy", "complaint", "contact_customer_service",
           "contact_human_agent", "create_account", "delete_account", "delivery_options", "delivery_period",
           "edit_account", "get_invoice", "get_refund", "newsletter_subscription", "payment_issue", "place_order",
           "recover_password", "registration_problems", "review", "set_up_shipping_address", "switch_account",
           "track_order", "track_refund"]
CATEGORIES = ["ACCOUNT", "CANCEL", "CONTACT", "DELIVERY", "FEEDBACK", "INVOICE", "ORDER", "PAYMENT", "REFUND",
              "SHIPPING", "SUBSCRIPTION"]


def conv_bitext(r, rng):
    text = re.sub(r"\{\{\s*(.*?)\s*\}\}", r"[\1]", r["instruction"])  # template slots, e.g. [Order Number]
    if r["intent"] not in INTENTS or r["category"] not in CATEGORIES:
        return None
    if rng.random() < 0.5:
        q = choice("bitext.intent", rng.choice(["What does the customer want?", "Which request is this message?"]),
                   [(i, i.replace("_", " ")) for i in INTENTS], r["intent"], max_options=rng.choice([6, 8, 10, 12]))
    else:
        q = choice("bitext.category", rng.choice(["Which team should handle this message?",
                                                  "File this customer message under one area."]),
                   [(c.lower(), "") for c in CATEGORIES], r["category"].lower())
    return text, [q]


PUBMED_ASK = ["{q} Answer from the abstract.", "Based on this abstract: {q}", "{q}"]


def pubmed_state(r):
    ctx = r["context"]
    labels = ctx.get("labels") or [None] * len(ctx["contexts"])
    return "\n".join(f"{l}: {t}" if l else t for l, t in zip(labels, ctx["contexts"]))


def conv_pubmed_labeled(r, rng):
    return pubmed_state(r), [choice("pubmedqa.decision", rng.choice(PUBMED_ASK).format(q=r["question"]),
                                    [("yes", "the abstract supports it"), ("no", "the abstract contradicts it"),
                                     ("maybe", "the abstract leaves it open")], r["final_decision"])]


def conv_pubmed_artificial(r, rng):
    if r["final_decision"] not in ("yes", "no"):
        return None
    return pubmed_state(r), [noul("pubmedqa.yesno", rng.choice(PUBMED_ASK).format(q=r["question"]),
                                  r["final_decision"] == "yes")]


def conv_qasc(r, rng):
    texts, keys = list(r["choices"]["text"]), list(r["choices"]["label"])
    if len({t.strip().lower() for t in texts}) != len(texts) or r["answerKey"] not in keys:
        return None
    state = rng.choice([f"{r['fact1']} {r['fact2']}", f"Facts:\n1. {r['fact1']}\n2. {r['fact2']}"])
    ask = rng.choice(["{q}", "Using the facts given: {q}", "{q} Answer from the facts."]).format(q=r["question"])
    return state, [choice("qasc.answer", ask, [(t, "") for t in texts], texts[keys.index(r["answerKey"])])]


@dataclass
class Source:
    name: str
    repo: str
    rev: str                       # Hub commit the files are read at
    files: tuple                   # paths in the repo: .parquet, .csv or .jsonl.gz
    licence: str                   # as the dataset card states it
    family: str                    # skill tag, for ablations
    asks: str                      # what it becomes
    cite: str                      # attribution
    convert: Callable              # (record, rng) -> (state, [question, ...]) or None
    view: tuple = ("default", "train")    # datasets-server config and split, for --sample
    prepare: Optional[Callable] = None    # rows -> records
    max_rows: Optional[int] = None        # read at most this many rows (enough to fill the cap)


SOURCES = [
    Source("civil_comments", "google/civil_comments", "f2970eb3a55777454c94069077cc8d9b5866312d",
           ("data/train-00000-of-00002.parquet",), "cc0-1.0", "moderation",
           "is it toxic (yes/no, with the annotators' share); which kind of toxicity",
           "Borkan et al. 2019, Nuanced Metrics for Measuring Unintended Bias (Jigsaw / Civil Comments)",
           conv_civil, max_rows=400_000),
    Source("measuring_hate_speech", "ucberkeley-dlab/measuring-hate-speech", "5468f6e118396646b02a2f691e771f6b6d9502ea",
           ("data/train-00000-of-00001.parquet",), "cc-by-4.0", "moderation",  # the root .parquet lacks targets
           "supportive / neutral / hateful (score); which group it targets",
           "Kennedy et al. 2020, Constructing interval variables via faceted Rasch measurement (UC Berkeley D-Lab)",
           conv_hate, prepare=prep_hate),
    Source("helpsteer2", "nvidia/HelpSteer2", "990b2711a36180dd19d9c94b8627844866f8982a", ("train.jsonl.gz",),
           "cc-by-4.0", "response_quality", "two of helpfulness, correctness, coherence, complexity, verbosity (0-4)",
           "Wang et al. 2024, HelpSteer2: Open-source dataset for training top-performing reward models (NVIDIA)",
           conv_helpsteer),
    Source("bias_in_bios", "LabHC/bias_in_bios", "052f01de644dba841176e0449528b41f27d94a61",
           ("data/train-00000-of-00001-0ab65b32c47407e8.parquet",), "mit", "routing",
           "occupation from a biography (6-12 of 28 options)",
           "De-Arteaga et al. 2019, Bias in Bios (Microsoft), as released by Ravfogel et al. 2020",
           conv_bios, max_rows=150_000),
    Source("go_emotions", "google-research-datasets/go_emotions", "add492243ff905527e67aeb8b80c082af02207c3",
           ("simplified/train-00000-of-00001.parquet",), "apache-2.0", "emotion",
           "emotion: 6-10 of 28, Ekman's 7 groups, or 4 sentiments",
           "Demszky et al. 2020, GoEmotions (Google Research)", conv_emotions, view=("simplified", "train")),
    Source("bitext_support", "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
           "430d1a89bd93bd1fa23c16f29dd53e73f0087443",
           ("Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv",), "cdla-sharing-1.0", "intent",
           "customer intent (6-12 of 27) or area (11)", "Bitext Innovations, Customer Support LLM Chatbot Training "
           "Dataset (CDLA-Sharing 1.0: results such as trained models are not restricted)", conv_bitext),
    Source("pubmedqa_labeled", "qiaojin/PubMedQA", "9001f2853fb87cab8d220904e0de81ac6973b318",
           ("pqa_labeled/train-00000-of-00001.parquet",), "mit", "grounded_qa",
           "yes / no / maybe from an abstract (expert labels)", "Jin et al. 2019, PubMedQA", conv_pubmed_labeled,
           view=("pqa_labeled", "train")),
    Source("pubmedqa_artificial", "qiaojin/PubMedQA", "9001f2853fb87cab8d220904e0de81ac6973b318",
           ("pqa_artificial/train-00000-of-00001.parquet",), "mit", "grounded_qa",
           "yes / no from an abstract (labels derived from its conclusion)", "Jin et al. 2019, PubMedQA",
           conv_pubmed_artificial, view=("pqa_artificial", "train"), max_rows=100_000),
    Source("qasc", "allenai/qasc", "a34ba204eb9a33b919c10cc08f4f1c8dae5ec070", ("data/train-00000-of-00001.parquet",),
           "cc-by-4.0", "grounded_qa", "8-way choice that two given facts settle",
           "Khot et al. 2020, QASC: A Dataset for Question Answering via Sentence Composition (AI2)", conv_qasc),
]


def check_sources(sources=SOURCES):
    """Every source has an allowed licence and is neither a benchmark dataset nor a rejected one."""
    bad = []
    for s in sources:
        if s.repo.lower() in EXCLUDED:
            bad.append(f"{s.name}: {s.repo} is benchmark data ({EXCLUDED[s.repo.lower()]})")
        if s.repo in REJECTED:
            bad.append(f"{s.name}: {s.repo} was rejected ({REJECTED[s.repo]})")
        if s.licence not in ALLOWED_LICENCES:
            bad.append(f"{s.name}: licence {s.licence} is not allowed")
    if len({s.name for s in sources}) != len(sources):
        bad.append("duplicate source names")
    if bad:
        raise SystemExit("bad public sources:\n  " + "\n  ".join(bad))


# ---------------------------------------------------------------- reading

def read_file(path, limit=None):
    """Rows of a .parquet, .csv or .jsonl(.gz) file as plain dicts (the same shapes the datasets-server returns)."""
    n = 0
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=10_000):
            for r in batch.to_pylist():
                if limit and n >= limit:
                    return
                n += 1
                yield r
        return
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        it = csv.DictReader(f) if ".csv" in path else (json.loads(l) for l in f if l.strip())
        for r in it:
            if limit and n >= limit:
                return
            n += 1
            yield r


def rows_full(s, cache=CACHE):
    from huggingface_hub import hf_hub_download
    left = s.max_rows
    for f in s.files:
        path = hf_hub_download(s.repo, f, repo_type="dataset", revision=s.rev, cache_dir=cache)
        for r in read_file(path, left):
            yield r
            if left:
                left -= 1
        if left == 0:
            return


def rows_sample(s, n):
    """The first n rows through the datasets-server (latest revision, not the pinned one; for checks only)."""
    got = 0
    while got < n:
        q = urllib.parse.urlencode({"dataset": s.repo, "config": s.view[0], "split": s.view[1], "offset": got,
                                    "length": min(100, n - got)})
        rows = json.load(urllib.request.urlopen(f"{ROWS_API}?{q}", timeout=60))["rows"]
        if not rows:
            return
        for r in rows:
            yield r["row"]
        got += len(rows)


# ---------------------------------------------------------------- building

def norm(text):
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def canon(e):
    """The label under the source's own keys, whatever keys the options are shown with."""
    return e["source_label"]


def rid_of(state):
    return hashlib.sha1(norm(state).encode()).hexdigest()[:16]


def convert(s, rows, seed=0, max_chars=4000, seen=None, counts=None):
    """rows -> examples. A record is dropped if its text is too long or (after normalisation) already seen."""
    seen = set() if seen is None else seen
    counts = Counter() if counts is None else counts
    out = []
    for rec in (s.prepare(rows) if s.prepare else rows):
        counts["records"] += 1
        rng = random.Random(f"{seed}:{s.name}:{json.dumps(rec, sort_keys=True, default=str)[:2000]}")
        got = s.convert(rec, rng)
        if not got:
            counts["not_converted"] += 1
            continue
        state, qs = got
        state = state.strip()
        if not state or len(state) > max_chars:
            counts["too_long_or_empty"] += 1
            continue
        rid = rid_of(state)
        if rid in seen:
            counts["duplicate"] += 1
            continue
        seen.add(rid)
        for q in qs:
            opts, label, target = _shown(rng, q)
            out.append({"id": f"public/{s.name}:{rid}:{q['id']}", "domain": f"public/{s.name}", "split": None,
                        "rid": f"{s.name}:{rid}", "state": state, "format": "public", "injected": False,
                        "question": {"id": q["id"], "type": q["type"], "instructions": q["instructions"],
                                     "options": opts},
                        "label": label, "rule": None, "rule_in_text": False, "pair": None, "facts": {},
                        "source": s.name, "licence": s.licence, "source_label": q["label"], "target": target})
    counts["examples"] += len(out)
    return out


class BenchFilter:
    """Tier C texts: drop a public record that matches one exactly (normalised) or shares >= max_share of its
    8-grams with them. Built from general.benchmarks (downloads about 13 MB on first use)."""

    def __init__(self, texts, n=8, max_share=0.5):
        self.exact = {norm(t) for t in texts}
        self.grams = set().union(*(ngrams(norm(t), n) for t in texts)) if texts else set()
        self.n, self.max_share = n, max_share

    def __call__(self, state):
        t = norm(state)
        if t in self.exact:
            return True
        g = ngrams(t, self.n)
        return bool(g) and len(g & self.grams) / len(g) >= self.max_share

    @classmethod
    def from_benchmarks(cls):
        from . import benchmarks
        return cls([e["state"] for task in benchmarks.TASKS for e in benchmarks.load(task)])


def cap_labels(examples, max_share, rng):
    """Within each question, no answer holds more than max(max_share, 1.3 / answers seen) of the examples."""
    groups = defaultdict(lambda: defaultdict(list))
    for e in examples:
        groups[e["question"]["id"]][canon(e)].append(e)
    out = []
    for qid in sorted(groups):
        by = groups[qid]
        share = max(max_share, 1.3 / len(by))
        c = max(len(v) for v in by.values())
        for _ in range(50):  # the cap c with c = share * sum(min(n, c)): a fixed point, reached in a few steps
            c2 = share * sum(min(len(v), c) for v in by.values())
            if abs(c2 - c) < 0.5:
                break
            c = c2
        for lab in sorted(by):
            v = by[lab]
            out += v if len(v) <= c else rng.sample(v, max(1, int(c)))
    return out


def allocate(sizes, total, temperature):
    """Examples to take per source: shares proportional to n^(1/T), never more than a source has; what a small
    source cannot fill goes to the others."""
    left, alloc = {k: v for k, v in sizes.items() if v > 0}, {}
    budget = min(total, sum(left.values()))
    while left:
        w = {k: v ** (1 / temperature) for k, v in left.items()}
        z = sum(w.values())
        full = [k for k in left if budget * w[k] / z >= left[k]]
        if not full:
            share = {k: budget * w[k] / z for k in left}
            alloc.update({k: int(v) for k, v in share.items()})
            rest = budget - sum(int(v) for v in share.values())
            for k in sorted(share, key=lambda k: share[k] - int(share[k]), reverse=True)[:rest]:
                alloc[k] += 1
            break
        for k in full:
            alloc[k] = left.pop(k)
            budget -= alloc[k]
    return alloc


def split_of(rid, val_share):
    return "val" if int(hashlib.sha1(rid.encode()).hexdigest(), 16) % 10_000 < val_share * 10_000 else "train"


def build(sources, rows_for, seed=0, cap=8000, total=40000, temperature=2.0, max_label_share=0.3, max_chars=4000,
          val_share=0.03, bench=None):
    """-> (examples with splits set, stats). rows_for(source) yields that source's rows."""
    check_sources(sources)
    seen, stats, kept = set(), {}, {}
    for s in sources:
        counts = Counter()
        ex = convert(s, rows_for(s), seed, max_chars, seen, counts)
        if bench is not None:
            n0 = len(ex)
            ex = [e for e in ex if not bench(e["state"])]
            counts["bench_overlap_dropped"] = n0 - len(ex)
        rng = random.Random(f"{seed}:{s.name}:sample")
        ex = cap_labels(ex, max_label_share, rng)
        counts["after_label_cap"] = len(ex)
        ex = sorted(ex, key=lambda e: e["id"])
        if len(ex) > cap:
            ex = rng.sample(ex, cap)
        kept[s.name] = ex
        stats[s.name] = {"repo": s.repo, "rev": s.rev, "licence": s.licence, "family": s.family, **counts}
    alloc = allocate({k: len(v) for k, v in kept.items()}, total, temperature)
    out = []
    for name, ex in kept.items():
        take = random.Random(f"{seed}:{name}:allocate").sample(sorted(ex, key=lambda e: e["id"]), alloc.get(name, 0))
        for e in take:
            e["split"] = split_of(e["rid"], val_share)
        out += take
        st = stats[name]
        st["kept"] = len(take)
        st["train"] = sum(e["split"] == "train" for e in take)
        st["val"] = len(take) - st["train"]
        st["labels"] = {qid: dict(Counter(canon(e) for e in take if e["question"]["id"] == qid))
                        for qid in sorted({e["question"]["id"] for e in take})}
    return out, stats


def check_example(e):
    """The checks every converted example must pass (also run by the tests)."""
    q = e["question"]
    keys = [o["key"] for o in q["options"]]
    assert e["label"] in keys, e["id"]
    assert len(keys) == len(set(keys)) >= 2, e["id"]
    assert q["type"] in ("choice", "score", "noul"), e["id"]
    if q["type"] == "score":
        assert keys == [str(i) for i in range(len(keys))], e["id"]
    if e["target"]:
        assert set(e["target"]) <= set(keys) and abs(sum(e["target"].values()) - 1) < 1e-6, e["id"]
    contract.to_jev(e)
    contract.markers(e)
    contract.letters(e)  # at most 26 options


def sources_md(sources, stats=None):
    lines = ["# Public sources", "", "Each source is read at the pinned Hub commit below. Attribution as each licence "
             "asks; rows keep their sources' terms.", "",
             "| Source | Hub dataset @ commit | Licence | Becomes | Kept | Credit |", "|---|---|---|---|---:|---|"]
    for s in sources:
        kept = (stats or {}).get(s.name, {}).get("kept", "")
        lines.append(f"| {s.name} | [{s.repo}](https://huggingface.co/datasets/{s.repo}) @ {s.rev[:12]} | {s.licence} "
                     f"| {s.asks} | {kept} | {s.cite} |")
    lines += ["", "## Considered and not used", ""] + [f"* `{k}`: {v}" for k, v in REJECTED.items()]
    lines += ["", "## Never used: benchmark data (tier C, Jev Decision Index 0.3 public suite, others)", ""]
    lines += [f"* `{k}`: {v}" for d in (TIER_C, INDEX, OTHER_BENCH) for k, v in d.items()]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="print the sources, the rejected ones and the excluded ones")
    ap.add_argument("--sample", type=int, help="convert the first N rows of each source via the datasets-server")
    ap.add_argument("--out", help="output directory for the full build")
    ap.add_argument("--sources", help="comma-separated source names (default: all)")
    ap.add_argument("--cap", type=int, default=8000, help="examples per source, at most")
    ap.add_argument("--total", type=int, default=40000, help="examples in all, at most")
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--max-label-share", type=float, default=0.3)
    ap.add_argument("--max-chars", type=int, default=4000, help="longer records are dropped, not cut")
    ap.add_argument("--val-share", type=float, default=0.03)
    ap.add_argument("--no-bench-filter", action="store_true", help="skip the tier C overlap filter (offline runs)")
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    check_sources()
    sources = [s for s in SOURCES if not args.sources or s.name in args.sources.split(",")]
    if args.list:
        print(sources_md(sources))
        return
    if not (args.sample or args.out):
        raise SystemExit("give --list, --sample N or --out DIR")
    rows_for = (lambda s: rows_sample(s, args.sample)) if args.sample else (lambda s: rows_full(s, args.cache))
    bench = None if args.no_bench_filter else BenchFilter.from_benchmarks()
    examples, stats = build(sources, rows_for, args.seed, args.cap, args.total, args.temperature,
                            args.max_label_share, args.max_chars, args.val_share, bench)
    for e in examples:
        check_example(e)
    for name, st in stats.items():
        print(f"{name:22s} records {st.get('records', 0):7d}  examples {st.get('examples', 0):6d}  "
              f"kept {st['kept']:6d}  dropped: not converted {st.get('not_converted', 0)}, long/empty "
              f"{st.get('too_long_or_empty', 0)}, duplicate {st.get('duplicate', 0)}, tier C overlap "
              f"{st.get('bench_overlap_dropped', 0)}", flush=True)
    print(f"{len(examples)} examples, all checks pass", flush=True)
    if args.sample:
        rng = random.Random(args.seed)
        for name in stats:
            ex = [e for e in examples if e["source"] == name]
            if ex:
                e = rng.choice(ex)
                print(f"\n--- {name}\n{contract.letters(e)[:700]}\n(label: {e['label']})")
        return
    os.makedirs(args.out, exist_ok=True)
    for split in ("train", "val"):
        with open(os.path.join(args.out, f"{split}.jsonl"), "w") as f:
            for e in sorted((e for e in examples if e["split"] == split), key=lambda e: e["id"]):
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    json.dump({"args": vars(args), "sources": stats}, open(os.path.join(args.out, "stats.json"), "w"), indent=1)
    open(os.path.join(args.out, "SOURCES.md"), "w").write(sources_md(sources, stats))
    print(f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
