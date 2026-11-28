# Public sources

Each source is read at the pinned Hub commit below. Attribution as each licence asks; rows keep their sources' terms.

| Source | Hub dataset @ commit | Licence | Becomes | Kept | Credit |
|---|---|---|---|---:|---|
| civil_comments | [google/civil_comments](https://huggingface.co/datasets/google/civil_comments) @ f2970eb3a557 | cc0-1.0 | is it toxic (yes/no, with the annotators' share); which kind of toxicity | 4919 | Borkan et al. 2019, Nuanced Metrics for Measuring Unintended Bias (Jigsaw / Civil Comments) |
| measuring_hate_speech | [ucberkeley-dlab/measuring-hate-speech](https://huggingface.co/datasets/ucberkeley-dlab/measuring-hate-speech) @ 5468f6e11839 | cc-by-4.0 | supportive / neutral / hateful (score); which group it targets | 4919 | Kennedy et al. 2020, Constructing interval variables via faceted Rasch measurement (UC Berkeley D-Lab) |
| helpsteer2 | [nvidia/HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) @ 990b2711a361 | cc-by-4.0 | two of helpfulness, correctness, coherence, complexity, verbosity (0-4) | 4919 | Wang et al. 2024, HelpSteer2: Open-source dataset for training top-performing reward models (NVIDIA) |
| bias_in_bios | [LabHC/bias_in_bios](https://huggingface.co/datasets/LabHC/bias_in_bios) @ 052f01de644d | mit | occupation from a biography (6-12 of 28 options) | 4918 | De-Arteaga et al. 2019, Bias in Bios (Microsoft), as released by Ravfogel et al. 2020 |
| go_emotions | [google-research-datasets/go_emotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) @ add492243ff9 | apache-2.0 | emotion: 6-10 of 28, Ekman's 7 groups, or 4 sentiments | 4918 | Demszky et al. 2020, GoEmotions (Google Research) |
| bitext_support | [bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) @ 430d1a89bd93 | cdla-sharing-1.0 | customer intent (6-12 of 27) or area (11) | 4918 | Bitext Innovations, Customer Support LLM Chatbot Training Dataset (CDLA-Sharing 1.0: results such as trained models are not restricted) |
| pubmedqa_labeled | [qiaojin/PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) @ 9001f2853fb8 | mit | yes / no / maybe from an abstract (expert labels) | 791 | Jin et al. 2019, PubMedQA |
| pubmedqa_artificial | [qiaojin/PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) @ 9001f2853fb8 | mit | yes / no from an abstract (labels derived from its conclusion) | 4918 | Jin et al. 2019, PubMedQA |
| qasc | [allenai/qasc](https://huggingface.co/datasets/allenai/qasc) @ a34ba204eb9a | cc-by-4.0 | 8-way choice that two given facts settle | 4780 | Khot et al. 2020, QASC: A Dataset for Question Answering via Sentence Composition (AI2) |

## Considered and not used

* `jgeuter/DecisionBank`: its card: mixed licences, 'Do not use this data commercially'; also holds tier C and Index datasets (Banking77, CLINC, MNLI, BoolQ, ARC, MMLU, SST-2, MASSIVE, emotion) and template siblings of OpenDecisions
* `allenai/prosocial-dialog`: CC BY 4.0, but the dialogues were written by GPT-3, whose terms restrict training competing models
* `casehold/casehold`: no licence on the card
* `ucirvine/sms_spam`: licence 'unknown' on the card
* `google/boolq`: CC BY-SA 3.0 (share-alike)
* `stanfordnlp/snli`: CC BY-SA 4.0 (share-alike)
* `fancyzhx/dbpedia_14`: CC BY-SA 3.0 (share-alike)
* `nyu-mll/multi_nli`: mixed licences (cc-by-3.0, cc-by-sa-3.0, mit, other)
* `copenlu/fever_gold_evidence`: CC BY-SA 3.0 and GPL-3.0
* `fancyzhx/ag_news`: no licence stated
* `community-datasets/yahoo_answers_topics`: no licence stated
* `SetFit/20_newsgroups`: no licence stated
* `SetFit/enron_spam`: no licence stated
* `Tobi-Bueck/customer-support-tickets`: CC BY-NC 4.0
* `lmsys/toxic-chat`: CC BY-NC 4.0
* `stanfordnlp/imdb`: IMDB terms
* `Yelp/yelp_review_full`: Yelp dataset terms
* `SetFit/amazon_reviews_multi_en`: Amazon terms (mirror)
* `cardiffnlp/tweet_eval`: mixed licences; tweets from the group behind tier C's tweet_topic
* `tau/commonsense_qa`: MIT, but knowledge recall rather than a decision over a given record (may be added)
* `openlifescienceai/medmcqa`: Apache-2.0, but knowledge recall rather than a decision (may be added)
* `google-research-datasets/paws`: card says 'other'; the upstream terms are not checked yet

## Never used: benchmark data (tier C, Jev Decision Index 0.3 public suite, others)

* `stanfordnlp/sst2`: SST-2 (tier C)
* `SetFit/sst2`: SST-2 mirror (tier C)
* `stanfordnlp/sst`: SST, source of SST-2
* `cornell-movie-review-data/rotten_tomatoes`: the reviews SST was built from
* `CogComp/trec`: TREC (tier C)
* `PolyAI/banking77`: Banking77 (tier C, Index)
* `mteb/banking77`: Banking77 mirror
* `AmazonScience/massive`: MASSIVE (tier C)
* `SetFit/amazon_massive_intent_en-US`: MASSIVE mirror
* `mteb/amazon_massive_intent`: MASSIVE mirror
* `marcel-gohsen/slurp`: SLURP, source of MASSIVE
* `xingkunliuxtracta/nlu_evaluation_data`: HWU64, source of SLURP and MASSIVE
* `dair-ai/emotion`: emotion (tier C)
* `cardiffnlp/tweet_topic_single`: tweet_topic (tier C)
* `cardiffnlp/tweet_topic_multi`: tweet_topic (tier C)
* `zeroshot/twitter-financial-news-topic`: fin_topic (tier C)
* `zeroshot/twitter-financial-news-sentiment`: same finance tweets as fin_topic (tier C)
* `li2017dailydialog/daily_dialog`: DailyDialog (tier C)
* `roskoN/dailydialog`: DailyDialog mirror
* `gorilla-llm/gorilla`: BFCL
* `mangopy/ToolRet-Queries`: ToolRet
* `mangopy/ToolRet-Tools`: ToolRet
* `AlibabaResearch/DAMO-ConvAI`: API-Bank
* `PolyAI-LDN/task-specific-datasets`: BANKING77
* `clinc/oos-eval`: CLINC150+OOS
* `clinc/clinc_oos`: CLINC150+OOS
* `withmartian/routerbench`: RouterBench
* `google-research-datasets/dstc8-schema-guided-dialogue`: SGD/SGD-X
* `google-research-datasets/schema_guided_dstc8`: SGD/SGD-X
* `stanfordnlp/contract-nli`: ContractNLI
* `kiddothe2b/contract-nli`: ContractNLI
* `facebook/anli`: ANLI
* `BPoMP`: BPoMP
* `Humicroedit`: Humicroedit (SemEval-2020 Task 7)
* `AndyWeasley2004/POP909-CL-Dataset`: POP909-CL
* `cfcolor`: cfcolor
* `cais/mmlu`: MMLU
* `idavidrein/gpqa`: GPQA Diamond
* `Idavidrein/gpqa`: GPQA Diamond
* `allenai/ai2_arc`: ARC-Easy, ARC-Challenge
* `allenai/winogrande`: WinoGrande
* `Rowan/hellaswag`: HellaSwag
* `openai/gsm8k`: GSM8K
* `google-deepmind/searchless_chess`: ChessBench
* `Zayne-sprague/MuSR`: MuSR
* `TAUR-Lab/MuSR`: MuSR
* `sata-bench/sata-bench`: SATA-Bench
* `simple-bench/SimpleBench`: SimpleBench
* `xlangai/BRIGHT`: BRIGHT
* `amazon-science/esci-data`: Amazon ESCI
* `tasksource/esci`: Amazon ESCI
* `NUSTM/ACOS`: ACOS
* `yixuantt/FinEntity`: FinEntity
* `iabufarha/iSarcasmEval`: iSarcasmEval
* `emilyallaway/zero-shot-stance`: VAST
* `ai-systems/Task-2-SemEval-2024`: NLI4CT
* `facebookresearch/cruxeval`: CRUXEval
* `cruxeval-org/cruxeval`: CRUXEval
* `causalNLP/cladder`: CLadder
* `causal-nlp/CLadder`: CLadder
* `cais/hle`: HLE
* `forecastingresearch/forecastbench-datasets`: ForecastBench
* `google-deepmind/habermas_machine`: Habermas Machine
* `TIGER-Lab/MMLU-Pro`: MMLU-Pro (added in 0.2)
* `suzgunmirac/BIG-Bench-Hard`: BBH (added in 0.2)
* `lukaemon/bbh`: BBH (added in 0.2)
* `ParticleMedia/RAGTruth`: RAGTruth (added in 0.2)
* `wandb/RAGTruth-processed`: RAGTruth (added in 0.2)
* `hover-nlp/hover`: HoVer (added in 0.2)
* `nvidia/When2Call`: When2Call (added in 0.2)
* `jmhessel/newyorker_caption_contest`: New Yorker caption matching (added in 0.2)
* `AreLit/PhishNChips`: PhishNChips (added in 0.2)
* `jgeuter/OpenDecisions`: OpenDecisions (tier D)
* `nguha/legalbench`: LegalBench (plan sources)
* `ought/raft`: RAFT (plan sources; contains Banking77)
