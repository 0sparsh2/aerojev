# Kaggle tooling

The development machine has no CUDA GPU and little free disk. So every GPU training run, every large evaluation and
every x86 CPU measurement in this repository ran as a **private Kaggle kernel**, using these two scripts. The
project code does not depend on them: any machine with a CUDA GPU can run the same commands directly (README,
section 8).

| Path | What it is | In git? |
|---|---|---|
| `make_kernel.py` | builds the code + data bundle, and writes a kernel folder from a job spec; **every round's exact jobs are defined here** | yes |
| `runner.py` | the kernel's entry point: one job queue per GPU, run in parallel threads | yes |
| `kernels/<name>/` | generated kernel folders (`kernel-metadata.json` + the script Kaggle runs), kept as a record of what ran | yes |
| `outputs/<name>/` | what came back: logs, `status.json`, metrics, predictions, training curves, small configs; never weights | yes |
| `dataset/` | the bundle archive (`aerojev_bundle.tar.gz`), rebuilt on demand | no (`.gitignore`) |

## How a round runs

```bash
# 1. pack code + data into the private dataset sparshnagpal/aerojev-bundle
python kaggle/make_kernel.py bundle
kaggle datasets version -p kaggle/dataset -m "what changed"      # first time: kaggle datasets create -p kaggle/dataset

# 2. write the kernel folder for a round defined in KERNELS (make_kernel.py), then start it
python kaggle/make_kernel.py kernel encoder
kaggle kernels push -p kaggle/kernels/encoder

# 3. follow it, then download only what you need (outputs are available once the run has ended)
kaggle kernels status sparshnagpal/aerojev-encoder
kaggle kernels output sparshnagpal/aerojev-encoder -p kaggle/outputs/encoder \
    --file-pattern '^(out/(status\.json|setup\.log|gpu\d\.log)|out/results/.*|out/runs/[^/]+/(summary\.json|train_log\.jsonl))$'
```

**Inside the kernel** (`runner.py`):
1. It copies the bundle to `/tmp/aerojev/proj`.
2. It installs pinned `transformers` / `peft`, and removes the image's `torchao`.
3. It logs the CPU and GPUs to `out/setup.log`.
4. It runs each queue (`"0"`, `"1"` = GPU 0 and GPU 1) in its own thread, logging to `out/gpu<N>.log`.

Every finished job is appended to `out/status.json` with its exit code and duration. Model weights are downloaded
from Hugging Face inside Kaggle, and large files stay in the kernel's output. Only what is selected with
`--file-pattern` comes back.

## Job format

A kernel spec in `KERNELS` maps queue ids to lists of jobs. Keys starting with `_` configure the kernel itself.

| Job `kind` | Runs | Main fields |
|---|---|---|
| `train` | `python -m train.train` | `model`, `out` (under `out/`), `args` (list; `{OUT}` is substituted), `required` |
| `eval` | `python -m eval.evaluate` | `model`, `adapter` (from this kernel) or `adapter_input` (from a mounted kernel), `out`, `layout`, `data`, `sets`, `dtype`, `limit`, `mode` |
| `export` | merge LoRA, then GGUF f16 → Q8_0 (+ Q4_K_M when llama.cpp is built) | `model`, `adapter`, `name`, `keep_f16` |
| `cmd` | any shell command in the project directory | `cmd`, `needs_llama` |

**Placeholders in `cmd`:**
* `{PY}`: the kernel's Python.
* `{OUT}`: `/kaggle/working/out`.
* `{PROJ}`: the project copy.
* `{GGUF:<path>}`: the first file or directory under `/kaggle/input/**/<path>`. Use it for anything a mounted
  kernel or dataset produced, not only GGUF files.

**Flags:**
* `required: True` stops that queue if the job fails. Use it for smoke tests and training steps.
* `needs_llama: True` installs the CPU wheel of `llama-cpp-python`.

**Kernel options:**
* `_gpu: False` makes a CPU-only kernel.
* `_kernel_sources` mounts other kernels' outputs (for example, adapters from a training kernel).
* `_datasets` mounts extra private datasets.

## Runs longer than one session

Kaggle stops a session at 12 hours. The encoder trainer (`train/train_encoder.py`) can stop cleanly before that and
continue in another kernel. The decoder trainer (`train/train.py`) cannot.

1. **Give the training job a budget:** `--time-budget H`, in hours.
   * The hours count from the kernel's start: `runner.py` sets `$AEROJEV_SESSION_START`. So a job late in a queue
     gets only what is left of the session.
   * Choose H as 12 minus what the rest of the session needs, such as the final evaluation, exports and later
     jobs, plus a margin. For example, 10.5.
2. **Past the budget,** the trainer saves `out/runs/<name>/ckpt` and exits with code **75**.
   * `status.json` shows `rc: 75` for that job.
   * With `required: True`, the queue stops there, so jobs that need the finished model don't run on an
     unfinished one.
   * The kernel then ends normally, so its output is kept.
3. **Continue in a new kernel,** for example `<round>-r1`:
   * set `_kernel_sources` to the paused kernel;
   * keep only the paused jobs;
   * add `--resume {GGUF:runs/<name>/ckpt}` to each, with the same budget.

   The trainer refuses to resume if the settings, data or teacher files differ from the checkpoint's. Each
   continuation saves its own checkpoint, so the chain can go on (`-r2`, ...).

The checkpoint holds the weights, the best weights so far, the optimizer, the scheduler, the random states, the
record order and the log. It takes about 4× the fp32 model on disk (2.4 GB at 150M), which counts toward the 20 GB
output limit. It is deleted when the run finishes, unless `--keep-ckpt` is set. `--ckpt-every N` also saves every N
steps. `tests/test_train_resume.py` checks that a run cut into three sessions ends bit-identical to one
uninterrupted run (on CPU, with a tiny random model).

## Kernels

All are private, under `sparshnagpal/aerojev-<name>`. The rounds are described in `docs/EXPERIMENTS.md`.

| Kernel | Machine | What it ran | Inputs besides the bundle | Results |
|---|---|---|---|---|
| `baselines` | 2× T4 | zero-shot logit readout, 4 Qwen models | – | `results/REPORT.md` |
| `train` | 2× T4 | LoRA training, branch layout, Qwen3-0.6B + Qwen2.5-0.5B; eval; GGUF export | – | `results/REPORT.md` |
| `train-cat` | 2× T4 | the same with the catalogue layout | – | `results/REPORT.md` |
| `gold2-v1` | T4 | blind gold2 for the four v1 adapters | `train`, `train-cat` | `results/REPORT.md` |
| `train-v2` | 2× T4 | data v2: Qwen3-0.6B (`best`); zero-shot gold2 | – | `results/REPORT.md` |
| `train-extra` | 2× T4 | Qwen3-1.7B (`large`); CPU-sized Qwen2.5-0.5B runs | – | `results/REPORT.md`, `docs/TRAIN_ON_CPU.md` |
| `notebook-exec` | T4 | the end-to-end notebook, executed unchanged | – | `notebooks/executed/` |
| `cpu-bench` | 4-vCPU x86 | latency suite for every system | `train`, `train-cat` | `docs/RUN_ON_CPU.md` |
| `cpu-train-bench` | 4-vCPU x86 | CPU training throughput | – | `docs/TRAIN_ON_CPU.md` |
| `ladder-smoke` | 2× T4 | the ladder's jobs on 64 records (plumbing check; outputs not kept) | `train-extra` | – |
| `ladder` | 2× T4 | CPU speed-up ladder L0–L6 | `train-extra` (distillation teacher) | `results/ladder/ladder.md` |
| `ladder-floor` | 2× T4 | catalogue-free with fewer records; a second seed | – | `results/ladder/ladder.md` |
| `prune` | 2× T4 | structured pruning + healing | `ladder` | `results/prune/prune.md` |
| `bakeoff` | 2× T4 | SmolLM2-135M, Gemma 3 270M, Ettin 32M/68M/150M; pruned Qwen second seed | – | `results/bakeoff/bakeoff.md` |
| `encoder` | 2× T4 | Ettin-150M: epochs, LR, pooling, distillation, seeds | `ladder`, `prune` (the reference runs, as distillation teachers) | `results/encoder/encoder.md` |
| `ultra` | 2× T4 | UltraBERT-150M against Ettin-150M; int8 export and CPU bench | – | `results/ultra/ultra.md` |
| `int8diag` | x86 CPU | why int8 fails on x86 without VNNI | `encoder`, `ultra` | `results/int8diag/int8_x86.md` |
| `int8fix` | x86 CPU | lossless weight-only recipes; the shipped int8 file | `int8diag`; dataset `aerojev-shipped-ettin` | `results/int8diag/int8_x86.md` |
| `general-build` | x86 CPU | builds and checks the pilot data from wording and prose made elsewhere; no API key | dataset `aerojev-general-text` | kernel output only; `general/README.md` |
| `public-mix` | x86 CPU | public decision data (`general/public.py`): 9 licence-checked sources at pinned Hub commits, filtered against tier C, balanced; no API key | – | kernel output only; `general/README.md` |
| `general-dry` | x86 CPU | dry run of the general trainer (`train/train_general.py`): arms A and B on Ettin-150M and UltraBERT-150M, a few steps on the pilot data, one run paused and resumed | `general-build`, `public-mix` | `kaggle/outputs/general-dry/` (logs and metrics; models deleted); `general/README.md` |
| `general-gen` | x86 CPU | general decision data: NIM-grown wording (`general/gen_banks.py`), prose (`general/gen_prose.py`), pilot builds and checks | Kaggle Secret `NVIDIA_API_KEY`; started from the editor | kernel output only (generated text is not redistributed); `general/README.md` |

**Private datasets:**
* `sparshnagpal/aerojev-bundle`: code + data, rebuilt per round.
* `sparshnagpal/aerojev-shipped-ettin`: the shipped `tiny` model's int8 file, uploaded so it could be scored on x86.
* `sparshnagpal/aerojev-general-text`: NIM-generated wording and prose for the general data. Kept private, because
  the trial terms forbid distributing generated content.

## What stays on Kaggle

The trained weights stay in the kernels' outputs and are downloaded only when needed:
* LoRA adapters;
* encoder checkpoints;
* fp32 / int8 / 4-bit ONNX files;
* GGUF files.

Examples:

```bash
# the shipped encoder's x86 file (rename model.int8.onnx -> model.int4.onnx; docs/ENCODER.md)
kaggle kernels output sparshnagpal/aerojev-int8fix -p /tmp/x86 --file-pattern 'onnx/e150-ep8/v-mnb4-a4/.*'
# a LoRA adapter
kaggle kernels output sparshnagpal/aerojev-train-v2 -p /tmp/v2 --file-pattern 'out/runs/qwen3-0.6b-cat-v2/best/.*'
```

`.gitignore` also keeps out copies of public tokenizers, encoder head weights saved next to (ignored) checkpoints,
and the distillation teachers' logits over the training set (regenerable).

## Gotchas

* **Archives are auto-extracted.** Kaggle unpacks an uploaded `.tar.gz` in a dataset, so `runner.py` looks for the
  extracted tree first.
* **The image's `torchao` breaks `peft`.** It makes `peft>=0.21` refuse to build LoRA layers, so the runner
  uninstalls it.
* **Embed job specs with `repr()`, not `json.dumps`.** Otherwise `true` / `True` breaks the generated Python.
* **`kaggle kernels output` only works after the run ends.** Until then use `kaggle kernels status`.
* **`/kaggle/input` is read-only.** Tools that write next to their input (e.g. ONNX Runtime's `quantize_dynamic`)
  need a copy in `/kaggle/working` or `/tmp` first.
* **Kaggle's CPUs lack VNNI.** Every Kaggle CPU seen so far (Skylake and AVX2 Xeons) lacks it, so dynamic int8 ONNX
  is wrong there (`results/int8diag/int8_x86.md`). Measure x86 CPU latency with fp32 or the 4-bit file.
* **Limits:**
  * about 30 GPU-hours a week;
  * 12-hour sessions;
  * 20 GB of output per kernel.

  Long rounds are split across two GPU queues and balanced on smoke-run speeds.
* **Secrets.** API keys go in as Kaggle Secrets, never in the bundle: the hosted Jev key and the NVIDIA NIM key.
  * **Account-wide but attached per kernel:** a secret is stored once in your account, and each kernel needs it
    attached once in the editor (Add-ons → Secrets).
  * **CLI pushes lose them.** A version pushed with `kaggle kernels push` cannot read secrets. On 2026-11-20, three
    pushes of `general-gen` all got `ConnectionError` from `UserSecretsClient`, with internet on. A third-party
    script reports the same: bindings are not kept across CLI or API pushes.
  * **So a run that needs a key must start from the editor:**
    1. Push the code with the CLI.
    2. In the editor, check the secrets are attached.
    3. Click **Save Version → Save & Run All**.
  * **Without the editor:** make the API calls elsewhere, and keep the keyless steps on Kaggle. Run 3 did this
    on 2026-11-24:
    1. The NIM calls (`gen_banks`, `gen_prose`) ran on the Mac with the key from `.env`. They only need the network,
       and the output is a few tens of MB.
    2. The generated text went to the private dataset `aerojev-general-text`.
    3. The kernel `general-build`, which needs no key, was pushed and run from the CLI.
  * **Where the secrets are read:** at start-up, in the kernel's main process (`runner.py`, the kernel's `_secrets`).
    `setup.log` shows each name as loaded or not readable; values are never logged.
  * **Code reads them through `general.nim.secret(name)`.** It tries the environment, then the Kaggle Secret, then
    the local `.env`. `.env` is git-ignored, and the bundle holds only `aerojev/`, `eval/`, `train/`, `data/`,
  `notebooks/`, `scripts/`, `general/` and `tests/`.
