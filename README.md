# Text2SQL Assistant

A local, fine-tuned **Text-to-SQL** developer tool. Paste a SQLite schema, ask
a business question in plain English, and get one validated `SELECT` query plus
read-only results.

**No external LLM API is used.** Training, evaluation, judging, and deployment
run on local or self-hosted open weights.

![Text2SQL Assistant running locally](docs/streamlit-demo.png)

---

## Results

Fine-tuning `Qwen/Qwen2.5-Coder-1.5B-Instruct` with QLoRA on
`b-mc2/sql-create-context`:

| Run | Execution accuracy | Exact match | Valid SQL |
|---|---:|---:|---:|
| Base model, zero-shot | 45.0% | 6.0% | 97.3% |
| Fine-tuned, fixed 300-example test | **85.3%** | **76.0%** | **98.3%** |
| Fine-tuned, 1,000-example held-out test | 83.0% | 71.0% | 97.6% |
| Fine-tuned **Q4_K_M GGUF**, 300-example test | 83.7% | 75.7% | 97.7% |

Quantization keeps accuracy while making CPU deployment practical:

| Build | Size | Throughput | Mean latency | Execution accuracy (50 examples) |
|---|---:|---:|---:|---:|
| FP16 GGUF | 2.95 GB | 4.87 tok/s | 4.75 s | 80% |
| **Q4_K_M GGUF** | **0.94 GB** | **12.33 tok/s** | **1.87 s** | **80%** |

Q4_K_M is **3.14x smaller** and **2.53x faster** than FP16 on the same CPU.
All numbers come from recorded artifacts in [`results/`](results) and
[`report/report.md`](report/report.md); unrun configurations are marked TODO,
never estimated.

---

## What it does

```
Schema + question
        |
        v
ChatML prompt (shared by training and inference)
        |
        v
Local GGUF model  ->  one SQL query
        |
        v
SQLGlot AST guardrail  ->  reject writes, DDL, multiple statements, unknown identifiers
        |
        v
Read-only in-memory SQLite sandbox  ->  validated result table
```

The Streamlit app uses the same inference, guardrail, and execution code as the
evaluator, so the demo and the recorded metrics exercise the same pipeline.

![System architecture](docs/architecture.png)

The project also includes an optional semantic layer: JSON business metadata,
deterministic schema linking, compact prompt context, clarification detection,
and advisory semantic checks. It is model-free and does not replace structural
validation.

---

## Quick start

### Requirements

- Python **3.10 or 3.11** (Python 3.12+ has wheel issues with `bitsandbytes` and
  `llama-cpp-python`)
- About **4 GB VRAM** for QLoRA training; CPU is enough for GGUF inference
- Windows, Linux, or macOS
- The Q4_K_M GGUF model at `out/gguf/qwen2.5-coder-1.5b-sql-q4_k_m.gguf`
  (not committed to git; build it with the pipeline below or set `MODEL_PATH`)

### 1. Create the environments

Windows PowerShell:

```powershell
cd "C:\path\to\text2sql"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup_env.ps1
```

Linux / macOS / Kaggle:

```bash
cd text2sql
bash setup_env.sh
```

This creates two isolated environments:

| Environment | Used for |
|---|---|
| `.venv-train` | data prep, training, merge, evaluation, tests |
| `.venv-app` | Streamlit app and CPU GGUF inference |

### 2. Run the Streamlit demo

```powershell
.\.venv-app\Scripts\Activate.ps1
streamlit run app\streamlit_app.py
```

Open <http://localhost:8501>.

The app looks for the model in this order:

1. `MODEL_PATH` (must exist)
2. `out/gguf/qwen2.5-coder-1.5b-sql-q4_k_m.gguf`
3. `huggingface_hub` using `MODEL_REPO` + `MODEL_FILE`
4. A setup banner if no model is available

Useful overrides:

```powershell
$env:N_THREADS = "4"
$env:N_CTX = "2048"
$env:MAX_TOKENS = "256"
$env:TEMPERATURE = "0"
```

---

## Reproduce the pipeline

All commands below use `.venv-train` unless stated otherwise.

### 1. Prepare the fixed data splits

```powershell
.\.venv-train\Scripts\Activate.ps1
python data\prepare_data.py --config config\train.yaml
```

This downloads `b-mc2/sql-create-context` (or reads a local file), shuffles with
seed `42`, and writes a fixed **3,800 train / 200 validation / 300 test** split
to `data/processed/`. The test set is saved once and reused; its fingerprint is
recorded in `data/processed/dataset_info.json`.

For a larger held-out set:

```powershell
python data\make_large_test.py --size 1000
```

### 2. Fine-tune with QLoRA

```powershell
# Recorded run: 200 optimizer steps
python train\finetune_qlora.py --config config\train.yaml --max_steps 200

# Full run (2 epochs, resumable)
python train\finetune_qlora.py --config config\train.yaml

# Resume from the latest checkpoint
python train\finetune_qlora.py --config config\train.yaml --resume
```

The configuration targets a 4 GB GTX 1650: 4-bit nf4, batch size 1, gradient
accumulation 16, gradient checkpointing, `max_length: 384`, and
`paged_adamw_8bit`. Training prints a preflight loss before starting and aborts
if the loss is not finite.

### 3. Merge and quantize

```powershell
python train\merge_lora.py --config config\train.yaml
```

Then follow [`train/quantize_gguf.md`](train/quantize_gguf.md) for the exact
`convert_hf_to_gguf.py` and `llama-quantize` commands. The conversion actually
performed is recorded in
[`train/gguf_conversion_log.md`](train/gguf_conversion_log.md); the 300-example
FP16-vs-Q4_K_M comparison is in
[`results/gguf_comparison.md`](results/gguf_comparison.md).

### 4. Evaluate

```powershell
python eval\evaluate.py `
  --config config\train.yaml `
  --configs base_zero_shot fine_tuned_zero_shot `
  --fine-tuned-model out\qwen2.5-coder-1.5b-sql-merged `
  --max-examples 300 `
  --max-new-tokens 256 `
  --seed 42
```

Outputs: `results/summary.csv`, `results/<config>.json`,
`results/eval_summary.md`, and charts in `results/charts/`.

Optional evaluations:

```powershell
# Perplexity, local LLM judge, error analysis, ambiguity/French/bias tests
python eval\perplexity.py --config config\train.yaml `
  --base-model Qwen/Qwen2.5-Coder-1.5B-Instruct `
  --fine-tuned-model out\qwen2.5-coder-1.5b-sql-merged `
  --max-examples 300 --max-length 384

python eval\llm_judge.py `
  --predictions results\fine_tuned_zero_shot_predictions.jsonl `
  --judge-samples 50 --model-kind hf `
  --model Qwen/Qwen2.5-Coder-1.5B-Instruct

python eval\error_analysis.py `
  --predictions results\fine_tuned_zero_shot_predictions.jsonl
```

Quantization benchmark (`.venv-app`):

```powershell
.\.venv-app\Scripts\Activate.ps1
python eval\benchmark_quant.py `
  --fp16-model out\gguf\qwen2.5-coder-1.5b-sql-f16.gguf `
  --q4-model out\gguf\qwen2.5-coder-1.5b-sql-q4_k_m.gguf `
  --max-examples 50 --n-ctx 2048 --max-tokens 256 --n-threads 4
```

### 5. Run the tests

```powershell
.\.venv-train\Scripts\python.exe -m pytest -q
```

Expected: **203 passed**.

---

## Safety model

The model output is untrusted. Before execution:

- Exactly **one statement** is allowed.
- Only `SELECT` / `WITH ... SELECT` (including set operations) is allowed.
- An AST check rejects `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`,
  `ATTACH`, `PRAGMA`, transactions, locking clauses, comments, multiple
  statements, and dangerous functions such as `load_extension`.
- Every referenced table and column must exist in the supplied schema; CTEs and
  aliases are resolved.
- The application returns `UNANSWERABLE` when the question cannot be answered
  from the schema.
- Execution happens on a **fresh in-memory SQLite database** built from the
  schema, with `PRAGMA query_only = ON`, a progress-handler timeout, and a row
  cap. The Streamlit demo uses a 5-second timeout and a 1,000-row cap.

This is an application-level sandbox, not OS or container isolation.

---

## Repository layout

```text
text2sql/
├── app/streamlit_app.py       Streamlit UI
├── app_core/
│   ├── prompts.py             shared system prompt, few-shot, CoT, parser
│   ├── guardrails.py          SQLGlot AST validation + read-only sandbox
│   ├── inference.py           local llama-cpp-python GGUF inference
│   ├── agent.py               bounded retry-on-SQL-error loop
│   ├── service.py             generate -> validate -> execute workflow
│   └── semantic/              metadata, schema linking, clarification, checks
├── data/
│   ├── prepare_data.py        fixed splits + ChatML formatting
│   ├── fake_db.py             deterministic synthetic SQLite databases
│   └── make_large_test.py     larger held-out test set
├── train/
│   ├── finetune_qlora.py      QLoRA training
│   ├── merge_lora.py          CPU merge to fp16 HF weights
│   ├── quantize_gguf.md       GGUF conversion + Q4_K_M commands
│   └── gguf_conversion_log.md actual conversion record
├── eval/
│   ├── evaluate.py            execution accuracy, exact match, charts
│   ├── perplexity.py          base vs fine-tuned perplexity
│   ├── llm_judge.py           local LLM-as-a-judge
│   ├── error_analysis.py      taxonomy, hallucination, ambiguity, French
│   ├── benchmark_quant.py     FP16 vs Q4_K_M
│   └── semantic_eval.py       model-free semantic regression
├── config/train.yaml          data, training, merge, evaluation config
├── metadata/                  business metadata for the demo schema
├── results/                   recorded metrics, charts, summaries
├── report/report.md           full project report
├── docs/architecture.png      architecture diagram
├── docs/streamlit-demo.png    app screenshot
├── tests/                     pytest suite
├── setup_env.ps1              Windows environment setup
├── setup_env.sh               Linux/macOS/Kaggle environment setup
├── requirements.txt           app / deployment dependencies
└── requirements-train.txt     training / evaluation dependencies
```

---

## Deployment

The included `Dockerfile` runs the Streamlit app on CPU at port `7860` and can
be used with Hugging Face Spaces (Docker SDK). The GGUF is **not** baked into the
image; mount it or download it through `MODEL_REPO` + `MODEL_FILE`.

> For Hugging Face Spaces, add the Spaces metadata block at the very top of the
> README (`sdk: docker`, `app_port: 7860`, plus `title` and `emoji`). It is kept
> out of this GitHub README so the page renders cleanly here.

Local Docker:

```powershell
docker build -t text2sql-assistant .
docker run --rm -p 7860:7860 `
  -v "C:\path\to\text2sql\out\gguf:/models" `
  -e MODEL_PATH=/models/qwen2.5-coder-1.5b-sql-q4_k_m.gguf `
  -e N_THREADS=4 `
  text2sql-assistant
```

Open <http://localhost:7860>.

---

## Performance notes

The demo is **CPU-only** local inference. Measured on the development machine
(12 logical cores, Q4_K_M, 8 threads):

| Step | Approximate time |
|---|---:|
| Model load, once per process | ~1 s |
| Warm baseline query | 1.5-2.5 s |
| Query with compact semantic context | 5-8 s |
| First request after startup (load + warm-up) | 10-15 s |

The semantic context is capped at 1,200 characters before clarification text is
added. A longer column-by-column context made the 1.5B model lose track of join
aliases and retry unnecessarily. Generation is the bottleneck; the read-only
sandbox and schema validation are sub-second.

---

## Limitations

- The recorded accuracy is measured on `sql-create-context`, a synthetic
  SQLite benchmark. It is not a claim of general accuracy on arbitrary
  production databases.
- The app does not connect to a real PostgreSQL/MySQL database. It executes
  against synthetic in-memory SQLite rows generated from the pasted schema.
- The model is a 1.5B parameter local model. Ambiguous questions may need
  clarification, and some answers can be semantically wrong even when the SQL
  is valid. See the error analysis in `report/report.md`.
- Training is tuned for a 4 GB GPU. Larger GPUs will be faster; CPUs can run
  inference but not practical QLoRA training.
- The app is a local demo: no authentication, multi-user access control, or
  production database connector.

---

## Reproducibility

- Fixed seed `42` for splits, training, and reported generation.
- The 300-example test set is written once and reused; its fingerprint is in
  `data/processed/dataset_info.json`.
- `temperature=0` for reported generations.
- Every recorded metric comes from a local run and is stored under `results/`.
- Missing results are marked TODO, never invented.

---

## License

The code is released under the [MIT License](LICENSE). Qwen2.5-Coder is
Apache-2.0; the dataset keeps its own Hugging Face license.
