# decide-anything

Train, evaluate and serve decision models on a single GPU. A decision model is a language-model backbone and a head
that scores the options of a question asked about a state: yes/no (`noul`), one of named options (`choice`) or a
level on a scale (`score`). Pick a backbone from the Hub, point the config at your rows, and choose a head.

The heads and training recipes are those of our paper,
[Small Heads, Strong Decisions: A Controlled Study of Typed-Decision Models](https://arxiv.org/abs/2611.15592).

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # requirements-dev.txt adds pytest
```

Tested on Python 3.12, with PyTorch 2.6+ and transformers 5.27+. Weights & Biases logging is optional: install
`wandb` and set `wandb.project` or `$WANDB_PROJECT`. The package imports as `decide_anything`, since Python names
cannot contain a hyphen.

## Quickstart

```bash
python -m examples.datasets.mix15 --sources emotion --calib-rows 400  # emotion rows to data/mix15, 12 MB
python -m decide_anything train configs/tiny.yaml                     # train, calibrate, save, evaluate
python -m decide_anything show runs/tiny/model
python -m decide_anything predict runs/tiny/model data/mix15/test/emotion.jsonl --limit 5
```

The same steps from Python are in [examples/quickstart.py](examples/quickstart.py):

```python
from decide_anything import DecisionConfig, DecisionModel, DecisionTrainer, Predictor

config = DecisionConfig.load("configs/tiny.yaml", ["train.lr=2e-5"])
with DecisionTrainer(DecisionModel.from_config(config), config) as trainer:
    trainer.train()
    trainer.calibrate()
    trainer.save_model()
    trainer.evaluate()
Predictor("runs/tiny/model").predict(row)   # row: a dict in the format under Data
```

## Configs

| Config | What it runs |
|---|---|
| [configs/tiny.yaml](configs/tiny.yaml) | Full fine-tune of Qwen3-0.6B-Base on 2,000 emotion rows: an end-to-end check of a setup |
| [configs/zero-shot.yaml](configs/zero-shot.yaml) | No training: the LM's own next-token scores for the answer codes (`code_readout` head). Run with `eval` |
| [configs/qwen3.yaml](configs/qwen3.yaml) | LoRA recipe for Qwen3, Qwen3.5/3.6/3.8, Qwen3-Embedding and Qwen3-Reranker; set to Qwen3-0.6B |
| [configs/gemma4.yaml](configs/gemma4.yaml) | LoRA recipe for Gemma 4; set to Gemma 4 12B |
| [configs/ministral3.yaml](configs/ministral3.yaml) | LoRA recipe for Ministral 3; set to Ministral 3 8B |

The three family recipes share our [paper's](https://arxiv.org/abs/2611.15592) settings: LoRA rank 32 and alpha 64,
causal attention, the cosine head (last-token pooling, width 256) at learning rate 1e-3, 5% warm-up and 32 rows per
step. They differ in the LoRA learning rate and the number of epochs, which depend on the backbone:

| Family | Hub id | LoRA LR | Epochs |
|---|---|---|---|
| Qwen3 | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B` | 2e-4 | 2 |
| | `Qwen/Qwen3-8B` | 1e-4 | 1 |
| | `Qwen/Qwen3-14B` | 2e-4 | 1 |
| | `Qwen/Qwen3.5-27B`, `Qwen/Qwen3.6-27B`, `Qwen/Qwen3.8-27B` | 2e-4 | 1 |
| Qwen3-Embedding | `Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3-Embedding-4B` | 2e-4 | 2 |
| | `Qwen/Qwen3-Embedding-8B` | 1e-4 | 1 |
| Qwen3-Reranker | `Qwen/Qwen3-Reranker-0.6B`, `Qwen/Qwen3-Reranker-4B` | 2e-4 | 2 |
| | `Qwen/Qwen3-Reranker-8B` | 1e-4 | 1 |
| Gemma 4 | `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it` | 2e-4 | 2 |
| | `google/gemma-4-12B-it`, `google/gemma-4-31B-it` | 3e-5 | 1 |
| Ministral 3 | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | 1e-4 | 2 |
| | `mistralai/Ministral-3-8B-Instruct-2512-BF16`, `mistralai/Ministral-3-14B-Instruct-2512-BF16` | 1e-4 | 1 |

Each recipe's header lists its family's ids and rates. Qwen3-Embedding and Qwen3-Reranker load as Qwen3;
Qwen3-Embedding-8B has no `lm_head`, so it needs a trained head, not `code_readout`.

The recipes train on at most 10,000 rows per source from `data/mix15-10k/train` and evaluate on each source's test
file (see [Data](#data)). In the paper we drew fresh rows each epoch; the recipes reuse the same sample. They fit the
temperatures on `data/mix15-10k/calib`, 400 rows per source held out from train; we fitted them on validation rows
that the dataset leaves out.

### Overrides

Any setting can be changed on the command line as `KEY=VALUE`, in YAML syntax:

```bash
python -m decide_anything train configs/qwen3.yaml \
    model.name=Qwen/Qwen3-8B train.lr=1e-4 train.epochs=1 output_dir=runs/paper/qwen3-8b
```

The recipes load each backbone's latest Hub revision; set `model.revision` to a commit hash to pin one.

### Sections

| Section | Holds |
|---|---|
| `output_dir` | Where the run writes its model, metrics and the config it ran with |
| `model` | The backbone: `name` (a Hub id or a saved folder to continue), `revision`, `attention` (`causal` or `noncausal`), `lora` (`r`, `alpha`, `dropout`, `targets`), `dtype`, `device`, `trust_remote_code` |
| `head` | `kind` (`cosine`, `candidate`, `code_readout` or a registered head) and its `args` |
| `data` | `train`, `calib` and named `eval` files; `questions` (`separate` or `joint`), `template`, `max_length`, `max_rows`, `json_aug` |
| `train` | `epochs` or `max_steps`, `lr`, `head_lr`, `lr_schedule`, warm-up, `batch_size`, `grad_accum`, `chunk_tokens`, `gradient_checkpointing`, `freeze_backbone`, what to save |
| `eval` | `limit`, `max_length` and `chunk_tokens` at evaluation |
| `wandb` | `project`, `entity`, `group`, `name` and `mode` for Weights & Biases |

Every setting, with its default, is documented in [decide_anything/config.py](decide_anything/config.py).

## Data

One JSON object per line: a state, typed questions about it, and their gold answers.

```json
{"id": "ticket-17",
 "state": "Order 114 arrived broken; the customer asks for a refund.",
 "questions": {"refund": {"type": "noul", "instructions": "Should we refund the order?"},
               "team": {"type": "choice", "instructions": "Which team handles it?",
                        "criteria": {"billing": "payments and refunds", "logistics": null}}},
 "gold": {"refund": true, "team": {"billing": 0.8, "logistics": 0.2}}}
```

A gold answer is hard (one option) or soft (a probability per option). The format is specified in
[decide_anything/data/schema.py](decide_anything/data/schema.py);
`decide_anything.data.io.rows_from_dataset` maps a Hub dataset's columns into it.

Our paper's 15 training sources are on the Hub as
[dair-ai/decide-anything-mix15](https://huggingface.co/datasets/dair-ai/decide-anything-mix15).
[examples/datasets/mix15.py](examples/datasets/mix15.py) downloads them as rows to `data/mix15/train/<source>.jsonl`
and `data/mix15/test/<source>.jsonl`; `data/` is git-ignored. All 15 take 2.3 GB, 1.1 GB of it
procedural_typed_decisions.

```bash
python -m examples.datasets.mix15 --out data/mix15                                              # every source
python -m examples.datasets.mix15 --out data/mix15 --sources emotion sst5                       # some of them
python -m examples.datasets.mix15 --out data/mix15-10k --max-train-rows 10000 --calib-rows 400  # the recipes' data
```

The dataset has no calibration split. `--calib-rows` moves a seeded random sample of each source's train rows to
`calib/<source>.jsonl`, the held-out rows for fitting temperatures. `--max-train-rows` then keeps a seeded random
sample of the remaining train rows. Both samples use `--seed` (default 0); test files stay whole. A config reads every
source with `train: data/mix15-10k/train` and `calib: data/mix15-10k/calib`, as the family recipes do. The dataset
card describes our paper's sampler.

## Commands

```text
python -m decide_anything train CONFIG [KEY=VALUE ...]       train, calibrate, save and evaluate
python -m decide_anything eval CONFIG [KEY=VALUE ...]        evaluate model.name on data.eval
python -m decide_anything calibrate CONFIG [KEY=VALUE ...]   fit a saved model's temperatures on data.calib
python -m decide_anything predict MODEL DATA [DATA ...]      predictions as JSON lines
python -m decide_anything average --out OUT MODEL MODEL ...  the uniform average of saved models
python -m decide_anything merge MODEL OUT                    fold LoRA adapters into a full model
python -m decide_anything serve MODEL                        answer System One requests over HTTP
python -m decide_anything show MODEL                         what a saved model holds
```

`python -m decide_anything COMMAND --help` lists each command's options.

## Custom heads

Register a head under a name and select it with `head.kind`; the trainer, checkpoints and predictor need no change.
[examples/custom_head.py](examples/custom_head.py) adds a small MLP head:

```bash
python -m examples.custom_head configs/tiny.yaml
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests build tiny random backbones from each supported family's config and tokenizer, and run on CPU. They
download those tokenizers and configs from the Hub on first use, never weights.

## Citation

```bibtex
@misc{rastogi2026smallheads,
  title         = {Small Heads, Strong Decisions: A Controlled Study of Typed-Decision Models},
  author        = {Rastogi, Ritvik and Saravia, Elvis},
  year          = {2026},
  eprint        = {2611.15592},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.15592}
}
```
