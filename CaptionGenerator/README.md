# CaptionGenerator

Builds the question-dependent caption dataset from VQA v2 questions and answers. Example: "What color is the train?" + "blue" →
"The train is blue." The language models see only text, never the image.

```
python generate.py --split train --llm \
    --model qwen2.5:3b-instruct-q4_K_M \
    --validation-llm qwen2.5:7b-instruct-q4_K_M
```

Requires a running [Ollama](https://ollama.com) with both models pulled; standard library only otherwise.

## Steps

| Step | What | Model | Code |
|---|---|---|---|
| filters | questions about reading text (keywords) and duplicates are removed | – | `caption_rules.py` |
| 1 classification | directly visual or not (needs text reading / knowledge / opinion) | `--classifier-model` (default `--model`) | `question_classifier.py` (prompt v20) |
| 2 generation | templates for four question families, else the model; rule checks on every caption, a rejected caption is regenerated | `--model` | `caption_rules.py`, `llm_prompts.py` (prompt v10), `llm_client.py`, `validation/rules.py` (v11) |
| 3 validation | every caption is judged once: `ok`, `GRAMMAR_ISSUE_ONLY` or `WRONG`; a wrong caption is regenerated at most twice and judged again | `--validation-llm` | `validation/validate_captions.py`, `llm_judge.py` (j2), `regenerate.py` (r2) |

`--validation-llm` chooses the model that judges and rewrites; use a stronger model than the generator. On 298 hand-labelled
captions (`audit/caption_error_audit_manual.json`) a 3B judge found 85% of the wrong captions, but only 56% of those it called
wrong were wrong, so the default is the 7B model.

Every step is resumable: run the same command again. `--skip-validation` stops after step 2; step 3 alone:

```
python -m validation.validate_captions --input outputs/<file>.json --output-dir outputs/validated --validation-llm <model>
```

| Useful option | Meaning |
|---|---|
| `--max-items N` | only the first N questions (smoke test) |
| `--questions`, `--annotations`, `--output` | paths (default `../dataset/`, `outputs/`) |
| `--batch-size 5` | question–answer pairs per generation request |
| `--llm-parallel 4` | parallel requests (set `OLLAMA_NUM_PARALLEL` accordingly) |
| `--ollama-host URL` | Ollama server |

## Output

`outputs/<name>.json` after step 2, `outputs/validated/<name>.json` after step 3: `{"info": ..., "annotations": [...]}`.

| Field | Meaning |
|---|---|
| `question_id`, `image_id`, `question` | from VQA v2 |
| `answer`, `answer_count`, `answer_consensus` | majority answer and how many of the ten annotators gave it |
| `caption` | the question-dependent caption |
| `caption_quality_verdict`, `verdict_reason` | result of step 3; the captioner trains on `ok` only |
| `suspicious`, `suspicious_reasons` | code check (words in neither question nor answer, flipped yes/no); information only |
| `rule` | template name or `llm_fallback` (written by the model) |

## Released dataset (train2014)

[Kaggle: questiondependentcaptions](https://www.kaggle.com/datasets/mahdirouzmeh/questiondependentcaptions)

| Stage | Records |
|---|--:|
| VQA v2 train2014 questions | 443,757 |
| text-reading keywords −15,824, duplicates −88 | 427,845 |
| not directly visual −143,880 (keyword list 21,272; model 122,608) | 283,965 |
| rule failures −250, empty −8 | 283,707 |
| validation: ok / WRONG / GRAMMAR_ISSUE_ONLY | 250,987 / 28,153 / 4,567 |
| regenerated 28,153: ok / GRAMMAR_ISSUE_ONLY / still WRONG | 26,331 / 145 / 1,677 |
| final: **ok** / GRAMMAR_ISSUE_ONLY / WRONG | **277,318** / 4,712 / 1,677 |

Counts, provenance and the execution order of the released file: [`DATASET_COUNTS.md`](DATASET_COUNTS.md).

## Kaggle

`kaggle/kaggle_runner.py` (steps 1–2) and `kaggle/kaggle_validation_runner.py` (step 3) start one Ollama server per GPU with a
load balancer and stop before the time limit; see [`kaggle/README.md`](kaggle/README.md).

## Human review and tests

[`audit/human_review/`](audit/human_review/): 500 captions reviewed by hand. Unit tests (no Ollama needed): `python -m unittest`.
