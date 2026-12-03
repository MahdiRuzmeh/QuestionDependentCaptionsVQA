# Kaggle runners (GPU T4 × 2, Internet on)

```
!git clone -b master --depth 1 https://github.com/MahdiRuzmeh/QuestionDependentCaptionsVQA.git /tmp/repo
!python -u /tmp/repo/CaptionGenerator/kaggle/kaggle_runner.py              # steps 1-2: classification, generation
!python -u /tmp/repo/CaptionGenerator/kaggle/kaggle_validation_runner.py   # step 3: validation
```

| File | Content |
|---|---|
| `kaggle_config.json` | inputs, generation model, time limit of steps 1–2 |
| `kaggle_validation_config.json` | captions file, `judge.validation_llm`, regeneration settings, time limit of step 3 |

Both start one Ollama server per GPU behind a load balancer. `--config my.json` overrides single keys, `--dry-run` only checks
the paths. Both stop before `run.hours`; to continue, add the output of the last session as an input (`inputs.outputs_dir`, or
`inputs.resume_progress` for the validation). `run.mode: "calibrate"` of the validation runner scores the judge on the 298
hand-labelled captions first.
