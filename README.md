# Image Captioning Improved Visual Question Answering

Code of *Cross-Fitted Question-Dependent Image Captions for Visual Question Answering: A Controlled Study with BLIP and MCAN*
(Mahdi Rouzmeh, Maryam Shoaran, Ghader Karimian; University of Tabriz).

A captioner describes an image **with respect to a question**. The caption is given to a VQA model as extra text next to the
image regions. The caption dataset, the captioner and the VQA model are the three modules of this repository.

```
VQA v2 question + answer ──► CaptionGenerator ──► question-dependent caption dataset
                                                        │  (training only)
image + question ──► ImageCaptioner (BLIP-Large, two image folds) ──► caption
image regions + question + caption ──► VQA (MCAN) ──► answer
```

| Folder | Content |
|---|---|
| [`CaptionGenerator/`](CaptionGenerator/) | Builds the caption dataset from VQA v2 with local Qwen2.5 models: classification, generation, validation; human review |
| [`ImageCaptioner/`](ImageCaptioner/) | Fine-tunes BLIP-Large with the question as prompt, on two disjoint image folds; writes captions; bottom-up region features |
| [`VQA/`](VQA/) | MCAN with and without captions, control captions (generic, fixed), official result files, timing |
| [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | All steps and commands from the raw data to the official results |

## Results (VQA v2, official server, two-seed ensembles)

| Captions given to MCAN | test-dev | yes/no | number | other | test-standard |
|---|--:|--:|--:|--:|--:|
| none (baseline) | 69.28 | 85.94 | 49.99 | 59.43 | 69.56 |
| fixed caption ("an image.") | 69.18 | 85.83 | 50.32 | 59.23 | – |
| generic (BLIP-Large as released) | 70.09 | 86.34 | 51.34 | 60.47 | – |
| **question-dependent (ours)** | **72.87** | **88.35** | **53.86** | **63.99** | **73.16** |

The server's result files are in [`VQA/results/`](VQA/results/). The generic and fixed captions were scored on test-dev only.

## Data

| Data | Where |
|---|---|
| Question-dependent caption dataset (283,707 records, 277,318 `ok`) | [Kaggle: questiondependentcaptions](https://www.kaggle.com/datasets/mahdirouzmeh/questiondependentcaptions) |
| VQA v2 questions and annotations | [visualqa.org](https://visualqa.org/download.html) |
| COCO images (train2014, val2014, test2015) | [cocodataset.org](https://cocodataset.org/#download) |
| GloVe 840B 300-d | [nlp.stanford.edu](https://nlp.stanford.edu/projects/glove/) |

## Setup

```
pip install -r ImageCaptioner/requirements.txt
```

Python 3.10+ and PyTorch with CUDA. The caption dataset is built with [Ollama](https://ollama.com). The full runs used Kaggle
notebooks with two T4 GPUs (`scripts/kaggle_*.sh`).

The code comments are partly written in Finglish (Persian in Latin letters).

## License

MIT ([`LICENSE`](LICENSE)). `ImageCaptioner/models/third_party/butd` is third-party code under the Apache License 2.0 (see the
file headers). Datasets and pretrained models have their own terms.
