# Indian food classifier

[![tests](https://github.com/RaniaBZ/indian-food-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/RaniaBZ/indian-food-classifier/actions)

Fine-tuning a pretrained Vision Transformer (ViT-Small) with **LoRA** to recognise 15 Indian dishes from a photo, compared against a frozen baseline and full fine-tuning, with a demo that says **"not sure"** instead of guessing.

> **Status:** all three models are trained and evaluated on the official test split (results below). Still to add: error analysis and a check on my own phone photos.

## Question this project answers

How much does fine-tuning help over a frozen backbone, how close does LoRA (training ~2% of the parameters) get to full fine-tuning, and does the model know when it is wrong?

## Data

[`bharat-raghunathan/indian-foods-dataset`](https://huggingface.co/datasets/bharat-raghunathan/indian-foods-dataset)
(CC0): 3,809 train + 961 test images, 15 classes: biryani, chole bhature, dabeli, dal, dhokla, dosa, jalebi,
kathi roll, kofta, naan, pakora, paneer, pani puri, pav bhaji, vada pav.

- Validation = 10% of the train split, stratified, fixed seed (42).
- The official test split is used **once**, at the end, by `evaluate.py`.

## Method

| Model | What is trained | Trainable params | Why |
|---|---|---|---|
| `frozen` (baseline) | Only the new 15-way head | ~5.8k | The "before": what pretrained features alone give you |
| `lora` | Rank-16 LoRA adapters on every attention `qkv` and `proj` layer, plus the head (via `peft`) | ~467k (2.1%) | Parameter-efficient fine-tuning |
| `finetune` | All layers | ~21.7M | Upper bound to compare LoRA against |

All three use the same backbone (`vit_small_patch16_224`, ImageNet-21k pretrained), AdamW, cosine schedule, label smoothing, augmentation and early stopping on validation accuracy.

Training uses mixed precision on a free Colab T4. Notebook: [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb).

## Results

Official test split, 961 images, evaluated once per model (Colab T4).

| Model | Trainable params | Test accuracy (95% CI) | Macro-F1 | Calibration error (ECE) |
|---|---|---|---|---|
| Frozen backbone (baseline) | ~5.8k | 94.7% (93.3-96.0) | 0.950 | 0.130 |
| **LoRA** (rank 16) | ~467k (2.1%) | **97.7%** (96.7-98.5) | 0.978 | 0.107 |
| Full fine-tune | ~21.7M | 97.7% (96.8-98.5) | 0.977 | 0.100 |

What this shows:
- **Fine-tuning helps:** LoRA is about 3 points above the frozen baseline, and the confidence intervals do not overlap (about 51 wrong answers down to about 22 out of 961).
- **LoRA matches full fine-tuning** at about 2% of the trainable parameters. The two are within 0.1 points, so I call this "matches", not "beats".
- Calibration error is about 0.10 for both fine-tuned models. Label smoothing probably makes them underconfident; this is not yet verified.

_Still to add: top-3 accuracy, training time, error analysis, and the own-photo check below._

Also reported by `evaluate.py`: per-class precision/recall/F1, confusion matrix, most confused dish pairs, the
20 most confident wrong predictions, and accuracy when only answering above a confidence threshold
(coverage vs accuracy at 0.5 / 0.7 / 0.9).

**Own-photo check:** _TBD: accuracy on N photos I took myself, which shows how far dataset accuracy carries over to real use._

## Limitations (known before running)

- 15 dishes only. Anything else gets a confident wrong answer unless the confidence threshold catches it.
- The dataset's test images come from the same source as the training images, so test accuracy will be higher than
  accuracy on random phone photos. The own-photo check exists to measure that gap.
- Classes are imbalanced (123 to 480 training images per dish), so macro-F1 and per-class recall are reported, not just accuracy.
- Several dishes look alike (e.g. kofta vs paneer curries, pakora vs vada pav); expect errors there.
- A single training seed: small differences between runs are within noise, hence the bootstrap intervals.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                                              # metric and split tests, no GPU needed
python -m foodclf.train --mode frozen   --epochs 6 --out runs/frozen
python -m foodclf.train --mode lora     --epochs 8 --out runs/lora
python -m foodclf.train --mode finetune --epochs 8 --out runs/finetune
python -m foodclf.evaluate --ckpt runs/lora/best.pt --out results/lora_test.json
CKPT=runs/lora/best.pt python app/app.py                     # demo
```

On Colab, open the notebook instead; it handles Drive, GPU and the run order.

## Layout

```
src/foodclf/  data.py  model.py  train.py  evaluate.py  predict.py  metrics.py
app/app.py    Gradio demo with a low-confidence "not sure" path
tests/        metrics, calibration, stratified split (pure Python)
results/      recorded evaluation JSON quoted above
```

## License

MIT. The dataset has its own licence (CC0).
