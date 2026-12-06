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
| `frozen` (baseline) | Only the new 15-way head | 5,775 | The "before": what pretrained features alone give you |
| `lora` | Rank-16 LoRA adapters on every attention `qkv` and `proj` layer, plus the head (via `peft`) | 466,575 (2.1%) | Parameter-efficient fine-tuning |
| `finetune` | All layers | 21,671,439 | Upper bound to compare LoRA against |

All three use the same backbone (`vit_small_patch16_224`, ImageNet-21k pretrained), AdamW, cosine schedule, label smoothing, augmentation and early stopping on validation accuracy.

Training uses mixed precision on a free Colab GPU. Notebook: [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb).

## Results

Official test split, 961 images, evaluated once per model. Raw numbers: [`results/summary.json`](results/summary.json).

| Model | Trainable params | Test accuracy (95% CI) | Top-3 | Macro-F1 | ECE | Train time |
|---|---|---|---|---|---|---|
| Frozen backbone (baseline) | 5,775 | 94.7% (93.3-96.0) | 99.4% | 0.950 | 0.130 | 190 s (6 epochs) |
| **LoRA** (rank 16) | 466,575 (2.1%) | **97.7%** (96.7-98.5) | 99.2% | 0.978 | 0.107 | 272 s (8 epochs) |
| Full fine-tune | 21,671,439 | 97.7% (96.8-98.5) | 99.4% | 0.977 | 0.100 | 205 s (stopped early at 6 of 8 epochs) |

What this shows:
- **Fine-tuning helps:** LoRA is about 3 points above the frozen baseline and the confidence intervals do not overlap (roughly 51 wrong answers down to 22 out of 961).
- **LoRA matches full fine-tuning** (both 97.7%) while training 2.1% of the parameters. The gap is within noise, so this is "matches", not "beats". Top-3 accuracy is about 99% for all three, so the models differ in how often they get the first guess right, not in whether the right dish is near the top.
- **LoRA was not faster here.** Per epoch all three take about 32-34 s on this small model and dataset. The benefit of LoRA is the small number of trained parameters (a small adapter to store per task), not training speed.
- **Single seed.** Each model was trained once, so differences of a few tenths of a point should not be read as real.

### Error analysis

The 22 remaining LoRA errors and the baseline's errors are very different:

- **The baseline's main weakness was paneer** (F1 0.81, the lowest of any dish for any model). Its top confusions all involve paneer: kofta predicted as paneer (7), pav bhaji as paneer (4), paneer as kofta (3). These are all curries, which is plausible for a frozen general-purpose backbone. After fine-tuning, paneer F1 rises to 0.97-0.98 and those confusions largely disappear.
- **What fine-tuning does not fix:** dabeli vs vada pav (3 and 2 errors for LoRA, 3 for full fine-tune) and kofta vs pakora (3 for both). Dabeli and vada pav are both bun-based potato snacks, and kofta and pakora are both fried balls, so these are understandable lookalikes. I have not inspected the individual images, so that is a hypothesis, not a finding. Dabeli is the weakest dish after fine-tuning (F1 0.94-0.95).
- **Selective answering:** answering only when confidence is at least 0.7, LoRA answers 93.1% of images and is right 99.6% of the time. At 0.9, it answers 55.8% at 99.6%.
- **Calibration:** ECE is about 0.10 for the fine-tuned models. Only 56% of LoRA's predictions reach 0.9 confidence although it is 97.7% accurate overall, and the rest are still about 95% accurate, which suggests the model is underconfident, probably due to label smoothing (0.1). I have not confirmed this with a reliability diagram.

Also reported by `evaluate.py`: per-class precision/recall/F1, confusion matrix, and the 20 most confident wrong predictions.

**Own-photo check:** _TBD: accuracy on N photos I took myself, which shows how far dataset accuracy carries over to real use._

## Limitations

- 15 dishes only. Anything else gets a confident wrong answer unless the confidence threshold catches it.
- The dataset's test images come from the same source as the training images (possibly including near-duplicates), so test accuracy is likely higher than accuracy on random phone photos. The own-photo check exists to measure that gap.
- Classes are imbalanced (123 to 480 training images per dish), so macro-F1 and per-class scores are reported, not just accuracy.
- One training seed per model, and one test split of 961 images: small differences between models are within noise, hence the bootstrap intervals.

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
results/      summary.json: recorded evaluation numbers quoted above
```

## License

MIT. The dataset has its own licence (CC0).
