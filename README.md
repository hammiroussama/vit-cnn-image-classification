# Vision Transformers vs. CNNs for Image Classification

I built this project to compare convolutional networks and Vision Transformers in two practical settings: training a model from scratch and fine-tuning a pretrained model. The goal was not simply to find the highest accuracy, but to understand what each approach gains from architecture, input resolution, and external pretraining.

On CIFAR-10, my scratch ResNet-18 reached **93.93%** test accuracy, compared with **82.08%** for the custom ViT. Fine-tuning a pretrained ViT-Small produced the strongest result at **98.70%**, although that model benefits from ImageNet pretraining and 224×224 inputs. I therefore report it as a transfer-learning result rather than an architecture-only comparison.

## What I built

- A shared PyTorch training pipeline for CNN and ViT experiments.
- A custom Vision Transformer implemented for 32×32 CIFAR-10 images.
- Scratch and transfer-learning configurations with saved preprocessing metadata.
- Stratified train/development splits with an untouched official test set.
- Strict checkpoint loading for evaluation and inference.
- Accuracy, macro-F1, confusion-matrix, and per-example prediction outputs.
- Automated tests for split isolation, preprocessing, metrics, checkpoints, training, and the Flask application.
- A local web demo for comparing predictions from trained models.

## Results

All three checkpoints were selected using the same stratified 45,000/5,000 training/development split with seed 42, then evaluated once on the official 10,000-image CIFAR-10 test set.

| Model | Training approach | Input size | Test accuracy | Test macro F1 |
|---|---|---:|---:|---:|
| Modified ResNet-18 | From scratch | 32×32 | **93.93%** | **0.9393** |
| Custom ViT | From scratch | 32×32 | **82.08%** | **0.8196** |
| ViT-Small | ImageNet-pretrained, fine-tuned | 224×224 | **98.70%** | **0.9870** |

The scratch comparison is the cleanest architectural result: under the tested settings, ResNet-18 outperformed the custom ViT by **11.85 percentage points**. This is consistent with the CNN's stronger inductive bias for a relatively small, low-resolution dataset.

The pretrained ViT-Small achieved the highest accuracy, but it is not a fair scratch architecture comparison. It uses external ImageNet pretraining, a larger input resolution, and a different model scale. Its result demonstrates the practical value of transfer learning.

These are single-seed results. They do not measure run-to-run training uncertainty or establish the best possible performance of either architecture. Full metrics and run provenance are recorded in [the CIFAR-10 results report](docs/CIFAR10_RESULTS.md).

### Evaluation visuals

The learning curves show the optimization behavior of the strongest model. The confusion matrix and failure examples come from its saved evaluation artifacts and provide a more detailed view than aggregate accuracy alone.

![ViT-Small training and validation learning curves](docs/images/vit_small_learning_curves.png)

<p align="center"><em>Learning curves for the fine-tuned ViT-Small.</em></p>

![ViT-Small CIFAR-10 confusion matrix](docs/images/vit_small_confusion_matrix.png)

<p align="center"><em>Confusion matrix for the fine-tuned ViT-Small on CIFAR-10.</em></p>

![Representative ViT-Small classification errors](docs/images/vit_small_failure_examples.png)

<p align="center"><em>Representative errors retained for qualitative failure analysis.</em></p>


## Questions I explored

1. How does a custom ViT compare with ResNet-18 when both are trained from scratch on CIFAR-10?
2. How much does a pretrained ViT gain from transfer learning and higher-resolution inputs?
3. Which class pairs remain difficult for each model?
4. Can the saved checkpoint reproduce the exact preprocessing used during evaluation and prediction?

## Experiment design

| Track | Models | CIFAR-10 input | Imagenette input |
|---|---|---:|---:|
| Scratch | Modified ResNet-18, custom ViT | 32×32 | 224×224 |
| Transfer | ResNet-18, ViT-Small, optional ViT-Base | 224×224 | 224×224 |

The training set is split into 45,000 training and 5,000 development images using stratified sampling and a fixed seed. Model selection uses development accuracy. `evaluate.py` is the only path that loads the official CIFAR-10 test set.

Each run saves its configuration, split indices, preprocessing definition, environment, training history, learning curves, and best/latest checkpoints. Checkpoints also store the ordered class labels and architecture metadata required for strict evaluation and inference.

The Imagenette pipeline and configurations are included, but the reported portfolio results currently cover CIFAR-10 only.

## What I learned

- **Data scale matters for Transformers.** My custom ViT did not match ResNet-18 when both were trained from scratch on CIFAR-10.
- **Transfer learning changes the comparison.** The pretrained ViT-Small was clearly strongest, but its gain cannot be attributed to architecture alone.
- **Evaluation protocol matters as much as model code.** Separating development selection from the official test set made the final numbers easier to defend.
- **Inference must reuse training metadata.** Strict checkpoint loading prevented silent architecture and normalization mismatches that could otherwise produce plausible but invalid predictions.
- **Softmax scores are not calibrated confidence.** The demo presents model scores as prediction scores and does not treat them as guaranteed probabilities.

## Installation

The recorded experiments used Python 3.11, PyTorch 2.5.1, and torchvision 0.20.1. Create a fresh environment:

```bash
git clone https://github.com/hammiroussama/vit-cnn-image-classification.git
cd vit-cnn-image-classification

python -m venv .venv
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the PyTorch build compatible with your system. For the recorded CUDA 12.1 environment:

```bash
python -m pip install --upgrade pip
python -m pip install \
  torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

For CPU-only checks, use PyTorch's CPU wheel index instead. Datasets, checkpoints, credentials, and local environments are excluded from Git.

## Data

### CIFAR-10

Pass `--download` during training or point `--data-root` to a directory containing `cifar-10-batches-py`.

### Imagenette

Download Imagenette from the [official fastai repository](https://github.com/fastai/imagenette) and provide the directory containing the canonical `train/` and `val/` class folders. The dataset is not redistributed here.

## Training

Run commands from the repository root. The configurations are documented experiment settings rather than claims of exhaustive hyperparameter optimization.

```bash
python train.py \
  --config configs/cifar10_cnn_scratch.json \
  --data-root /path/to/cifar-data \
  --output runs/cifar-resnet \
  --device cuda

python train.py \
  --config configs/cifar10_vit.json \
  --data-root /path/to/cifar-data \
  --output runs/cifar-vit \
  --device cuda
```

Existing run directories cannot be overwritten. Validation selects the best checkpoint, while test evaluation remains a separate command.

## Evaluation and prediction

```bash
python evaluate.py \
  --checkpoint runs/cifar-resnet/best.pt \
  --data-root /path/to/cifar-data \
  --output runs/cifar-resnet/test.json \
  --device cuda

python predict.py \
  --checkpoint runs/cifar-resnet/best.pt \
  --image /path/to/image.jpg
```

Evaluation records accuracy, macro F1, a confusion matrix, and per-example labels and predictions. Inference loads the stored architecture and preprocessing metadata strictly and never downloads replacement weights.

## Local demo

I built a Flask interface that loads the verified checkpoints, applies each model's recorded preprocessing, and displays the ranked CIFAR-10 class scores. Uploaded images are processed in memory.

```bash
python export_portfolio.py
MODEL_REGISTRY=demo_models.trained.json python app.py
```

Open `http://127.0.0.1:5000` and select a model before running a prediction.

![Flask demo showing a ViT-Small cat prediction](docs/images/flask_demo_vit_small_cat.png)

<p align="center"><em>The fine-tuned ViT-Small predicts the selected CIFAR-10 cat image with a 92.7% softmax score.</em></p>

As a small interface check, I passed the same airplane and cat examples through all three checkpoints:

| Model | Airplane example | Cat example |
|---|---:|---:|
| Modified ResNet-18, from scratch | Airplane — 66.8% | Cat — 82.0% |
| Custom ViT, from scratch | Airplane — 73.3% | Cat — 50.9% |
| ViT-Small, pretrained and fine-tuned | Airplane — 85.9% | Cat — 92.7% |

All three models classified both examples correctly. The fine-tuned ViT-Small produced the largest top-class score for each image, while the custom scratch ViT was much less decisive on the cat. These two selected examples demonstrate the interface and model behavior; they are not a substitute for the 10,000-image held-out test results reported above. The displayed values are softmax scores rather than calibrated probabilities.

## Validation checks

Run the automated tests:

```bash
python -m unittest discover -s tests -v
```

The tests cover split isolation, partial gradient accumulation, metrics, checkpoint strictness, inference preprocessing, a small end-to-end training run, and Flask success/error paths. See [validation notes](docs/VALIDATION.md) for the checks completed in the recorded environment.

## Repository structure

```text
configs/                 Scratch and transfer-learning experiment settings
models/                  Custom ViT and model factory
docs/                    Results, validation notes, and review history
tests/                   Pipeline and validation-analysis tests
static/, templates/      Local Flask demo
train.py                 Training entry point
evaluate.py              Held-out evaluation
predict.py               Single-image prediction
analyze_validation.py    Error and confusion analysis
export_portfolio.py      Verified artifact export
```

## Current scope and limitations

- The reported models were each trained once with seed 42; repeated-seed uncertainty has not been measured.
- CIFAR-10 is a small benchmark and does not represent real-world distribution shifts.
- The pretrained ViT result is not directly comparable with the scratch models because pretraining, input size, and model scale differ.
- Imagenette configurations are present, but final Imagenette results are not reported yet.
- The demo accepts arbitrary uploads, while benchmark performance applies only to the ten CIFAR-10 classes.
- The project does not currently provide training resume, ONNX export, calibrated probabilities, or production serving.

## Next steps

- Repeat the main CIFAR-10 experiments across multiple seeds.
- Complete the Imagenette scratch and transfer-learning comparison.
- Benchmark preprocessing and batch-one inference latency.
- Add ONNX export and verify prediction parity with PyTorch.

## Attribution

Project and original implementation by [Hammir Oussama](https://github.com/hammiroussama). The project uses [PyTorch](https://pytorch.org/), [torchvision](https://github.com/pytorch/vision), and [timm](https://github.com/huggingface/pytorch-image-models). Dataset sources are [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) and [Imagenette](https://github.com/fastai/imagenette).

