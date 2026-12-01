# CassavaClassification

CS5131 Final Project Repository

## Model comparison: `compare_models.py`

`compare_models.py` compares a handcrafted-feature Random Forest with a ResNet-50 on the Cassava leaf-disease dataset. The Random Forest runs on the CPU. ResNet-50 uses a GPU when PyTorch detects one (including an AMD GPU through the ROCm build); otherwise it runs on the CPU.

The dataset directory must contain `train.csv` and `train_images/`. A `label_num_to_disease_map.json` file is optional. The default split file is `splits/splits.csv` in the project directory.

Run from the project root:

```powershell
python compare_models.py --dataset-dir "C:\path\to\cassava-leaf-disease-classification"
```

From WSL, use the mounted Windows path and the Python environment configured for WSL:

```bash
python -u compare_models.py --dataset-dir "/mnt/c/path/to/cassava-leaf-disease-classification"
```

In WSL, pass `--dataset-dir` explicitly because the script's automatic dataset search uses the Linux home directory. Use `python compare_models.py --help` to display the available options. The script writes predictions, the best ResNet checkpoint, and comparison metrics to `comparison_results/` by default.

### Command-line arguments

All arguments are optional. Defaults are shown below.

| Argument | Default | Description |
|---|---:|---|
| `--dataset-dir PATH` | Auto-detect | Dataset directory containing `train.csv` and `train_images/`. |
| `--split MODE` | `grouped` | Split strategy: `grouped` keeps precomputed groups together; `random` creates a stratified random split and requires the split CSV; `stratified` creates a stratified split without grouping. |
| `--val-fold N` | `0` | Validation fold used by the grouped or random split. |
| `--rf-image-size N` | `128` | Resize dimension for Random Forest feature extraction. |
| `--image-size N` | `384` | Resize dimension for ResNet-50 inputs. |
| `--batch-size N` | `32` | Number of images per ResNet training batch. |
| `--epochs N` | `20` | Maximum ResNet training epochs. |
| `--patience N` | `5` | Stop after this many consecutive epochs without improved validation macro-F1. |
| `--learning-rate RATE` | `0.001` | Classifier-head learning rate. |
| `--weight-decay RATE` | `0.0001` | AdamW weight-decay value. |
| `--dropout RATE` | `0.3` | Dropout probability in the ResNet classifier head. |
| `--label-smoothing RATE` | `0.1` | Label-smoothing value for the loss. |
| `--loss NAME` | `ce` | Loss function: `ce` (cross-entropy) or `focal`. |
| `--focal-gamma VALUE` | `2.0` | Focal-loss gamma; used only when `--loss focal` is selected. |
| `--resnet-imbalance MODE` | `sampler` | ResNet training imbalance strategy: `none`, `sampler`, `weights`, or `oversample`. Validation and test data are not resampled. |
| `--weight-power VALUE` | `0.5` | Strength of class-frequency weighting for `sampler` or `weights`. |
| `--oversample-target TARGET` | `median` | Oversampling target per class: `median`, `max`, or an integer count. Used only with `--resnet-imbalance oversample`. |
| `--num-workers N` | `8` | Data-loader worker processes. |
| `--output-dir PATH` | `comparison_results/` | Directory for predictions, checkpoint, and metrics. |

The backbone learning-rate multiplier (`0.1`), learning-rate warmup (`1` epoch), initial backbone freeze (`1` epoch), and automatic mixed precision on a detected GPU are fixed by the script; they are not command-line options.
