# Member 01: Baseline CNN (FER2013)

Two-block CNN in PyTorch that classifies 48x48 grayscale faces into 7 expressions.

## Dataset location
The dataset is not stored in this repository. Upload the dataset ZIP (containing `train.zip` and `test.zip`) to Google Drive as `MyDrive/W2_Dataset.zip`, or change `ZIP_PATH` in the notebook. For a local run, set `FER_DIR` to a folder containing `train/` and `test/`.

## Packages
Python 3.12, `torch`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `pillow` (all preinstalled in Colab).

## How to run
1. Open `Baseline_CNN.ipynb` in Colab and select a GPU runtime if available.
2. Run all cells in order and allow Drive access.
3. Download `results/`, `splits/`, the two JSON files and `baseline_model.pth`. Do not commit the `.pth` file; share it through the team's private Drive.

## Results (selected epoch 4, lowest validation loss)
| Split | Accuracy | Precision (macro) | Recall (macro) |
|---|---|---|---|
| Validation | 0.525 | 0.526 | 0.460 |
| Test | 0.526 | 0.543 | 0.467 |

## Handover to Member 02
Use `splits/train.txt` and `splits/val.txt` (seed 42), the class order in `class_mapping.json` and the normalisation values in `model_config.json`.

To load the checkpoint, define `BaselineCNN` as in the notebook, then:

```python
ck = torch.load("baseline_model.pth", map_location="cpu")
model = BaselineCNN()
model.load_state_dict(ck["model_state"])
model.eval()
```

## AI use
An AI assistant (Claude, Anthropic) wrote the initial notebook, README and discussion draft and ran the first training. Edit this statement to describe what you then checked and changed.
