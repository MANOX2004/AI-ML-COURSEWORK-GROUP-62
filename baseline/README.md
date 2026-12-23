# Member 01: Baseline CNN (FER2013, 7 emotion classes)

## Run in Google Colab
1. Open `Baseline_CNN.ipynb` in Colab and choose a T4 GPU runtime.
2. Upload the dataset ZIP (name starting with `W2`) to the Colab Files panel (`/content`). The dataset is not stored in this repository.
3. Run all cells.

## Model and training
Two convolution blocks (32 and 64 filters, 3x3, ReLU, max pooling), a 128-unit layer and 7 outputs (1,199,495 parameters). Adam, learning rate 0.001, batch size 64, 20 epochs, cross-entropy loss, seed 42. Stratified 80/20 train/validation split of the original training folder (`splits/`). The checkpoint is the epoch with the lowest validation loss (epoch 4).

## Results (Colab GPU run)
| Split | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Validation | 52.2% | 0.504 | 0.456 | 0.464 |
| Test | 52.7% | 0.529 | 0.470 | 0.483 |

Lowest test recall: fear (0.236) and disgust (0.252). Curves and the confusion matrix are in `results/`.

## Limitations
Class imbalance, no augmentation or regularisation, clear overfitting after epoch 4, and one seed only. 392 validation and 481 test images are identical to training images and were not removed.

## Model file
`baseline_model.pth` is not stored in GitHub. It is shared through the team's private Drive.

## AI use
An AI assistant (Claude) wrote the initial code, this README and the discussion draft, and ran a first training on CPU. The results above come from a re-run in Google Colab.
