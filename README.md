# MEG-Based Speech Detection

Binary speech-versus-silence classification from magnetoencephalography (MEG) signals using a hybrid CNN–Transformer model. Developed as part of the **NeurIPS 2025 PNPL Competition**, Stage 1, using the [LibriBrain dataset](https://libribrain.com/editions/2025/).

## Model Architecture

The model combines three 1D convolutional layers for local temporal feature extraction with a two-layer Pre-LN Transformer encoder to model longer-range temporal dependencies. It uses sinusoidal positional encoding, adaptive average pooling and a linear classifier that returns a single logit.

![CNN–Transformer architecture for MEG-based speech detection](architecture.png)

The diagram shows tensor dimensions throughout the network, including the residual connections and feed-forward network inside each Transformer encoder layer. `B` denotes batch size.

## Dataset and Training

- **Input:** 0.8-second MEG windows with 200 time samples and 23 selected sensors.
- **Target:** speech (1) or silence (0), using the label at the centre of each window.
- **Preprocessing:** standardisation using the LibriBrain dataset loader and a fixed 23-sensor mask.
- **Split:** shuffled samples from 91 runs, with a 60/20/20 train/validation/test split.

| Split | Samples |
| :--- | ---: |
| Training | 144,109 |
| Validation | 48,036 |
| Test | 48,038 |
| **Total** | **240,183** |

| Training parameter | Value |
| :--- | :--- |
| Model dimension | 128 |
| Transformer layers | 2 |
| Attention heads | 8 |
| FFN hidden dimension | 2,048 |
| Dropout | 0.5 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Batch size | 32 |
| Loss | Binary cross-entropy with logits |
| Epochs | 15 |
| Random seed | 42 |

## Results

Evaluation of the final-epoch model on the internal test split (48,038 MEG windows), using a sigmoid probability threshold of 0.5.

| Metric | Score |
| :--- | ---: |
| **Accuracy** | **82.76%** |
| **Macro F1** | **0.7089** |
| Speech F1 | 0.8948 |
| Silence F1 | 0.5230 |

### Class-wise performance

| Class | Precision | Recall | F1-score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Silence (0) | 0.6537 | 0.4358 | 0.5230 | 10,417 |
| Speech (1) | 0.8570 | 0.9361 | 0.8948 | 37,621 |

The macro F1 score is calculated as the mean of the two class-wise F1 scores. The model detects speech substantially better than silence, especially in recall. The test set is class-imbalanced and was split at the sample level; these results are not scores from the official competition leaderboard or an independent run-wise test set.

## Running the Notebook

1. Install the Python dependencies:

   ```bash
   pip install pnpl torch numpy h5py matplotlib scikit-learn tqdm seaborn
   ```

2. Open [`71_macro.ipynb`](71_macro.ipynb) using Jupyter or Google Colab.
3. Set `base_path` to the LibriBrain data directory (the loader reads from `base_path/data/`).
4. Configure the checkpoint and metrics output paths for your environment (mount Google Drive first if using the original Colab paths), then run the data-loading, model, training, and evaluation cells.

**Reproducibility note:** Before rerunning, correct the training-curve path typo (`curves_pathpath`) and use a separate filename for the metrics text output. The original notebook’s train-time prediction threshold is applied to logits rather than sigmoid probabilities. Validation and test metrics use sigmoid probabilities. Despite the name of the loss wrapper, label smoothing is not applied in its implementation. The scores above are from the saved test output; the notebook has not been rerun for this README.
