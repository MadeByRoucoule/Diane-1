# Diane 1.6.0

<img src="assets/Diane-1_dark.png" alt="Diane" width="80">

A terminal image-classification laboratory with a NumPy neural network, dataset explorer and live drawing canvas.

## Run

Python 3.11 or newer is required. Install dependencies once from the project directory:

```powershell
python -m pip install -r requirements.txt
```

Launch in PowerShell:

```powershell
.\Lancer-Diane.ps1
```

If script execution is disabled, use this command for this launch only:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Lancer-Diane.ps1
```

The launcher uses `.venv\Scripts\python.exe` when available, otherwise Python from PATH. It works from any directory and prevents Python bytecode caches from cluttering the project.

You can also run the app directly:

```powershell
python -B src/main.py
```

## Project files

| Path | Purpose |
| --- | --- |
| `src/main.py` | Application entry point |
| `src/application.py` | Connects training, inference, evaluation and saved models |
| `src/architecture.py` | Validated architecture and optimizer configuration |
| `src/checks.py` | NumPy mathematics, storage and interactive editor regression checks |
| `src/network.py` | Neural network, evaluation and JSON model storage |
| `src/training.py` | Mini-batches, cancellation and early stopping |
| `src/dataset.py` | Digits, MNIST, Fashion-MNIST, image imports and dataset splits |
| `src/drawing.py` | Pixel canvas, strokes, erasing, undo and centering |
| `src/definitions.py` | Shared types and application version |
| `src/tui.py` | Terminal interface, pages and charts |
| `models/` | Saved JSON models, including architecture and optimizer state |
| `assets/` | Application logos (PNG and ICO) |
| `Lancer-Diane.ps1` | PowerShell launcher |

Digits is included with scikit-learn. MNIST and Fashion-MNIST are downloaded on demand into the ignored `.datasets/` cache, with checksum validation and temporary-file cleanup. Existing cache files are reused. Models are loaded and saved in `models/` at the project root, regardless of the current working directory. Existing format-2 (v1.4) models remain loadable. New models use format 3, which saves layer sizes, activations, initializations, optimizer settings, weights, optimizer moments, random generator state and the dataset descriptor (image shape, class names and preprocessing). Loading a compatible model rebuilds its hidden architecture automatically. Activate the matching dataset first if image dimensions or class names differ. A rejected file leaves the active network unchanged.

## Interactive architecture editor

Open **Architecture** in the terminal workspace. Edits remain in a draft until applied.

1. Select a layer with **Previous layer** / **Next layer**.
2. Edit **Neurons**, cycle **Act** and **Init**, or insert, remove and reorder hidden layers.
3. Choose an optimizer and edit its learning rate and relevant hyperparameters. Cycling optimizers also selects a starting learning rate: SGD 0.1, Momentum 0.01, RMSProp/Adam 0.001. You can change it immediately.
4. Choose a reproducible seed or random initialization.
5. Select **Apply / reset weights**, then **Confirm rebuild**. This creates new weights and clears training curves and evaluation results. Saved models are retained. **Discard draft** restores the active configuration.

| Setting | Options |
| --- | --- |
| Hidden layers | 0–8 layers, 1–1,024 neurons each, up to 2,000,000 parameters |
| Hidden activation (per layer) | Sigmoid, Tanh, ReLU, Leaky ReLU (slope 0.01), Linear |
| Initialization (per dense layer) | Auto, Xavier uniform/normal, He uniform/normal, Normal (standard deviation 0.01) |
| Optimizer | SGD, Momentum, RMSProp, Adam |
| Optimizer settings | Learning rate; momentum for Momentum; decay and epsilon for RMSProp; beta1, beta2 and epsilon for Adam |
| Seed | Random or a fixed integer from 0 to 4,294,967,295 |

The input and output are derived automatically from the active dataset: 64 inputs for Digits, 784 for MNIST/Fashion-MNIST, and height × width inputs for custom images. The output has one Softmax class per dataset label, trained with cross-entropy. Hidden layers are preserved on dataset changes; if necessary, their widths are reduced to respect the parameter budget. A network without hidden layers is supported. Auto initialization chooses He normal for ReLU/Leaky ReLU and Xavier uniform for other activations. Biases start at zero.

Forward passes, backpropagation, activations, initialization and all four optimizers are implemented with NumPy. Scikit-learn supplies Digits and stratified dataset splitting only. Pillow decodes/resizes images and renders previews; it is not used as a neural-network framework.

Editing is locked during training. Early stopping restores the best weights together with the corresponding optimizer state and random generator state.

## Dynamic visualizations

The overview counts layers and parameters from the active model. The Network page shows every layer together, including all added hidden layers, with a sample of neurons and the strongest visible weighted signals. Blue/orange indicate positive/negative signals. These signals are activation × weight; they are not causal explanations of the final prediction.

The diagram adapts to the terminal width and height by reducing node detail rather than hiding layers. Wide layer spacing shows neuron IDs, activation functions and values; compact spacing shows neuron brightness from activation magnitude and layer sizes. The full architecture remains readable above the diagram. The output's predicted class stays among the displayed neurons. The dataset image, expected class, prediction, confidence and output probabilities appear to the right, with next/random sample controls. Larger images use two vertical pixels per terminal character and resize for display only; inference still receives every input pixel. For datasets with many classes, the most likely classes are shown. Applying or loading an architecture updates the diagram and clears stale metrics.

## Dataset explorer

Open **Datasets**, select a source on the left, then **Activate + reset**. Successful activation creates a network with the correct input/output sizes and clears old training metrics. Failed or cancelled imports leave the active dataset and model unchanged. Loading runs in the background; Ctrl+C or **Cancel loading** cancels it. Dataset changes are locked during training.

| Dataset | Images | Inputs | Classes | Availability |
| --- | --- | --- | --- | --- |
| Digits | 1,797 | 8 × 8 = 64 | 10 digits | Bundled with scikit-learn |
| MNIST | 70,000 | 28 × 28 = 784 | 10 digits | Download or local IDX files |
| Fashion-MNIST | 70,000 | 28 × 28 = 784 | 10 clothing classes | Download or local IDX files |
| Custom folders | Up to 70,000 | User-selected grayscale dimensions, 1–64 per axis | 2–100 named folders | Local images |

MNIST/Fashion-MNIST preserve the official 10,000-image test set. Of the 60,000 original training images, 6,000 form a stratified validation set and 54,000 are used for training. The explorer shows image previews, labels, dimensions and split sizes. Use **Split**, **Class**, previous/next and random sample controls to browse samples.

For offline loading, select MNIST or Fashion-MNIST, enter a **Folder**, then choose **Load local IDX files**. The folder must contain `train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`; `.gz` versions are supported too. Official downloads check all four published MD5 values. Local IDX imports validate headers, dimensions, byte counts and label/image counts.

For custom training data, put images directly inside named class subfolders, for example `my-images/cats/*.png` and `my-images/dogs/*.png`. Each class needs at least three images so that train, validation and test all include it. Choose **Custom folders**, enter the parent folder, set **Width**, **Height** and **Invert**, then activate. Classes are sorted by folder name. PNG, JPEG, BMP, WebP and TIFF are supported. Images become grayscale, keep their aspect ratio, are padded to the chosen dimensions and normalized to [0, 1]. Auto inversion detects a light border and converts it to a dark background. Use `off` or `on` for explicit control. Corrupt image files are reported without partially activating a dataset.

Splits use index-backed sample views and float32 image storage; evaluation runs in batches to avoid creating full-dataset float64 activation arrays.

Dataset sources: [MNIST archive mirror](https://ossci-datasets.s3.amazonaws.com/mnist/), [Torchvision MNIST resource checksums](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py), [official Fashion-MNIST files and class names](https://github.com/zalandoresearch/fashion-mnist). Neither PyTorch nor TensorFlow is required.

## Live drawing and individual images

Open **Drawing**. The board uses the active dataset's pixel dimensions and scales to the terminal. Predictions update after each stroke, erasure, clear, undo or imported image. The canvas starts blank; train or load a compatible model for meaningful predictions.

- Mouse: click or drag to draw. Right-click erases where supported; the **Eraser** button works in all terminals.
- Keyboard: arrow keys move the cursor; Space or Enter paints. `D` toggles drawing while moving, `E` toggles erasing, `U` undoes, and `C` clears.
- Tab cycles between menu, canvas and tool actions.
- **Brush** changes brush size; **Center image** fits the foreground into a centered box (useful for drawn digits).
- **Import image** accepts a local file path; use Ctrl+A to replace it and Enter to load. It uses the active dataset's dimensions and inversion policy.
- **Inspect network** opens the drawn/imported image in Network, retaining all layers and the image preview. No expected label is invented for a drawing.

Undo retains up to 32 changes. Live drawing is paused during training and refreshes against new weights afterwards. Fashion-MNIST predicts clothing categories, including when a drawing is used as input.

## Model browser

The Models page has a details panel on the left and a paginated file list on the right. Selecting a file previews its information without changing the active network. **Load selected** loads it explicitly.

The details panel shows filename, file size, save date, architecture, parameter count, optimizer, learning rate, completed epochs, best epoch of the last run and validation accuracy when available. Model information is cached and refreshed when the file changes. Old files without an embedded save date use their last modification time.

**Rename selected** edits the filename. Use Ctrl+A to clear, Enter to save or Escape to cancel. Spaces are supported and `.json` is added automatically. Invalid names and collisions are rejected. Renaming preserves model contents and updates the active filename when applicable.

New saves include cumulative completed epoch counts and training metadata. Early stopping records both the epochs executed and the best validation epoch of the last run. Older files without epoch metadata display **unknown**. Training such a model records the epochs completed since import separately; it does not invent a historical total. Rebuilding or resetting weights starts the count at zero.

## Features

Training, inference, a network diagram based on real weights, evaluation with a confusion matrix, model storage and settings. Training supports mini-batches, cancellation, validation curves, early stopping and autosave. The best validation weights are restored before saving. Set patience to 0 to disable early stopping.

The interface adapts to terminal size. At 80 columns and 24 rows or larger, standard screens fit without scrolling. Smaller terminals support Page Up and Page Down. Saved models use pagination.

## Controls

- Up/Down selects an item.
- Left/Right or Tab switches panes.
- Enter confirms or activates.
- The mouse selects menu items and buttons.
- Escape cancels editing or returns to navigation.
- Ctrl+C cancels training or exits.

## Validation

Run the regression suite without generating bytecode caches:

```powershell
python -B src/checks.py
```

The checks cover numerical gradients for every activation, optimizer updates against a scalar reference, initialization statistics, learning, cancellation, early stopping, checkpoint resumption, corrupted files, v1.4 compatibility, keyboard interaction, editor validation, all-layer diagrams with digit pixels, model preview, metadata persistence, renaming, pagination, IDX files, mocked downloads/checksums/cache/cancellation, custom image imports, automatic architecture adaptation, mouse drawing, keyboard drawing and live predictions. Network access is not needed to run the regression suite. GitHub Actions runs them on Windows and Linux with Python 3.11–3.13.
