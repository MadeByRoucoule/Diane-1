# Diane 1.3.3

<img src="assets/Diane-1_dark.png" alt="Diane" width="80">

A terminal laboratory for handwritten digit recognition with a NumPy neural network.

## Windows

Install dependencies once from the project directory:

```powershell
python -m pip install -r requirements.txt
```

Double-click `Diane.pyw` to launch a new Windows PowerShell window directly, without opening CMD. Python must be installed with the `.pyw` file association enabled. The launcher uses the associated Python installation and keeps PowerShell open after Diane exits.

Alternatively, from an existing terminal:

```powershell
python main.py
```

## Layout

The workspace adapts to the terminal width. At 80 columns and 24 rows or larger, standard screens fit without scrolling. Training displays compact learning curves and a live sample; inference places the sample and digit alongside all ten probabilities. Network and evaluation also use side-by-side panels. Saved models use pagination. Very small terminals retain Page Up / Page Down as a fallback.

## Controls

- Up/Down: select an item
- Left/Right or Tab: switch between navigation and workspace
- Enter: activate a button or confirm a value
- Mouse: click a button or menu item
- Escape: cancel editing or return to navigation
- Ctrl+C: cancel training or exit

Existing format-2 model files can be placed in `weights/`. The directory is created automatically. The Digits dataset is provided by scikit-learn.

## Tests

```powershell
python -m unittest discover -s tests -v
```
