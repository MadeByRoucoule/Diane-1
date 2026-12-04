from pathlib import Path

from dataset import DigitsDataset
from network import NeuralNetwork
from tui import DianeTUI


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    DianeTUI(NeuralNetwork([64, 16, 10], learning_rate=0.5, seed=42), DigitsDataset(), root).run()
