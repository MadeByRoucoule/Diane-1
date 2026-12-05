from pathlib import Path

from dataset import DigitsDataset
from network import NeuralNetwork
from tui import DianeTUI


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    network = NeuralNetwork([64, 16, 10], learning_rate=0.5, seed=42)
    DianeTUI(network, DigitsDataset(), root).run()


if __name__ == '__main__':
    main()
