from pathlib import Path

import customtkinter as ctk

from interface import Interface
from network import NeuralNetwork


class Diane:
    def __init__(self):
        ctk.set_appearance_mode('dark')
        self.network = NeuralNetwork([64, 16, 10], learning_rate=0.25)
        self.interface = Interface(self.network, Path(__file__).resolve().parent)

    def run(self):
        self.interface.mainloop()


if __name__ == '__main__':
    Diane().run()
