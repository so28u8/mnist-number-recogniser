from neural_network import NeuralNetwork
from Data_loader import DataLoader
from gui import DigitRecognizerGUI


def main():
    loader = DataLoader()
    nn = NeuralNetwork(128, 10)
    nn.train(loader.X_train, loader.Y_train, loader.X_test, loader.Y_test, 10, 0.1, 64, 0.15)

    nn.evaluate(loader.X_train, loader.Y_train, "Train")
    nn.evaluate(loader.X_test, loader.Y_test, "Test")

    app = DigitRecognizerGUI(nn)
    app.run()



if __name__ == "__main__":
    main()


