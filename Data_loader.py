from sklearn.datasets import fetch_openml
import numpy as np
import pandas as pd
class DataLoader:
    def __init__(self):
        mnist = fetch_openml('mnist_784', version=1)
        mnist.data = mnist.data.to_numpy()
        mnist.target = mnist.target.to_numpy()

        self.X_train = mnist.data[:60000]
        self.X_test = mnist.data[60000:]
        self.Y_train = mnist.target[:60000]
        self.Y_test = mnist.target[60000:]

        self.Y_train = self.Y_train.astype(int)
        self.Y_test = self.Y_test.astype(int)

        self.X_train = self.X_train / 255.0
        self.X_test = self.X_test / 255.0

        Y_trainmask = np.zeros((60000,10))
        Y_trainmask[np.arange(60000), self.Y_train] = 1
        Y_testmask = np.zeros((10000,10))
        Y_testmask[np.arange(10000), self.Y_test] = 1
        self.Y_train = Y_trainmask
        self.Y_test = Y_testmask