import numpy as np
class NeuralNetwork:
    def __init__(self, layer_size0, layer_size1):
        self.w1 = np.random.randn(784, layer_size0) * 0.01
        self.b1 = np.zeros(layer_size0)
        self.w2 = np.random.randn(layer_size0, layer_size1) * 0.01
        self.b2 = np.zeros(layer_size1)

    def feedForward(self, X):
        Z1 = np.dot(X, self.w1) + self.b1
        A1 = self.ReLu(Z1)
        Z2 = np.dot(A1, self.w2) + self.b2
        A2 = self.softmax(Z2)
        return A1,A2,Z1

    def ReLu(self, Z):
        return np.maximum(0,Z)

    def softmax(self, Z):
        eZ = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return eZ / np.sum(eZ, axis=1, keepdims=True)

    def compute_cost(self, A2, Y):
        loss = -np.sum(Y * np.log(A2 + 1e-8)) / len(Y)
        return loss

    def backprop(self, X, Y, A1, A2, Z1):
        dZ2 = A2 - Y
        dW2 = np.dot(A1.T, dZ2)/ len(X)
        dB2 = np.sum(dZ2, axis=0)/ len(X)

        dZ1 = np.dot(dZ2, self.w2.T)*self.dRelu(Z1)
        dW1 = np.dot(X.T, dZ1)/ len(X)
        dB1 = np.sum(dZ1, axis=0)/ len(X)

        return dW1, dB1, dW2, dB2

    def dRelu(self, z):
        return (z > 0).astype(float)

    def update_parameters(self, learning_rate,dW1,dB1,dW2,dB2):
        self.w1 = self.w1 - learning_rate*dW1
        self.b1 = self.b1 - learning_rate*dB1
        self.w2 = self.w2 - learning_rate*dW2
        self.b2 = self.b2 - learning_rate*dB2

    def train(self, X, Y, X_test, Y_test, epochs, learning_rate, batch_size, noise=0.1):
        for epoch in range(epochs):
            indices = np.random.permutation(len(X))
            X_shuffled = X[indices]
            Y_shuffled = Y[indices]
            epoch_loss = 0
            batch_count = 0
            for j in range(0, len(X), batch_size):
                X_batch = X_shuffled[j:j + batch_size]
                Y_batch = Y_shuffled[j:j + batch_size]
                X_batch_noisy = X_batch + np.random.normal(0, noise, X_batch.shape)
                X_batch_noisy = np.clip(X_batch_noisy, 0, 1)
                A1, A2, Z1 = self.feedForward(X_batch_noisy)
                loss = self.compute_cost(A2, Y_batch)

                epoch_loss += loss
                batch_count += 1
                dW1, dB1, dW2, dB2 = self.backprop(X_batch_noisy, Y_batch, A1, A2, Z1)
                self.update_parameters(learning_rate, dW1, dB1, dW2, dB2)
            avg_loss = epoch_loss / batch_count
            A1_test, A2_test, Z1_test = self.feedForward(X_test)
            test_loss = self.compute_cost(A2_test, Y_test)
            print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {avg_loss:.4f} | Test Loss: {test_loss:.4f}")

    def evaluate(self, X, Y_onehot, dataset_name="Dataset"):
        _, A2, _ = self.feedForward(X)
        y_pred = np.argmax(A2, axis=1)
        y_true = np.argmax(Y_onehot, axis=1)

        correct = np.sum(y_pred == y_true)
        n = len(y_true)
        print(f"\n--- {dataset_name} ---")
        print(f"Accuracy: {correct}/{n} ({correct/n*100:.2f}%)")

        for c in range(10):
            mask = y_true == c
            c_correct = np.sum(y_pred[mask] == c)
            c_total = np.sum(mask)
            print(f"  {c}: {c_correct}/{c_total} ({c_correct/c_total*100:.1f}%)")