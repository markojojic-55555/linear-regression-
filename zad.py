import numpy as np 
import matplotlib.pyplot as plt

class LinearRegression:
    def __init__(self, learning_rate = 0.01, iterations = 1000):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None 
        self.cost_history = []

    def fit(self, X, y):
        m = len(X)
        self.weights = np.zeros(X.shape[1])
        self.bias = 0

        for i in range(self.iterations):
            y_pred = np.dot(X, self.weights)
            error = y_pred - y 

            dw = (2 / m) * np.dot(X.T, error)
            db = (2 / m) * np.sum(error)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            cost = (1 / m) * np.sum(error ** 2)
            self.cost_history.append(cost)

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
    
    def plot_cost(self):
        plt.plot(self.cost_history)
        plt.xlabel("Iteration")
        plt.ylabel("Cost (MSE)")
        plt.title("Gradient Descent - Cost Function")
        plt.grid(True)
        plt.show()



np.random.seed(42)
X = np.random.randn(100, 1)
y = 2 * X.squeeze() + 1 + np.random.randn(100) * 0.1

model = LinearRegression(learning_rate=0.01, iterations=1000)
model.fit(X, y)

# Predictions
predictions = model.predict(X)
print(f"Weights: {model.weights}")
print(f"Bias: {model.bias}")

# Plot results
model.plot_cost()