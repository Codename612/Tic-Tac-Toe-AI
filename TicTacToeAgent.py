import random
import math
from engine import *

class Perceptron:
    def __init__(self, n, c):
        self.weights = []
        self.learning_constant = c
        self.bias = random.uniform(-1, 1)
        for i in range(n):
            self.weights.append(random.uniform(-1, 1))

    def activate(self, z):
        return 1/(1+math.exp(-z))

    def loss(self, inputs, desired):
        p = self.feed_forward(inputs)
        eps = 1e-12
        p = min(max(p, eps), 1-eps)
        return -(desired*math.log(p)+(1-desired)*math.log(1-p))

    def feed_forward(self, inputs):
        z = self.bias
        for i in range(len(self.weights)):
            z += inputs[i] * self.weights[i]
        return self.activate(z)

    def train(self, inputs, desired):
        guess = self.feed_forward(inputs)
        error = desired-guess

        for i in range(len(self.weights)):
            self.weights[i] = self.weights[i]+error*inputs[i]*self.learning_constant
        self.bias += error * self.learning_constant

def sigmoid(z):
    return 1 / (1 + math.exp(-z))


class Network:
    def __init__(self, n_in=2, n_hid=2, lr=1.0):
        self.n_in, self.n_hid, self.lr = n_in, n_hid, lr
        self.w = [[random.uniform(-1, 1) for _ in range(n_in)] for _ in range(n_hid)]
        self.b = [random.uniform(-1, 1) for _ in range(n_hid)]
        self.v = [random.uniform(-1, 1) for _ in range(n_hid)]
        self.c = [random.uniform(-1, 1)]

    def forward(self, x):
        """Returns (hidden outputs, final output). Hidden outputs are kept for backprop."""
        h = []
        for j in range(self.n_hid):
            z = self.b[j]
            for i in range(self.n_in):
                z += self.w[j][i] * x[i]
            h.append(sigmoid(z))
        z_out = self.c[0]
        for j in range(self.n_hid):
            z_out += self.v[j] * h[j]
        return h, sigmoid(z_out)

    def predict(self, x):
        return self.forward(x)[1]

    def loss(self, x, d):
        y = min(max(self.predict(x), 1e-12), 1 - 1e-12)
        return -(d * math.log(y) + (1 - d) * math.log(1 - y))

    def gradients(self, x, d):
        h, y = self.forward(x)

        delta_out = y - d
        delta_h = [delta_out * self.v[j] * h[j] * (1 - h[j]) for j in range(self.n_hid)]

        gv = [delta_out * h[j] for j in range(self.n_hid)]
        gc = delta_out
        gw = [[delta_h[j] * x[i] for i in range(self.n_in)] for j in range(self.n_hid)]
        gb = delta_h
        return gw, gb, gv, gc

    def train_step(self, x, d):
        gw, gb, gv, gc = self.gradients(x, d)
        for j in range(self.n_hid):
            for i in range(self.n_in):
                self.w[j][i] -= self.lr * gw[j][i]
            self.b[j] -= self.lr * gb[j]
            self.v[j] -= self.lr * gv[j]
        self.c[0] -= self.lr * gc


def check_gradients(net, x, d):
    """Compare backprop gradients to numerical ones. Should print a tiny number."""
    gw, gb, gv, gc = net.gradients(x, d)
    eps = 1e-5

    def numeric(container, idx):
        old = container[idx]
        container[idx] = old + eps
        up = net.loss(x, d)
        container[idx] = old - eps
        down = net.loss(x, d)
        container[idx] = old
        return (up - down) / (2 * eps)

    worst = abs(numeric(net.c, 0) - gc)
    for j in range(net.n_hid):
        worst = max(worst, abs(numeric(net.b, j) - gb[j]))
        worst = max(worst, abs(numeric(net.v, j) - gv[j]))
        for i in range(net.n_in):
            worst = max(worst, abs(numeric(net.w[j], i) - gw[j][i]))
    return worst


def set_known_solution(net):
    """Hand-set weights: h0 = OR, h1 = NAND, output = AND of the two."""
    net.w = [[20, 20], [-20, -20]]
    net.b = [-10, 30]
    net.v = [20, 20]
    net.c = [-30]


XOR = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]


def avg_loss(net):
    return sum(net.loss(x, d) for x, d in XOR) / len(XOR)


def solved(net):
    return all((net.predict(x) > 0.5) == bool(d) for x, d in XOR)

training_data = [
    ([0, 0], 0),
    ([0, 1], 0),
    ([1, 0], 0),
    ([1, 1], 1)
]

if __name__ == "__main__":
    # forward pass sanity check with hand-set weights (no training)
    net = Network()
    set_known_solution(net)
    print("Hand-set solution:")
    for x, d in XOR:
        print(f"  {x} -> {net.predict(x):.4f} (want {d})")

    # gradient check on a random network
    random.seed(1)
    net = Network()
    worst = max(check_gradients(net, x, d) for x, d in XOR)
    print(f"\nGradient check, worst difference: {worst:.2e}  (should be ~1e-9 or smaller)")

    # train
    random.seed(3)
    net = Network(n_hid=3, lr=1.0)   # try n_hid=2: about half of seeds get stuck
    print("\nTraining:")
    for epoch in range(1, 10001):
        random.shuffle(XOR)
        for x, d in XOR:
            net.train_step(x, d)
        if epoch == 1 or epoch % 1000 == 0:
            print(f"  epoch {epoch:5d}  loss {avg_loss(net):.4f}")
    for x, d in XOR:
        print(f"  {x} -> {net.predict(x):.3f} (want {d})")