import math
import random
from engine import *
import json

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

def softmax(zs):
    m = max(zs)
    exps = [math.exp(z-m) for z in zs]
    total = sum(exps)
    return [e/total for e in exps]

"""
_in	9	Number of inputs: one per board square. For XOR it was 2.
n_hid	32	Number of hidden neurons. This is the network's capacity. More neurons can represent more complex functions but train slower, and too few can fail to learn (XOR with 2 got stuck about half the time).
n_out	9	Number of output neurons: one per square, each giving a score for "play here." XOR needed 1.
lr	0.1	Learning rate: how big a step to take down the gradient. Too small and learning is slow, and too large and the loss bounces or diverges.

Parameters (the learned numbers)
Variable	Shape	What it is
self.w	n_hid × n_in	Hidden-layer weights. w[j][i] is the weight from input i into hidden neuron j. Each row belongs to one hidden neuron.
self.b	n_hid	Hidden-layer biases. b[j] is added to hidden neuron j's weighted sum, shifting when it activates.
self.v	n_out × n_hid	Output-layer weights. v[k][j] is the weight from hidden neuron j into output k. Each row belongs to one output.
self.c	n_out	Output-layer biases. c[k] is added to output k's weighted sum.
"""

class Network:
    def __init__(self, n_in=9, n_hid=32, n_out=9, lr=0.1):
        self.n_in, self.n_hid, self.n_out, self.lr = n_in, n_hid, n_out, lr

        self.w = [[random.uniform(-1, 1) for _ in range(n_in)]  for _ in range(n_hid)]   # n_hid x n_in
        self.b = [0.0] * n_hid
        self.v = [[random.uniform(-1, 1) for _ in range(n_hid)] for _ in range(n_out)]   # n_out x n_hid
        self.c = [0.0] * n_out

    def forward(self, x):
        h = []
        for j in range(self.n_hid):
            z = self.b[j]
            for i in range(self.n_in):
                z += self.w[j][i] * x[i]
            h.append(sigmoid(z))

        logits = []
        for k in range(self.n_out):
            s = self.c[k]
            for j in range(self.n_hid):
                s += self.v[k][j] * h[j]
            logits.append(s)
        return h, softmax(logits)

    def predict(self, x):
        return self.forward(x)[1]

    def loss(self, x, target):
        _, probs = self.forward(x)
        total = 0.0
        for k in range(self.n_out):
            total += target[k] * math.log(probs[k] + 1e-12)
        return -total
    
    def gradients(self, x, target):
        h, probs = self.forward(x)

        delta_out = [probs[k] - target[k] for k in range(self.n_out)]
        delta_h = [
            sum(delta_out[k] * self.v[k][j] for k in range(self.n_out)) * h[j] * (1 - h[j])
            for j in range(self.n_hid)]

        gv = [[delta_out[k] * h[j] for j in range(self.n_hid)] for k in range(self.n_out)]
        gc = delta_out
        gw = [[delta_h[j] * x[i] for i in range(self.n_in)] for j in range(self.n_hid)]
        gb = delta_h
        return gw, gb, gv, gc

    def train_step(self, x, target):
        gw, gb, gv, gc = self.gradients(x, target)
        for j in range(self.n_hid):
            for i in range(self.n_in):
                self.w[j][i] -= self.lr * gw[j][i]
            self.b[j] -= self.lr * gb[j]
        for k in range(self.n_out):
            for j in range(self.n_hid):
                self.v[k][j] -= self.lr * gv[k][j]
            self.c[k] -= self.lr * gc[k]

def check_gradients(net, x, target):
    gw, gb, gv, gc = net.gradients(x, target)
    eps = 1e-5

    def numeric(container, idx):
        old = container[idx]
        container[idx] = old + eps
        up = net.loss(x, target)
        container[idx] = old - eps
        down = net.loss(x, target)
        container[idx] = old
        return (up - down) / (2 * eps)

    worst = 0.0
    for k in range(net.n_out):
        worst = max(worst, abs(numeric(net.c, k) - gc[k]))
        for j in range(net.n_hid):
            worst = max(worst, abs(numeric(net.v[k], j) - gv[k][j]))
    for j in range(net.n_hid):
        worst = max(worst, abs(numeric(net.b, j) - gb[j]))
        for i in range(net.n_in):
            worst = max(worst, abs(numeric(net.w[j], i) - gw[j][i]))
    return worst

def save_network(net, path="weights.json"):
    with open(path, "w") as f:
        json.dump({
            "n_in": net.n_in, "n_hid": net.n_hid, "n_out": net.n_out, "lr": net.lr,
            "w": net.w, "b": net.b, "v": net.v, "c": net.c,
        }, f)
        print("Successfully saved network to ", path)


def load_network(path="weights.json"):
    with open(path) as f:
        d = json.load(f)
        print("Successfully loaded network at ", path)
    net = Network(d["n_in"], d["n_hid"], d["n_out"], d["lr"])
    net.w, net.b, net.v, net.c = d["w"], d["b"], d["v"], d["c"]
    return net