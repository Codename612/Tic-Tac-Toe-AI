from network import *
from game import *

def avg_loss(net):
    return sum(net.loss(x, d) for x, d in data) / len(data)

def accuracy(net, d):
    ok = 0
    for x, t in d:
        probs = net.predict(x)
        legal = [i for i in range(9) if x[i]==0]
        best = max(legal, key=lambda m: probs[m])
        ok += t[best] > 0
    return ok/len(d)

def make_network(lr, epochs):
    net = Network(n_hid=32, lr=lr)
    for epoch in range(1, epochs):
        random.shuffle(data)
        for x, t in data:
            net.train_step(x, t)
        print(f"  epoch {epoch:5d}  loss {avg_loss(net):.4f}")
    return net

if __name__ == "__main__":
    random.seed(1)
    small = Network(n_hid=3)
    worst = max(check_gradients(small, x, d) for x, d in random.sample(data, 20))
    print(f"\nGradient check, worst difference: {worst:.2e}")

    net = make_network(0.1, 1500)
    save_network(net)
    print(accuracy(net, data))

    while input("\nPlay against the AI? (y/n) ").strip().lower() == "y":
        play_human(net)