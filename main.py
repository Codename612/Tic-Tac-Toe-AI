from network import *

def choose_move(net, board, player):
    probs = net.predict([c*player for c in board])
    return max(legal_moves(board), key=lambda m:probs[m])

def avg_loss(net):
    return sum(net.loss(x, d) for x, d in data) / len(data)

if __name__ == "__main__":
    random.seed(1)
    net = Network()
    worst = max(check_gradients(net, x, d) for x, d in data)
    print(f"\nGradient check, worst difference: {worst:.2e}")

    net = Network(n_hid=32, lr=0.1)
    for epoch in range(1, 16):
        random.shuffle(data)
        for x, t in data:
            net.train_step(x, t)
        print(f"  epoch {epoch:5d}  loss {avg_loss(net):.4f}")