from network import Network, data

if __name__ == "__main__":
    net = Network()
    h, probs = net.forward([0 for i in range(9)])
    print(len(probs))
    print(sum(probs))
    print(len(h))
    print(len(data))