from network import *

def choose_move(net, board, player):
    probs = net.predict([c*player for c in board])
    return max(legal_moves(board), key=lambda m:probs[m])

def play_game(x_policy, o_policy):
    b, p = [0]*9, 1
    policies = {1: x_policy, -1: o_policy}
    while winner(b) == 0 and legal_moves(b):
        b = play(b, policies[p](b, p), p)
        p = -p
    return winner(b)

def show(board):
    sym = {1: "X", -1: "O"}
    for r in range(3):
        print(" ".join(sym.get(board[3*r + c], str(3*r + c)) for c in range(3)))
    print()

def ask_move(board):
    while True:
        try:
            move = int(input("Your move (0-8): "))
        except ValueError:
            print("Enter a number from 0 to 8.")
            continue
        if move in legal_moves(board):
            return move
        print("That square isn't available.")

def play_human(net):
    side = ""
    while side not in ("x", "o"):
        side = input("Play as X (moves first) or O? ").strip().lower()
    human = 1 if side == "x" else -1

    board, player = [0]*9, 1
    while winner(board) == 0 and legal_moves(board):
        show(board)
        if player == human:
            move = ask_move(board)
        else:
            move = choose_move(net, board, player)
            print(f"AI plays {move}")
        board = play(board, move, player)
        player = -player

    show(board)
    w = winner(board)
    print("Draw." if w == 0 else "You win!" if w == human else "AI wins.")