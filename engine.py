rows = [[3*r+c for c in range(3)] for r in range(3)]
cols = [[3*r+c for r in range(3)] for c in range(3)]
diags = [[4*i for i in range(3)], [2+2*i for i in range(3)]]
LINES = rows + cols + diags

cache= {}

def winner(board):
    for line in LINES:
        s = sum(board[i] for i in line)
        if s == 3:
            return 1

        if s == -3:
            return -1
    return 0

"""
alternate winner functions

MAGIC = [8, 1, 6, 3, 5, 7, 4, 9, 2] # value of each board index
def has_won(board, player):
    mine = [MAGIC[i] for i in range(9) if board[i] == player]
    for a in range(len(mine)):
        for b in range(a+1, len(mine)):
            for c in range(b+1, len(mine)):
                if mine[a] + mine[b] + mine[c] == 15:
                    return True
    return False

WIN_MASKS = [sum(1 << i for i in line) for line in LINES]

def has_won(mask):
    return any(mask & w == w for w in WIN_MASKS)
"""
def legal_moves(board):
    return [i for i in range(9) if board[i] == 0]

def play(board, move, player):
    if board[move] != 0:
        raise ValueError(f"square {move} already taken")
    b = list(board)
    b[move] = player
    return b

def minmax(board, player):
    key = (tuple(board), player)
    if key in cache:
        return cache[key]

    w = winner(board)
    if w!= 0:
        return 1 if w==player else -1
    if not legal_moves(board):
        return 0

    best = -2
    for move in legal_moves(board):
        value = -minmax(play(board, move, player), -player)
        best = max(best, value)
    
    cache[key] = best
    return best