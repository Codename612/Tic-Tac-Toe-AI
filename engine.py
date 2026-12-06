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

"""alternate winner functions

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
    if not 0 <= move <= 8:
        raise ValueError(f"square {move} is not on the board")
    if board[move] != 0:
        raise ValueError(f"square {move} already taken")
    b = list(board)
    b[move] = player
    return b

def minimax(board, player):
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
        value = -minimax(play(board, move, player), -player)
        best = max(best, value)
    
    cache[key] = best
    return best

def optimal_moves(board, player):
    values = {m : -minimax(play(board, m, player), -player) for m in legal_moves(board)}
    best = max(values.values())
    return [m for m,v in values.items() if v == best]

data = []

seen=set()
st={"x":0,"o":0,"draw":0,"open":0}

def visit(b,p):
    k=(tuple(b),p)
    if k in seen:
        return
    seen.add(k)
    w=winner(b)
    if w==1:
        st["x"]+=1
        return
    if w==-1:
        st["o"]+=1
        return
    if not legal_moves(b):
        st["draw"]+=1
        return

    best = optimal_moves(b, p)
    target = [1/len(best) if i in best else 0.0 for i in range(9)]
    data.append(([c*p for c in b], target))
    for m in legal_moves(b):
        visit(play(b,m,p),-p)


def test_perspective():
    expected_input  = [0, 0, 0,
                    0, -1, 0,
                    0, 0, 0]
    expected_target = [0.25 if i in (0, 2, 6, 8) else 0.0 for i in range(9)]

    matches = [(x, t) for x, t in data if x == expected_input]

    print("entries with that input:", len(matches))     # should be exactly 1
    for x, t in matches:
        print("input :", x)
        print("target:", t)
    print("target correct:", all(t == expected_target for _, t in matches))

#print(len(data), data[0], all(abs(sum(t) - 1) < 1e-9 for _, t in data))

visit([0]*9,1) # create data