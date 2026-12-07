"""
Pygame GUI for playing against the trained tic-tac-toe network.

1. Run main.py once so weights.json exists (it trains the network and saves it).
2. Run this file from the same folder:  python gui.py

pygame is used only for the window. The network itself is still pure Python.
Install it with:  pip install pygame
"""
import os
import sys

import pygame

from engine import LINES, winner, legal_moves, play
from network import load_network

WEIGHTS = "weights.json"

WIDTH, HEIGHT = 600, 740
CELL = 180
LEFT, TOP = (WIDTH - 3 * CELL) // 2, 130      # top-left corner of the board
AI_DELAY_MS = 500                             # pause before the AI replies

BG = (24, 26, 33)
GRID = (70, 74, 90)
X_COLOR = (240, 98, 98)
O_COLOR = (92, 184, 255)
TEXT = (235, 237, 245)
MUTED = (150, 155, 175)
HOVER = (38, 41, 52)
WIN_BG = (46, 74, 58)
BTN = (52, 56, 72)
BTN_HOVER = (68, 73, 94)


def choose_move(net, board, player):
    """Highest-probability LEGAL square, from the mover's point of view."""
    probs = net.predict([c * player for c in board])
    return max(legal_moves(board), key=lambda m: probs[m])


def winning_line(board):
    for line in LINES:
        if abs(sum(board[i] for i in line)) == 3:
            return line
    return None


def cell_rect(i):
    r, c = divmod(i, 3)
    return pygame.Rect(LEFT + c * CELL, TOP + r * CELL, CELL, CELL)


class Game:
    def __init__(self, net):
        self.net = net
        self.score = {"you": 0, "ai": 0, "draw": 0}
        self.state = "menu"
        self.font_big = pygame.font.Font(None, 72)
        self.font = pygame.font.Font(None, 40)
        self.font_small = pygame.font.Font(None, 28)
        self.buttons = {
            1: pygame.Rect(WIDTH // 2 - 220, 310, 440, 80),     # play as X
            -1: pygame.Rect(WIDTH // 2 - 220, 420, 440, 80),    # play as O
        }
        self.reset_board()

    def reset_board(self):
        self.board = [0] * 9
        self.player = 1
        self.ai_due = None
        self.win_line = None
        self.result = None

    def start(self, human, now):
        self.human, self.ai = human, -human
        self.reset_board()
        self.state = "playing"
        if self.player == self.ai:
            self.ai_due = now + AI_DELAY_MS

    def check_over(self):
        w = winner(self.board)
        if w == 0 and legal_moves(self.board):
            return False
        self.win_line = winning_line(self.board)
        self.result = "draw" if w == 0 else ("you" if w == self.human else "ai")
        self.score[self.result] += 1
        self.state = "over"
        return True

    def handle_click(self, pos, now):
        if self.state == "menu":
            for side, rect in self.buttons.items():
                if rect.collidepoint(pos):
                    self.start(side, now)
        elif self.state == "over":
            self.state = "menu"
        elif self.state == "playing" and self.player == self.human:
            for i in range(9):
                if cell_rect(i).collidepoint(pos) and self.board[i] == 0:
                    self.board = play(self.board, i, self.human)
                    self.player = self.ai
                    if not self.check_over():
                        self.ai_due = now + AI_DELAY_MS
                    break

    def update(self, now):
        if (self.state == "playing" and self.player == self.ai
                and self.ai_due is not None and now >= self.ai_due):
            move = choose_move(self.net, self.board, self.ai)
            self.board = play(self.board, move, self.ai)
            self.player = self.human
            self.ai_due = None
            self.check_over()

    def text(self, surface, string, font, color, center):
        img = font.render(string, True, color)
        surface.blit(img, img.get_rect(center=center))

    def draw_score(self, surface, y):
        s = self.score
        self.text(surface, f"You {s['you']}      Draws {s['draw']}      AI {s['ai']}",
                  self.font_small, MUTED, (WIDTH // 2, y))

    def draw_menu(self, surface):
        self.text(surface, "Tic-Tac-Toe", self.font_big, TEXT, (WIDTH // 2, 130))
        self.text(surface, "vs. a neural network built from scratch",
                  self.font_small, MUTED, (WIDTH // 2, 190))
        self.text(surface, "Choose your side", self.font, TEXT, (WIDTH // 2, 265))
        mouse = pygame.mouse.get_pos()
        labels = {1: "Play as X  (you go first)", -1: "Play as O  (AI goes first)"}
        for side, rect in self.buttons.items():
            pygame.draw.rect(surface, BTN_HOVER if rect.collidepoint(mouse) else BTN,
                             rect, border_radius=14)
            color = X_COLOR if side == 1 else O_COLOR
            self.text(surface, labels[side], self.font, color, rect.center)
        self.draw_score(surface, 600)

    def draw_mark(self, surface, i, mark):
        rect = cell_rect(i)
        if mark == 1:
            pad = 45
            a, b = (rect.left + pad, rect.top + pad), (rect.right - pad, rect.bottom - pad)
            c, d = (rect.right - pad, rect.top + pad), (rect.left + pad, rect.bottom - pad)
            pygame.draw.line(surface, X_COLOR, a, b, 16)
            pygame.draw.line(surface, X_COLOR, c, d, 16)
        elif mark == -1:
            pygame.draw.circle(surface, O_COLOR, rect.center, 56, 14)

    def draw_board(self, surface):
        mouse = pygame.mouse.get_pos()
        my_turn = self.state == "playing" and self.player == self.human
        for i in range(9):
            rect = cell_rect(i)
            if self.win_line and i in self.win_line:
                pygame.draw.rect(surface, WIN_BG, rect)
            elif my_turn and self.board[i] == 0 and rect.collidepoint(mouse):
                pygame.draw.rect(surface, HOVER, rect)
        for k in (1, 2):                                  # grid lines
            x, y = LEFT + k * CELL, TOP + k * CELL
            pygame.draw.line(surface, GRID, (x, TOP + 10), (x, TOP + 3 * CELL - 10), 6)
            pygame.draw.line(surface, GRID, (LEFT + 10, y), (LEFT + 3 * CELL - 10, y), 6)
        for i in range(9):
            self.draw_mark(surface, i, self.board[i])

    def status(self):
        if self.state == "over":
            return {"you": ("You win!", X_COLOR if self.human == 1 else O_COLOR),
                    "ai": ("The AI wins", X_COLOR if self.ai == 1 else O_COLOR),
                    "draw": ("Draw", TEXT)}[self.result]
        if self.player == self.human:
            return "Your turn", X_COLOR if self.human == 1 else O_COLOR
        return "AI is thinking...", MUTED

    def draw(self, surface):
        surface.fill(BG)
        if self.state == "menu":
            self.draw_menu(surface)
            return
        message, color = self.status()
        self.text(surface, message, self.font_big, color, (WIDTH // 2, 55))
        self.draw_score(surface, 100)
        self.draw_board(surface)
        you = "X" if self.human == 1 else "O"
        if self.state == "over":
            self.text(surface, "Click anywhere to play again",
                      self.font_small, MUTED, (WIDTH // 2, TOP + 3 * CELL + 40))
        else:
            self.text(surface, f"You are {you}", self.font_small, MUTED,
                      (WIDTH // 2, TOP + 3 * CELL + 40))


def main():
    if not os.path.exists(WEIGHTS):
        sys.exit(f"{WEIGHTS} not found. Run main.py first to train and save the network.")
    net = load_network(WEIGHTS)

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Tic-Tac-Toe vs. Neural Network")
    clock = pygame.time.Clock()
    game = Game(net)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                game.handle_click(event.pos, pygame.time.get_ticks())
        game.update(pygame.time.get_ticks())
        game.draw(screen)
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()