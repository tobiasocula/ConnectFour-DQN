import tensorflow as tf
from connectfour import Game, play_against_random, encode_state
import numpy as np

class Tester:

    def __init__(self, model_path):
        self.model = tf.keras.models.load_model(model_path)
        self.game = Game()

    def start_randomized(self, numgames=1000):
        winrate, loserate, drawrate, startmoves_dist = play_against_random(self.model, numgames)
        print('winrate:', winrate)
        print('loserate:', loserate)
        print('drawrate:', drawrate)
        print('distributino starting moves:'); print(startmoves_dist)

    def start_human(self):
        """
        player 0 = bot
        player 1 = human
        """
        while True:
            print('grid:'); print(self.game.grid)
            print()
            print('encoded grid:', encode_state(self.game.grid))
            qvals = self.model.predict(np.expand_dims(encode_state(self.game.grid), axis=0))[0]
            valid_actions = np.where(self.game.grid[0,:] == -1)[0]

            print('qvals:'); print(qvals)
            print('valid_actions:'); print(valid_actions)

            masked = np.full_like(qvals, -np.inf)
            masked[valid_actions] = qvals[valid_actions]
            argm = np.argmax(masked)

            print('having chosen action:', argm)
            move = self.game.move(player=0, action=argm)
            """
            return code:
            return code (AFTER THE ACTION HAS BEEN TAKEN):
            1 if player 1 won
            0 if player 0 won
            2 if draw
            3 if column is full
            4 if 3 in a row
            5 if blocked opponents move
            None otherwise
            """
            while move == 3:
                print('model has picked wrong tile')
                argm = np.random.choice(list(range(7)))
                print('picked random move:', argm)
                move = self.game.move(player=0, action=argm)

            if move == 2:
                print('draw')
                return
            if move == 0:
                print('bot has won')
                return
            
            self.game.print_correctly()
            
            # continue
            player_move = int(input('move:'))
            move = self.game.move(player=1, action=player_move)
            if move == 3:
                raise
            if move == 1:
                print('player has won')
                return
            if move == 2:
                print('draw')
                return


from pathlib import Path

tester = Tester(Path.cwd() / "model.keras")

# PLAY AGAINST RANDOM OPPONENT
#tester.start_randomized(numgames=200)

# PLAY AGAINST HUMAN
tester.start_human()