import numpy as np
import tensorflow as tf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from connectfour import *
import json


g = Game()
p0 = Agent(
    gamma=0.95,
    target_update_freq=100,
    call_model=model_2,
    epsilon_decay=0.999998,
    game=g,
    model_constructor_name="player_1"
)
rb_capacity = 50_000
batch_size = 64
replay_buffer = ReplayBuffer(rb_capacity)
epochs = 50_000

losses_p0 = []
qvals_p0 = []

save_between = 2000
    

def train():
    for e in range(epochs):
        """
        player 0: agent
        player 1: random
        """

        if e != 0 and e % save_between == 0:
            p0.save(Path.cwd(), "model")
            with open(Path.cwd() / "results.json", "w") as f:
                json.dump({
                "qvals": qvals_p0,
                "losses": losses_p0
            }, f)
                
        print('IN EPOCH', e)
        first_player = np.random.choice([0,1])
        if first_player == 1: # random player moves first:
            assert g.random_move() is None, AssertionError()
        while True:
            """
            return code (move_result):
            1 if player 1 won
            0 if player 0 won
            2 if draw
            3 if column is full
            4 if three in a row
            5 if blocked opponents move
            None otherwise
            """
            # NOW LETS AGENT AND RANDOM PLAYER BOTH PLAY
            old_state, reward, action, new_state, move_result = p0.progression_step()    
            replay_buffer.update(old_state, reward, action, new_state, move_result in [0,1,2])
        
            if move_result in [0,1,2]:
                p0.reset()
                break

        # update buffer
        if replay_buffer.len < 5000:
            continue
        states, rewards, actions, next_states, dones = replay_buffer.sample(size=batch_size)
        # states are in shape (6, 7) each

        loss, qval = p0.train_session(states,rewards,actions,next_states,dones,e)
        qvals_p0.append(float(qval))
        losses_p0.append(float(loss))
        print('loss p0:', loss)
        print('qval p0:', qval)
        

    p0.save(Path.cwd(), "model")

    with open(Path.cwd() / "results.json", "w") as f:
        json.dump({
            "qvals": qvals_p0,
            "losses": losses_p0
        }, f)


train()
    
