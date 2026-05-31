import numpy as np
import tensorflow as tf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys
import json

def multi_dim_argmax(a):
    flat_index = np.argmax(a)
    multi_dim_index = np.unravel_index(flat_index, a.shape)
    return multi_dim_index

class Game:
    def __init__(self):
        """
        players 0, 1
        """
        self.grid = np.full((6,7), -1)
        self.available = np.full(7, 5)

    def print_correctly(self):
        grid = self.grid.astype(float)
        grid[grid == -1] = np.nan
        print(grid)

    def board_to_agentrepr(self, player):
        board_self = (self.grid == player).astype(np.float32)
        board_opp = (self.grid == 1-player).astype(np.float32)
        state = np.stack([board_self, board_opp], axis=-1)
        return state

    def move(self, action, player):
        # assume agent makes move
        """
        return code (AFTER THE ACTION HAS BEEN TAKEN):
        1 if player 1 won
        0 if player 0 won
        2 if draw
        3 if column is full
        4 if 3 in a row
        5 if blocked opponents move
        None otherwise
        """
        if not np.any(self.grid[0,:] == -1):
            return 2
        if self.grid[0,action] != -1:
            return 3
        self.grid[self.available[action],action] = player
        won = self.check_won(self.available[action], action, player)
        row3 = self.check_3_row(self.available[action], action, player)
        blocked = self.check_blocking_move(self.available[action], action, player)
        self.available[action] -= 1
        if won:
            return player
        if not np.any(self.grid[0,:] == -1):
            return 2
        if row3:
            return 4
        if blocked:
            return 5
        return None
    
    def check_blocking_move(self, y, x, player):
        opp = 1 - player

        directions = [
            (0, 1),   # horizontal
            (1, 0),   # vertical
            (1, 1),   # diagonal down-right
            (1, -1),  # diagonal down-left
        ]

        for dy, dx in directions:

            # Examine all 4-cell windows containing (y,x)
            for offset in range(-3, 1):

                cells = []

                for i in range(4):
                    ny = y + (offset + i) * dy
                    nx = x + (offset + i) * dx

                    if 0 <= ny < 6 and 0 <= nx < 7:
                        cells.append((ny, nx))
                    else:
                        break

                if len(cells) != 4:
                    continue

                values = [self.grid[cy, cx] for cy, cx in cells]

                # Exactly 3 opponent pieces
                # Exactly 1 player piece
                if values.count(opp) == 3 and values.count(player) == 1:

                    # Ensure OUR newly placed piece is the blocker
                    if (y, x) in cells:
                        return True

        return False
    
    def random_move(self):
        player = 1
        if not np.any(self.grid[0,:] == -1):
            return 2
        valid_indices = np.where(self.grid[0,:] == -1)[0]
        action = np.random.choice(valid_indices)
        self.grid[self.available[action],action] = player
        won = self.check_won(self.available[action], action, player)
        self.available[action] -= 1
        if won:
            return player
        if not np.any(self.grid[0,:] == -1):
            return 2
        return None

    def check_3_row(self, y, x, player):
        left = True
        right = True
        upper = True
        down = True
        upperleft = True
        upperright = True
        lowerleft = True
        lowerright = True

        for idx in range(1,3):
            if not (
                left and x-idx >= 0 and player == self.grid[y,x-idx]
            ):
                left = False
            if not (
                right and x+idx <= 6 and player == self.grid[y,x+idx]
            ):
                right = False
            if not (
                upper and y+idx <= 5 and player == self.grid[y+idx,x]
            ):
                upper = False
            if not (
                down and y-idx >= 0 and player == self.grid[y-idx,x]
            ):
                down = False
            if not (
                upperleft and x-idx >= 0 and y-idx >= 0 and player == self.grid[y-idx,x-idx]
            ):
                upperleft = False
            if not (
                upperright and x+idx <= 6 and y-idx >= 0 and player == self.grid[y-idx,x+idx]
            ):
                upperright = False
            if not (
                lowerleft and x-idx >= 0 and y+idx <= 5 and player == self.grid[y+idx,x-idx]
            ):
                lowerleft = False
            if not (
                lowerright and x+idx <= 6 and y+idx <= 5 and player == self.grid[y+idx,x+idx]
            ):
                lowerright = False
            if idx == 2:
                if lowerright or lowerleft or upperright or upperleft or left or right or upper or down:
                    return True

        return (
            y-1 >= 0 and y+1 <= 5 and player == self.grid[y+1,x] == self.grid[y-1,x]
        ) or (
            x-1 >= 0 and x+1 <= 6 and player == self.grid[y,x-1] == self.grid[y,x+1]
        ) or (
            x-1 >= 0 and y-1 >= 0 and x+1 <= 6 and y+1 <= 5 and
            player == self.grid[y-1,x-1] == self.grid[y+1,x+1]
        ) or (
            x-1 >= 0 and x+1 <= 6 and y+1 <= 5 and y-1 >= 0 and
            player == self.grid[y+1,x-1] == self.grid[y-1,x+1]
        )


    def check_won(self, y, x, player):
        # y, x, player from last move

        left = True
        right = True
        upper = True
        down = True
        upperleft = True
        upperright = True
        lowerleft = True
        lowerright = True
        
        for idx in range(1,4):
            if not (
                left and x-idx >= 0 and player == self.grid[y,x-idx]
            ):
                left = False
            if not (
                right and x+idx <= 6 and player == self.grid[y,x+idx]
            ):
                right = False
            if not (
                upper and y+idx <= 5 and player == self.grid[y+idx,x]
            ):
                upper = False
            if not (
                down and y-idx >= 0 and player == self.grid[y-idx,x]
            ):
                down = False
            if not (
                upperleft and x-idx >= 0 and y-idx >= 0 and player == self.grid[y-idx,x-idx]
            ):
                upperleft = False
            if not (
                upperright and x+idx <= 6 and y-idx >= 0 and player == self.grid[y-idx,x+idx]
            ):
                upperright = False
            if not (
                lowerleft and x-idx >= 0 and y+idx <= 5 and player == self.grid[y+idx,x-idx]
            ):
                lowerleft = False
            if not (
                lowerright and x+idx <= 6 and y+idx <= 5 and player == self.grid[y+idx,x+idx]
            ):
                lowerright = False
            if idx == 3:
                if lowerright or lowerleft or upperright or upperleft or left or right or upper or down:
                    return True

        return (
            y-1 >= 0 and y+2 <= 5 and player == self.grid[y+1,x] == self.grid[y+2,x] == self.grid[y-1,x]
        ) or (
            y-2 >= 0 and y+1 <= 5 and player == self.grid[y+1,x] == self.grid[y-1,x] == self.grid[y-2,x]
        ) or (
            x-2 >= 0 and x+1 <= 6 and player == self.grid[y,x-2] == self.grid[y,x-1] == self.grid[y,x+1]
        ) or (
            x-1 >= 0 and x+2 <= 6 and player == self.grid[y,x-1] == self.grid[y,x+1] == self.grid[y,x+2]
        ) or (
            x-2 >= 0 and y-2 >= 0 and x+1 <= 6 and y+1 <= 5 and
            player == self.grid[y-1,x-1] == self.grid[y-2,x-2] == self.grid[y+1,x+1]
        ) or (
            x-1 >= 0 and y-1 >= 0 and x+2 <= 6 and y+2 <= 5 and
            player == self.grid[y-1,x-1] == self.grid[y+1,x+1] == self.grid[y+2,x+2]
        ) or (
            x-2 >= 0 and x+1 <= 6 and y+2 <= 5 and y-1 >= 0 and
            player == self.grid[y+2,x-2] == self.grid[y+1,x-1] == self.grid[y-1,x+1]
        ) or (
            x-1 >= 0 and x+2 <= 6 and y+1 <= 5 and y-2 >= 0 and
            player == self.grid[y+1,x-1] == self.grid[y-1,x+1] == self.grid[y-2,x+2]
        )
            
    def __repr__(self):
        return str(self.grid)
    
    def reset(self):
        self.grid = np.full((6,7), -1)
        self.available = np.full(7, 5)

class ReplayBuffer:

    def __init__(self, capacity):
        self.buffer = []
        self.capacity = capacity
        self.len = 0
        self.pos = 0
        self.feature_dim = None

    def sample(self, size):
        # returns random sequence of lists (state, reward, action, next_state)
        if self.len < size:
            states = np.empty((self.len, 6, 7))
            rewards = np.empty(self.len)
            actions = np.empty(self.len)
            next_states = np.empty((self.len, 6, 7))
            dones = np.empty(self.len)

            for k in range(self.len):
                states[k] = self.buffer[k][0]
                rewards[k] = self.buffer[k][1]
                actions[k] = self.buffer[k][2]
                next_states[k] = self.buffer[k][3]
                dones[k] = self.buffer[k][4]
            
            return states, rewards, actions, next_states, dones
        
        indices = np.random.choice(self.len, size=size, replace=False)

        states = np.empty((size, 6, 7))
        rewards = np.empty(size)
        actions = np.empty(size)
        next_states = np.empty((size, 6, 7))
        dones = np.empty(size)

        for j, i in enumerate(indices):
            states[j, :, :] = self.buffer[i][0]
            rewards[j] = self.buffer[i][1]
            actions[j] = self.buffer[i][2]
            next_states[j, :, :] = self.buffer[i][3]
            dones[j] = self.buffer[i][4]

        return states, rewards, actions, next_states, dones

    def update(self, state, reward, action, next_state, done):
        
        if state is not None:
            self.training_lookback_period, self.feature_dim = state.shape
        if self.len < self.capacity:
            self.buffer.append([state, reward, action, next_state, done])
            self.len += 1
        else:
            self.buffer[self.pos] = [state, reward, action, next_state, done]
        self.pos = (self.pos + 1) % self.capacity

def encode_state_selfplay(board, player):
    """
    Returns shape (6,7,2)

    channel 0 = my pieces
    channel 1 = opponent pieces
    """ 

    state = np.zeros((6,7,2), dtype=np.float32)

    state[:,:,0] = (board == player)
    state[:,:,1] = (board == 1 - player)

    return state

def encode_state(board):
    """
    Returns shape (6,7,2)

    channel 0 = my pieces
    channel 1 = opponent pieces
    """ 

    state = np.zeros((6,7,2), dtype=np.float32)

    state[:,:,0] = (board == 0)
    state[:,:,1] = (board == 1)

    return state

class Agent:
    def __init__(self,
        gamma,
        target_update_freq,
        call_model,
        epsilon_decay,
        game,
        model_constructor_name = None
        ):
        self.game = game
        self.eps = 1 # will be decreasing
        self.model_constructor_name = model_constructor_name
        self.epsilon_decay = epsilon_decay
        self.gamma = gamma
        self.main_model = call_model()
        self.main_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss='huber'
        )
        self.target_model = call_model()
        # initially: exact copy of main network
        self.target_model.set_weights(self.main_model.get_weights())
        self.target_update_freq = target_update_freq
    
    def save(self, dirname: Path, modelname: str):

        Path(dirname).mkdir(parents=True, exist_ok=True)
        self.main_model.save(Path(dirname) / f"{modelname}.keras")

    def progression_step(self):
        valid_actions = np.where(self.game.grid[0, :] == -1)[0]
        if np.random.uniform() <= self.eps:
            action = np.random.choice(valid_actions)
        else:
            encoded = encode_state(self.game.grid)

            qvalues = self.main_model.predict(
                np.expand_dims(encoded, axis=0),
                verbose=0
            )[0]
            masked_qvalues = np.full_like(qvalues, -np.inf)
            masked_qvalues[valid_actions] = qvalues[valid_actions]
            action = np.argmax(masked_qvalues)

        old_state = self.game.grid.copy()
        move_result = self.game.move(action, player=0)

        continue_random = True
        reward = 0
        if move_result == 1:
            reward += 1
            continue_random = False

        elif move_result == 2:
            continue_random = False

        elif move_result == 3:
            reward -= 1

        elif move_result == 4:
            reward += 0.01

        elif move_result == 5:
            reward += 0.02

        if continue_random:

            move_result_random = self.game.random_move()
            if move_result_random == 0:
                reward -= 1

        new_state = self.game.grid.copy()
        if continue_random:
            return old_state, reward, action, new_state, move_result_random
        return old_state, reward, action, new_state, move_result
    
        """
        return code:
        1 if player 1 won
        0 if player 0 won
        2 if draw
        3 if column is full
        4 if three in a row
        5 if blocked opponent
        None otherwise
        """

    def reset(self):
        self.game.reset()
        
    def train_session(
        self,
        states,
        rewards,
        actions_taken,
        next_states,
        dones,
        step
    ):
        self.eps = max(0.1, self.eps * self.epsilon_decay)

        rb_sample_size = states.shape[0]
        states_correct = np.empty((rb_sample_size, 6, 7, 2))
        next_states_correct = np.empty((rb_sample_size, 6, 7, 2))
        for i in range(rb_sample_size):
            states_correct[i] = encode_state(states[i])
            next_states_correct[i] = encode_state(next_states[i])

        # ------------------------------------------------------------
        # Current Q-values
        # ------------------------------------------------------------
        current_Q = self.main_model.predict_on_batch(states_correct)
        avg_q_value = np.mean(current_Q)

        # ------------------------------------------------------------
        # Double DQN target computation
        # ------------------------------------------------------------
        next_Q_main = self.main_model.predict_on_batch(next_states_correct)
        next_Q_target = self.target_model.predict_on_batch(next_states_correct)

        # Will contain the best valid next action for each sample
        next_actions = np.zeros(rb_sample_size, dtype=np.int32)

        for i in range(rb_sample_size):

            # --------------------------------------------------------
            # Determine valid actions from next_state
            # A column is valid if its top cell is empty (-1)
            # --------------------------------------------------------
            valid_actions = np.where(next_states[i][0] == -1)[0]

            # If somehow terminal/full board
            if len(valid_actions) == 0:
                next_actions[i] = 0
                continue

            # --------------------------------------------------------
            # Mask invalid actions
            # --------------------------------------------------------
            masked_q = np.full(7, -np.inf)

            masked_q[valid_actions] = next_Q_main[i][valid_actions]

            # --------------------------------------------------------
            # Choose best VALID action using main network
            # --------------------------------------------------------
            next_actions[i] = np.argmax(masked_q)

        # ------------------------------------------------------------
        # Evaluate chosen actions using target network
        # ------------------------------------------------------------
        actual_Q = next_Q_target[
            np.arange(rb_sample_size),
            next_actions
        ]

        # ------------------------------------------------------------
        # Build Bellman targets
        # ------------------------------------------------------------
        target_Q = current_Q.copy()

        for i in range(rb_sample_size):

            if dones[i]:
                target = rewards[i]
            else:
                target = rewards[i] + self.gamma * actual_Q[i]

            target_Q[i, int(actions_taken[i])] = target

        # ------------------------------------------------------------
        # Train
        # ------------------------------------------------------------
        loss = self.main_model.train_on_batch(
            states_correct,
            target_Q
        )

        # ------------------------------------------------------------
        # Update target network
        # ------------------------------------------------------------
        if step % self.target_update_freq == 0:
            self.target_model.set_weights(
                self.main_model.get_weights()
            )

        return loss, float(avg_q_value)

class SelfPlayAgent:

    def __init__(self,
    gamma,
    target_update_freq,
    call_model,
    epsilon_decay,
    game,
    model_constructor_name = None
    ):
        self.game = game
        self.eps = 1 # will be decreasing
        self.opp_eps = 0.1
        self.model_constructor_name = model_constructor_name
        self.epsilon_decay = epsilon_decay
        self.gamma = gamma
        self.main_model = call_model()
        self.main_model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss='huber'
        )
        self.center_rewards = [0.0, 0.05, 0.1, 0.15, 0.1, 0.05, 0.0]
        self.target_model = call_model()
        self.call_model = call_model # need to save function for later
        # initially: exact copy of main network
        self.target_model.set_weights(self.main_model.get_weights())
        self.target_update_freq = target_update_freq
        
        self.eval_model_period = 500 # in episodes
        self.save_model_period = 100 # in games
        self.max_opponent_len = 10

        first_opp_model = call_model()
        first_opp_model.set_weights(self.main_model.get_weights())
        self.stored_opponents = [first_opp_model]
        self.choose_past_model_weights = np.array([1])
        self.opponent_model = first_opp_model
        self.pending_model = None


    def save(self, dirname: Path, modelname: str):

        Path(dirname).mkdir(parents=True, exist_ok=True)
        self.main_model.save(Path(dirname) / f"{modelname}.keras")

    def switch_opponent_model(self):
        self.opponent_model = np.random.choice(self.stored_opponents)

    def save_opponent_model(self, new):
        self.stored_opponents.append(new)
    
    def opponent_first_move(self):
        if np.random.uniform() <= self.opp_eps:
            action = np.random.choice(list(range(7)))
        else:
            encoded = encode_state_selfplay(self.game.grid, player=1)
            qvalues = self.opponent_model.predict(
                np.expand_dims(encoded, axis=0),
                verbose=0
            )[0]
            assert len(qvalues) == 7, AssertionError()
            action = np.argmax(qvalues)
            self.game.move(action, player=1)

        
    def progression_step(self):
        valid_actions = np.where(self.game.grid[0, :] == -1)[0]
        board_empty = np.all(self.game.grid[-1, :] == -1)
        if np.random.uniform() <= self.eps:
            action = np.random.choice(valid_actions)
        else:
            encoded = encode_state_selfplay(self.game.grid, player=0)

            qvalues = self.main_model.predict(
                np.expand_dims(encoded, axis=0),
                verbose=0
            )[0]
            masked_qvalues = np.full_like(qvalues, -np.inf)
            masked_qvalues[valid_actions] = qvalues[valid_actions]
            action = np.argmax(masked_qvalues)

        old_state = self.game.grid.copy()
        move_result = self.game.move(action, player=0)
        assert move_result != 1, AssertionError("shouldnt happen")

        continue_opp = True
        reward = 0
        if move_result == 0:
            reward += 1
            continue_opp = False

        elif move_result == 2:
            continue_opp = False

        elif move_result == 3:
            reward -= 1

        elif move_result == 4:
            reward += 0.1

        elif move_result == 5:
            reward += 0.2

        if board_empty: # first round playing
            reward += self.center_rewards[action]

        if continue_opp:

            valid_actions = np.where(self.game.grid[0, :] == -1)[0]
            encoded = encode_state_selfplay(self.game.grid, player=1)
            qvalues = self.opponent_model.predict(
                np.expand_dims(encoded, axis=0),
                verbose=0
            )[0]

            masked = np.full_like(qvalues, -np.inf)
            masked[valid_actions] = qvalues[valid_actions]

            if np.random.uniform() < self.opp_eps:
                opp_action = np.random.choice(valid_actions)
            else:
                opp_action = np.argmax(masked)
            move_result_opp = self.game.move(opp_action, player=1)
            assert move_result != 0, AssertionError("shouldnt happen")

            if move_result_opp == 1:
                reward -= 1

        new_state = self.game.grid.copy()

        if continue_opp:
            return old_state, reward, action, new_state, move_result_opp
        return old_state, reward, action, new_state, move_result
    
        """
        return code:
        1 if player 1 won
        0 if player 0 won
        2 if draw
        3 if column is full
        4 if three in a row
        5 if blocked opponent
        None otherwise
        """

    def reset(self):
        self.game.reset()
        
    def train_session(
        self,
        states,
        rewards,
        actions_taken,
        next_states,
        dones,
        step
    ):
        self.eps = max(0.1, self.eps * self.epsilon_decay)

        rb_sample_size = states.shape[0]
        states_correct = np.empty((rb_sample_size, 6, 7, 2))
        next_states_correct = np.empty((rb_sample_size, 6, 7, 2))
        for i in range(rb_sample_size):
            states_correct[i] = encode_state_selfplay(states[i], player=0)
            next_states_correct[i] = encode_state_selfplay(next_states[i], player=0)

        # ------------------------------------------------------------
        # Current Q-values
        # ------------------------------------------------------------
        current_Q = self.main_model.predict_on_batch(states_correct)
        avg_q_value = np.mean(current_Q)

        # ------------------------------------------------------------
        # Double DQN target computation
        # ------------------------------------------------------------
        next_Q_main = self.main_model.predict_on_batch(next_states_correct)
        next_Q_target = self.target_model.predict_on_batch(next_states_correct)

        # Will contain the best valid next action for each sample
        next_actions = np.zeros(rb_sample_size, dtype=np.int32)

        for i in range(rb_sample_size):

            # --------------------------------------------------------
            # Determine valid actions from next_state
            # A column is valid if its top cell is empty (-1)
            # --------------------------------------------------------
            valid_actions = np.where(next_states[i][0] == -1)[0]

            # If somehow terminal/full board
            if len(valid_actions) == 0:
                next_actions[i] = 0
                continue

            # --------------------------------------------------------
            # Mask invalid actions
            # --------------------------------------------------------
            masked_q = np.full(7, -np.inf)

            masked_q[valid_actions] = next_Q_main[i][valid_actions]

            # --------------------------------------------------------
            # Choose best VALID action using main network
            # --------------------------------------------------------
            next_actions[i] = np.argmax(masked_q)

        # ------------------------------------------------------------
        # Evaluate chosen actions using target network
        # ------------------------------------------------------------
        actual_Q = next_Q_target[
            np.arange(rb_sample_size),
            next_actions
        ]

        # ------------------------------------------------------------
        # Build Bellman targets
        # ------------------------------------------------------------
        target_Q = current_Q.copy()

        for i in range(rb_sample_size):

            if dones[i]:
                target = rewards[i]
            else:
                target = rewards[i] + self.gamma * actual_Q[i]

            target_Q[i, int(actions_taken[i])] = target

        # ------------------------------------------------------------
        # Train
        # ------------------------------------------------------------
        loss = self.main_model.train_on_batch(
            states_correct,
            target_Q
        )

        # ------------------------------------------------------------
        # Update target network
        # ------------------------------------------------------------
        if step % self.target_update_freq == 0:
            self.target_model.set_weights(
                self.main_model.get_weights()
            )

        return loss, float(avg_q_value)
    
    def sample_new_opponent(self):
        if len(self.choose_past_model_weights) != len(self.stored_opponents):
            self.choose_past_model_weights = np.linspace(1, 3, len(self.stored_opponents))
            self.choose_past_model_weights /= np.sum(self.choose_past_model_weights)
        return np.random.choice(
            self.stored_opponents,
            p=self.choose_past_model_weights
        )

    
    def train_full(self,
                save_between=200,
                rb_capacity = 50_000,
                batch_size = 64,
                epochs = 50_000,
                ):
        replay_buffer = ReplayBuffer(rb_capacity)
        qvals = []
        losses = []
        game_counter = 0 # increases by one if current game is over

        """
        if game_counter % self.eval_model_period == 0:
            game = self.game.copy()
            game.reset()
            print('evaluating model performance²')
            wins, _, _ = model_vs_model(game, self.main_model, self.opponent_model, num_games=100)
            winrate = wins / 100
            winrate_thresh = 0.65
            if winrate > winrate_thresh:
                # update old model
                self.opponent_model.set_weights(self.main_model.get_weights())
        """

        step = 0 # increment
        for e in range(epochs):

            if e != 0 and e % save_between == 0:
                self.save(Path.cwd(), f"model_after_game_{game_counter}")
                with open(Path.cwd() / "results.json", "w") as f:
                    json.dump({
                    "qvals": qvals,
                    "losses": losses
                }, f)
                
            print('IN EPOCH', e)
            start_player = np.random.choice([0,1])
            if start_player == 1:
                # opponent moves first
                self.opponent_first_move()
            while True:
                step += 1
                """
                self.eval_model_period = 500 # in episodes
                self.save_model_period = 100 # in games
                
                self.max_opponent_len = 10

                first_opp_model = call_model()
                first_opp_model.set_weights(self.main_model.get_weights())
                self.stored_opponents = [first_opp_model]
                self.opponent_model = first_opp_model
                self.pending_model = None
                """

                old_state, reward, action, new_state, move_result = self.progression_step()
                done = move_result in [0,1,2]
                replay_buffer.update(old_state, reward, action, new_state, done)

                if replay_buffer.len >= 5000:
                    states, rewards, actions, next_states, dones = replay_buffer.sample(size=batch_size)
                    loss, qval = self.train_session(states,rewards,actions,next_states,dones,step)
                    qvals.append(float(qval))
                    losses.append(float(loss))
                        
                if done:
                    self.reset()
                    game_counter += 1
                    break

            if game_counter % self.save_model_period == 0:
                # save previously stored model and put current one in queue
                if self.pending_model is not None:
                    if len(self.stored_opponents) > self.max_opponent_len:
                        self.stored_opponents.pop(0)
                    self.stored_opponents.append(self.pending_model)

                self.pending_model = self.call_model()
                self.pending_model.set_weights(
                    self.main_model.get_weights()
                )
                self.opponent_model = self.sample_new_opponent()

            if game_counter % 100 == 0:
                print(
                    f"Games={game_counter} | "
                    f"Eps={self.eps:.3f} | "
                    f"Replay={replay_buffer.len} | "
                    f"Loss={np.mean(losses[-100:]):.4f} | "
                    f"Q={np.mean(qvals[-100:]):.4f}"
                )


        self.save(Path.cwd(), "model")

        with open(Path.cwd() / "results.json", "w") as f:
            json.dump({
                "qvals": qvals,
                "losses": losses
            }, f)

        print("done")

def model():
    inputs = tf.keras.layers.Input(shape=(6,7))

    x = tf.keras.layers.Flatten()(inputs)

    x = tf.keras.layers.Dense(128, activation='relu')(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)

    outputs = tf.keras.layers.Dense(7)(x)

    return tf.keras.models.Model(inputs, outputs)

def model_2():
    inputs = tf.keras.layers.Input(shape=(6,7,2))

    x = tf.keras.layers.Conv2D(
        128,
        kernel_size=3,
        padding='same',
        activation='relu'
    )(inputs)

    x = tf.keras.layers.Conv2D(
        128,
        kernel_size=3,
        padding='same',
        activation='relu'
    )(x)

    x = tf.keras.layers.Conv2D(
        128,
        kernel_size=3,
        padding='same',
        activation='relu'
    )(x)

    x = tf.keras.layers.Flatten()(x)

    x = tf.keras.layers.Dense(256, activation='relu')(x)

    outputs = tf.keras.layers.Dense(7)(x)

    return tf.keras.models.Model(inputs, outputs)

def play_against_random(model, num_games=1000):
    g = Game()

    num_won = 0
    num_lost = 0
    num_draw = 0

    count_beginning_moves = np.zeros(7)

    player = 0
    # 0 = random player, 1 = model

    for i in range(num_games):
        print('in iteration:', i)
        g.reset()
        player = 0
        while True:
            possible_actions = np.where(g.grid[0, :] == -1)[0]
            if len(possible_actions) == 0:
                num_draw += 1
                break

            if player == 0:
                # make random move
                move = np.random.choice(possible_actions)
            else:
                qvals = model.predict(
                    np.expand_dims(encode_state(g.grid), axis=0),
                    verbose=0
                )[0]
                masked = np.full_like(qvals, -np.inf)
                masked[possible_actions] = qvals[possible_actions]
                move = np.argmax(masked)
                count_beginning_moves[move] += 1

            move_result = g.move(move, player=player)
            player = 1 - player
            assert move_result not in [2,3], AssertionError()
            if move_result is None:
                continue
            if move_result == 1:
                # random player won
                num_lost += 1
                break
            elif move_result == 0:
                num_won += 1
                break
            #raise AssertionError()

            """
            return code:
            1 if player 1 won
            0 if player 0 won
            2 if draw
            3 if column is full
            None otherwise
            """
            

    return num_won / num_games, num_lost / num_games, num_draw / num_games, count_beginning_moves / np.sum(count_beginning_moves)


def model_vs_model(g, m0, m1, num_games):
    """
    records winrate of m0
    """
    wins = 0
    losses = 0
    num_draw = 0


    for i in range(num_games):
        g.reset()
        player = np.random.choice([0,1])
        while True:
            possible_actions = np.where(g.grid[0, :] == -1)[0]
            if len(possible_actions) == 0:
                num_draw += 1
                break

            if player == 0:
                qvals = m0.predict(
                    np.expand_dims(encode_state_selfplay(g.grid, player=0), axis=0),
                    verbose=0
                )[0]
                masked = np.full_like(qvals, -np.inf)
                masked[possible_actions] = qvals[possible_actions]
                move = np.argmax(masked)
            else:
                qvals = m1.predict(
                    np.expand_dims(encode_state_selfplay(g.grid, player=1), axis=0),
                    verbose=0
                )[0]
                masked = np.full_like(qvals, -np.inf)
                masked[possible_actions] = qvals[possible_actions]
                move = np.argmax(masked)

            move_result = g.move(move, player=player)
            player = 1 - player
            assert move_result not in [2,3], AssertionError()
            if move_result is None:
                continue
            if move_result == 1:
                losses += 1
                break
            elif move_result == 0:
                wins += 1
                break

    return wins / num_games, losses / num_games, num_draw / num_games