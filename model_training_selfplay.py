from connectfour import *

g = Game()
a = SelfPlayAgent(
    gamma=0.95,
    target_update_freq=100,
    call_model=model_2,
    epsilon_decay=0.999998,
    game=g,
    model_constructor_name="player_1"
)

a.train_full()