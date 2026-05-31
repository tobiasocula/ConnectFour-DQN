### DQN Agent for the task of playing Connect Four

An OOP implementation for a connect-four playing Deep-Q Learning system.

#### Progression of agent logic and improvements

-The agent was first trained to play against an opponent who would make random moves each time. This proved very effective against random players, as expected, but it didn't have any chance to compete against human players. The logic then got updated to play against older versions of itself.

-I first used a basic NN for Q-value prediction, being a dense network, before switching it to a CNN instead, which made more sense given the local pattern recognition on the board.

-Added additional rewards for the agent for blocking opponent moves and making three-in-a-rows.

-Massively increased the learning rate, amount of epochs and overall size of the model.