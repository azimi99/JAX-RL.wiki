Arguebly the first deep reinforcement learning algorithm (Correct me if I'm wrong!). It's essentially Q-learning, where we approximate Q values (state, action) using deep neural networks. The network is optimized using the td_error, or the fancier `Huber Loss`.  
It's not clear to me why people use Huber Loss. As of writing this, I was too lazy to dig into it. It's probably numerically more stable (no?). Anyway, DQN has one major limitation, which is its restricted to discrete action spaces. 

Also, why do we perform one update per environment step over a batch? Why not multiple of epochs of batches like PPO? These questions also highlight the limit of my understanding of stochastic optimization principles (haha). 

TODO: dive more into the math
