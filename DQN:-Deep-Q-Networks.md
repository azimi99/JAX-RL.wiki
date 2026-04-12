Arguably, the first deep reinforcement learning algorithm (Correct me if I'm wrong)! It's essentially Q-learning, where we approximate Q values (state, action) using deep neural networks. The network is optimized using the td_error, or the fancier `Huber Loss`.  
It's not clear to me why people use Huber Loss. As of writing this, I was too lazy to dig into it. It's probably numerically more stable (no?). Anyway, DQN has one major limitation, which is its restricted to discrete action spaces. 

Also, why do we perform one update per environment step over a batch? Why not multiple of epochs of batches like PPO? These questions also highlight the limit of my understanding of stochastic optimization principles (haha). Anyways let's go into it

## max Q

The signature sauce of this whole Q-learning fiasco is the **max Q** thing. More explicitly, the greedy action is

$$
a^* = \arg\max_a Q(s,a)
$$

and the policy is

$$
\pi(a \mid s) =
\begin{cases}
1 & \text{if } a = a^* \\
0 & \text{otherwise}
\end{cases}
$$

That is the policy. Pretty simple. Pick the action that makes the Q-value the biggest and call it a day.

Now people will tell you that $\max_a Q(s,a)$ is a good estimate of the state value function. Is it though? Well, yes — but only in a specific case, and this is where people start waving their hands around like they explained something deep.

In general, the value of a state is **not** just the max Q-value. It is the expected Q-value under the policy:

$$
V^\pi(s) := \mathbb{E}_{a \sim \pi(\cdot \mid s)}[Q^\pi(s,a)]
$$

Since we are in a discrete action setting, this becomes

$$
V^\pi(s) := \sum_a \pi(a \mid s) Q^\pi(s,a)
$$

So the state value is really a weighted average over the action-values, where the weights come from the policy.

Now here is the trick. Our policy is not some soft, diplomatic, everybody-gets-a-chance kind of policy. It is greedy. Ruthlessly greedy. It puts all the probability mass on the action with the highest Q-value:

$$
\pi(a^* \mid s) = 1, \qquad \pi(a \mid s) = 0 \text{ for } a \neq a^*
$$

So when you plug that into the state value expression, everything dies except the greedy action:

$$
V^\pi(s) = \sum_a \pi(a \mid s) Q^\pi(s,a) = Q^\pi(s,a^*)
$$

and since

$$
a^* = \arg\max_a Q^\pi(s,a)
$$

we get

$$
V^\pi(s) = \max_a Q^\pi(s,a)
$$

So there you have it. Under a **deterministic greedy policy**, the state value is exactly the maximum action-value.

But this is **not true in general**. If your policy is stochastic, then the state value is a weighted average of the Q-values, not just the biggest one. This equality only shows up because, in Q-learning land, we are obsessed with greed.

So this is the philosophy behind Q-learning, a value-based method: learn the action-values, then act like a complete max-value goblin.

How do we make it deep? Well, that is where the next section comes in.
## Deep Q Networks
It's in the name, just replace Q with $\hat{Q}$, and you're done. It's that easy. Also, pass in some parameters and give it a name like $\theta$; technically, that's also part of the input as well. So a Deep Q network  can be represented using $\hat{Q}(s,a,\theta)$.

In practice, the implementation threw me off in the beginning. Naturally, I'd imagined the input to the neural network to consist of both the state and action. In essence, some form of concatenation of the two. However, in an implementation I've seen, we think of $a$ as the index and the output dimension of the neural network is set to the number of possible values $a$ can take. So in practice, a deep Q network is one that maps from input space $R^n$ to output space $R^m$ where each value in the output space corresponds to $Q(s,a, \theta)$. I think this is a clever trick and works quite well for descrete action spaces. However it seems to be a trick and a less obvious one nevertheless. Too lazy for it right now but someone should try the naive approach of $s \compose a$ to see if that works. '

## Optimizing Deep Q network
A neural network requires a signal to optimize. Either in the form of maximization or minimization. In good old supervised learning, we tend to minimize an error metric. That is the discrepancy between the label and prediction. In reinforcement learning weirdly enough, we do the same essentially. Error metrics are a bit different here; we use bootstrapping to estimate what the value of a state should be versus what we are predicting it to be. Is that maximizing or minimizing? I'll dig into this a bit later. For now, let's talk about the TD error. 

Let's assume the estimate for the value of the current state is some value $\hat{v}$. Ok let's use the bellman equations now:

$$
\hat{v}(s) = \E_\pi[ \hat{Q}(s,a;\theta) \pi(a|s)]
$$

And we know that \pi is a greedy function we talked about previously: ... Incomplete thought will come back to this
### There's a replay buffer
It's just a storage container for data. So essentially, it samples data from the buffer for training and not directly from the environment. It's still online, though technically. I personally am not a fan of all this stupid terminology; that's why we invented math! on policy, off policy, online, model-based, model-free blah blah blah! It doesn't matter! How about I say we take actions by selecting greedily? We sample batches from the replay buffer for the policy. Done! Give it whatever fancy label your heart desires. Maybe my opinion on the matter would change in the future. Who knows!

## Tricks of the trade

Having many parallel environments doesn't help much in DQN. Seems to be an issue with SAC as well. Consulted ChatGPT on this and it suggests it may be due to the i.i.d assumption breaking down. Sampling in parallel injects more correlated data into the buffer. Which brings me to my next point, of why do we even need this to be satisfied in the first place? What's so catastrophic about having correlated labels in my dataset? Is this just a party trick that we accepted to work with neural networks?

