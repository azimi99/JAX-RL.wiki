Lambda Labs sucks. No GPU availability.

Runpod is excellent so far. Lots of variety of GPUs. Easy-to-use interface and easy-to-start pods! Woohoo!
I feel like I'm obligated to advertise for them: https://www.runpod.io/

Saving this command to run jobs in parallel:
```
parallel -j 2 \
'XLA_PYTHON_CLIENT_PREALLOCATE=false python train.py --env={1} --seed={2} > logs_{1}_seed_{2}.log 2>&1' \
::: CartPole-v1 LunarLander-v3 \
::: 0 1 2 3 4
```
