import os, sys, time, pickle
import numpy as np
import gymnasium as gym
import text_flappy_bird_gym

def discretize(obs, bins=10, dx_range=(-20,20), dy_range=(-15,15)):
    dx, dy = obs
    dx_bin = np.digitize(dx, np.linspace(dx_range[0], dx_range[1], bins))
    dy_bin = np.digitize(dy, np.linspace(dy_range[0], dy_range[1], bins))
    return (dx_bin, dy_bin)

# Load trained Q-table
with open("q_table_mc.pkl", "rb") as f:
    Q = pickle.load(f)

if __name__ == '__main__':
    env = gym.make('TextFlappyBird-v0', height=15, width=20, pipe_gap=4)
    obs, _ = env.reset()          # ← fix: gymnasium returns (obs, info)

    while True:
        state = discretize(obs)
        action = np.argmax(Q.get(state, [0, 0]))  # greedy; default idle if unseen state

        obs, reward, done, _, info = env.step(action)

        os.system("clear")
        sys.stdout.write(env.render())
        time.sleep(0.2)

        if done:
            break

    env.close()
