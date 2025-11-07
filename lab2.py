
from typing import Dict, List, Tuple
import numpy as np
import matplotlib.pyplot as plt

class GridWorld:
    def __init__(self, size: int = 4, reward_step: float = -1.0):
        self.size = size
        self.nS = size * size
        self.nA = 4
        self.terminals = {0, self.nS - 1}
        self.reward_step = reward_step
        self.P = self._build_transitions()

    def _build_transitions(self):
        P = {s: {a: [] for a in range(self.nA)} for s in range(self.nS)}
        deltas = [(-1, 0), (0, 1), (1, 0), (0, -1)]  # up, right, down, left
        for s in range(self.nS):
            if s in self.terminals:
                for a in range(self.nA):
                    P[s][a] = [(1.0, s, 0.0, True)]
                continue
            r, c = divmod(s, self.size)
            for a, (dr, dc) in enumerate(deltas):
                nr, nc = r + dr, c + dc
                ns = nr * self.size + nc if 0 <= nr < self.size and 0 <= nc < self.size else s
                done = ns in self.terminals
                reward = 0.0 if done else self.reward_step
                P[s][a] = [(1.0, ns, reward, done)]
        return P

def policy_evaluation(env: GridWorld, policy: np.ndarray, gamma: float = 0.9, theta: float = 1e-8):
    V = np.zeros(env.nS)
    deltas = []
    while True:
        delta = 0.0
        for s in range(env.nS):
            v = V[s]
            new_v = 0.0
            for a in range(env.nA):
                pi = policy[s, a]
                if pi == 0.0: 
                    continue
                for prob, ns, r, done in env.P[s][a]:
                    new_v += pi * prob * (r + gamma * (0.0 if done else V[ns]))
            V[s] = new_v
            delta = max(delta, abs(v - new_v))
        deltas.append(delta)
        if delta < theta:
            break
    return V, deltas

def policy_improvement(env: GridWorld, V: np.ndarray, gamma: float = 0.9):
    policy = np.zeros((env.nS, env.nA))
    for s in range(env.nS):
        q = np.zeros(env.nA)
        for a in range(env.nA):
            for prob, ns, r, done in env.P[s][a]:
                q[a] += prob * (r + gamma * (0.0 if done else V[ns]))
        policy[s, np.argmax(q)] = 1.0
    return policy

def policy_iteration(env: GridWorld, gamma: float = 0.9, theta: float = 1e-8):
    policy = np.ones((env.nS, env.nA)) / env.nA
    all_deltas = []
    while True:
        V, deltas = policy_evaluation(env, policy, gamma=gamma, theta=theta)
        all_deltas.extend(deltas)
        new_policy = policy_improvement(env, V, gamma=gamma)
        if np.array_equal(new_policy, policy):
            return V, policy, all_deltas
        policy = new_policy

def value_iteration(env: GridWorld, gamma: float = 0.9, theta: float = 1e-8):
    V = np.zeros(env.nS)
    deltas = []
    while True:
        delta = 0.0
        for s in range(env.nS):
            v = V[s]
            q = np.zeros(env.nA)
            for a in range(env.nA):
                for prob, ns, r, done in env.P[s][a]:
                    q[a] += prob * (r + gamma * (0.0 if done else V[ns]))
            V[s] = np.max(q)
            delta = max(delta, abs(v - V[s]))
        deltas.append(delta)
        if delta < theta:
            break
    policy = np.zeros((env.nS, env.nA))
    for s in range(env.nS):
        q = np.zeros(env.nA)
        for a in range(env.nA):
            for prob, ns, r, done in env.P[s][a]:
                q[a] += prob * (r + gamma * (0.0 if done else V[ns]))
        policy[s, np.argmax(q)] = 1.0
    return V, policy, deltas

# Run
env = GridWorld()
V_vi, pi_vi, deltas_vi = value_iteration(env)
V_pi, pi_pi, deltas_pi = policy_iteration(env)

# 1) Value Iteration convergence
plt.figure(); plt.plot(deltas_vi)
plt.xlabel("Iteration"); plt.ylabel("Max Bellman Error")
plt.title("Value Iteration Convergence"); plt.tight_layout()
plt.savefig("vi_convergence.png", dpi=150)

# 2) Policy Iteration evaluation convergence
plt.figure(); plt.plot(deltas_pi)
plt.xlabel("Evaluation Sweep"); plt.ylabel("Max ΔV during Evaluation")
plt.title("Policy Iteration – Evaluation Convergence per Sweep"); plt.tight_layout()
plt.savefig("pi_eval_convergence.png", dpi=150)

# 3) Value heatmap
plt.figure()
plt.imshow(V_vi.reshape(4,4)); plt.colorbar()
plt.title("Value Function V* (GridWorld 4x4)"); plt.tight_layout()
plt.savefig("value_function_heatmap.png", dpi=150)

# 4) Greedy policy arrows
arrows = {0: (-1,0), 1:(0,1), 2:(1,0), 3:(0,-1)}
Y = np.arange(4); X = np.arange(4)
XX, YY = np.meshgrid(X, Y); U = np.zeros_like(XX, float); W = np.zeros_like(YY, float)
for r in range(4):
    for c in range(4):
        s = r*4 + c
        a = int(np.argmax(pi_vi[s]))
        dr, dc = arrows[a]; U[r,c] = dc; W[r,c] = -dr
plt.figure(); plt.quiver(XX, YY, U, W); plt.gca().invert_yaxis()
plt.title("Greedy Policy π* (arrows)"); plt.tight_layout()
plt.savefig("greedy_policy_quiver.png", dpi=150)
