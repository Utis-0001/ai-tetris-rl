"""Replay identical primitive fixed-policy trajectories and compare R2/R3 returns.
Not training, not periodic evaluation; the heuristic is an audit control only.
"""
import json
import math
import random
import statistics
from collections import deque
from rl.env import TetrisEnv, RewardConfig
from tools.check_r2_reward import placement_plan


def run(policy, seed, cap=500, *, include_terminal=False):
    env = TetrisEnv(seed=seed, max_steps=cap, gamma=.995, rewards=RewardConfig(game_over_penalty=0.))
    rng = random.Random(seed+20_000_000)
    plan = deque(); rows = []
    for _ in range(cap):
        legal = env.game.legal_actions()
        if policy == 'drop': a='drop'
        elif policy == 'rotate': a='cw' if 'cw' in legal else 'noop'
        elif policy == 'wait': a='noop'
        elif policy == 'random': a=rng.choice(legal)
        else:
            if not plan: plan=placement_plan(env.game)
            a=plan.popleft()
            if a not in legal: a='drop'; plan.clear()
        _, r, term, trunc, i=env.step(a)
        if i['pieces_locked']: plan.clear()
        rows.append((r-i['reward_shaping']-i['reward_efficiency'],i['potential_before'],i['potential_after'],i['reward_efficiency']))
        if term or trunc: break
    results=[]
    for gamma in (.995,.999):
        task=sum(gamma**j*b for j,(b,p,q,c) in enumerate(rows))
        shape=sum(gamma**j*(gamma*q-p) for j,(b,p,q,c) in enumerate(rows))
        eff=sum(gamma**j*c for j,(b,p,q,c) in enumerate(rows))
        assert math.isclose(shape,-3.8+gamma**env.steps*i['potential_after'],abs_tol=1e-8)
        if gamma==.995: assert math.isclose(task+shape+eff,env.discounted_reward,abs_tol=1e-8)
        results.append(dict(gamma=gamma, lines=env.game.lines,pieces=env.game.pieces,steps=env.steps,cycle_revisits=env.cycle_count,idle_no_progress=env.idle_count,discounted_r2=task+shape,discounted_r3=task+shape+eff,discounted_efficiency=eff,discounted_base_task=task))
    if include_terminal:
        for row in results:
            row['terminated'] = term
    return results


def audit():
    out=[]
    for policy in ('drop','rotate','wait','random','heuristic'):
        runs=[run(policy,s) for s in range(400000,400005)]
        for index in range(2):
            rows=[r[index] for r in runs]
            out.append(dict(policy=policy,episodes=len(rows),**{k:round(statistics.mean(r[k] for r in rows),6) for k in rows[0]}))
    return out

if __name__=='__main__': print(json.dumps(audit(),indent=2))
