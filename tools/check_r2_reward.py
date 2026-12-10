"""Deterministic fixed-policy R2 audit; not training or periodic eval."""
from __future__ import annotations
import copy
import json
import math
import random
import statistics
from collections import deque
from rl.env import RewardConfig, TetrisEnv


def placement_plan(game):
    """Search rotation, horizontal moves and hard drop using actual game ticks."""
    best = None
    for turns in ((), ('cw',), ('cw','cw'), ('ccw',)):
        for dx in range(-5,6):
            moves = turns + (('left',)*(-dx) if dx < 0 else ('right',)*dx) + ('drop',)
            sim = copy.deepcopy(game)
            for j, action in enumerate(moves):
                if action not in sim.legal_actions(): break
                sim.act(action)
                sim.update(.1)
                if j < len(moves)-1 and (sim.game_over or sim.pieces != game.pieces): break
            else:
                if sim.game_over: continue
                f=sim.board.features()
                value=8*(sim.lines-game.lines)-.51*f['aggregate_height']-.9*f['holes']-.3*f['bumpiness']-.2*f['max_height']
                item=(value,-len(moves),moves)
                if best is None or item>best: best=item
    return deque(best[2] if best else ('drop',))


def run(policy, seed, cap=500):
    env=TetrisEnv(seed=seed,max_steps=cap,gamma=.95, rewards=RewardConfig(game_over_penalty=0., cycle_penalty=0., idle_penalty=0.))
    rng=random.Random(seed+20000000)
    plan=deque(); transitions=[]
    for _ in range(cap):
        legal=env.game.legal_actions()
        if policy=='drop': action='drop'
        elif policy=='rotate': action='cw' if 'cw' in legal else 'noop'
        elif policy=='wait': action='noop'
        elif policy=='random': action=rng.choice(legal)
        elif policy=='heuristic':
            if not plan: plan=placement_plan(env.game)
            action=plan.popleft()
            if action not in legal: action='drop'; plan.clear()
        _,r,term,trunc,info=env.step(action)
        if info['pieces_locked']: plan.clear()
        transitions.append((r-info['reward_shaping'],info['potential_before'],info['potential_after']))
        if term or trunc: break
    result=[]
    for gamma in (.95,.98,.995):
        base=sum(gamma**i*b for i,(b,p,q) in enumerate(transitions))
        shaping=sum(gamma**i*(gamma*q-p) for i,(b,p,q) in enumerate(transitions))
        expected=-3.8+gamma**env.steps*info['potential_after']
        assert math.isclose(expected,shaping,abs_tol=1e-8)
        if gamma==.95: assert math.isclose(base+shaping,env.discounted_reward,abs_tol=1e-8)
        result.append(dict(lines=env.game.lines,pieces=env.game.pieces,steps=env.steps,
                terminated=term,truncated=trunc,raw_reward=sum(b+gamma*q-p for b,p,q in transitions),
                discounted_reward=base+shaping,discounted_task_reward=base,discounted_shaping=shaping))
    return result


def audit():
    result=[]
    for policy in ('drop','rotate','wait','random','heuristic'):
        runs=[run(policy,s) for s in range(400000,400005)]
        for j,gamma in enumerate((.95,.98,.995)):
            rows=[x[j] for x in runs]
            result.append(dict(gamma=gamma,policy=policy,episodes=len(rows),
                **{key:round(statistics.mean(x[key] for x in rows),6) for key in rows[0]}))
    return result

if __name__=='__main__': print(json.dumps(audit(),indent=2))
