"""Audit R4 versus R3 on identical fixed-policy trajectories; not training."""
import json
import statistics
from tools.check_r3_reward import run


def audit():
    out=[]
    for policy in ('drop','rotate','wait','random','heuristic'):
        runs=[run(policy,s,include_terminal=True) for s in range(400000,400005)]
        # run() preserves R3 reward. At 500 steps a run could top out exactly
        # on the boundary, so inspect the actual terminal flag, not step count.
        for index,gamma in enumerate((.995,.999)):
            rows=[r[index] for r in runs]
            extra=[-6*gamma**(r['steps']-1) if r['terminated'] else 0 for r in rows]
            out.append(dict(policy=policy,gamma=gamma,episodes=len(rows),
                mean_lines=round(statistics.mean(r['lines'] for r in rows),6),
                mean_steps=round(statistics.mean(r['steps'] for r in rows),6),
                terminated_count=sum(r['terminated'] for r in rows),
                mean_discounted_r3=round(statistics.mean(r['discounted_r3'] for r in rows),6),
                mean_discounted_terminal=round(statistics.mean(extra),6),
                mean_discounted_r4=round(statistics.mean(r['discounted_r3']+e for r,e in zip(rows,extra)),6)))
    return out

if __name__=='__main__': print(json.dumps(audit(),indent=2))
