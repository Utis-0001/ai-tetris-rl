"""Deep Q-Network for the existing 8-action headless Tetris environment.

PyTorch is imported only if DQN is selected. Q-Learning and the game do not
require torch. Model files store a state_dict (tensors only) and are loaded
with weights_only=True. Never load a teammate's arbitrary pickle/checkpoint.
"""
from __future__ import annotations
import random
from collections import deque
from pathlib import Path

from config import COLS, ROWS
from pieces import ROTATIONS, SHAPES
from .env import ACTIONS

KINDS=tuple(SHAPES)
NUMERIC=8
OBS_SIZE=ROWS*COLS*2+len(KINDS)*4+NUMERIC
DQN_VERSION='tetris-dqn-mlp-v1'
MAX_DQN_BYTES=8*1024*1024


def vectorize(obs:dict)->list[float]:
    """Pure Python, stable 436-feature board+active-piece representation."""
    board=obs['board']
    if len(board)!=ROWS or any(len(row)!=COLS for row in board):
        raise ValueError('Unexpected Tetris board shape')
    occupied=[float(cell is not None) for row in board for cell in row]
    active=[0.]* (ROWS*COLS)
    kind=obs['piece']
    if kind not in KINDS:
        raise ValueError('Unknown piece kind')
    for dx,dy in ROTATIONS[kind][int(obs['rotation'])]:
        x,y=obs['x']+dx,obs['y']+dy
        if 0<=x<COLS and 0<=y<ROWS:
            active[y*COLS+x]=1.
    onehots=[]
    for piece in (kind,obs.get('hold'),*(list(obs.get('next',()))[:2]+[None]*2)[:2]):
        onehots.extend(float(piece==candidate) for candidate in KINDS)
    extra=[
        float(obs['x'])/COLS,float(obs['y'])/ROWS,float(obs['rotation'])/3.,
        float(bool(obs.get('hold_used'))),
        float(obs.get('aggregate_height',0))/(ROWS*COLS),
        float(obs.get('holes',0))/(ROWS*COLS),
        float(obs.get('bumpiness',0))/(ROWS*COLS),
        float(obs.get('max_height',0))/ROWS,
    ]
    result=occupied+active+onehots+extra
    if len(result)!=OBS_SIZE:
        raise AssertionError(f'Feature count mismatch {len(result)} != {OBS_SIZE}')
    return result


def make_network(hidden_size:int):
    import torch
    from torch import nn
    return nn.Sequential(nn.Linear(OBS_SIZE,hidden_size),nn.ReLU(),
                         nn.Linear(hidden_size,hidden_size),nn.ReLU(),
                         nn.Linear(hidden_size,len(ACTIONS)))


class DQNAgent:
    def __init__(self, *, hidden_size=128, lr=0.001, gamma=0.95, seed=42,
                 buffer_size=10000, batch_size=64, warmup=200,
                 target_update=250, train_frequency=4, device='auto'):
        import torch
        self.torch=torch
        if device=='cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA requested but no GPU supported by this PyTorch installation')
        self.device='cuda' if device=='cuda' or (device=='auto' and torch.cuda.is_available()) else 'cpu'
        self.hidden_size=hidden_size
        self.lr=lr
        self.gamma=gamma
        self.rng=random.Random(seed+99_991)
        torch.manual_seed(seed)
        self.online=make_network(hidden_size).to(self.device)
        self.target=make_network(hidden_size).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=lr)
        self.replay=deque(maxlen=buffer_size)
        self.batch_size=batch_size
        self.warmup=warmup
        self.target_update=target_update
        self.train_frequency=train_frequency
        self.steps=0
        self.updates=0

    def action(self, obs:dict, epsilon:float=0., *, rng=None)->str:
        source=rng if rng is not None else self.rng
        if source.random()<epsilon:
            return source.choice(ACTIONS)
        with self.torch.no_grad():
            state=self.torch.tensor(vectorize(obs),dtype=self.torch.float32,device=self.device).unsqueeze(0)
            scores=self.online(state).squeeze(0).tolist()
        best=max(scores)
        winners=[i for i,val in enumerate(scores) if val==best]
        return ACTIONS[source.choice(winners)]

    def remember(self,obs,action,reward,next_obs,terminated,truncated):
        if action not in ACTIONS:
            raise ValueError('Unknown action')
        self.replay.append((vectorize(obs),ACTIONS.index(action),float(reward),
                            vectorize(next_obs),bool(terminated),bool(truncated)))
        self.steps+=1

    def learn(self):
        import torch
        from torch.nn import functional as F
        if (len(self.replay)<max(self.batch_size,self.warmup)
                or self.steps%self.train_frequency):
            return None
        batch=self.rng.sample(self.replay,self.batch_size)
        states=torch.tensor([row[0] for row in batch],dtype=torch.float32,device=self.device)
        actions=torch.tensor([row[1] for row in batch],dtype=torch.long,device=self.device)
        rewards=torch.tensor([row[2] for row in batch],dtype=torch.float32,device=self.device)
        next_states=torch.tensor([row[3] for row in batch],dtype=torch.float32,device=self.device)
        # For an administrative time-limit truncation, bootstrap is permitted;
        # only a true game-over (terminated) removes the future-value term.
        terminated=torch.tensor([row[4] for row in batch],dtype=torch.float32,device=self.device)
        estimate=self.online(states).gather(1,actions[:,None]).squeeze(1)
        with torch.no_grad():
            next_max=self.target(next_states).max(dim=1).values
            target=rewards+self.gamma*(1.-terminated)*next_max
        loss=F.smooth_l1_loss(estimate,target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(),10.)
        self.optimizer.step()
        self.updates+=1
        if self.updates%self.target_update==0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self,path:Path):
        path=Path(path)
        with path.open('xb') as stream:
            self.torch.save(self.online.state_dict(),stream)

    @classmethod
    def load(cls,path:Path,*,hidden_size:int,device='cpu'):
        import torch
        path=Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size>MAX_DQN_BYTES:
            raise ValueError('Invalid DQN weight file')
        # A torch state_dict is itself a ZIP; reject dangerous nested sizes before loading.
        import zipfile
        if not zipfile.is_zipfile(path):
            raise ValueError('DQN weights must be in PyTorch ZIP state_dict format')
        with zipfile.ZipFile(path) as checkpoint_zip:
            entries=checkpoint_zip.infolist()
            if len(entries)>48 or sum(e.file_size for e in entries)>MAX_DQN_BYTES*3:
                raise ValueError('DQN internal tensor data exceed limits')
        agent=cls(hidden_size=hidden_size,device=device)
        # weights_only protects against arbitrary user-defined pickle classes.
        weights=torch.load(path,map_location='cpu',weights_only=True)
        if not isinstance(weights,dict) or set(weights)!=set(agent.online.state_dict()):
            raise ValueError('Incompatible DQN state_dict')
        for name,tensor in weights.items():
            if not isinstance(tensor,torch.Tensor) or tensor.shape!=agent.online.state_dict()[name].shape:
                raise ValueError('DQN tensor shape mismatch')
        agent.online.load_state_dict(weights,strict=True)
        agent.target.load_state_dict(agent.online.state_dict())
        agent.online.eval()
        return agent
