"""Deep Q-Network for the existing 8-action headless Tetris environment.

PyTorch is imported only if DQN is selected. Q-Learning and the game do not
require torch. Model files store a versioned state_dict plus scalar metadata and are loaded
with weights_only=True. Never load a teammate's arbitrary pickle/checkpoint.
"""
from __future__ import annotations
import random
from collections import deque

from pathlib import Path

from config import COLS, ROWS
from game import CYCLE_ACTIONS
from pieces import ROTATIONS, SHAPES
from .env import ACTIONS, REWARD_VERSION
from .dqn_config import DQN_ENCODER
from config import LOCK_DELAY, MAX_LOCK_RESETS

KINDS=tuple(SHAPES)
NUMERIC=8
OBS_SIZE=ROWS*COLS*2+len(KINDS)*4+NUMERIC+5+len(CYCLE_ACTIONS)+len(ACTIONS)

def obs_size(encoder):
    if encoder != DQN_ENCODER: raise ValueError("Incompatible DQN encoder")
    return OBS_SIZE
DQN_VERSION='tetris-dqn-mlp-v1'
MAX_DQN_BYTES=8*1024*1024


def vectorize(obs:dict, *, encoder=DQN_ENCODER)->list[float]:
    """Current 453-feature board, timing and legal-action representation."""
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
    result += [obs['gravity_elapsed']/obs['gravity_interval'],obs['lock_elapsed']/LOCK_DELAY,obs['lock_resets']/MAX_LOCK_RESETS,obs['level']/20.,(obs['lines']%10)/10.]
    result += [float(a in obs['cycle_risk']) for a in CYCLE_ACTIONS]
    result += [float(a in obs['legal_actions']) for a in ACTIONS]
    if len(result)!=obs_size(encoder):
        raise AssertionError('Feature count mismatch')
    return result


def make_network(hidden_size:int, *, encoder=DQN_ENCODER):
    import torch
    from torch import nn
    return nn.Sequential(nn.Linear(obs_size(encoder),hidden_size),nn.ReLU(),
                         nn.Linear(hidden_size,hidden_size),nn.ReLU(),
                         nn.Linear(hidden_size,len(ACTIONS)))


class CompactReplay:
    """Memory-efficient replay: float32 NumPy vectors, not Python-float lists.

    Allocates incrementally up to capacity. The public sample API retains the
    original 6-field transition contract for compatibility.
    """
    def __init__(self, capacity: int, *, input_size=OBS_SIZE):
        self.capacity = capacity
        self.input_size = input_size
        self.items = deque(maxlen=capacity)

    def __len__(self):
        return len(self.items)

    def append(self, row):
        import numpy as np
        state, action, reward, successor, terminal, truncated = row
        a = np.asarray(state, dtype=np.float32)
        b = np.asarray(successor, dtype=np.float32)
        if a.shape != (self.input_size,) or b.shape != (self.input_size,):
            raise ValueError('Replay state shape mismatch')
        self.items.append((a, int(action), float(reward), b, bool(terminal), bool(truncated)))

    def sample(self, rng, count: int):
        return rng.sample(self.items, count)

    def export_arrays(self):
        import numpy as np
        n=len(self.items)
        states=np.empty((n, self.input_size),dtype=np.float32)
        next_states=np.empty((n, self.input_size),dtype=np.float32)
        actions=np.empty(n,dtype=np.uint8)
        rewards=np.empty(n,dtype=np.float32)
        terminated=np.empty(n,dtype=np.bool_)
        truncated=np.empty(n,dtype=np.bool_)
        for i,(s,a,r,nxt,term,trunc) in enumerate(self.items):
            states[i],next_states[i]=s,nxt
            actions[i],rewards[i]=a,r
            terminated[i],truncated[i]=term,trunc
        return dict(states=states, next_states=next_states,actions=actions,
                    rewards=rewards,terminated=terminated,truncated=truncated)

    def import_arrays(self,arrays):
        import numpy as np
        expected={'states','next_states','actions','rewards','terminated','truncated'}
        if set(arrays)!=expected:
            raise ValueError('Missing replay arrays')
        n=len(arrays['actions'])
        if n>self.capacity or arrays['states'].shape!=(n,self.input_size) or arrays['next_states'].shape!=(n,self.input_size):
            raise ValueError('Replay capacity or shape mismatch')
        types={'states':np.float32,'next_states':np.float32,'actions':np.uint8,
               'rewards':np.float32,'terminated':np.bool_,'truncated':np.bool_}
        for key,dtype in types.items():
            if arrays[key].dtype!=dtype or arrays[key].shape != ((n,self.input_size) if key in ('states','next_states') else (n,)):
                raise ValueError(f'Invalid replay array {key}')
        if (not np.isfinite(arrays['states']).all() or not np.isfinite(arrays['next_states']).all()
                or not np.isfinite(arrays['rewards']).all() or np.any(arrays['actions']>=len(ACTIONS))):
            raise ValueError('Invalid replay values')
        self.items.clear()
        for i in range(n):
            self.items.append((arrays['states'][i].copy(),int(arrays['actions'][i]),
                               float(arrays['rewards'][i]),arrays['next_states'][i].copy(),
                               bool(arrays['terminated'][i]),bool(arrays['truncated'][i])))


class DQNAgent:
    def __init__(self, *, hidden_size=128, lr=0.001, gamma=0.95, seed=42,
                 buffer_size=10000, batch_size=64, warmup=200,
                 target_update=250, train_frequency=4, device='auto',encoder=DQN_ENCODER):
        import torch
        self.torch=torch
        self.encoder=encoder
        self.input_size=obs_size(encoder)
        if device=='cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA requested but no GPU supported by this PyTorch installation')
        self.device='cuda' if device=='cuda' or (device=='auto' and torch.cuda.is_available()) else 'cpu'
        self.hidden_size=hidden_size
        self.lr=lr
        self.gamma=gamma
        self.rng=random.Random(seed+99_991)
        torch.manual_seed(seed)
        self.online=make_network(hidden_size,encoder=encoder).to(self.device)
        self.target=make_network(hidden_size,encoder=encoder).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=lr)
        self.replay=CompactReplay(buffer_size,input_size=self.input_size)
        self.batch_size=batch_size
        self.warmup=warmup
        self.target_update=target_update
        self.train_frequency=train_frequency
        self.steps=0
        self.updates=0

    def action(self, obs:dict, epsilon:float=0., *, rng=None)->str:
        source=rng if rng is not None else self.rng
        allowed=tuple(obs['legal_actions'])
        if not allowed: raise ValueError('No legal action')
        if source.random()<epsilon:
            return source.choice(allowed)
        with self.torch.no_grad():
            state=self.torch.tensor(vectorize(obs,encoder=self.encoder),dtype=self.torch.float32,device=self.device).unsqueeze(0)
            scores=self.online(state).squeeze(0).tolist()
        eligible=[ACTIONS.index(a) for a in allowed]
        best=max(scores[i] for i in eligible)
        winners=[i for i in eligible if scores[i]==best]
        return ACTIONS[source.choice(winners)]

    def remember(self,obs,action,reward,next_obs,terminated,truncated):
        if action not in ACTIONS:
            raise ValueError('Unknown action')
        self.replay.append((vectorize(obs,encoder=self.encoder),ACTIONS.index(action),float(reward),
                            vectorize(next_obs,encoder=self.encoder),bool(terminated),bool(truncated)))
        self.steps+=1

    def learn(self):
        import torch
        from torch.nn import functional as F
        if (len(self.replay)<max(self.batch_size,self.warmup)
                or self.steps%self.train_frequency):
            return None
        batch=self.replay.sample(self.rng,self.batch_size)
        import numpy as np
        states=torch.from_numpy(np.stack([row[0] for row in batch])).to(self.device)
        actions=torch.tensor([row[1] for row in batch],dtype=torch.long,device=self.device)
        rewards=torch.tensor([row[2] for row in batch],dtype=torch.float32,device=self.device)
        next_states=torch.from_numpy(np.stack([row[3] for row in batch])).to(self.device)
        # For an administrative time-limit truncation, bootstrap is permitted;
        # only a true game-over (terminated) removes the future-value term.
        terminated=torch.tensor([row[4] for row in batch],dtype=torch.float32,device=self.device)
        estimate=self.online(states).gather(1,actions[:,None]).squeeze(1)
        with torch.no_grad():
            next_q=self.target(next_states)
            mask=next_states[:,-len(ACTIONS):].bool()
            next_max=next_q.masked_fill(~mask,-torch.inf).max(dim=1).values
            next_max=torch.where(mask.any(dim=1),next_max,torch.zeros_like(next_max))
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
            self.torch.save({'reward_version': REWARD_VERSION, 'gamma': self.gamma,
                             'weights': self.online.state_dict()}, stream)

    @classmethod
    def load(cls,path:Path,*,hidden_size:int,device='cpu',encoder=None):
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
        # weights_only protects against arbitrary user-defined pickle classes.
        payload=torch.load(path,map_location='cpu',weights_only=True)
        if not isinstance(payload,dict) or set(payload) != {'reward_version','gamma','weights'} or payload['reward_version'] != REWARD_VERSION:
            raise ValueError('Incompatible DQN model: R4 required')
        gamma=payload['gamma']
        if type(gamma) not in (int,float) or not 0 <= gamma <= 1:
            raise ValueError('Invalid saved DQN gamma')
        weights=payload['weights']
        if not isinstance(weights,dict) or not isinstance(weights.get('0.weight'),torch.Tensor) or weights['0.weight'].ndim!=2:
            raise ValueError('Incompatible DQN state_dict')
        if encoder is None:
            encoder=DQN_ENCODER
        if encoder != DQN_ENCODER or weights['0.weight'].shape[1] != OBS_SIZE:
            raise ValueError('Incompatible DQN encoder: 453 features required')
        agent=cls(hidden_size=hidden_size,device=device,encoder=encoder,gamma=gamma)
        if set(weights)!=set(agent.online.state_dict()):
            raise ValueError('Incompatible DQN state_dict')
        expected = agent.online.state_dict()
        for name, tensor in weights.items():
            if (not isinstance(tensor, torch.Tensor)
                    or tensor.shape != expected[name].shape
                    or tensor.dtype != expected[name].dtype):
                raise ValueError('DQN tensor shape or dtype mismatch')
            # Even tensors-only ZIPs can contain NaN/Inf values that would
            # make greedy action selection invalid on a teammate's machine.
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError('DQN weights contain non-finite values')
        agent.online.load_state_dict(weights, strict=True)
        agent.target.load_state_dict(agent.online.state_dict())
        agent.online.eval()
        return agent
