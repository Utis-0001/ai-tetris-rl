"""DQN Training Lab worker engine: same TetrisEnv, reward and seed convention.

No pygame, no model import during Q-Learning sessions. This module is loaded
only by the DQN branch of the child worker process.
"""
from __future__ import annotations
import csv
import hashlib
import json
import random
import zipfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .dqn import DQNAgent, DQN_VERSION
from .lab_artifacts import publish_run
from .experiment_metadata import training_provenance
from .dqn_config import DQN_ENCODER
from .diagnostics import EpisodeTracker
from .env import ACTIONS, TetrisEnv
from .run_policy_ablation import ACTION_FIELDS, EPISODE_FIELDS
from .run_q_learning import _episode_summary, _metrics

TRAIN_COLUMNS = ('episode','environment_seed','epsilon','score','lines','pieces','steps',
                 'total_reward','terminated','truncated','gradient_updates',
                 'replay_size','mean_loss')


def _csv(path,cols,rows):
    with path.open('x',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def run_dqn(settings,run_id: str,*,root:Path,emit,frame_stream_class,parent=None):
    from .dqn_config import DQNOptions
    if not run_id.startswith('lab_') or not all(c.isalnum() or c=='_' for c in run_id):
        raise ValueError('Unsafe DQN run id')
    opt=settings.dqn_options()
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    stage=root/f'.pending_{run_id}'
    final=root/run_id
    if final.exists() or stage.exists():
        raise FileExistsError('DQN training run path not available')
    if stage.is_symlink():
        raise ValueError('Linked training run folder not allowed')
    stage.mkdir(exist_ok=False)
    # Thread control is process-local (this is the training child).
    import torch
    torch.set_num_threads(1)
    encoder=parent.summary['encoder'] if parent else DQN_ENCODER
    agent=DQNAgent(encoder=encoder,hidden_size=opt.dqn_hidden_size,lr=opt.dqn_lr,
                   gamma=opt.gamma,seed=opt.seed,buffer_size=opt.dqn_buffer_size,
                   batch_size=opt.dqn_batch_size,warmup=opt.dqn_warmup,
                   target_update=opt.dqn_target_update,
                   train_frequency=opt.dqn_train_frequency,device=opt.dqn_device)
    if parent is not None:
        prior_opts = __import__('rl.dqn_config', fromlist=['dqn_options_from_saved']).dqn_options_from_saved(
            parent.summary['training_config'])
        if opt.dqn_hidden_size != prior_opts.dqn_hidden_size:
            raise ValueError('DQN hidden layer size must match parent model')
        saved = DQNAgent.load(parent.model_file, hidden_size=opt.dqn_hidden_size, device='cpu',encoder=encoder)
        # Warm start ONLY neural weights. Adam moments, replay and RNG reset.
        agent.online.load_state_dict(saved.online.state_dict())
        agent.target.load_state_dict(saved.online.state_dict())
        agent.online.train()
    train=[]
    emit('started',variants=['DQN'],episodes_per_policy=opt.episodes,
         total_train_episodes=opt.episodes,completed=0)
    emit('phase',phase='train',policy='DQN',message=f'Training DQN on {agent.device}')
    viewer=frame_stream_class(settings.speed,frame_dt=opt.frame_dt) if settings.visualize else None
    env=TetrisEnv(frame_dt=opt.frame_dt,max_steps=opt.max_steps,
                  **({'rewards':parent.reward} if parent else {}),
                  **({'piece_randomizer':parent.piece_randomizer} if parent else {}))
    for i in range(opt.episodes):
        seed=opt.seed+i
        obs,_=env.reset(seed=seed)
        epsilon=opt.epsilon_at(i)
        total=0.
        losses=[]
        while True:
            action=agent.action(obs,epsilon=epsilon)
            next_obs,reward,terminated,truncated,info=env.step(action)
            agent.remember(obs,action,reward,next_obs,terminated,truncated)
            loss=agent.learn()
            if loss is not None:
                losses.append(loss)
            if viewer is not None and i%settings.watch_every==0:
                viewer.show(env.game,policy='DQN',phase='train',
                            episode=i+1,action=action,epsilon=epsilon)
            obs=next_obs
            total+=reward
            if terminated or truncated:
                row=_episode_summary(episode=(parent.prior_episodes if parent else 0)+i+1,
                                     seed=seed,env=env,reward=total,
                                     terminated=terminated,truncated=truncated)
                row.update(epsilon=round(epsilon,6),gradient_updates=agent.updates,
                           replay_size=len(agent.replay),
                           mean_loss=round(sum(losses)/len(losses),6) if losses else 0.)
                train.append(row)
                emit('progress',phase='train',policy='DQN',episode=i+1,total=opt.episodes,
                     completed=i+1,total_train_episodes=opt.episodes,
                     score=row['score'],lines=row['lines'],reward=row['total_reward'],
                     epsilon=epsilon,states=agent.updates,
                     loss=row['mean_loss'],replay_size=len(agent.replay))
                break
    emit('phase',phase='eval',policy='DQN',message='Evaluating DQN (weights frozen)')
    eval_rows=[]
    action_counts=Counter()
    invalid_counts=Counter()
    before_updates=agent.updates
    for i in range(opt.eval_episodes):
        seed=opt.eval_seed+i
        obs,_=env.reset(seed=seed)
        rng=random.Random(seed+20_000_000)
        tracker=EpisodeTracker(policy='dqn',rewards=env.rewards)
        while True:
            action=agent.action(obs,epsilon=0.,rng=rng)
            obs,reward,terminated,truncated,info=env.step(action)
            if viewer is not None and i==0:
                viewer.show(env.game,policy='DQN',phase='eval',episode=i+1,action=action)
            tracker.observe(action,reward=reward,info=info,obs_after=obs,
                            terminated=terminated,state_known=True,greedy_tied=False)
            if terminated or truncated:
                row=tracker.row(i+1,seed,env.game.score,env.game.lines,env.game.pieces,
                                terminated,truncated)
                eval_rows.append({'variant':'DQN',**row})
                action_counts.update(tracker.action_counts)
                invalid_counts.update(tracker.invalid_counts)
                break
    assert agent.updates==before_updates,'Evaluation modified DQN weights'
    eval_metrics=_metrics(eval_rows)
    # Diagnostic rows are in the same schema as Q-Learning policy evaluations.
    eval_metrics['mean_total_reward']=eval_metrics['mean_reward']
    counts_total=sum(action_counts.values())
    action_rows=[dict(variant='DQN',action=action,count=action_counts[action],
                      percentage=round(100*action_counts[action]/counts_total,4) if counts_total else 0.,
                      invalid_count=invalid_counts[action]) for action in ACTIONS]
    emit('eval_result',policy='DQN',score=eval_metrics['mean_score'],
         lines=eval_metrics['mean_lines'],reward=eval_metrics['mean_total_reward'])
    emit('phase',phase='export',policy='DQN',message='Exporting DQN weights and ZIP')
    # Exchange ZIP contains only final model and metrics, never optimizer/replay.
    agent.save(stage/'model_DQN.pt')
    _csv(stage/'train_episodes_DQN.csv',TRAIN_COLUMNS,train)
    _csv(stage/'evaluation_episodes.csv',EPISODE_FIELDS,eval_rows)
    _csv(stage/'action_counts.csv',ACTION_FIELDS,action_rows)
    runtime = training_provenance(algorithm='dqn',encoder=encoder)
    if parent is not None:
        from .env import LEGACY_REWARD_VERSION
        runtime['reward_version'] = (parent.summary.get('runtime') or {}).get('reward_version', LEGACY_REWARD_VERSION)
        runtime['reward_new_holes_column'] = ('R1 combined bounded placement adjustment' if parent.reward.bounded_quality else 'Legacy new hole penalty only')
        runtime['reward_config'] = asdict(parent.reward)
        runtime['piece_randomizer'] = parent.piece_randomizer
    summary=dict(experiment='tetris-stage5-dqn-v1',
                 interface='in_game_training_lab_v1',algorithm='deep_q_network',
                 encoder=encoder,mode='continue' if parent else 'train',variants=['DQN'],
                 training_config=asdict(opt),lab_config=asdict(settings),
                 train_results={'DQN':_metrics(train)},results={'DQN':eval_metrics},
                 neural_network=dict(type='mlp',input_features=agent.input_size,
                                     hidden_size=opt.dqn_hidden_size,actions=len(ACTIONS)),
                 model_format='torch_state_dict_weights_only',
                 device_used=agent.device,gradient_updates=agent.updates,
                 runtime=runtime,
                 interpretation='independent_dqn_training_same_tetris_reward_and_action_space')
    runtime['action_masking'] = encoder == DQN_ENCODER
    if parent is not None:
        summary['continuation'] = parent.lineage(opt.episodes)
        summary['warm_start'] = 'weights only; fresh optimizer, replay buffer and RNG'
    (stage/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,
                                                  allow_nan=False)+'\n',encoding='utf-8')
    publish_run(stage,final,run_id)
    emit('done',run_id=run_id,directory=str(final),zip=str(final/f'{run_id}.zip'),
         summary={'DQN':eval_metrics})
    return final
