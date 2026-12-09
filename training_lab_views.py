"""Pygame-only Training Lab presentation layer.

Contains drawing and layout, not training, persistence or model updates.
The concrete TrainingLabUI class owns navigation and model actions.
"""
from __future__ import annotations

import pygame
from config import COLS, ROWS
from renderer import BG, PANEL, TEXT, MUTED, GRID
from rl.training_lab_core import completed_lab_runs
from rl.model_archive import archived_models
from rl.lab_archives import IMPORT_INBOX

ACCENT = (96, 165, 250)
GOLD = (245, 204, 68)
FIELDS = (
    (('episodes', 'Training episodes (max 100000)'), ('eval_episodes', 'Test episodes')),
    (('alpha', 'Alpha (learning rate)'), ('gamma', 'Gamma (discount)')),
    (('epsilon_start', 'Epsilon start'), ('epsilon_end', 'Epsilon end')),
    (('epsilon_decay_episodes', 'Epsilon decay episodes'), ('seed', 'Training seed')),
    (('eval_seed', 'Evaluation seed'), ('watch_every', 'Show every N episodes')),
    (('speed', 'Playback speed (0.5-64x)'),),
)


DQN_FIELDS = (
    (('episodes','Training episodes (max 100000)'),('eval_episodes','Test episodes')),
    (('dqn_lr','Network learning rate'),('gamma','Discount factor')),
    (('epsilon_start','Epsilon start'),('epsilon_end','Epsilon end')),
    (('epsilon_decay_episodes','Epsilon decay episodes'),('seed','Training seed')),
    (('eval_seed','Evaluation seed'),('dqn_batch_size','Replay batch size')),
    (('watch_every','Show every N episodes'),('speed','Playback speed (0.5-64x)')),
)
DQN_ADVANCED_FIELDS = (
    (('dqn_buffer_size','Replay buffer capacity'),('dqn_warmup','Warmup steps')),
    (('dqn_target_update','Target update (gradients)'),('dqn_train_frequency','Learn every N steps')),
    (('dqn_hidden_size','Hidden units (64/128/256)'),
    ),
)



class TrainingLabViews:
    def _draw_library(self):
        self.app.title('AI TETRIS - MY MODELS',
                       'Create a model first. Train, import, export or replay inside the game.')
        self.input_rects = {}
        runs = completed_lab_runs(limit=1000)
        if not runs:
            self._text('No trained models yet.', 500, 218, center=True, color=ACCENT)
            self._text('Choose NEW MODEL to train, or IMPORT ZIP to load teammate results.',
                       500, 259, center=True, color=MUTED, small=True)
            self._text('Existing Stage 3 research models are not automatically imported.',
                       500, 291, center=True, color=MUTED, small=True)
        else:
            total_pages = (len(runs) + 5) // 6
            self.catalog_page = max(0, min(self.catalog_page, total_pages - 1))
            self._text(f'SAVED MODELS ({len(runs)} total; page {self.catalog_page+1}/{total_pages})',
                       92, 128, color=ACCENT)
            for index, entry in enumerate(runs[self.catalog_page * 6:self.catalog_page * 6+6]):
                y = 174 + index * 62
                pygame.draw.rect(self.app.screen, PANEL, (90, y, 815, 54), border_radius=7)
                name = entry['model_name']
                if len(name) > 29:
                    name = name[:26] + '...'
                self._text(name, 105, y + 15)
                origin = 'Imported' if entry['folder'].name.startswith('lab_import_') else 'Local'
                algorithm = 'DQN' if entry['algorithm'] == 'dqn' else 'Q-Learning'
                self._text(f'{algorithm} / {origin}', 500, y + 18, small=True, color=MUTED)
                self._button('Open', 757, y + 6, 132, 42,
                             lambda folder=entry['folder']: self.load_saved_run(folder))
            if total_pages > 1:
                self._button('Prev', 90, 555, 140, 38,
                             lambda: setattr(self, 'catalog_page', max(0, self.catalog_page-1)),
                             disabled=self.catalog_page == 0)
                self._button('Next', 765, 555, 140, 38,
                             lambda: setattr(self, 'catalog_page', min(total_pages-1, self.catalog_page+1)),
                             disabled=self.catalog_page >= total_pages-1)
        self._text('New models start fresh. Completed models can be extended; stopped runs cannot resume.',
                   500, 570, center=True, color=MUTED, small=True)
        self._button('+ New Model', 65, 605, 208, 49, self.create_new_model)
        self._button('Import ZIP', 294, 605, 208, 49, self.show_import)
        self._button('Archived Models', 522, 605, 208, 49, self.show_archived)
        self._button('Back to Lobby', 750, 605, 208, 49, self.back)


    def _draw_archived(self):
        self.app.title('AI TETRIS - ARCHIVED MODELS',
                       'Archived models are hidden, not permanently deleted. Restore here.')
        self.input_rects = {}
        entries = archived_models()
        total_pages = max(1, (len(entries) + 5) // 6)
        self.catalog_page = max(0, min(self.catalog_page, total_pages - 1))
        self._text(f'ARCHIVED MODELS ({len(entries)} total; page {self.catalog_page + 1}/{total_pages})',
                   92, 128, color=ACCENT)
        if not entries:
            self._text('No archived models.', 500, 278, center=True, color=MUTED)
        else:
            for index, entry in enumerate(entries[self.catalog_page * 6:self.catalog_page * 6+6]):
                y = 174 + index * 62
                pygame.draw.rect(self.app.screen, PANEL, (90, y, 815, 54), border_radius=7)
                name = entry['model_name']
                self._text(name[:30] + ('...' if len(name) > 30 else ''), 105, y+15)
                algorithm = 'DQN' if entry['algorithm'] == 'dqn' else 'Q-Learning'
                self._text(algorithm, 560, y+18, small=True, color=MUTED)
                self._button('Restore', 757, y+6, 132, 42,
                             lambda folder=entry['folder']: self.restore_archived(folder))
        if total_pages > 1:
            self._button('Prev', 90, 555, 140, 38,
                         lambda: setattr(self, 'catalog_page', max(0, self.catalog_page-1)),
                         disabled=self.catalog_page == 0)
            self._button('Next', 765, 555, 140, 38,
                         lambda: setattr(self, 'catalog_page', min(total_pages-1, self.catalog_page+1)),
                         disabled=self.catalog_page >= total_pages-1)
        self._button('Back to Models', 90, 605, 385, 49, self.back_setup)
        self._button('Back to Lobby', 521, 605, 385, 49, self.back)


    def _draw_import(self):
        self.app.title('AI TETRIS - IMPORT MODEL',
                       'Only verified Training Lab ZIPs are accepted; originals stay untouched.')
        self.input_rects = {}
        self._text('IMPORT INBOX', 92, 135, color=ACCENT)
        self._text('Place teammate ZIPs into the training_imports folder, or use Browse ZIP.',
                   92, 170, small=True, color=MUTED)
        files = sorted((p for p in IMPORT_INBOX.glob('*.zip') if p.is_file() and not p.is_symlink()),
                       key=lambda p: p.stat().st_mtime, reverse=True)[:6] if IMPORT_INBOX.is_dir() else []
        if not files:
            self._text('No ZIP files in import inbox yet.', 500, 292, center=True, color=MUTED)
        else:
            for i, path in enumerate(files):
                y = 218 + i * 58
                pygame.draw.rect(self.app.screen, PANEL, (90, y, 815, 49), border_radius=7)
                name = path.name if len(path.name) <= 51 else path.name[:48] + '...'
                self._text(name, 105, y+13, small=True)
                self._button('Import', 760, y+4, 128, 41,
                             lambda p=path: self.import_archive(p))
        self._button('Browse ZIP', 90, 608, 246, 48, self.browse_import)
        self._button('Open Import Folder', 376, 608, 247, 48, self.open_import_folder)
        self._button('Back to Models', 663, 608, 246, 48, self.back_setup)


    def _draw_new_model(self):
        self.app.title('AI TETRIS - CREATE MODEL',
                       'Choose the algorithm first, then configure its hyperparameters.')
        self._text('MODEL NAME', 93, 190, color=ACCENT, small=True)
        rect = pygame.Rect(93, 228, 812, 45)
        self.input_rects = {'model_name': rect}
        pygame.draw.rect(self.app.screen, (40, 55, 76) if self.active_field == 'model_name' else PANEL,
                         rect, border_radius=6)
        pygame.draw.rect(self.app.screen, ACCENT if self.active_field == 'model_name' else GRID,
                         rect, 2 if self.active_field == 'model_name' else 1, border_radius=6)
        display_name = self.model_name + (self.composition or '')
        if len(display_name) > 36:
            display_name = '...' + display_name[-33:]
        self._text(display_name + ('|' if self.active_field == 'model_name' else ''), 104, 240)
        self._text('ALGORITHM', 93, 317, color=ACCENT, small=True)
        self._button('Q-Learning', 93, 345, 385, 57,
                     lambda: self.choose_algorithm('q_learning'),
                     selected=self.algorithm == 'q_learning')
        self._button('DQN (Deep Q-Network)', 520, 345, 385, 57,
                     lambda: self.choose_algorithm('dqn'),
                     selected=self.algorithm == 'dqn')
        self._text('Model creation makes a configuration draft only.', 94, 436, color=MUTED)
        self._text('A trained model file is saved only after training completes.',
                   94, 470, color=MUTED)
        self._button('Next: Parameters', 93, 592, 385, 47, self.continue_new_model)
        self._button('Back to Models', 520, 592, 385, 47, self.back_setup)


    def _draw_parameters(self):
        dqn = self.algorithm == 'dqn'
        self.app.title('AI TETRIS - DQN PARAMETERS' if dqn
                       else 'AI TETRIS - Q-LEARNING PARAMETERS',
                       f'Model: {self.model_name} | '+('Add episodes to saved weights' if self.continue_parent_run else 'Configure before training'))
        self._text(('ADD EPISODES TO SAVED MODEL' if self.continue_parent_run else
                    'DEEP Q-NETWORK' if dqn else 'ADVANCED Q-LEARNING STRATEGY'),
                   92, 119, color=ACCENT, small=True)
        toggle = ('Advanced DQN: ON' if self.advanced else 'Advanced DQN: OFF') if dqn else (
            'Advanced: ON' if self.advanced else 'Advanced: OFF')
        self._button(toggle, 89, 137, 300, 42,
                     lambda: setattr(self,'advanced',not self.advanced),selected=self.advanced)
        if not dqn and self.advanced:
            for index, (policy, label) in enumerate((('B0','B0'),('B1','B1'),
                                                      ('B2','B2'),('ALL','Compare'))):
                self._button(label,404+index*126,137,115,42,
                             lambda p=policy:setattr(self,'policy',p),
                             selected=self.policy==policy)
        elif dqn:
            self._text('Neural network / Experience Replay / Target Network',
                       418,147,color=MUTED,small=True)
        else:
            self._text(f'Q-Learning policy: {self.policy}',432,148,color=MUTED,small=True)
        fields = (DQN_ADVANCED_FIELDS if self.advanced else DQN_FIELDS) if dqn else FIELDS
        self.input_rects={}
        for row,entries in enumerate(fields):
            y=197+row*63
            for col,(name,label) in enumerate(entries):
                x=93+col*453
                self._text(label,x,y,color=MUTED,small=True)
                rect=pygame.Rect(x,y+20,385,35)
                self.input_rects[name]=rect
                pygame.draw.rect(self.app.screen,
                                 (40,55,76) if self.active_field==name else PANEL,
                                 rect,border_radius=6)
                pygame.draw.rect(self.app.screen,
                                 ACCENT if self.active_field==name else GRID,
                                 rect,2 if self.active_field==name else 1,border_radius=6)
                self._text(self.values[name]+('|' if self.active_field==name else ''),
                           x+12,y+26)
        if dqn and self.advanced:
            order=('auto','cpu','cuda')
            current=self.values.get('dqn_device','auto')
            self._button(f'Device: {current.upper()}',90,409,320,42,
                         lambda: self.values.__setitem__('dqn_device',order[
                             (order.index(self.values.get('dqn_device','auto'))+1)%3]))
            self._text('AUTO uses CUDA when PyTorch detects a compatible GPU.',
                       430,422,color=MUTED,small=True)
            self._text('CPU is recommended for initial validation.',
                       95,482,color=MUTED,small=True)
        self._button('Visual preview: ON' if self.visualize else 'Visual preview: OFF',
                     90,588,316,40,
                     lambda: setattr(self,'visualize',not self.visualize),
                     selected=self.visualize)
        self._button('Back to Models',548,588,357,40,self.back_setup)
        self._button('Continue Training' if self.continue_parent_run else 'Start Training',
                     90,644,376,39,self.start)
        self._button('Back to Lobby',547,644,358,39,self.back)


    def _draw_setup(self):
        if self.setup_page == 'library':
            self._draw_library()
        elif self.setup_page == 'new':
            self._draw_new_model()
        elif self.setup_page == 'import':
            self._draw_import()
        elif self.setup_page == 'archive':
            self._draw_archived()
        else:
            self._draw_parameters()


    def _draw_board(self):
        frame = self.last_frame
        x, y, size = 85, 147, 22
        pygame.draw.rect(self.app.screen, (8,12,20), (x,y,COLS*size,ROWS*size))
        if frame:
            board = frame.get('board', [])
            if len(board) == ROWS and all(isinstance(row,list) and len(row)==COLS for row in board):
                for r,row in enumerate(board):
                    for c,kind in enumerate(row):
                        pygame.draw.rect(self.app.screen, GRID, (x+c*size,y+r*size,size,size), 1)
                        if kind:
                            self.app.ui.block(x+c*size,y+r*size,kind,size)
                kind = frame.get('kind')
                if kind:
                    for c,r in frame.get('ghost', []):
                        if 0 <= c < COLS and 0 <= r < ROWS:
                            self.app.ui.block(x+c*size,y+r*size,kind,size,True)
                    for c,r in frame.get('active', []):
                        if 0 <= c < COLS and 0 <= r < ROWS:
                            self.app.ui.block(x+c*size,y+r*size,kind,size)
        else:
            for r in range(ROWS):
                for c in range(COLS):
                    pygame.draw.rect(self.app.screen, GRID, (x+c*size,y+r*size,size,size), 1)
            self._text('Waiting for sample', x+110, y+160, center=True, small=True, color=MUTED)
        self._text('Actual AI gameplay', x+110, y-24, center=True, color=ACCENT, small=True)
        if frame:
            self._text(f"{frame.get('policy','')}  {frame.get('phase','').upper()}  Action: {frame.get('action','')}",
                       75, 605, small=True)
            self._text(f"Score: {frame.get('score',0)}   Lines: {frame.get('lines',0)}   Pieces: {frame.get('pieces',0)}",
                       75, 626, small=True)


    def _draw_monitor(self):
        self.app.title('AI TETRIS - TRAINING LAB',
                       'Training stays headless; sampled steps display here in the same window')
        self._draw_board()
        x = 365
        self._text('RUN STATUS', x, 140, color=ACCENT)
        self._text(f'Model: {self.model_name[:38]} ({self.algorithm or "Q-Learning"})',
                   x, 118, color=MUTED, small=True)
        self._text(self.phase or ('Training finished' if self.status == 'done' else 'Starting...'),
                   x, 176)
        p = self.progress
        if p:
            done, total = p.get('completed',0), max(1,p.get('total_train_episodes',1))
            self._text(f'Train episodes: {done} / {total}', x, 214)
            pygame.draw.rect(self.app.screen, GRID, (x,248,540,12), border_radius=6)
            pygame.draw.rect(self.app.screen, ACCENT, (x,248,int(540*min(1,done/total)),12),
                             border_radius=6)
            self._text(f"Strategy: {p.get('policy','')}    Epsilon: {p.get('epsilon',0):.3f}", x, 285)
            self._text(f"Last score: {p.get('score',0)}    Lines: {p.get('lines',0)}", x, 319)
            detail = (f'Gradient updates: {p.get("states",0)}   Loss: {p.get("loss",0):.4f}'
                      if self.algorithm == 'dqn' else f'Q states: {p.get("states",0)}')
            self._text(f"Last reward: {p.get('reward',0):.3f}   {detail}",x,353)
        else:
            self._text('Training episodes will appear here.', x, 215, color=MUTED)
        self._text(f"Sample playback: {self.values['speed']}x every {self.values['watch_every']} episodes",
                   x, 401, color=MUTED, small=True)
        self._text('Real training and evaluation use fixed frame_dt = 0.1s.', x, 426, color=MUTED, small=True)
        if self.job:
            self._text(f'Run ID: {self.job.run_id}', x, 460, small=True)
        self._draw_live_reward()
        if self.status == 'running':
            self._button('CONFIRM STOP' if self.stop_confirm else 'Stop training',
                         366, 565, 260, 46, self.stop)
            self._button('Back (disabled)', 649, 565, 255, 46, self.back, disabled=True)
        elif self.status == 'cancelled' or self.status == 'error':
            self._button('Back to settings', 365, 565, 260, 46, self.reset_to_setup)
            self._button('Back to Lobby', 649, 565, 255, 46, self.back)


    def _draw_done(self):
        saved_name = (self.summary or {}).get('lab_config', {}).get('model_name', 'Training result')
        is_dqn = (self.summary or {}).get('algorithm') == 'deep_q_network'
        self.app.title('AI TETRIS - TRAINING RESULTS',
                       f'{saved_name} | {"DQN" if is_dqn else "Q-Learning"} | Replay in this window')
        if self.status == 'replay':
            self._draw_board()
            self._text(f'Replaying {self.replay_policy} at {self.values["speed"]}x',
                       365, 220, color=ACCENT)
            self._text('Same model, no additional learning.', 365, 265, color=MUTED)
            self._button('Stop Replay', 365, 565, 240, 46, self.stop_replay)
            self._button('Back to Lobby', 640, 565, 265, 46, self.back)
            return
        self._text(f'Run: {self.result_dir.name if self.result_dir else "unknown"}',
                   93, 127, color=ACCENT)
        summary = self.summary or {}
        results = summary.get('results', {})
        config = summary.get('training_config') or {}
        self._text(f"Train: {config.get('episodes','?')} episodes   Seed: {config.get('seed','?')}   "
                   f"{'Network LR' if is_dqn else 'Alpha'}: {config.get('dqn_lr' if is_dqn else 'alpha','?')}   Gamma: {config.get('gamma','?')}",
                   95, 151, color=MUTED, small=True)
        self._text('Policy', 100, 185, color=MUTED)
        self._text('Score', 318, 185, color=MUTED)
        self._text('Lines', 510, 185, color=MUTED)
        self._text('Reward', 700, 185, color=MUTED)
        for i, (variant, result) in enumerate(results.items()):
            y = 220 + i*72
            pygame.draw.rect(self.app.screen, PANEL, (91,y-7,815,57), border_radius=6)
            display_variant = (saved_name[:30] if len(results) == 1
                               else f'{variant} / {saved_name[:20]}')
            self._text(display_variant, 100, y+5)
            self._text(f"{result['mean_score']:.2f}", 318, y+5)
            self._text(f"{result['mean_lines']:.3f}", 510, y+5)
            self._text(f"{result['mean_total_reward']:.3f}", 700, y+5)
        lineage = summary.get('continuation') or {}
        if lineage:
            self._text(f"Cumulative: {lineage.get('total_episodes','?'):,} episodes | "
                       f"Added: {lineage.get('added_episodes','?'):,} | "
                       f"Parent: {str(lineage.get('parent_run_id','?'))[:25]}",
                       95, 412, color=ACCENT, small=True)
        self._text('Select a model for read-only replay:', 95, 445, color=MUTED, small=True)
        for i, policy in enumerate(summary.get('variants', [])):
            button_label = 'Replay Model' if len(summary.get('variants', [])) == 1 else f'Replay {policy}'
            self._button(button_label, 95+i*276, 472, 260, 48,
                         lambda p=policy:self.start_replay(p))
        self._button('Export ZIP', 95, 540, 260, 47, self.export_selected)
        self._button('Continue Training', 375, 540, 260, 47, self.request_continue_training)
        self._button('Delete Model', 655, 540, 251, 47, self.request_delete)
        self._button('Analytics', 95, 610, 259, 46, self.open_analytics)
        self._button('My Models', 370, 610, 259, 46, self.reset_to_setup)
        self._button('Back to Lobby', 645, 610, 263, 46, self.back)


    def _draw_continue_choose(self):
        self.app.title('AI TETRIS - CONTINUE TRAINING',
                       'Choose which trained policy to extend; original models are preserved.')
        self._text('CHOOSE THE Q-TABLE TO CONTINUE', 95, 150, color=ACCENT)
        for i, variant in enumerate((self.summary or {}).get('variants', [])):
            self._button(f'Continue {variant}', 120+i*265, 292, 238, 64,
                         lambda v=variant: self.choose_continuation_variant(v))
        self._text('Each policy receives its own new version and additional episodes.',
                   500, 420, color=MUTED, small=True, center=True)
        self._button('Back to Model', 315, 560, 370, 53,
                     self.cancel_continuation_choice)

    def _draw_confirm_delete(self):
        saved_name = (self.summary or {}).get('lab_config', {}).get('model_name', 'Unknown model')
        self.app.title('AI TETRIS - CONFIRM MODEL REMOVAL',
                       'This action hides one completed model from My Models.')
        self._text('REMOVE MODEL?', 500, 197, center=True, color=(240,125,130))
        self._text(saved_name[:40], 500, 258, center=True)
        self._text('The complete model + training CSV + run ZIP will be moved',
                   500, 323, center=True, small=True, color=MUTED)
        self._text('to training_outputs/.model_archive (recoverable).',
                   500, 350, center=True, small=True, color=MUTED)
        self._text('Exported ZIP files, player data, and research baselines stay untouched.',
                   500, 392, center=True, small=True, color=MUTED)
        self._text('This does NOT free disk space. Restore from Archived Models.',
                   500, 428, center=True, small=True, color=ACCENT)
        self._button('Cancel', 120, 520, 340, 56, self.cancel_delete)
        self._button('CONFIRM ARCHIVE', 530, 520, 340, 56, self.confirm_delete)


    def draw(self):
        if self.status == 'setup':
            self._draw_setup()
        elif self.status in ('running', 'error', 'cancelled'):
            self._draw_monitor()
        elif self.status == 'confirm_delete':
            self._draw_confirm_delete()
        elif self.status == 'continue_choose':
            self._draw_continue_choose()
        elif self.status == 'analytics':
            self._draw_analytics()
        else:
            self._draw_done()
        if self.err:
            self._text('ERROR: '+self.err[:116], 30, 687, color=(240,85,98), small=True)
        elif self.info:
            self._text(self.info[:125], 30, 687, color=GOLD, small=True)
        else:
            self._text('Training Lab is part of the game. No files are overwritten.',
                       30, 687, color=MUTED, small=True)

