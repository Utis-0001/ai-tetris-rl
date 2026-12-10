"""In-window charts and Q-Table browser for completed Training Lab runs.

No plotting dependency; pygame draws charts directly in the existing game window.
The model and CSV readers live in rl.lab_analytics (no pygame / no writes).
"""
from __future__ import annotations

import math

import pygame

from renderer import PANEL, MUTED, GRID, TEXT
from rl.env import ACTIONS
from rl.state_encoder import PIECES
from rl.lab_analytics import load_curve, load_actions, load_qtable
from training_lab_views import ACCENT, GOLD

TABS = (('curves', 'Learning Curves'), ('actions', 'Actions'),
        ('qtable', 'Q-Table'), ('details', 'Run Details'))
CURVE_METRICS = (('total_reward', 'Reward'), ('score', 'Score'),
                 ('lines', 'Lines'), ('epsilon', 'Epsilon'),
                 ('steps', 'Steps'), ('mean_loss', 'DQN Loss'),
                 ('unique_states', 'Q States'))


class TrainingAnalyticsViews:
    """Mixin: requires existing TrainingLabUI's _text, _button and callbacks."""

    def _analytics_read(self, key, reader):
        if key not in self.analytics_cache:
            try:
                self.analytics_cache[key] = (reader(), None)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, UnicodeError) as exc:
                self.analytics_cache[key] = (None, str(exc))
        return self.analytics_cache[key]

    def _analytics_variants(self):
        return tuple(v for v in (self.summary or {}).get('variants', [])
                     if v in ('Q', 'DQN'))

    def _draw_analytics_variants(self):
        variants = self._analytics_variants()
        self._text('MODEL', 95, 198, color=ACCENT, small=True)
        for idx, variant in enumerate(variants):
            self._button(variant, 160 + idx * 133, 188, 122, 35,
                         lambda v=variant: self._analytics_change_variant(v),
                         selected=variant == self.analytics_variant)

    def _analytics_curve(self):
        phase = self.analytics_phase
        metric = self.analytics_metric
        config = (self.summary or {}).get('training_config') or {}
        if phase == 'eval' and metric in ('epsilon', 'unique_states', 'mean_loss'):
            self.analytics_metric = metric = 'total_reward'
        expected = config.get('episodes' if phase == 'train' else 'eval_episodes', 1)
        # Never read files while drawing frames repeatedly. Every result is cached.
        key = ('curve', self.analytics_variant, phase, metric)
        return self._analytics_read(key, lambda: load_curve(
            self.result_dir, self.analytics_variant, phase=phase,
            metric=metric, expected_episodes=int(expected)))

    def _draw_curve_chart(self, points, *, x, y, width, height, color=ACCENT):
        pygame.draw.rect(self.app.screen, PANEL, (x, y, width, height), border_radius=6)
        margin_left, margin_bottom, margin_top, margin_right = 70, 37, 25, 20
        px, py = x + margin_left, y + margin_top
        pw, ph = width - margin_left - margin_right, height - margin_top - margin_bottom
        pygame.draw.line(self.app.screen, GRID, (px, py), (px, py + ph), 1)
        pygame.draw.line(self.app.screen, GRID, (px, py + ph), (px + pw, py + ph), 1)
        if not points:
            self._text('No episode data available.', x + width//2, y + height//2,
                       center=True, small=True, color=MUTED)
            return
        values = [point[1] for point in points]
        low = min(values)
        high = max(values)
        pad = max((high - low) * .08, abs(high) * .02, 0.01)
        low -= pad
        high += pad
        start_ep, end_ep = points[0][0], points[-1][0]
        if end_ep <= start_ep:
            end_ep = start_ep + 1
        for i in range(5):
            yy = py + int(i * ph / 4)
            value = high - i * (high - low) / 4
            pygame.draw.line(self.app.screen, GRID, (px, yy), (px+pw, yy), 1)
            self._text(f'{value:.2f}', x + 9, yy - 8, color=MUTED, small=True)
        chart_points = [
            (px + int((ep-start_ep)/(end_ep-start_ep)*pw),
             py + int((high-value)/(high-low)*ph))
            for ep, value in points]
        if len(chart_points) > 1:
            pygame.draw.lines(self.app.screen, color, False, chart_points, 2)
        else:
            pygame.draw.circle(self.app.screen, color, chart_points[0], 3)
        self._text(f'Episode {int(start_ep)}', px, y+height-25, color=MUTED, small=True)
        self._text(f'Episode {int(points[-1][0])}', px+pw-105, y+height-25,
                   color=MUTED, small=True)

    def _draw_analytics_curves(self):
        self._draw_analytics_variants()
        self._button('Training', 690, 189, 102, 35,
                     lambda: self._analytics_change_phase('train'),
                     selected=self.analytics_phase == 'train')
        self._button('Evaluation', 801, 189, 111, 35,
                     lambda: self._analytics_change_phase('eval'),
                     selected=self.analytics_phase == 'eval')
        metrics = [(k, label) for k, label in CURVE_METRICS
                   if (self.analytics_phase == 'train' or k not in
                       ('epsilon', 'unique_states', 'mean_loss'))
                   and (self.analytics_variant == 'DQN' or k != 'mean_loss')
                   and (self.analytics_variant != 'DQN' or k != 'unique_states')]
        for i, (metric, label) in enumerate(metrics):
            self._button(label, 93 + i * 118, 237, 109, 35,
                         lambda m=metric: self._analytics_change_metric(m),
                         selected=self.analytics_metric == metric)
        curve, error = self._analytics_curve()
        if error:
            self._text(f'Cannot read chart: {error[:100]}', 95, 315, color=GOLD, small=True)
        else:
            self._draw_curve_chart(curve.points, x=92, y=286, width=820, height=275)
            self._text(f'Episodes: {curve.episodes:,}    Mean: {curve.mean:.3f}    '
                       f'Min: {curve.minimum:.3f}    Max: {curve.maximum:.3f}',
                       99, 577, small=True, color=MUTED)
            if curve.bucket_size > 1:
                self._text(f'Chart: mean per {curve.bucket_size} episodes (raw CSV is preserved)',
                           99, 602, small=True, color=MUTED)
            else:
                self._text('Chart: each point is one recorded episode.',
                           99, 602, small=True, color=MUTED)

    def _draw_analytics_actions(self):
        self._draw_analytics_variants()
        rows, error = self._analytics_read(('actions', self.analytics_variant),
                                           lambda: load_actions(self.result_dir, self.analytics_variant))
        if error:
            self._text(f'Cannot read action counts: {error[:100]}', 93, 280, color=GOLD, small=True)
            return
        self._text('EVALUATION ACTION DISTRIBUTION (not training actions)',
                   92, 252, color=MUTED, small=True)
        total = sum(row['count'] for row in rows)
        for i, action in enumerate(rows):
            y = 286 + i * 39
            self._text(action['action'].upper(), 96, y, small=True)
            pygame.draw.rect(self.app.screen, PANEL, (218, y, 420, 20), border_radius=4)
            pygame.draw.rect(self.app.screen, ACCENT, (218, y, round(420 * action['percentage']/100), 20),
                             border_radius=4)
            self._text(f"{action['percentage']:5.1f}%", 652, y, small=True)
            self._text(f"{action['count']:,} actions", 744, y, small=True)
            if action['invalid_count']:
                self._text(f"invalid {action['invalid_count']}", 744, y+19, small=True, color=GOLD)
        self._text(f'Evaluation actions: {total:,}. Invalid actions are already included.',
                   98, 611, small=True, color=MUTED)

    @staticmethod
    def _analytics_rows(report, filter_piece, sort, nonzero_only):
        from rl.qtable_inspector import choose_rows
        return choose_rows(report.rows, piece=filter_piece, sort=sort,
                           nonzero_only=nonzero_only)

    def _draw_analytics_qtable(self):
        """Real 5xAction heatmap, keeping the other 8 state fields fixed."""
        if self.analytics_variant == 'DQN':
            self._text('DQN stores neural weights, not a tabular Q-Table.',
                       96, 255, color=ACCENT)
            self._text('See Learning Curves and Actions for neural model analysis.',
                       96, 290, color=MUTED, small=True)
            return

        from rl.qtable_inspector import (ACTION_GROUPS, state_slices, heatmap_color,
                                         readable_state, state_statistics, q_text, heatmap_scale)
        self._draw_analytics_variants()
        report, error = self._analytics_read(
            ('qtable', self.analytics_variant),
            lambda: load_qtable(self.result_dir, self.analytics_variant))
        if error:
            self._text(f'Cannot load Q-Table: {error[:95]}', 94, 250, color=GOLD, small=True)
            return
        stats = report.statistics
        extra, _ = self._analytics_read(('qtable_overview', self.analytics_variant),
                                        lambda: state_statistics(report.rows))
        self._text(f'Stored states: {report.states:,}      Nonzero states: '
                   f"{extra['nonzero_states']:,}      Updates: {report.updates:,}",
                   94, 231, color=ACCENT, small=True)
        self._text(f"Q-values: {stats['positive']:,} positive  |  "
                   f"{stats['negative']:,} negative  |  "
                   f"{stats['values']-stats['nonzero']:,} zero   "
                   f"Encoder: {report.encoder}",
                   94, 253, color=MUTED, small=True)

        filter_piece = self.analytics_piece_filter
        self._button('ALL', 94, 293, 62, 30,
                     lambda: self._analytics_set_piece_filter(None),
                     selected=filter_piece is None)
        for index, piece in enumerate(PIECES):
            self._button(piece, 161 + index * 46, 293, 42, 30,
                         lambda n=index: self._analytics_set_piece_filter(n),
                         selected=filter_piece == index)
        short_sort = {'magnitude': '|Q| high', 'best': 'Best Q', 'state': 'State order'}
        self._button(f"Sort: {short_sort[self.analytics_sort]}", 495, 293, 190, 30,
                     self._analytics_toggle_sort)
        self._button('Nonzero ON' if self.analytics_nonzero_only else 'Nonzero OFF',
                     696, 293, 213, 30, self._analytics_toggle_nonzero,
                     selected=self.analytics_nonzero_only)

        slices, _ = self._analytics_read(
            ('matrix', self.analytics_variant, filter_piece, self.analytics_sort,
             self.analytics_nonzero_only),
            lambda: state_slices(report.rows, piece=filter_piece,
                                 sort=self.analytics_sort,
                                 nonzero_only=self.analytics_nonzero_only))
        if not slices:
            self._text('No saved states for this selection.', 500, 450, center=True)
            return
        self.analytics_page = max(0, min(self.analytics_page, len(slices)-1))
        context, xrows = slices[self.analytics_page]
        if self.analytics_selected not in xrows:
            self.analytics_selected = min(xrows)
        selected_state, selected_values = xrows[self.analytics_selected]
        readable = readable_state(selected_state, report.encoder)

        group_idx = self.analytics_action_group % len(ACTION_GROUPS)
        for index, (name, _) in enumerate(ACTION_GROUPS):
            self._button(name, 94 + index * 272, 334, 258, 34,
                         lambda n=index: setattr(self, 'analytics_action_group', n),
                         selected=index == group_idx)
        self._text(f"Fixed state: {readable['piece']}  Y={readable['y']}  "
                   f"Rotation={readable['rotation']}  Hold={readable['hold']}" + (f"  Xoff={readable['x_offset']} Valley={readable['valley']} {readable['lock_phase']}" if 'valley' in readable else ''),
                   97, 375, small=True)
        self._text(f"Holes={readable['holes']}  Total height={readable['height']}  "
                   f"Max={readable['maximum']}  Bump={readable['bumpiness']}  Cycle={readable['cycle_risk']}",
                   97, 397, small=True, color=MUTED)
        # A single Q-table has eight actions. Show three at a time, like the
        # supplied reference image, rather than shrinking eight columns.
        group_name, actions = ACTION_GROUPS[group_idx]
        action_labels = {'noop': 'STAY', 'left': 'LEFT', 'right': 'RIGHT',
                         'cw': 'TURN CW', 'ccw': 'TURN CCW', 'down': 'SOFT DOWN',
                         'drop': 'HARD DROP', 'hold': 'HOLD'}
        for idx, action in enumerate(actions):
            self._text(action_labels[action], 349 + idx*214, 417,
                       color=ACCENT, small=True, center=True)
        xb = [readable_state((selected_state[0], x, *selected_state[2:]),
                             report.encoder)['x'] for x in range(5)]
        # Each matrix cell stores (state, q_values); iterate all eight values.
        scale = heatmap_scale(xrows)
        for xband in range(5):
            yy = 438 + xband*31
            entry = xrows.get(xband)
            self._button(f"{'* ' if xband == self.analytics_selected else ''}X {xb[xband]}",
                         95, yy, 147, 27,
                         lambda index=xband: self._analytics_select_x(index),
                         disabled=entry is None, selected=xband == self.analytics_selected)
            for idx, action in enumerate(actions):
                rect = pygame.Rect(254+idx*214, yy, 195, 27)
                if entry is None:
                    pygame.draw.rect(self.app.screen, (31, 38, 50), rect, border_radius=4)
                    self._text('not saved', rect.centerx, yy+5, center=True,
                               color=MUTED, small=True)
                    continue
                values = entry[1]
                value = values[ACTIONS.index(action)]
                pygame.draw.rect(self.app.screen, heatmap_color(value, scale=scale),
                                 rect, border_radius=4)
                best = max(values)
                if value == best:
                    pygame.draw.rect(self.app.screen, (242, 216, 132), rect,
                                     2, border_radius=4)
                if xband == self.analytics_selected:
                    pygame.draw.rect(self.app.screen, (190, 215, 239), rect,
                                     1, border_radius=4)
                self._text(q_text(value), rect.centerx, yy+5,
                           center=True, color=TEXT, small=True)

        highest = max(selected_values)
        best = ', '.join(name.upper() for name, val in zip(ACTIONS, selected_values)
                         if val == highest)
        self._text(f"Selected X={xb[self.analytics_selected]}  |  Best across 8 actions: "
                   f'{best[:45]}  (Q={q_text(highest)})',
                   96, 597, color=ACCENT, small=True)
        self._button('Prev context', 94, 617, 146, 27,
                     lambda: self._analytics_turn_page(-1),
                     disabled=self.analytics_page == 0)
        self._text(f'Context {self.analytics_page+1:,} / {len(slices):,}',
                   262, 624, small=True)
        self._button('Next context', 475, 617, 146, 27,
                     lambda: self._analytics_turn_page(1),
                     disabled=self.analytics_page == len(slices)-1)
        self._text('Gray=0 | Red=negative | Green=positive | Gold=best | Blank=not saved',
                   634, 624, color=MUTED, small=True)

    def _draw_analytics_details(self):
        summary = self.summary or {}
        training = summary.get('training_config') or {}
        lab = summary.get('lab_config') or {}
        runtime = summary.get('runtime') or {}
        results = (summary.get('results') or {}).get(self.analytics_variant, {})
        self._draw_analytics_variants()
        fields = (
            ('Model', lab.get('model_name', 'Unknown')),
            ('Algorithm', summary.get('algorithm', '?')),
            ('Encoder', summary.get('encoder', '?')),
            ('Randomizer', runtime.get('piece_randomizer', summary.get('piece_randomizer', 'See summary.json'))),
            ('Reward version', runtime.get('reward_version', summary.get('reward_version', 'See summary.json'))),
            ('Training episodes', training.get('episodes', '?')),
            ('Train seed / Eval seed', f"{training.get('seed','?')} / {training.get('eval_seed','?')}"),
            ('Gamma / Epsilon start', f"{training.get('gamma','?')} / {training.get('epsilon_start','?')}"),
            ('Evaluation mean score', results.get('mean_score', '?')),
            ('Evaluation mean lines', results.get('mean_lines', '?')),
            ('Evaluation mean reward', results.get('mean_total_reward', '?')),
        )
        for i, (label, value) in enumerate(fields):
            y = 249 + i*31
            self._text(label, 104, y, small=True, color=MUTED)
            val = str(value)
            self._text(val[:83] + ('...' if len(val)>83 else ''), 390, y, small=True)
        self._text('Full training and evaluation records remain in the original CSV / JSON files.',
                   104, 612, color=MUTED, small=True)

    def _draw_live_reward(self):
        """Only an in-memory view of progress events; no child changes."""
        if not self.live_rewards:
            return
        policy = self.live_rewards[-1][0]
        samples = [p[1] for p in self.live_rewards if p[0] == policy]
        x, y, width, height = 366, 488, 538, 66
        pygame.draw.rect(self.app.screen, PANEL, (x, y, width, height), border_radius=5)
        self._text(f'Recent training reward ({policy}, last {len(samples)} episodes)',
                   x+8, y+3, color=MUTED, small=True)
        low, high = min(samples), max(samples)
        spread = max(high-low, 0.001)
        points = [(x+10+int(i*(width-20)/max(len(samples)-1,1)),
                   y+30+int((high-v)/spread*29)) for i,v in enumerate(samples)]
        if len(points) > 1:
            pygame.draw.lines(self.app.screen, ACCENT, False, points, 2)
        elif points:
            pygame.draw.circle(self.app.screen, ACCENT, points[0], 3)

    def _draw_analytics(self):
        name = (self.summary or {}).get('lab_config', {}).get('model_name', 'Model')
        self.app.title('AI TETRIS - TRAINING ANALYTICS',
                       f'{name[:35]} | Read-only training results and model inspection')
        for i, (tab, label) in enumerate(TABS):
            self._button(label, 90+i*207, 128, 196, 44,
                         lambda t=tab: self._analytics_change_tab(t),
                         selected=self.analytics_tab == tab)
        if self.analytics_tab == 'curves':
            self._draw_analytics_curves()
        elif self.analytics_tab == 'actions':
            self._draw_analytics_actions()
        elif self.analytics_tab == 'qtable':
            self._draw_analytics_qtable()
        else:
            self._draw_analytics_details()
        self._button('Back to Model', 90, 641, 392, 43, self.close_analytics)
        if self.analytics_tab == 'qtable' and self.analytics_variant != 'DQN':
            self._button('Export Q-Table CSV', 517, 641, 392, 43, self.export_qtable_data)
        else:
            self._button('My Models', 517, 641, 392, 43, self.reset_to_setup)
