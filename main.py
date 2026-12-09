import json
from copy import deepcopy
import pygame
from config import FPS, COLS, ROWS, NEXT_COUNT
from game import Game
from battle import Battle
from controller import Controller
from renderer import Renderer, BG, PANEL, TEXT, MUTED, GRID
from storage import Store, ACTIONS, control_defaults, defaults, validate_single, validate_bindings, normalize_controls
from i18n import translate

W,H=1000,720
BLUE=(96,165,250); GOLD=(245,204,68); RED=(240,85,98)

class App:
    def __init__(self, screen, store=None):
        self.screen=screen; self.ui=Renderer(screen); self.store=store or Store()
        self.message=''; self.controls=control_defaults()
        self.namefont=self.ui.namefont
        try:
            loaded=self.store.controls()
            Controller(loaded['single'])
            for b in loaded['multi'].values(): Controller(b)
            self.controls=loaded
        except (ValueError,OSError,TypeError,KeyError) as e: self.message=self.t('settings_load_error',error=e)
        self.mode='lobby'; self.buttons=[]; self.running=True
        self.capture=None; self.settings_scope='single'; self.name=''; self.composition=''; self.detail=None
        self.detail_scroll=0; self.elapsed=0; self.games=[]; self.controllers=[]; self.battle=None
        self.data_stats=None
        self.lab=None
        self.ai=None; self.ai_models=[]; self.ai_speed=8.0; self.ai_accumulator=0.0

    def t(self,key,**values):return translate(key,**values)
    def text(self,t,x,y,**kw):self.ui.text(t,x,y,**kw)
    def button(self,t,rect,fn,disabled=False,selected=False):
        r=pygame.Rect(rect);hover=r.collidepoint(pygame.mouse.get_pos()) and not disabled
        pygame.draw.rect(self.screen,(42,67,99) if hover or selected else PANEL,r,border_radius=8)
        pygame.draw.rect(self.screen,BLUE if hover or selected else GRID,r,2 if selected else 1,border_radius=8)
        font=self.ui.namefont if any(ord(char)>127 for char in str(t)) and self.ui.cjk_path else self.ui.font
        if font.size(str(t))[0]>r.width-14:font=self.ui.small
        self.text(t,*r.center,color=MUTED if disabled else TEXT,font=font,center=True)
        if not disabled:self.buttons.append((r,fn))
    def title(self,title,subtitle=''):
        self.text(title,W//2,53,font=self.ui.big,center=True)
        if subtitle: self.text(subtitle,W//2,90,color=MUTED,center=True)
    def lobby(self):
        pygame.key.stop_text_input(); self.mode='lobby'; self.capture=None; self.message=''

    def open_training_lab(self):
        # Same pygame window and App event loop; no separate training window.
        from training_lab_ui import TrainingLabUI
        self.lab=TrainingLabUI(self)
        self.mode='training_lab'
        self.message=''
    def start(self, battle=False):
        if battle:self.ai=None
        if not battle and self.ai is None:
            self.ai_accumulator=0.0
        self.battle=Battle() if battle else None
        self.games=self.battle.games if battle else [Game()]
        self.controllers=([Controller(self.controls['multi'][f'p{i+1}']) for i in range(2)] if battle
                          else [Controller(self.controls['single'])])
        self.elapsed=0; self.mode='play'; self.message=''
    def choose_single(self):
        self.mode='single_choice'; self.ai=None; self.message=''
    def choose_ai_model(self):
        from single_ai import current_models
        self.ai_models=current_models(); self.mode='ai_models'
        self.message='' if self.ai_models else 'No compatible trained models. Train or import a current Q/DQN model.'
    def start_ai(self, item):
        from single_ai import SingleAI
        try:self.ai=SingleAI(*item)
        except (ValueError,OSError,KeyError,ImportError,RuntimeError) as exc:
            self.message=f'Cannot load model: {exc}'; return
        self.ai_accumulator=0.0; self.start()
    def restart(self):
        self.start(bool(self.battle))
    def pause(self):
        self.mode='pause'
        for c in self.controllers:c.reset()
    def resume(self):
        self.mode='play'
        for c in self.controllers:c.reset()
    def finish(self):
        if self.battle: self.mode='result'; return
        g=self.games[0]
        if self.ai is not None:
            try:
                if self.store.qualifies(g.score,g.lines):
                    self.store.record(self.ai.name,g.score,g.lines,g.pieces,kind='ai',
                                      model=self.ai.details(),seconds=int(self.elapsed))
            except (ValueError,OSError,TypeError,KeyError) as exc:self.message=f'AI score could not be saved: {exc}'
            self.mode='result'; return
        try: qualifies=self.store.qualifies(g.score,g.lines)
        except (ValueError,OSError,TypeError) as e:
            qualifies=False; self.message=self.t('leaderboard_unavailable',error=e)
        self.mode='record' if qualifies else 'result'
        if qualifies:
            self.name=''; self.composition=''; pygame.key.start_text_input()
            pygame.key.set_text_input_rect(pygame.Rect(260,310,480,55))
    def save_record(self):
        if not self.name.strip(): self.message=self.t('enter_name'); return
        g=self.games[0]
        try:
            saved=self.store.record(self.name,g.score,g.lines,g.pieces, seconds=int(self.elapsed))
        except (ValueError,OSError,TypeError) as e:
            self.message=self.t('unable_to_save',error=e); return
        pygame.key.stop_text_input(); self.mode='scores'
        self.message=self.t('record_saved') if saved else self.t('existing_better')
    def skip_record(self):
        pygame.key.stop_text_input(); self.mode='result'; self.message=self.t('record_not_saved')
    def change_key(self,key):
        scope, player, action = self.capture
        name = pygame.key.name(key)
        candidate = deepcopy(self.controls)
        if scope == 'single':
            candidate['single'][action] = name
        else:
            candidate['multi'][player][action] = name
        try:
            normalize_controls(candidate)
            Controller(candidate['single'])
            for binding in candidate['multi'].values():
                Controller(binding)
            self.store.save_controls(candidate)
        except (ValueError, OSError, TypeError) as error:
            self.message = str(error)
            self.capture = None
            return
        self.controls = candidate
        self.capture = None
        self.message = self.t('key_saved')

    def restore(self):
        candidate = deepcopy(self.controls)
        fresh = control_defaults()
        candidate[self.settings_scope] = fresh[self.settings_scope]
        try:
            self.store.save_controls(candidate)
        except (ValueError, OSError, TypeError) as error:
            self.message = str(error)
            return
        self.controls = candidate
        self.capture = None
        self.message = self.t('defaults_restored')

    def change_settings_scope(self, scope):
        if scope not in ('single', 'multi'):
            raise ValueError('Unknown settings scope')
        self.settings_scope = scope
        self.capture = None
        self.message = ''
    def show(self,mode):
        self.mode=mode; self.message=''; self.capture=None
        if mode=='data': self.refresh_data()

    def refresh_data(self):
        try: self.data_stats=self.store.data_report()
        except (OSError, ValueError) as error:
            self.data_stats=None; self.message=self.t('data_error',error=error)

    def export_data(self):
        try:
            dest=self.store.export_backup()
            self.refresh_data()
            self.message=self.t('data_exported',filename=dest.name)
        except (OSError, ValueError, TypeError) as error:
            self.message=self.t('data_error',error=error)
    def model(self,row): self.detail=row; self.detail_scroll=0; self.mode='detail'
    def event(self,e):
        if e.type==pygame.QUIT:
            if self.lab is not None:self.lab.close()
            self.running=False
            return
        if self.mode=='training_lab' and self.lab is not None:
            if self.lab.handle_event(e):return
        if e.type==pygame.WINDOWFOCUSLOST and self.mode=='play':self.pause();return
        if self.mode=='detail' and e.type==pygame.MOUSEWHEEL:
            self.detail_scroll=max(0,self.detail_scroll-e.y*3); return
        if e.type==pygame.MOUSEBUTTONDOWN and e.button==1:
            for rect,fn in reversed(self.buttons):
                if rect.collidepoint(e.pos):
                    self.buttons=[];fn();break
            return
        if self.mode=='record' and e.type==pygame.TEXTINPUT:
            self.name=(self.name+''.join(c for c in e.text if c.isprintable()))[:16];self.composition='';return
        if self.mode=='record' and e.type==pygame.TEXTEDITING:self.composition=e.text;return
        if e.type==pygame.KEYUP:
            for c in self.controllers:c.keyup(e.key)
        if e.type!=pygame.KEYDOWN:return
        k=e.key
        if self.mode=='settings' and self.capture:
            if k==pygame.K_ESCAPE:self.capture=None;self.message=self.t('cancelled')
            else:self.change_key(k)
            return
        if self.mode=='record':
            if k==pygame.K_BACKSPACE and not self.composition:self.name=self.name[:-1]
            elif k==pygame.K_RETURN and not self.composition:self.save_record()
            elif k==pygame.K_ESCAPE and not self.composition:self.skip_record()
            return
        if k==pygame.K_ESCAPE:
            if self.mode=='lobby':self.running=False
            elif self.mode=='detail':self.show('scores')
            elif self.mode=='play':self.pause()
            else:self.lobby()
            return
        if self.mode=='lobby' and k==pygame.K_RETURN:self.choose_single()
        elif self.mode=='pause' and k in (pygame.K_p,pygame.K_RETURN):self.resume()
        elif self.mode=='result' and k in (pygame.K_r,pygame.K_RETURN):self.restart()
        elif self.mode=='play':
            if k==pygame.K_p:self.pause()
            elif self.ai is not None and k in (pygame.K_MINUS,pygame.K_KP_MINUS):self.ai_speed=max(0.5,self.ai_speed/2)
            elif self.ai is not None and k in (pygame.K_EQUALS,pygame.K_PLUS,pygame.K_KP_PLUS):self.ai_speed=min(64,self.ai_speed*2)
            elif self.ai is not None:return
            else:
                for c,g in zip(self.controllers,self.games):c.keydown(k,g)
    def update(self,dt):
        if self.mode=='training_lab' and self.lab is not None:
            self.lab.update(dt)
            return
        if self.mode!='play':return
        self.elapsed+=dt
        if self.ai is not None:
            g=self.games[0];self.ai_accumulator=min(2.0,self.ai_accumulator+dt*self.ai_speed)
            steps=0
            while self.ai_accumulator>=0.1 and steps<64 and not g.game_over:
                self.ai_accumulator-=0.1;steps+=1
                try:g.act(self.ai.action(g))
                except (ValueError,RuntimeError,KeyError) as exc:
                    self.message=f'AI inference stopped: {exc}';self.pause();return
                g.update(0.1)
        else:
            for c,g in zip(self.controllers,self.games):
                if not g.game_over:c.update(dt,g);g.update(dt)
        if self.battle:
            self.battle.resolve()
            if self.battle.result:self.finish()
        elif self.games[0].game_over:self.finish()
    def board(self,g,x,y,size):
        pygame.draw.rect(self.screen,(8,12,20),(x,y,COLS*size,ROWS*size))
        for r,row in enumerate(g.board.grid):
            for c,kind in enumerate(row):
                pygame.draw.rect(self.screen,GRID,(x+c*size,y+r*size,size,size),1)
                if kind:self.ui.block(x+c*size,y+r*size,kind,size)
        if not g.game_over:
            for c,r in g.cells(y=g.ghost_y()):
                if r>=0:self.ui.block(x+c*size,y+r*size,g.kind,size,True)
            for c,r in g.cells():
                if r>=0:self.ui.block(x+c*size,y+r*size,g.kind,size)
    def panel(self,g,x,y,width,player):
        self.text(self.t('player_1') if player=='p1' else self.t('player_2'),x,y,color=BLUE)
        for i,(label,value) in enumerate(((self.t('score'),g.score),(self.t('lines'),g.lines),(self.t('level'),g.level),(self.t('pieces'),g.pieces))):
            self.text(label,x,y+32+i*47,color=MUTED,font=self.ui.small)
            self.text(value,x,y+49+i*47)
        self.text(self.t('hold_label'),x,y+225,color=MUTED)
        self.ui.preview(g.hold,pygame.Rect(x,y+250,width,57))
        self.text(self.t('next_label'),x,y+319,color=MUTED)
        for i,kind in enumerate(g.queue[:NEXT_COUNT]): self.ui.preview(kind,pygame.Rect(x,y+345+i*63,width,57))
        if self.battle:self.text(self.t('incoming',count=g.pending),x,y+483,color=RED,font=self.ui.small)
    def draw_game(self):
        self.title(self.t('local_battle') if self.battle else self.t('single_player'),f"{int(self.elapsed)//60:02}:{int(self.elapsed)%60:02}   |   {self.t('pause_hint')}")
        if self.battle:
            self.board(self.games[0],32,119,27);self.panel(self.games[0],318,119,155,'p1')
            self.board(self.games[1],527,119,27);self.panel(self.games[1],812,119,155,'p2')
        else:
            self.board(self.games[0],340,106,28);self.panel(self.games[0],655,106,180,'p1')
            if self.ai is not None:
                self.text('AI PLAYER',55,135,color=BLUE)
                self.text(self.ai.name[:27],55,174,font=self.ui.small)
                self.text(self.ai.algorithm,55,207,font=self.ui.small)
                self.text(f'Speed: {self.ai_speed:g}x',55,245,font=self.ui.small)
                self.text('- / + to change speed',55,278,font=self.ui.small)
            else:
                self.text(self.t('controls'),55,135,color=BLUE)
                for i,a in enumerate(ACTIONS):self.text(f"{self.t('action_'+a)}: {self.controls['single'][a]}",55,174+i*31,font=self.ui.small)
        if self.mode=='pause':
            overlay=pygame.Surface((W,H),pygame.SRCALPHA);overlay.fill((0,0,0,190));self.screen.blit(overlay,(0,0))
            self.text(self.t('paused'),500,220,font=self.ui.big,center=True)
            self.button(self.t('resume'),(350,275,300,48),self.resume)
            self.button(self.t('restart_discard'),(350,335,300,48),self.restart)
            self.button(self.t('lobby_discard'),(350,395,300,48),self.lobby)
    def draw(self):
        self.buttons=[];self.screen.fill(BG)
        if self.mode=='lobby':
            self.title('T E T R I S',self.t('project_subtitle'))
            choices=((self.t('single_player'),self.choose_single),
                     (self.t('two_players'),lambda:self.start(True)),
                     ('AI Training Lab',self.open_training_lab),
                     (self.t('leaderboard_button'),lambda:self.show('scores')),
                     (self.t('settings'),lambda:self.show('settings')),
                     (self.t('data_management'),lambda:self.show('data')),
                     (self.t('exit'),lambda:setattr(self,'running',False)))
            for i,(label,fn) in enumerate(choices):
                self.button(label,(320,132+i*72,360,54),fn)
        elif self.mode=='single_choice':
            self.title('SINGLE PLAYER','Choose who plays this game')
            self.button('Human Player',(320,250,360,62),lambda:(setattr(self,'ai',None),self.start()))
            self.button('AI Player',(320,335,360,62),self.choose_ai_model)
            self.button('Back to Lobby',(320,450,360,50),self.lobby)
        elif self.mode=='ai_models':
            self.title('SELECT AI MODEL','Current Q-Learning and DQN models')
            for i,item in enumerate(self.ai_models[:8]):
                _,summary,_=item
                name=summary['lab_config']['model_name']
                label=f"{name[:27]}  |  {summary['algorithm']}"
                self.button(label,(180,125+i*60,640,49),lambda item=item:self.start_ai(item))
            self.button('Back',(380,630,240,45),self.choose_single)
        elif self.mode=='training_lab' and self.lab is not None:
            self.lab.draw()
            return
        elif self.mode in ('play','pause'):self.draw_game()
        elif self.mode=='settings':
            self.title(self.t('settings_title'),self.t('settings_hint'))
            self.button(self.t('single_keys_tab'),(185,134,285,43),
                        lambda:self.change_settings_scope('single'),selected=self.settings_scope=='single')
            self.button(self.t('multi_keys_tab'),(530,134,285,43),
                        lambda:self.change_settings_scope('multi'),selected=self.settings_scope=='multi')
            self.text(self.t('action'),110,209,color=MUTED)
            if self.settings_scope=='single':
                self.text(self.t('single_keys_heading'),680,209,color=BLUE,center=True)
            else:
                self.text(self.t('player_1'),445,209,color=BLUE,center=True)
                self.text(self.t('player_2'),740,209,color=BLUE,center=True)
            for i,a in enumerate(ACTIONS):
                y=244+i*48
                self.text(self.t('action_'+a),110,y+10)
                if self.settings_scope=='single':
                    label=(self.t('press_key') if self.capture==('single',None,a)
                           else self.controls['single'][a])
                    self.button(label,(515,y,340,42),
                                lambda a=a:setattr(self,'capture',('single',None,a)))
                else:
                    for j,p in enumerate(('p1','p2')):
                        label=(self.t('press_key') if self.capture==('multi',p,a)
                               else self.controls['multi'][p][a])
                        self.button(label,(330+j*295,y,230,42),
                                    lambda p=p,a=a:setattr(self,'capture',('multi',p,a)))
            self.text(self.t('single_key_hint') if self.settings_scope=='single'
                      else self.t('key_layout_hint'),500,602,color=MUTED,font=self.ui.small,center=True)
            self.button(self.t('restore_mode_defaults'),(330,630,230,43),self.restore)
            self.button(self.t('back'),(625,630,230,43),self.lobby)
        elif self.mode=='data':
            self.title(self.t('data_management'),self.t('data_subtitle'))
            report=self.data_stats
            if report is not None:
                self.text(self.t('data_total',bytes=report['bytes_text'],count=report['file_count']),110,160)
                self.text(self.t('data_backups',count=report['backup_count']),110,218)
                self.text(self.t('data_exports',count=report['export_count']),110,272)
                self.text(self.t('data_live'),110,342,color=BLUE)
                for i,entry in enumerate(report['active']):
                    self.text(f"{entry['name']}   —   {entry['bytes']:,} B" if entry['exists'] else f"{entry['name']}   —   {self.t('data_not_created')}",125,380+i*43,font=self.ui.small)
                self.text(self.t('data_warnings',count=len(report['warnings'])),110,530,color=GOLD if report['warnings'] else MUTED,font=self.ui.small)
                if report['warnings']:
                    self.text(report['warnings'][0][:103],110,552,color=GOLD,font=self.ui.small)
            self.text(self.t('data_export_hint'),500,585,color=MUTED,font=self.ui.small,center=True)
            self.button(self.t('data_export'),(135,619,270,45),self.export_data)
            self.button(self.t('data_refresh'),(423,619,195,45),self.refresh_data)
            self.button(self.t('back'),(635,619,230,45),self.lobby)
        elif self.mode=='scores':
            self.title(self.t('leaderboard_title'),self.t('leaderboard_subtitle'))
            try:rows=self.store.scores()
            except (ValueError,OSError,TypeError) as e:rows=[];self.message=self.t('read_error',error=e)
            for x,t in ((100,self.t('rank')),(200,self.t('player')),(540,self.t('score')),(700,self.t('lines')),(815,self.t('type'))):self.text(t,x,125,color=MUTED)
            for i in range(10):
                y=157+i*44;pygame.draw.rect(self.screen,PANEL,(80,y,840,39),border_radius=5)
                self.text(f'{i+1:02}',102,y+8,color=GOLD if i==0 else MUTED)
                if i>=len(rows):self.text('-',200,y+8,color=MUTED);continue
                row=rows[i];ai=row['type']=='ai'
                display_name = row['name'][:27] + ('…' if len(row['name']) > 27 else '')
                self.text(display_name,200,y+7,color=BLUE if ai else TEXT,font=self.namefont)
                if ai:self.buttons.append((pygame.Rect(180,y,330,39),lambda row=row:self.model(row)))
                self.text(f"{row['score']:,}",540,y+8);self.text(row.get('lines',0),700,y+8);self.text(self.t('ai_type') if ai else self.t('human_type'),815,y+8,color=BLUE if ai else MUTED)
            self.button(self.t('back'),(380,615,240,44),self.lobby)
        elif self.mode=='detail':
            import textwrap
            row=self.detail;self.title(self.t('model_details'),row['name'])
            entries=[self.t('score_details',score=row['score'],lines=row.get('lines',0)),self.t('date_details',date=row.get('date','')),self.t('rules_details',ruleset=row.get('ruleset',''))]
            for k,v in row.get('model',{}).items():
                entries+=textwrap.wrap(f'{k}: {json.dumps(v,ensure_ascii=False)}',width=82) or ['']
            self.detail_scroll=min(self.detail_scroll,max(0,len(entries)-17))
            for i,t in enumerate(entries[self.detail_scroll:self.detail_scroll+17]):self.text(t,80,125+i*27,font=self.ui.small)
            self.button(self.t('back'),(380,615,240,44),lambda:self.show('scores'))
        elif self.mode in ('record','result'):
            g=self.games[0]
            results={'DRAW':'battle_draw','PLAYER 1 WINS':'battle_p1_wins','PLAYER 2 WINS':'battle_p2_wins'}
            self.title(self.t('record_title') if self.mode=='record' else self.t(results.get(self.battle.result,'battle_draw')) if self.battle else self.t('game_over'))
            if self.battle:
                self.text(f'P1: {g.score:,}  |  P2: {self.games[1].score:,}',500,180,center=True,font=self.ui.big)
            else:
                self.text(f'{g.score:,}',500,170,center=True,font=self.ui.big,color=GOLD)
                self.text(self.t('record_stats',lines=g.lines,pieces=g.pieces,minutes=int(self.elapsed)//60,seconds=int(self.elapsed)%60),500,225,center=True)
            if self.mode=='record':
                self.text(self.t('name_hint'),500,285,center=True)
                pygame.draw.rect(self.screen,PANEL,(260,310,480,55),border_radius=7)
                pygame.draw.rect(self.screen,BLUE,(260,310,480,55),1,border_radius=7)
                self.text(self.name+self.composition+'|',275,325,font=self.namefont)
                self.button(self.t('save_record'),(260,395,230,50),self.save_record)
                self.button(self.t('skip'),(510,395,230,50),self.skip_record)
            else:
                self.button(self.t('play_again'),(350,325,300,52),self.restart)
                self.button(self.t('lobby'),(350,395,300,52),self.lobby)
        if self.message:self.text(self.message[:125],30,688,color=GOLD,font=self.ui.small)
        else:self.text(self.t('footer'),30,688,color=MUTED,font=self.ui.small)

def main():
    pygame.init()
    try:
        screen=pygame.display.set_mode((W,H));pygame.display.set_caption('AI Tetris')
        app=App(screen);clock=pygame.time.Clock()
        while app.running:
            dt=min(clock.tick(FPS)/1000,.1)
            for e in pygame.event.get():app.event(e)
            app.update(dt);app.draw();pygame.display.flip()
    finally:pygame.quit()
if __name__=='__main__':main()
