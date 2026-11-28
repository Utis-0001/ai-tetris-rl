import json
import pygame
from config import FPS, COLS, ROWS, NEXT_COUNT
from game import Game
from battle import Battle
from controller import Controller
from renderer import Renderer, BG, PANEL, TEXT, MUTED, GRID
from storage import Store, ACTIONS, defaults, validate_bindings

W,H=1000,720
BLUE=(96,165,250); GOLD=(245,204,68); RED=(240,85,98)
LABELS=dict(zip(ACTIONS,('Move left','Move right','Rotate CW','Rotate CCW','Soft drop','Hard drop','Hold')))

class App:
    def __init__(self, screen, store=None):
        self.screen=screen; self.ui=Renderer(screen); self.store=store or Store()
        # Prefer a Windows CJK font for user-entered names; English UI is portable.
        path=next((p for n in ('microsoftjhenghei','microsoftyahei','notosanscjk','simsun') if (p:=pygame.font.match_font(n))),None)
        self.namefont=pygame.font.Font(path,22) if path else self.ui.font
        self.message=''; self.bindings=defaults()
        try:
            loaded=self.store.settings()
            for b in loaded.values(): Controller(b)
            self.bindings=loaded
        except (ValueError,OSError,TypeError,KeyError) as e: self.message=f'Settings could not load: {e}'
        self.mode='lobby'; self.buttons=[]; self.running=True
        self.capture=None; self.name=''; self.composition=''; self.detail=None
        self.detail_scroll=0; self.elapsed=0; self.games=[]; self.controllers=[]; self.battle=None

    def text(self,t,x,y,**kw): self.ui.text(t,x,y,**kw)
    def button(self,t,rect,fn,disabled=False):
        r=pygame.Rect(rect); hover=r.collidepoint(pygame.mouse.get_pos()) and not disabled
        pygame.draw.rect(self.screen,(42,67,99) if hover else PANEL,r,border_radius=8)
        pygame.draw.rect(self.screen,BLUE if hover else GRID,r,1,border_radius=8)
        self.text(t,*r.center,color=MUTED if disabled else TEXT,center=True)
        if not disabled: self.buttons.append((r,fn))
    def title(self,title,subtitle=''):
        self.text(title,W//2,53,font=self.ui.big,center=True)
        if subtitle: self.text(subtitle,W//2,90,color=MUTED,center=True)
    def lobby(self):
        pygame.key.stop_text_input(); self.mode='lobby'; self.capture=None; self.message=''
    def start(self, battle=False):
        self.battle=Battle() if battle else None
        self.games=self.battle.games if battle else [Game()]
        self.controllers=[Controller(self.bindings[f'p{i+1}']) for i in range(len(self.games))]
        self.elapsed=0; self.mode='play'; self.message=''
    def pause(self):
        self.mode='pause'
        for c in self.controllers:c.reset()
    def resume(self):
        self.mode='play'
        for c in self.controllers:c.reset()
    def finish(self):
        if self.battle: self.mode='result'; return
        g=self.games[0]
        try: qualifies=self.store.qualifies(g.score,g.lines)
        except (ValueError,OSError,TypeError) as e:
            qualifies=False; self.message=f'Leaderboard unavailable: {e}'
        self.mode='record' if qualifies else 'result'
        if qualifies:
            self.name=''; self.composition=''; pygame.key.start_text_input()
            pygame.key.set_text_input_rect(pygame.Rect(260,310,480,55))
    def save_record(self):
        if not self.name.strip(): self.message='Enter a name first.'; return
        g=self.games[0]
        try:
            saved=self.store.record(self.name,g.score,g.lines,g.pieces, seconds=int(self.elapsed))
        except (ValueError,OSError,TypeError) as e:
            self.message=f'Unable to save: {e}'; return
        pygame.key.stop_text_input(); self.mode='scores'
        self.message='Record saved.' if saved else 'Existing record is equal or better.'
    def skip_record(self):
        pygame.key.stop_text_input(); self.mode='result'; self.message='Record not saved.'
    def change_key(self,key):
        player,action=self.capture
        name=pygame.key.name(key)
        candidate={p:dict(b) for p,b in self.bindings.items()}; candidate[player][action]=name
        try:
            validate_bindings(candidate)
            for b in candidate.values():Controller(b)
            self.store.save_settings(candidate)
        except (ValueError,OSError,TypeError) as e:self.message=str(e); self.capture=None; return
        self.bindings=candidate; self.capture=None; self.message='Key saved.'
    def restore(self):
        try:self.store.save_settings(defaults())
        except (ValueError,OSError) as e:self.message=str(e);return
        self.bindings=defaults(); self.capture=None; self.message='Defaults restored.'
    def show(self,mode): self.mode=mode; self.message=''; self.capture=None
    def model(self,row): self.detail=row; self.detail_scroll=0; self.mode='detail'
    def event(self,e):
        if e.type==pygame.QUIT: self.running=False; return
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
            if k==pygame.K_ESCAPE:self.capture=None;self.message='Cancelled.'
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
        if self.mode=='lobby' and k==pygame.K_RETURN:self.start()
        elif self.mode=='pause' and k in (pygame.K_p,pygame.K_RETURN):self.resume()
        elif self.mode=='result' and k in (pygame.K_r,pygame.K_RETURN):self.start(bool(self.battle))
        elif self.mode=='play':
            if k==pygame.K_p:self.pause()
            else:
                for c,g in zip(self.controllers,self.games):c.keydown(k,g)
    def update(self,dt):
        if self.mode!='play':return
        self.elapsed+=dt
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
        self.text(player,x,y,color=BLUE)
        for i,(label,value) in enumerate((('SCORE',g.score),('LINES',g.lines),('LEVEL',g.level),('PIECES',g.pieces))):
            self.text(label,x,y+32+i*47,color=MUTED,font=self.ui.small)
            self.text(value,x,y+49+i*47)
        self.text('HOLD',x,y+225,color=MUTED)
        self.ui.preview(g.hold,pygame.Rect(x,y+250,width,57))
        self.text('NEXT',x,y+319,color=MUTED)
        for i,kind in enumerate(g.queue[:NEXT_COUNT]): self.ui.preview(kind,pygame.Rect(x,y+345+i*63,width,57))
        if self.battle:self.text(f'Incoming: {g.pending}',x,y+483,color=RED)
    def draw_game(self):
        self.title('LOCAL BATTLE' if self.battle else 'SINGLE PLAYER',f'{int(self.elapsed)//60:02}:{int(self.elapsed)%60:02}   |   P / Esc: Pause')
        if self.battle:
            self.board(self.games[0],32,119,27);self.panel(self.games[0],318,119,155,'PLAYER 1')
            self.board(self.games[1],527,119,27);self.panel(self.games[1],812,119,155,'PLAYER 2')
        else:
            self.board(self.games[0],340,106,28);self.panel(self.games[0],655,106,180,'PLAYER 1')
            self.text('CONTROLS',55,135,color=BLUE)
            for i,a in enumerate(ACTIONS):self.text(f'{LABELS[a]}: {self.bindings["p1"][a]}',55,174+i*31,font=self.ui.small)
        if self.mode=='pause':
            overlay=pygame.Surface((W,H),pygame.SRCALPHA);overlay.fill((0,0,0,190));self.screen.blit(overlay,(0,0))
            self.text('PAUSED',500,220,font=self.ui.big,center=True)
            self.button('Resume',(350,275,300,48),self.resume)
            self.button('Restart (discard run)',(350,335,300,48),lambda:self.start(bool(self.battle)))
            self.button('Lobby (discard run)',(350,395,300,48),self.lobby)
    def draw(self):
        self.buttons=[];self.screen.fill(BG)
        if self.mode=='lobby':
            self.title('T E T R I S','AI RESEARCH PROJECT  /  V0.2.1')
            for i,(label,fn) in enumerate((('Single Player',lambda:self.start()),('Two Players - Local',lambda:self.start(True)),('Leaderboard - TOP 10',lambda:self.show('scores')),('Settings',lambda:self.show('settings')),('Exit',lambda:setattr(self,'running',False)))):
                self.button(label,(320,160+i*79,360,60),fn)
        elif self.mode in ('play','pause'):self.draw_game()
        elif self.mode=='settings':
            self.title('SETTINGS','Click a key to change it. P, R, Enter and Esc are reserved.')
            self.text('ACTION',110,132,color=MUTED);self.text('PLAYER 1',445,132,color=BLUE,center=True);self.text('PLAYER 2',740,132,color=BLUE,center=True)
            for i,a in enumerate(ACTIONS):
                y=160+i*62;self.text(LABELS[a],110,y+12)
                for j,p in enumerate(('p1','p2')):
                    self.button('Press a key...' if self.capture==(p,a) else self.bindings[p][a],(330+j*295,y,230,46),lambda p=p,a=a:setattr(self,'capture',(p,a)))
            self.button('Restore defaults',(330,615,230,45),self.restore);self.button('Back',(625,615,230,45),self.lobby)
        elif self.mode=='scores':
            self.title('LEADERBOARD','SINGLE PLAYER  /  TOP 10')
            try:rows=self.store.scores()
            except (ValueError,OSError,TypeError) as e:rows=[];self.message=f'Unable to read: {e}'
            for x,t in ((100,'RANK'),(200,'PLAYER'),(540,'SCORE'),(700,'LINES'),(815,'TYPE')):self.text(t,x,125,color=MUTED)
            for i in range(10):
                y=157+i*44;pygame.draw.rect(self.screen,PANEL,(80,y,840,39),border_radius=5)
                self.text(f'{i+1:02}',102,y+8,color=GOLD if i==0 else MUTED)
                if i>=len(rows):self.text('-',200,y+8,color=MUTED);continue
                row=rows[i];ai=row['type']=='ai'
                self.text(row['name'],200,y+7,color=BLUE if ai else TEXT,font=self.namefont)
                if ai:self.buttons.append((pygame.Rect(180,y,330,39),lambda row=row:self.model(row)))
                self.text(f"{row['score']:,}",540,y+8);self.text(row.get('lines',0),700,y+8);self.text('AI >' if ai else 'Human',815,y+8,color=BLUE if ai else MUTED)
            self.button('Back',(380,615,240,44),self.lobby)
        elif self.mode=='detail':
            import textwrap
            row=self.detail;self.title('MODEL DETAILS',row['name'])
            entries=[f"Score: {row['score']:,}   Lines: {row.get('lines',0)}",f"Date: {row.get('date','')}",f"Rules: {row.get('ruleset','')}"]
            for k,v in row.get('model',{}).items():
                entries+=textwrap.wrap(f'{k}: {json.dumps(v,ensure_ascii=False)}',width=82) or ['']
            self.detail_scroll=min(self.detail_scroll,max(0,len(entries)-17))
            for i,t in enumerate(entries[self.detail_scroll:self.detail_scroll+17]):self.text(t,80,125+i*27,font=self.ui.small)
            self.button('Back',(380,615,240,44),lambda:self.show('scores'))
        elif self.mode in ('record','result'):
            g=self.games[0]; self.title('NEW RECORD!' if self.mode=='record' else self.battle.result if self.battle else 'GAME OVER')
            if self.battle:
                self.text(f'P1: {g.score:,}  |  P2: {self.games[1].score:,}',500,180,center=True,font=self.ui.big)
            else:
                self.text(f'{g.score:,}',500,170,center=True,font=self.ui.big,color=GOLD)
                self.text(f'Lines: {g.lines}  |  Pieces: {g.pieces}  |  Time: {int(self.elapsed)//60:02}:{int(self.elapsed)%60:02}',500,225,center=True)
            if self.mode=='record':
                self.text('Enter your name (max 16 characters)',500,285,center=True)
                pygame.draw.rect(self.screen,PANEL,(260,310,480,55),border_radius=7)
                pygame.draw.rect(self.screen,BLUE,(260,310,480,55),1,border_radius=7)
                self.text(self.name+self.composition+'|',275,325,font=self.namefont)
                self.button('Save record',(260,395,230,50),self.save_record)
                self.button('Skip',(510,395,230,50),self.skip_record)
            else:
                self.button('Play again',(350,325,300,52),lambda:self.start(bool(self.battle)))
                self.button('Lobby',(350,395,300,52),self.lobby)
        if self.message:self.text(self.message[:125],30,688,color=GOLD,font=self.ui.small)
        else:self.text('V0.2.1  |  Local data only',30,688,color=MUTED,font=self.ui.small)

def main():
    pygame.init()
    try:
        screen=pygame.display.set_mode((W,H));pygame.display.set_caption('AI Tetris V0.2.1')
        app=App(screen);clock=pygame.time.Clock()
        while app.running:
            dt=min(clock.tick(FPS)/1000,.1)
            for e in pygame.event.get():app.event(e)
            app.update(dt);app.draw();pygame.display.flip()
    finally:pygame.quit()
if __name__=='__main__':main()
