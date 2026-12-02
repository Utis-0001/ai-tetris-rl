"""Shared Pygame rendering primitives, with optional system CJK fonts."""
import pygame
from config import *
from pieces import COLORS, ROTATIONS

BG=(13,18,29); PANEL=(24,32,48); TEXT=(234,240,249); MUTED=(155,169,190); GRID=(29,38,53)

# No fonts are redistributed. Match installed Windows/macOS/Linux CJK fonts.
CJK_FONTS=(
    'microsoftjhenghei', 'microsoftjhengheiui', 'microsoftyahei',
    'pingfangtc', 'heiti tc', 'notosanscjktc', 'notosanscjk',
    'noto sans cjk tc', 'wenquanyizenhei', 'arialunicodems',
    'simsun',
)


def find_cjk_font():
    for name in CJK_FONTS:
        path=pygame.font.match_font(name)
        if path:
            return path
    return None


class Renderer:
    def __init__(self, screen):
        self.screen=screen
        self.cjk_path=find_cjk_font()
        self.set_language('en')

    def set_language(self, language):
        if language == 'zh-TW' and self.cjk_path:
            self.font=pygame.font.Font(self.cjk_path,20)
            self.small=pygame.font.Font(self.cjk_path,15)
            self.big=pygame.font.Font(self.cjk_path,36)
            self.big.set_bold(True)
        else:
            self.font=pygame.font.SysFont('Arial',20)
            self.small=pygame.font.SysFont('Arial',15)
            self.big=pygame.font.SysFont('Arial',36,bold=True)
        self.namefont=pygame.font.Font(self.cjk_path,22) if self.cjk_path else self.font

    def text(self, text, x, y, color=TEXT, font=None, center=False):
        img=(font or self.font).render(str(text),True,color)
        self.screen.blit(img,img.get_rect(center=(x,y)) if center else (x,y))

    def block(self,x,y,kind,size=CELL,ghost=False):
        color=COLORS[kind]
        r=pygame.Rect(x+1,y+1,size-2,size-2)
        pygame.draw.rect(self.screen,color,r,2 if ghost else 0,border_radius=3)
        if not ghost:
            pygame.draw.line(self.screen,tuple(min(255,c+45) for c in color),(x+4,y+4),(x+size-5,y+4),2)

    def preview(self, kind, rect):
        pygame.draw.rect(self.screen,PANEL,rect,border_radius=7)
        if not kind:return
        cells=ROTATIONS[kind][0];size=20
        minx=min(x for x,y in cells);maxx=max(x for x,y in cells)
        miny=min(y for x,y in cells);maxy=max(y for x,y in cells)
        ox=rect.centerx-(maxx-minx+1)*size//2
        oy=rect.centery-(maxy-miny+1)*size//2
        for x,y in cells:self.block(ox+(x-minx)*size,oy+(y-miny)*size,kind,size)

    # Legacy renderer API retained; the V0.2.x game lobby is drawn by main.App.
    def draw(self,game,mode):
        s=self.screen;s.fill(BG)
        self.text('T E T R I S',WIDTH//2,25,font=self.big,center=True)
        pygame.draw.rect(s,(8,12,20),(BOARD_X,BOARD_Y,COLS*CELL,ROWS*CELL))
        for y,row in enumerate(game.board.grid):
            for x,kind in enumerate(row):
                px,py=BOARD_X+x*CELL,BOARD_Y+y*CELL
                pygame.draw.rect(s,GRID,(px,py,CELL,CELL),1)
                if kind:self.block(px,py,kind)
        if not game.game_over:
            for x,y in game.cells(y=game.ghost_y()):
                if 0<=y<ROWS:self.block(BOARD_X+x*CELL,BOARD_Y+y*CELL,game.kind,ghost=True)
            for x,y in game.cells():
                if 0<=y<ROWS:self.block(BOARD_X+x*CELL,BOARD_Y+y*CELL,game.kind)
        self.text('HOLD',32,60,MUTED)
        self.preview(game.hold,pygame.Rect(30,90,155,84))
        for i,(label,value) in enumerate((('SCORE',game.score),('LINES',game.lines),('LEVEL',game.level),('PIECES',game.pieces))):
            self.text(label,32,201+i*75,MUTED,self.small)
            self.text(value,32,220+i*75,font=self.big)
        self.text('NEXT',530,60,MUTED)
        for i,kind in enumerate(game.queue[:NEXT_COUNT]):
            self.preview(kind,pygame.Rect(530,90+77*i,185,69))
        for i,t in enumerate(('Arrows: Move / Rotate','Z / X: Rotate','Space: Hard drop','C: Hold   P: Pause','R: Restart   Esc: Menu')):
            self.text(t,530,282+24*i,MUTED,self.small)
        self.text('MANUAL  /  V0.1.1',32,635,MUTED,self.small)
        if mode!='play' or game.game_over:
            overlay=pygame.Surface((WIDTH,HEIGHT),pygame.SRCALPHA);overlay.fill((5,9,17,195));s.blit(overlay,(0,0))
            title='GAME OVER' if game.game_over and mode=='play' else 'TETRIS' if mode=='menu' else 'PAUSED'
            subtitle='Enter / R: New game' if title!='PAUSED' else 'P / Enter: Resume'
            self.text(title,WIDTH//2,HEIGHT//2-48,font=self.big,center=True)
            self.text(subtitle,WIDTH//2,HEIGHT//2+8,center=True)
            if mode=='menu':self.text('Single player  |  Esc: Exit',WIDTH//2,HEIGHT//2+43,MUTED,center=True)
