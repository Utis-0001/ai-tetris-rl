import pygame
from storage import DEFAULTS

class Controller:
    def __init__(self, bindings=None):
        self.bindings=bindings or DEFAULTS['p1']
        self.keys={action:pygame.key.key_code(name) for action,name in self.bindings.items()}
        self.actions={key:action for action,key in self.keys.items()}
        self.reset()

    def reset(self):
        self.horizontal=None
        self.horizontal_time=self.down_time=0.0
        self.repeating=False
        self.held=set()

    def keydown(self,key,game):
        action=self.actions.get(key)
        if not action or key in self.held: return
        self.held.add(key)
        game.act(action)
        if action in ('left','right'):
            self.horizontal=key
            self.horizontal_time=0.0
            self.repeating=False
        if action=='down': self.down_time=0.0

    def keyup(self,key):
        self.held.discard(key)

    def update(self,dt,game):
        if self.horizontal not in self.held:
            other=next((self.keys[a] for a in ('left','right') if self.keys[a] in self.held),None)
            if other!=self.horizontal:
                self.horizontal=other
                self.horizontal_time=0.0
                self.repeating=False
                if other is not None: game.act(self.actions[other])
        if self.horizontal is not None:
            self.horizontal_time+=dt
            interval=.045 if self.repeating else .15
            while self.horizontal_time>=interval:
                self.horizontal_time-=interval
                game.act(self.actions[self.horizontal])
                self.repeating=True
                interval=.045
        if self.keys['down'] in self.held:
            self.down_time+=dt
            while self.down_time>=.045:
                self.down_time-=.045
                game.act('down')
        else: self.down_time=0.0
