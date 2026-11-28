# Fixed rotation boxes; I uses 4x4, O uses 2x2, others use 3x3.
SHAPES = {
    'I': ('....', 'IIII', '....', '....'),
    'O': ('OO', 'OO'),
    'T': ('.T.', 'TTT', '...'),
    'S': ('.SS', 'SS.', '...'),
    'Z': ('ZZ.', '.ZZ', '...'),
    'J': ('J..', 'JJJ', '...'),
    'L': ('..L', 'LLL', '...'),
}
COLORS = {'I': (49,201,224), 'O': (245,204,68), 'T': (170,105,230),
          'S': (76,204,117), 'Z': (240,85,98), 'J': (79,133,241), 'L': (244,155,65)}

def rotations(kind):
    matrix = SHAPES[kind]
    result = []
    for _ in range(4):
        result.append(tuple((x,y) for y,row in enumerate(matrix) for x,v in enumerate(row) if v != '.'))
        matrix = tuple(''.join(row) for row in zip(*matrix[::-1]))
    return tuple(result)

ROTATIONS = {k: rotations(k) for k in SHAPES}

# Neutral garbage blocks, not included in the seven-bag.
COLORS['G'] = (120, 132, 151)
