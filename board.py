from config import COLS, ROWS

class Board:
    def __init__(self):
        self.grid = [[None] * COLS for _ in range(ROWS)]

    def fits(self, cells):
        return all(0 <= x < COLS and -4 <= y < ROWS and (y < 0 or self.grid[y][x] is None) for x,y in cells)

    def lock(self, cells, kind):
        cells = tuple(cells)
        if not self.fits(cells) or any(y < 0 for _,y in cells):
            return False
        for x,y in cells:
            self.grid[y][x] = kind
        return True

    def clear_lines(self):
        remaining = [row for row in self.grid if not all(cell is not None for cell in row)]
        count = ROWS - len(remaining)
        self.grid = [[None]*COLS for _ in range(count)] + remaining
        return count

    def features(self):
        heights, holes = [], 0
        for x in range(COLS):
            occupied = [y for y in range(ROWS) if self.grid[y][x] is not None]
            if not occupied:
                heights.append(0)
                continue
            top = occupied[0]
            heights.append(ROWS-top)
            holes += sum(self.grid[y][x] is None for y in range(top+1, ROWS))
        return {'holes': holes, 'aggregate_height': sum(heights), 'max_height': max(heights),
                'bumpiness': sum(abs(a-b) for a,b in zip(heights, heights[1:]))}
