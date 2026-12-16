# Value table if the alphabet were A, B, C, D:
#          A    B    C    D
#     A    0   -2    4   -8
#     B   -1    1   -4    7
#     C    2   -3    3   -7
#     D   -5    5   -6    6
def cell_to_value(row, col):
    layer = max(row, col)
    index = layer * layer + layer + col - row
    return -(index + 1) // 2 if index % 2 else index // 2

CHUNK_SIZE = 2
ALPHABET = [chr(i) for i in range(32, 127)]
CHUNK_TO_VALUE = {x + y: cell_to_value(i, j) for i, x in enumerate(ALPHABET) for j, y in enumerate(ALPHABET)}
VALUE_TO_CHUNK = {value: chunk for chunk, value in CHUNK_TO_VALUE.items()}
