import pyautogui
import time
from tensorflow.keras.models import load_model
import cv2
import numpy as np
import chess
import chess.engine
import keyboard

is_withe = True
region = (227, 153, 804, 804) 

clases = ["alfil_blanco", "alfil_negro","caballo_blanco","caballo_negro",
          "peon_blanco","peon_negro","rey_blanco","rey_negro",
          "reyna_blanco","reyna_negro","torre_blanco","torre_negro","vacio"]

fen_map = {
    "peon_blanco": "P", "caballo_blanco": "N", "alfil_blanco": "B",
    "torre_blanco": "R", "reyna_blanco": "Q", "rey_blanco": "K",
    "peon_negro": "p", "caballo_negro": "n", "alfil_negro": "b",
    "torre_negro": "r", "reyna_negro": "q", "rey_negro": "k",
    "vacio": "1"
}

model = load_model("modelo.h5")
engine = chess.engine.SimpleEngine.popen_uci("C:\\Program Files (x86)\\stockfish\\stockfish.exe")
print('iniciando..')

def get_fen(board):
    fen_rows = []
    for row in board:
        fen_row = ""
        empty = 0
        for sq in row:
            if sq == "1":
                empty += 1
            else:
                if empty > 0:
                    fen_row += str(empty)
                    empty = 0
                fen_row += sq
        if empty > 0:
            fen_row += str(empty)
        fen_rows.append(fen_row)
    if not is_withe:
        fen_rows = fen_rows[::-1]
    fen = "/".join(fen_rows)
    fen = fen + f" {'w' if is_withe else 'b'} KQkq - 0 1"
    return fen

def square_to_screen(row, col, is_white_bottom=True):
    if is_white_bottom:
        screen_row = 7 - row
        screen_col = col
    else:
        screen_row = row
        screen_col = col
    
    x = x0 + screen_col * cell_w + cell_w // 2
    y = y0 + screen_row * cell_h + cell_h // 2
    return x, y

while True:
    if keyboard.is_pressed('space'):
        start_time = time.time()

        # Captura y conversión a numpy
        screenshot = pyautogui.screenshot(region=region)
        img_np = np.array(screenshot)  # shape (h, w, 3)
        h, w = img_np.shape[:2]
        cell_w, cell_h = w // 8, h // 8

        # Preparar batch para predicción
        casillas = []
        for i in range(8):
            for j in range(8):
                c = img_np[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
                c = cv2.cvtColor(c, cv2.COLOR_RGB2BGR)
                c = cv2.resize(c, (128,128))
                c = c.astype("float32") / 255.0
                casillas.append(c)
        casillas = np.array(casillas)
        preds = model.predict(casillas, verbose=0)
        clase_idx = np.argmax(preds, axis=1)

        # Reconstruir tablero FEN
        board = []
        for i in range(8):
            row = []
            for j in range(8):
                clase = clases[clase_idx[i*8 + j]]
                row.append(fen_map[clase])
            board.append(row)

        fen = get_fen(board)
        print(f'fen: {fen}')
        board_chess = chess.Board(fen)

        # Jugada del engine
        result = engine.play(board_chess, chess.engine.Limit(time=0.5))  # más rápido
        move = result.move
        from_square = move.from_square
        to_square = move.to_square
        from_row, from_col = chess.square_rank(from_square), chess.square_file(from_square)
        to_row, to_col = chess.square_rank(to_square), chess.square_file(to_square)

        # Movimiento del mouse (más rápido)
        x0, y0, w, h = region
        cell_w, cell_h = w // 8, h // 8
        fx, fy = square_to_screen(from_row, from_col, is_withe)
        tx, ty = square_to_screen(to_row, to_col, is_withe)
        pyautogui.moveTo(fx, fy, duration=0.05)
        pyautogui.dragTo(tx, ty, duration=0.1)

        end_time = time.time()
        print(f"⏱ Tiempo total: {end_time - start_time:.2f} segundos")
        print(f"♟️ Jugada: {move}")

    if keyboard.is_pressed('esc'):
        print('saliendo')
        break
    if keyboard.is_pressed('w'):
        is_withe = True
    if keyboard.is_pressed('b'):
        is_withe = False


engine.quit()
