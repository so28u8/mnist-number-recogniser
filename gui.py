import tkinter as tk
from tkinter import ttk
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from neural_network import NeuralNetwork
from scipy import ndimage


class DigitRecognizerGUI:
    def __init__(self, model):
        self.model = model
        self.window = tk.Tk()
        self.window.title("Számjegy Felismerő")
        self.window.configure(bg="#1e1e1e")
        self.window.resizable(False, False)

        self.canvas_size = 400
        self.brush_size = 16

        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw = ImageDraw.Draw(self.image)

        self._build_ui()

    def _build_ui(self):
        left_frame = tk.Frame(self.window, bg="#1e1e1e")
        left_frame.pack(side=tk.LEFT, padx=20, pady=20)

        tk.Label(left_frame, text="Rajzolj egy számot!", bg="#1e1e1e", fg="white",
                 font=("Arial", 16, "bold")).pack(pady=(0, 10))

        self.canvas = tk.Canvas(left_frame, width=self.canvas_size, height=self.canvas_size,
                                bg="black", cursor="crosshair",
                                highlightthickness=2, highlightbackground="#444")
        self.canvas.pack()

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)

        btn_frame = tk.Frame(left_frame, bg="#1e1e1e")
        btn_frame.pack(pady=10, fill=tk.X)

        tk.Button(btn_frame, text="Felismerés", command=self.predict,
                  bg="#4CAF50", fg="white", font=("Arial", 13, "bold"),
                  relief=tk.FLAT, padx=10, pady=6).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))

        tk.Button(btn_frame, text="Törlés", command=self.clear,
                  bg="#f44336", fg="white", font=("Arial", 13, "bold"),
                  relief=tk.FLAT, padx=10, pady=6).pack(side=tk.LEFT, expand=True, fill=tk.X)

        right_frame = tk.Frame(self.window, bg="#1e1e1e")
        right_frame.pack(side=tk.LEFT, padx=(0, 20), pady=20, fill=tk.Y)

        tk.Label(right_frame, text="Eredmény", bg="#1e1e1e", fg="white",
                 font=("Arial", 16, "bold")).pack(pady=(0, 5))

        self.result_label = tk.Label(right_frame, text="?", bg="#2d2d2d", fg="#4CAF50",
                                     font=("Arial", 80, "bold"), width=3, relief=tk.FLAT)
        self.result_label.pack(pady=(0, 15))

        tk.Label(right_frame, text="Valószínűségek:", bg="#1e1e1e", fg="#aaaaaa",
                 font=("Arial", 12)).pack(anchor=tk.W)

        self.bar_frame = tk.Frame(right_frame, bg="#1e1e1e")
        self.bar_frame.pack(fill=tk.X)

        self.bars = []
        self.pct_labels = []

        bar_width = 220

        for i in range(10):
            row = tk.Frame(self.bar_frame, bg="#1e1e1e")
            row.pack(fill=tk.X, pady=2)

            tk.Label(row, text=str(i), bg="#1e1e1e", fg="white",
                     font=("Arial", 12, "bold"), width=2).pack(side=tk.LEFT)

            bg_bar = tk.Frame(row, bg="#333333", width=bar_width, height=20)
            bg_bar.pack(side=tk.LEFT, padx=5)
            bg_bar.pack_propagate(False)

            fill_bar = tk.Frame(bg_bar, bg="#4CAF50", width=0, height=20)
            fill_bar.place(x=0, y=0, height=20)

            pct = tk.Label(row, text="0.0%", bg="#1e1e1e", fg="#aaaaaa",
                           font=("Arial", 11), width=6)
            pct.pack(side=tk.LEFT)

            self.bars.append((fill_bar, bar_width))
            self.pct_labels.append(pct)

    def paint(self, event):
        x, y = event.x, event.y
        r = self.brush_size
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="?", fg="#4CAF50")
        for i in range(10):
            fill_bar, max_width = self.bars[i]
            fill_bar.place(x=0, y=0, width=0, height=20)
            self.pct_labels[i].config(text="0.0%", fg="#aaaaaa")

    def _preprocess_mnist(self):

        img = self.image.copy()
        arr = np.array(img)

        if arr.max() == 0:
            return np.zeros((1, 784), dtype=np.float32)

        rows = np.any(arr > 0, axis=1)
        cols = np.any(arr > 0, axis=0)
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]

        cropped = arr[rmin:rmax + 1, cmin:cmax + 1]

        h, w = cropped.shape
        if h > w:
            new_h = 20
            new_w = max(1, int(round(20.0 * w / h)))
        else:
            new_w = 20
            new_h = max(1, int(round(20.0 * h / w)))

        cropped_img = Image.fromarray(cropped)
        resized = cropped_img.resize((new_w, new_h), Image.LANCZOS)
        resized_arr = np.array(resized, dtype=np.float32)

        result = np.zeros((28, 28), dtype=np.float32)
        pad_top = (28 - new_h) // 2
        pad_left = (28 - new_w) // 2
        result[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized_arr

        cy, cx = ndimage.center_of_mass(result)
        shift_x = int(round(14 - cx))
        shift_y = int(round(14 - cy))
        result = np.roll(result, shift_y, axis=0)
        result = np.roll(result, shift_x, axis=1)

        result_img = Image.fromarray(result.astype(np.uint8))
        result_img = result_img.filter(ImageFilter.GaussianBlur(radius=0.8))
        result_arr = np.array(result_img, dtype=np.float32) / 255.0

        return result_arr.reshape(1, 784)

    def predict(self):
        arr = self._preprocess_mnist()

        _, A2, _ = self.model.feedForward(arr)
        probs = A2[0]
        predicted = np.argmax(probs)

        self.result_label.config(text=str(predicted), fg="#4CAF50")

        for i in range(10):
            pct = probs[i] * 100
            fill_bar, max_width = self.bars[i]
            bar_w = int(pct / 100 * max_width)
            color = "#4CAF50" if i == predicted else "#2196F3"
            fill_bar.config(bg=color)
            fill_bar.place(x=0, y=0, width=bar_w, height=20)
            self.pct_labels[i].config(text=f"{pct:.1f}%",
                                       fg="white" if i == predicted else "#aaaaaa")

    def run(self):
        self.window.mainloop()