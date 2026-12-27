"""Interactive desktop demo of the exported NEU few-shot classifier."""
import argparse
import io
import json
import tkinter as tk
import zipfile
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, ImageTk

from edge_infer import model_input

ROOT = Path(__file__).resolve().parent
BG, WHITE, INK, MUTED = "#f0f4f3", "#ffffff", "#17312e", "#4f6662"
TEAL, DARK, ORANGE = "#087362", "#103d37", "#a75c32"
FONT = "Microsoft YaHei UI"
CHARTS = {"方法对比": "benchmark", "校准消融": "ablation", "光照与划痕召回率": "contrast",
          "混淆矩阵": "confusion", "误判个案": "case_study", "六类缺陷样图": "steel_examples"}


def label(parent, text="", size=10, color=INK, bold=False, bg=WHITE, **kw):
    return tk.Label(parent, text=text, font=(FONT, size, "bold" if bold else "normal"),
                    fg=color, bg=bg, anchor="w", **kw)


def button(parent, text, command, primary=False):
    return tk.Button(parent, text=text, command=command, font=(FONT, 10), cursor="hand2",
                     bg=TEAL if primary else "#e5eeeb", fg=WHITE if primary else INK,
                     activebackground=DARK, activeforeground=WHITE, relief="flat", bd=0,
                     padx=14, pady=6, highlightthickness=0)


class Demo:
    def __init__(self, root, run):
        self.root, self.run = root, run
        self.edge = run / "edge"
        self.meta = json.loads((self.edge / "labels.json").read_text(encoding="utf-8"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.net = ort.InferenceSession(str(self.edge / "steel_resnet12.onnx"), sess_options=options,
                                        providers=["CPUExecutionProvider"])
        self.classes = self.meta["classes"]
        self.names = [self.meta["chinese"][key] for key in self.classes]
        self.source = self.chart_image = None
        self.photos = []
        self.job = None
        root.title("带钢表面缺陷识别 · 小样本实验")
        root.geometry(f"{min(1160,root.winfo_screenwidth()-30)}x{min(760,root.winfo_screenheight()-90)}")
        root.minsize(830, 590)
        root.configure(bg=BG)
        header = tk.Frame(root, bg=DARK, padx=22, pady=12)
        header.pack(fill="x")
        label(header, "带钢表面缺陷识别", 20, WHITE, True, DARK).pack(side="left")
        label(header, f"ResNet12   /   {self.meta['size']} × {self.meta['size']}   /   CPU",
              10, "#d4ece5", bg=DARK).pack(side="right")
        tabs = ttk.Notebook(root)
        tabs.pack(fill="both", expand=True, padx=16, pady=12)
        style = ttk.Style(root)
        style.configure("TNotebook.Tab", font=(FONT, 11), padding=(18, 6))
        main = tk.Frame(tabs, bg=BG)
        charts = tk.Frame(tabs, bg=WHITE)
        tabs.add(main, text="缺陷识别")
        tabs.add(charts, text="实验图表")
        self.build_recognition(main)
        self.build_charts(charts)
        root.bind("<Control-o>", lambda _: self.open_image())
        self.load_sample()

    def build_recognition(self, parent):
        toolbar = tk.Frame(parent, bg=BG, pady=10)
        toolbar.pack(fill="x")
        button(toolbar, "打开图像…", self.open_image, True).pack(side="left", padx=(0, 16))
        label(toolbar, "数据集样例", bg=BG).pack(side="left", padx=(0, 6))
        self.archive = ROOT / "data/raw/neu.zip"
        choices = self.names if self.archive.exists() else ["内置示例"]
        self.choice = ttk.Combobox(toolbar, values=choices, state="readonly", width=11, font=(FONT,10))
        self.choice.current(0)
        self.choice.pack(side="left")
        self.choice.bind("<<ComboboxSelected>>", lambda _: self.load_sample())
        self.filename = label(toolbar, bg=BG, color=MUTED)
        self.filename.pack(side="left", padx=12)
        area = tk.Frame(parent, bg=BG)
        area.pack(expand=True, fill="both")
        area.rowconfigure(0, weight=1)
        self.previews, self.answers = [], []
        for col, title in enumerate(("原图预览", "光照调整预览", "调整后的类别得分")):
            area.columnconfigure(col, weight=1, uniform="panel")
            pane = tk.Frame(area, bg=WHITE, padx=14, pady=12)
            pane.grid(row=0, column=col, sticky="nsew", padx=(0, 6) if col < 2 else (0, 0))
            label(pane, title, 13, bold=True).pack(fill="x", pady=(0,8))
            if col < 2:
                canvas = tk.Canvas(pane, bg="#192725", bd=0, highlightthickness=0)
                canvas.pack(fill="both", expand=True)
                canvas.bind("<Configure>", lambda _: self.queue_draw())
                self.previews.append(canvas)
                result = label(pane, size=13, color=TEAL, bold=True)
                result.pack(fill="x", pady=(8,0))
                self.answers.append(result)
            else:
                label(pane, "与六个类别原型的余弦相似度", 9, MUTED).pack(fill="x")
                self.scores = tk.Canvas(pane, bg=WHITE, highlightthickness=0, width=200, height=190)
                self.scores.pack(fill="both", expand=True)
                self.scores.bind("<Configure>", lambda _: self.queue_draw())
        controls = tk.Frame(parent, bg=WHITE, padx=16, pady=7)
        controls.pack(fill="x", pady=(8,0))
        self.brightness, self.contrast = tk.DoubleVar(value=1.), tk.DoubleVar(value=1.)
        for col, (name, var, lo, hi) in enumerate((("亮度",self.brightness,.4,1.6),("对比度",self.contrast,.25,1.5))):
            controls.columnconfigure(col*2+1, weight=1)
            label(controls, name).grid(row=0, column=col*2, padx=(4,6))
            tk.Scale(controls, variable=var, from_=lo, to=hi, orient="horizontal", resolution=.01,
                     command=lambda _: self.queue_draw(), font=(FONT,9), bg=WHITE, fg=INK,
                     troughcolor="#d2e1dd", activebackground=TEAL, highlightthickness=0, bd=0,
                     length=110).grid(row=0, column=col*2+1, sticky="ew", padx=(0,12))
        button(controls, "恢复原图参数", self.reset).grid(row=0,column=4)
        label(parent, f"预览保留原图纹理，分类模型读取 {self.meta['size']} × {self.meta['size']} 像素的图块。", 9,
              MUTED, bg=BG).pack(fill="x", pady=(6,0))

    def build_charts(self, parent):
        toolbar = tk.Frame(parent, bg=WHITE, padx=14, pady=10)
        toolbar.pack(fill="x")
        label(toolbar, "选择图表", 11, bold=True).pack(side="left", padx=(0,10))
        self.chart_choice = ttk.Combobox(toolbar, values=list(CHARTS), state="readonly", width=18, font=(FONT,10))
        self.chart_choice.current(0)
        self.chart_choice.pack(side="left")
        self.chart_choice.bind("<<ComboboxSelected>>", lambda _: self.load_chart())
        label(toolbar, f"实验结果目录   {self.run.name}", 9, MUTED).pack(side="right")
        self.chart = tk.Canvas(parent, bg=WHITE, highlightthickness=0)
        self.chart.pack(expand=True, fill="both")
        self.chart.bind("<Configure>", lambda _: self.draw_chart())
        self.load_chart()

    def load_chart(self):
        path = self.run / "figures" / (CHARTS[self.chart_choice.get()] + ".png")
        self.chart_image = None
        if path.is_file():
            with Image.open(path) as im:
                self.chart_image = im.convert("RGB")
        self.draw_chart()

    def draw_chart(self):
        self.chart.delete("all")
        w, h = self.chart.winfo_width(), self.chart.winfo_height()
        if min(w,h) < 4:
            return
        if self.chart_image is None:
            self.chart.create_text(w/2,h/2,text="当前实验尚未生成此图。",font=(FONT,12),fill=MUTED)
            return
        im = self.chart_image.copy()
        im.thumbnail((w-2,h-2), Image.Resampling.LANCZOS)
        self.chart_photo = ImageTk.PhotoImage(im)
        self.chart.create_image(w/2,h/2,image=self.chart_photo)

    def reset(self):
        self.brightness.set(1.)
        self.contrast.set(1.)
        self.queue_draw()

    def set_image(self, payload, name, known=None):
        try:
            with Image.open(io.BytesIO(payload)) as image:
                original = image.convert("RGB")
            source = model_input(original, self.meta["size"])
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            messagebox.showerror("图像读取失败", str(exc), parent=self.root)
            return
        self.original = original
        self.source = source
        self.clean_scores = self.predict(source)
        self.filename.config(text=f"{name}    ·    {original.width} × {original.height}" +
                             (f"    ·    真实类别  {known}" if known else ""))
        self.reset()

    def open_image(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择带钢缺陷图块",
                   filetypes=[("常见图像","*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),("所有文件","*")])
        if path:
            try:
                payload = Path(path).read_bytes()
            except OSError as exc:
                messagebox.showerror("读取失败",str(exc),parent=self.root)
                return
            self.choice.set("")
            self.set_image(payload, Path(path).name)

    def load_sample(self):
        i = self.choice.current()
        if self.archive.is_file() and i >= 0:
            key = self.classes[i]
            number = {"patches": 272, "scratches": 265}.get(key, 241)
            filename = f"{key}_{number}.jpg"
            with zipfile.ZipFile(self.archive) as data:
                payload = data.read(f"NEU-DET/validation/images/{key}/{filename}")
            self.set_image(payload,filename,self.names[i])
        else:
            name = "example.jpg"
            actual = self.meta["examples"][name]["actual"]
            self.set_image((self.edge/name).read_bytes(),name,self.meta["chinese"][actual])

    def predict(self, x):
        return self.net.run(["scores"], {"images": x})[0][0]

    def queue_draw(self):
        if self.job is not None:
            self.root.after_cancel(self.job)
        self.job = self.root.after(30,self.draw)

    def draw(self):
        self.job = None
        if self.source is None:
            return
        mean = self.source.mean()
        contrast, brightness = self.contrast.get(), self.brightness.get()
        changed = np.clip((mean + (self.source-mean)*contrast)*brightness, 0, 1).astype(np.float32)
        adjusted_scores = self.predict(changed)
        levels = np.arange(256, dtype=np.float32) / 255
        lut = np.rint(np.clip((mean + (levels-mean)*contrast)*brightness, 0, 1)*255).astype(np.uint8)
        adjusted_preview = self.original if (brightness, contrast) == (1., 1.) else self.original.point(lut.tolist()*3)
        self.photos = []
        for canvas, result, preview, scores in zip(self.previews,self.answers,(self.original,adjusted_preview),(self.clean_scores,adjusted_scores)):
            size = (max(1,canvas.winfo_width()-12), max(1,canvas.winfo_height()-12))
            photo = ImageTk.PhotoImage(ImageOps.contain(preview, size, Image.Resampling.LANCZOS))
            self.photos.append(photo)
            canvas.delete("all")
            canvas.create_image(canvas.winfo_width()/2,canvas.winfo_height()/2,image=photo)
            result.config(text="预测  " + self.names[int(np.argmax(scores))])
        self.draw_scores(adjusted_scores)

    def draw_scores(self, scores):
        c = self.scores
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if min(w,h) < 4:
            return
        row = min(51, max(24, (h-22)/6))
        top = max(3,(h-row*6-15)/2)
        zero = w/2
        for rank, i in enumerate(np.argsort(-scores)):
            y = top + row*rank
            color = TEAL if rank == 0 else MUTED
            c.create_text(1,y,anchor="nw",text=self.names[i],font=(FONT,10),fill=color)
            c.create_text(w-2,y,anchor="ne",text=f"{scores[i]:+.3f}",font=("Consolas",11),fill=color)
            y += min(22,row*.65)
            c.create_line(2,y,w-2,y,fill="#e4ebe9",width=4)
            c.create_line(zero,y-4,zero,y+4,fill="#91a8a2")
            c.create_line(zero,y,zero+float(scores[i])*(w/2-3),y,fill=TEAL if scores[i]>=0 else ORANGE,width=4)


if __name__ == "__main__":
    latest = ROOT / "results/rerun_48"
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=latest if (latest/"edge/steel_resnet12.onnx").exists()
                        else ROOT/"results/classroom")
    root = tk.Tk()
    try:
        app = Demo(root, parser.parse_args().run.resolve())
    except Exception as exc:
        root.withdraw()
        messagebox.showerror("实验界面启动失败", str(exc), parent=root)
        root.destroy()
        raise
    root.mainloop()
