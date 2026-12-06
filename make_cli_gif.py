"""
docs/make_cli_gif.py -- regenerate docs/assets/cli_demo.gif + cli_demo.png for the README.

    pip install pillow
    python docs/make_cli_gif.py

It RUNS the real CLI commands below and renders their ACTUAL captured output as a terminal-style
animation (typing effect added for readability). It is a rendering of real output, not a screen
recording. Edit COMMANDS to change what is shown.
"""
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "assets")
COMMANDS = [
    "python cli.py teleport --theta 1.2 --phi 0.5",
    "python cli.py qkd --qubits 400 --eve",
    "python cli.py mps-demo --qubits 100",
]
W, H, PAD, LINE = 980, 560, 18, 21
BG, FG, PROMPT, DIM, ACC = (13, 17, 28), (222, 232, 245), (0, 184, 169), (120, 135, 160), (245, 166, 35)


def font(size=15):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "C:/Windows/Fonts/consola.ttf",
              "/System/Library/Fonts/Menlo.ttc"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def run(cmd):
    env = dict(os.environ, PYTHONPATH=ROOT)
    args = [sys.executable if a == "python" else a for a in cmd.split()]
    r = subprocess.run(args, capture_output=True, text=True, cwd=ROOT, env=env, timeout=120)
    return (r.stdout + r.stderr).rstrip().splitlines()


def frame(lines, f):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 34], fill=(26, 33, 52))
    for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        d.ellipse([14 + i * 22, 11, 26 + i * 22, 23], fill=c)
    d.text((W // 2 - 110, 9), "my_quantum_core  -  CLI", font=font(14), fill=DIM)
    y = 46
    for kind, text in lines[-(H - 56) // LINE:]:
        col = {"prompt": PROMPT, "out": FG, "dim": DIM, "acc": ACC}[kind]
        if kind == "prompt":
            d.text((PAD, y), "$ ", font=f, fill=PROMPT)
            d.text((PAD + 22, y), text, font=f, fill=(255, 255, 255))
        else:
            d.text((PAD, y), text[:112], font=f, fill=col)
        y += LINE
    return im


def main():
    os.makedirs(OUT, exist_ok=True)
    f = font()
    frames, durs, shown = [], [], []
    for cmd in COMMANDS:
        out = run(cmd)
        step = max(2, len(cmd) // 12)
        for i in range(0, len(cmd) + step, step):
            frames.append(frame(shown + [("prompt", cmd[:i] + "_")], f)); durs.append(60)
        shown.append(("prompt", cmd))
        for ln in out:
            shown.append(("acc" if "DETECTED" in ln or "fidelity" in ln else "out", ln))
            frames.append(frame(shown, f)); durs.append(110)
        shown.append(("dim", ""))
        durs[-1] = 1400
    frames.append(frame(shown, f)); durs.append(2800)
    frames[0].save(os.path.join(OUT, "cli_demo.gif"), save_all=True, append_images=frames[1:],
                   duration=durs, loop=0, optimize=True)
    frames[-1].save(os.path.join(OUT, "cli_demo.png"))
    print("wrote docs/assets/cli_demo.gif and cli_demo.png")


if __name__ == "__main__":
    main()
