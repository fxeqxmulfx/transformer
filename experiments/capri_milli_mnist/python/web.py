"""A small web page for a trained Capri-Milli MNIST: draw a digit and the model reads it; pick a digit and the model
draws eight of it, pixel by pixel along the snake.

    uv run web.py --run ../runs/w128-d3-f128-u30000-wd0.1-lr0.003

then open http://localhost:8000. The page draws with the mouse or a finger on a 280 by 280 pad. Before reading, the
ink is put in the frame MNIST's digits were put in: its bounding box scaled to fit 20 by 20 pixels, its center of mass
at the center of the 28 by 28 image, and every pixel of at least 128 white.
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

import capri_milli_mnist as program

DRAWINGS = 8

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Capri-Milli MNIST</title>
<style>
  body { font: 15px/1.45 system-ui, sans-serif; background: #f3f2ee; color: #1f1f1f; margin: 28px; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  h2 { font-size: 17px; margin: 0 0 12px; }
  .note { color: #666; margin: 0 0 20px; }
  main { display: flex; gap: 28px; flex-wrap: wrap; align-items: flex-start; }
  section { background: #fff; border-radius: 10px; padding: 18px 22px; box-shadow: 0 1px 3px #0002; }
  canvas { image-rendering: pixelated; background: #000; border-radius: 4px; }
  #pad { touch-action: none; cursor: crosshair; width: 280px; height: 280px; }
  .row { display: flex; gap: 8px; align-items: center; margin: 10px 0; flex-wrap: wrap; }
  button { font: inherit; padding: 5px 12px; border: 1px solid #bbb; border-radius: 6px; background: #fafafa;
           cursor: pointer; }
  button:hover { background: #eee; }
  button.chosen { background: #2f5d8a; color: #fff; border-color: #2f5d8a; }
  .bars { display: grid; grid-template-columns: 14px 200px 52px; gap: 3px 8px; align-items: center;
          font-variant-numeric: tabular-nums; }
  .bar { height: 13px; background: #2f5d8a; border-radius: 2px; }
  .best { font-weight: 600; }
  .drawings { display: grid; grid-template-columns: repeat(4, 96px); gap: 10px; margin-top: 12px; }
  .drawings figure { margin: 0; text-align: center; font-size: 13px; color: #555; }
  .drawings canvas { width: 96px; height: 96px; display: block; }
  input[type=range] { width: 150px; }
</style>
</head>
<body>
<h1>Capri-Milli MNIST</h1>
<p class="note" id="model"></p>
<main>
<section>
  <h2>Image &rarr; digit</h2>
  <canvas id="pad" width="280" height="280"></canvas>
  <div class="row">
    <button id="clear">Clear</button>
    <button id="example">A test digit</button>
    <span id="truth"></span>
  </div>
  <div class="row">The model reads <canvas id="seen" width="28" height="28" style="width:84px;height:84px"></canvas></div>
  <div class="bars" id="bars"></div>
</section>
<section>
  <h2>Digit &rarr; image</h2>
  <div class="row" id="digits"></div>
  <div class="row">guidance <input id="guidance" type="range" min="0" max="4" step="0.5" value="2">
    <span id="guidance-value"></span></div>
  <div class="row">temperature <input id="temperature" type="range" min="0.5" max="1.5" step="0.1" value="1">
    <span id="temperature-value"></span></div>
  <div class="row"><button id="draw">Draw eight</button> <span id="timing"></span></div>
  <div class="drawings" id="drawings"></div>
</section>
</main>
<script>
const SIDE = 28, PIXELS = SIDE * SIDE, PAD = 280;
// The index y * 28 + x of the pixel at each step of the snake: even rows from the left, odd ones from the right.
const SNAKE = Array.from({length: PIXELS}, (_, step) => {
  const y = Math.floor(step / SIDE), along = step % SIDE;
  return y * SIDE + (y % 2 === 0 ? along : SIDE - 1 - along);
});
const pad = document.getElementById("pad"), context = pad.getContext("2d");
let loaded = null;  // a test digit's pixels, read as they are until the pad is drawn on

async function ask(path, body) {
  const response = await fetch(path, body === undefined ? {} : {method: "POST", body: JSON.stringify(body)});
  return response.json();
}

function paint(canvas, pixels) {
  const picture = canvas.getContext("2d"), image = picture.createImageData(SIDE, SIDE);
  pixels.forEach((value, index) => {
    image.data.fill(value ? 255 : 0, 4 * index, 4 * index + 3);
    image.data[4 * index + 3] = 255;
  });
  picture.putImageData(image, 0, 0);
}

function clearPad() {
  context.fillStyle = "#000";
  context.fillRect(0, 0, PAD, PAD);
  loaded = null;
  document.getElementById("truth").textContent = "";
}

let stroking = false, last = null;
function point(event) {
  const box = pad.getBoundingClientRect();
  return [(event.clientX - box.left) * PAD / box.width, (event.clientY - box.top) * PAD / box.height];
}
function line(from, to) {
  context.strokeStyle = "#fff"; context.lineWidth = 22; context.lineCap = "round";
  context.beginPath(); context.moveTo(...from); context.lineTo(...to); context.stroke();
}
pad.addEventListener("pointerdown", event => {
  stroking = true; loaded = null; last = point(event); line(last, last);
  document.getElementById("truth").textContent = "";
});
pad.addEventListener("pointermove", event => {
  if (!stroking) return;
  const next = point(event); line(last, next); last = next;
});
addEventListener("pointerup", () => { if (stroking) { stroking = false; read(); } });

// The ink in MNIST's frame: its bounding box scaled to fit 20 by 20, averaged over each pixel it covers, moved so that
// its center of mass is the image's center, and white from 128.
function framed() {
  const data = context.getImageData(0, 0, PAD, PAD).data;
  let top = PAD, bottom = -1, left = PAD, right = -1;
  for (let y = 0; y < PAD; y++) for (let x = 0; x < PAD; x++) if (data[4 * (y * PAD + x)] > 0) {
    top = Math.min(top, y); bottom = Math.max(bottom, y); left = Math.min(left, x); right = Math.max(right, x);
  }
  if (bottom < 0) return new Array(PIXELS).fill(0);
  const width = right - left + 1, height = bottom - top + 1, factor = 20 / Math.max(width, height);
  const offsetX = (SIDE - width * factor) / 2, offsetY = (SIDE - height * factor) / 2;
  const gray = new Float64Array(PIXELS);
  for (let y = top; y <= bottom; y++) for (let x = left; x <= right; x++) {
    const value = data[4 * (y * PAD + x)];
    if (value === 0) continue;
    const row = Math.floor(offsetY + (y - top + 0.5) * factor), column = Math.floor(offsetX + (x - left + 0.5) * factor);
    gray[row * SIDE + column] += value * factor * factor;
  }
  let mass = 0, sumX = 0, sumY = 0;
  gray.forEach((value, index) => { mass += value; sumX += value * (index % SIDE); sumY += value * Math.floor(index / SIDE); });
  const shiftX = Math.round((SIDE - 1) / 2 - sumX / mass), shiftY = Math.round((SIDE - 1) / 2 - sumY / mass);
  const pixels = new Array(PIXELS).fill(0);
  gray.forEach((value, index) => {
    const y = Math.floor(index / SIDE) + shiftY, x = index % SIDE + shiftX;
    if (value >= 128 && y >= 0 && y < SIDE && x >= 0 && x < SIDE) pixels[y * SIDE + x] = 1;
  });
  return pixels;
}

async function read() {
  const pixels = loaded || framed();
  paint(document.getElementById("seen"), pixels);
  const {probabilities} = await ask("/recognize", {pixels});
  const best = probabilities.indexOf(Math.max(...probabilities));
  document.getElementById("bars").innerHTML = probabilities.map((probability, digit) =>
    `<span class="${digit === best ? "best" : ""}">${digit}</span>` +
    `<div class="bar" style="width:${Math.max(1, 200 * probability)}px"></div>` +
    `<span class="${digit === best ? "best" : ""}">${(100 * probability).toFixed(1)}%</span>`).join("");
}

document.getElementById("clear").onclick = () => { clearPad(); read(); };
document.getElementById("example").onclick = async () => {
  const {pixels, label} = await ask("/example");
  clearPad();
  context.fillStyle = "#fff";
  pixels.forEach((value, index) => {
    if (value) context.fillRect((index % SIDE) * 10, Math.floor(index / SIDE) * 10, 10, 10);
  });
  loaded = pixels;
  document.getElementById("truth").textContent = `labelled ${label}`;
  read();
};

let digit = 7;
const digits = document.getElementById("digits");
for (let value = 0; value < 10; value++) {
  const button = document.createElement("button");
  button.textContent = value;
  button.onclick = () => {
    digit = value;
    digits.querySelectorAll("button").forEach(other => other.classList.toggle("chosen", other === button));
  };
  button.classList.toggle("chosen", value === digit);
  digits.appendChild(button);
}
for (const name of ["guidance", "temperature"]) {
  const input = document.getElementById(name), shown = document.getElementById(`${name}-value`);
  const show = () => { shown.textContent = input.value; };
  input.oninput = show; show();
}

// Shows each drawing pixel by pixel in the order it was drawn, along the snake.
function unveil(canvas, pixels) {
  const picture = canvas.getContext("2d"), image = picture.createImageData(SIDE, SIDE);
  for (let index = 0; index < PIXELS; index++) image.data[4 * index + 3] = 255;
  let step = 0;
  const frame = () => {
    for (const stop = Math.min(PIXELS, step + 14); step < stop; step++) {
      const index = SNAKE[step];
      image.data.fill(pixels[index] ? 255 : 0, 4 * index, 4 * index + 3);
      if (step + 1 < PIXELS) image.data.fill(110, 4 * SNAKE[step + 1], 4 * SNAKE[step + 1] + 3);
    }
    picture.putImageData(image, 0, 0);
    if (step < PIXELS) requestAnimationFrame(frame);
  };
  frame();
}

document.getElementById("draw").onclick = async () => {
  const button = document.getElementById("draw");
  button.disabled = true;
  const guidance = Number(document.getElementById("guidance").value);
  const temperature = Number(document.getElementById("temperature").value);
  const answer = await ask("/draw", {digit, guidance, temperature});
  document.getElementById("timing").textContent = `${answer.seconds.toFixed(2)} s on the server`;
  const place = document.getElementById("drawings");
  place.innerHTML = "";
  answer.images.forEach((pixels, index) => {
    const figure = document.createElement("figure"), canvas = document.createElement("canvas");
    canvas.width = canvas.height = SIDE;
    const caption = document.createElement("figcaption");
    caption.textContent = `read as ${answer.read[index]}`;
    figure.append(canvas, caption);
    place.appendChild(figure);
    unveil(canvas, pixels);
  });
  button.disabled = false;
};

ask("/model").then(({description}) => { document.getElementById("model").textContent = description; });
clearPad();
read();
</script>
</body>
</html>
"""


class Server:
    """The model, its compiled drawing step, and the test digits the page shows."""

    def __init__(self, options: argparse.Namespace) -> None:
        self.device = program.device_of()
        self.model = program.load_model(options.run / "model.bin", self.device)
        self.step = torch.compile(self.model.step, dynamic=False) if options.compile else self.model.step
        self.test = program.read_digits(options.data, "t10k") if (options.data / "t10k-labels-idx1-ubyte").exists() else None
        self.generator = torch.Generator().manual_seed(options.seed)
        self.seed = options.seed
        model = self.model
        self.description = (
            f"{options.run.name}: {model.depth} blocks, width {model.width}, {model.heads} heads, feed-forward "
            f"{model.inner}, {sum(tensor.numel() for tensor in model.ordered()):,} parameters, on {self.device}"
        )
        # Compiles the step and captures it for eight drawings with guidance, before the first visitor waits for it.
        self.draw(7, 2.0, 1.0)

    def recognize(self, pixels: list[int]) -> list[float]:
        image = torch.tensor(pixels, dtype=torch.uint8, device=self.device).view(1, program.PIXELS)
        log_probabilities = program.recognize(self.model, image[:, program.SNAKE.to(self.device)])
        return log_probabilities[0].softmax(0).tolist()

    def draw(self, digit: int, guidance: float, temperature: float) -> dict:
        start = time.perf_counter()
        digits = torch.full((DRAWINGS,), digit, device=self.device)
        self.seed += 1
        images, _ = program.draw(self.model, digits, guidance, temperature, self.seed, self.step, alone=True)
        read = program.recognize(self.model, images[:, program.SNAKE.to(self.device)]).argmax(1)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return {"images": images.tolist(), "read": read.tolist(), "seconds": time.perf_counter() - start}

    def example(self) -> dict:
        image_bytes, labels = self.test
        index = int(torch.randint(labels.shape[0], (1,), generator=self.generator))
        return {"pixels": (image_bytes[index] >= program.THRESHOLD).long().tolist(), "label": int(labels[index])}


def handler_of(server: Server) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def answer(self, body: bytes, kind: str = "application/json") -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self.answer(PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/model":
                self.answer(json.dumps({"description": server.description}).encode())
            elif self.path == "/example" and server.test is not None:
                self.answer(json.dumps(server.example()).encode())
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/recognize":
                pixels = [int(bool(value)) for value in request["pixels"]][: program.PIXELS]
                self.answer(json.dumps({"probabilities": server.recognize(pixels)}).encode())
            elif self.path == "/draw":
                digit = min(max(int(request["digit"]), 0), 9)
                guidance = min(max(float(request["guidance"]), 0.0), 8.0)
                temperature = min(max(float(request["temperature"]), 0.05), 4.0)
                self.answer(json.dumps(server.draw(digit, guidance, temperature)).encode())
            else:
                self.send_error(404)

        def log_message(self, format: str, *arguments) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="the run's directory, which holds model.bin")
    parser.add_argument("--data", type=Path, default=Path(__file__).parent.parent / "data")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--no-compile", dest="compile", action="store_false")
    options = parser.parse_args()
    server = Server(options)
    print(f"{server.description}\nhttp://{options.host}:{options.port}", flush=True)
    HTTPServer((options.host, options.port), handler_of(server)).serve_forever()


if __name__ == "__main__":
    main()
