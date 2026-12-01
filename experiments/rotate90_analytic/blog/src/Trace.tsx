import { useEffect, useRef } from "react";
import type { Demo, Stage } from "./core.ts";

type Point = readonly [x: number, y: number];
const position: Record<Stage, number> = { input: 0, projection: 0.55, residual: 1 };

function drawLane(
  context: CanvasRenderingContext2D,
  points: readonly Point[],
  progress: number,
  color: string,
  pulseRadius: number,
) {
  context.beginPath();
  context.moveTo(...points[0]);
  for (const point of points.slice(1)) context.lineTo(...point);
  context.strokeStyle = "#8299b95c";
  context.lineWidth = 1;
  context.stroke();

  const spans = points.slice(1).map(([x, y], index) => {
    const [left, top] = points[index];
    return Math.hypot(x - left, y - top);
  });
  let remaining = spans.reduce((sum, span) => sum + span, 0) * progress;
  let pulse = points[0];

  context.beginPath();
  context.moveTo(...pulse);
  for (const [index, span] of spans.entries()) {
    const [x, y] = points[index];
    const [nextX, nextY] = points[index + 1];
    const fraction = Math.min(remaining / span, 1);
    pulse = [x + (nextX - x) * fraction, y + (nextY - y) * fraction];
    context.lineTo(...pulse);
    if (fraction < 1) break;
    remaining -= span;
  }
  context.strokeStyle = color;
  context.lineWidth = 2;
  context.stroke();

  context.beginPath();
  context.arc(...pulse, pulseRadius + 5, 0, 2 * Math.PI);
  context.fillStyle = color + "26";
  context.fill();
  context.beginPath();
  context.arc(...pulse, pulseRadius, 0, 2 * Math.PI);
  context.fillStyle = color;
  context.fill();
}

export function Trace({ stage, scale }: Pick<Demo, "stage" | "scale">) {
  const element = useRef<HTMLCanvasElement>(null);
  const progress = useRef(position[stage]);
  const radii = useRef({ raw: 4, normalized: 4 });

  useEffect(() => {
    const canvas = element.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;

    const draw = () => {
      const { width, height } = canvas.getBoundingClientRect();
      if (width < 1 || height < 1) return;
      const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
      const deviceWidth = Math.round(width * pixelRatio);
      const deviceHeight = Math.round(height * pixelRatio);
      if (canvas.width !== deviceWidth || canvas.height !== deviceHeight) {
        canvas.width = deviceWidth;
        canvas.height = deviceHeight;
      }
      context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
      context.clearRect(0, 0, width, height);
      context.fillStyle = "#839cb475";
      for (let x = 12; x < width; x += 18) {
        for (let y = 12; y < height; y += 18) context.fillRect(x, y, 1, 1);
      }

      const center = height / 2;
      const lane = (y: number): readonly Point[] => [
        [width * 0.08, center], [width * 0.34, center],
        [width * 0.53, y], [width * 0.92, y],
      ];
      context.lineJoin = "round";
      context.lineCap = "round";
      drawLane(context, lane(height * 0.25), progress.current, "#c5baff", radii.current.raw);
      drawLane(context, lane(height * 0.75), progress.current, "#a8edbd", radii.current.normalized);
    };

    const resize = new ResizeObserver(draw);
    resize.observe(canvas);
    const target = position[stage];
    const scaledRadius = 4 + (scale - 1) * 2;
    const raw = stage === "input" ? 4 : scaledRadius;
    const normalized = stage === "projection" ? scaledRadius : 4;
    const start = progress.current;
    const startRadii = radii.current;
    const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    let frame: number | undefined;
    const started = performance.now();
    const advance = (now: number) => {
      const portion = motion.matches ? 1 : Math.min((now - started) / 620, 1);
      const easing = 1 - (1 - portion) ** 3;
      progress.current = start + (target - start) * easing;
      radii.current = {
        raw: startRadii.raw + (raw - startRadii.raw) * easing,
        normalized: startRadii.normalized + (normalized - startRadii.normalized) * easing,
      };
      draw();
      if (portion < 1) frame = requestAnimationFrame(advance);
    };
    draw();
    if (start !== target || startRadii.raw !== raw || startRadii.normalized !== normalized) {
      frame = requestAnimationFrame(advance);
    }
    return () => {
      resize.disconnect();
      if (frame !== undefined) cancelAnimationFrame(frame);
    };
  }, [stage, scale]);

  return <canvas ref={element} className="trace" aria-hidden="true" />;
}
