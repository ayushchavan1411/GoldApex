import { useEffect, useRef } from "react";

type Props = {
  pendingSum: number;
};

export function WaveCanvas({ pendingSum }: Props) {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let raf = 0;
    let running = true;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      canvas.width = Math.floor(rect.width * dpr);
      canvas.height = Math.floor(rect.height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    window.addEventListener("resize", resize);

    const intensity = Math.min(1, Math.log10((pendingSum || 1) + 1) / 5);
    const start = performance.now();

    const draw = (now: number) => {
      if (!running) return;
      const rect = canvas.getBoundingClientRect();
      const w = rect.width;
      const h = rect.height;
      const t = (now - start) / 1000;

      ctx.clearRect(0, 0, w, h);

      for (let layer = 0; layer < 3; layer++) {
        const amp = (18 + layer * 10) * (0.55 + intensity);
        const yBase = h * (0.38 + layer * 0.16);
        const speed = 0.55 + layer * 0.22;
        ctx.beginPath();
        for (let x = 0; x <= w; x += 4) {
          const y =
            yBase +
            Math.sin(x * 0.008 + t * speed + layer) * amp +
            Math.sin(x * 0.021 - t * (speed * 0.7)) * (amp * 0.35);
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.strokeStyle =
          layer === 0
            ? `rgba(10, 79, 74, ${0.35 + intensity * 0.25})`
            : layer === 1
              ? `rgba(196, 92, 38, ${0.22 + intensity * 0.2})`
              : `rgba(20, 51, 58, ${0.18 + intensity * 0.15})`;
        ctx.lineWidth = 2 + layer * 0.4;
        ctx.stroke();
      }

      const dots = 28 + Math.floor(intensity * 40);
      for (let i = 0; i < dots; i++) {
        const drift = (t * (20 + (i % 7) * 8) + i * 37) % (w + 40);
        const x = drift - 20;
        const y =
          h * 0.3 +
          ((i * 47) % (h * 0.5)) +
          Math.sin(t * 1.4 + i) * 8;
        const r = 1.2 + (i % 3) * 0.6;
        ctx.fillStyle = i % 3 === 0 ? "rgba(196,92,38,0.55)" : "rgba(15,118,110,0.45)";
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
      }

      raf = requestAnimationFrame(draw);
    };

    raf = requestAnimationFrame(draw);

    return () => {
      running = false;
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", resize);
    };
  }, [pendingSum]);

  return <canvas ref={ref} className="wave-canvas" aria-hidden="true" />;
}
