export const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const clip = n => Math.min(1, Math.max(0, n));
const mix = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);

export function makeRoute(random = Math.random) {
  const int = (lo, hi) => lo + Math.floor(random() * (hi - lo + 1));
  const count = int(4, 8);
  let points;
  for (let retry = 0; retry < 128 && !points; retry++) {
    const trial = [[int(58, 242), int(296, 402)]];
    for (let attempt = 0; attempt < 128 && trial.length < count; attempt++) {
      const last = trial.length === count - 1;
      const q = [int(45, 255), last ? int(108, 176) : int(134, 400)];
      const step = distance(q, trial.at(-1));
      if (step >= 42 && step <= 205 && trial.every(p => distance(p, q) >= 30)) trial.push(q);
    }
    const delta = trial.slice(1).map(([x, y], i) => [x-trial[i][0], y-trial[i][1]]);
    if (trial.length === count && delta.some(([, y]) => y >= 37) &&
        delta.some(([, y]) => y <= -40) && delta.some(([x, y]) => Math.abs(x) >= 49 && Math.abs(y) <= 23)) {
      points = trial;
    }
  }
  if (!points) {
    // В варианте с четырьмя точками сохраняем передачу поперёк площадки
    const base = [[70,320], [170,151], [231,191], [123,172], [62,262], [155,280], [236,160]];
    points = count === 4 ? base.slice(0,4) : [...base.slice(0, count-1), [90,130]];
    if (random() < .5) points = points.map(([x,y]) => [300-x, y]);
  }
  const weights = points.slice(1).map((p, i) => distance(points[i], p) + 37);
  return {points, weights, total:weights.reduce((a,b) => a+b, 0),
    style:random() < .5 ? "slap" : "wrist", target:[int(129,171), int(58,68)]};
}

export function passPosition(route, progress) {
  let travelled = clip(progress) * route.total;
  const path = [route.points[0]];
  for (let i = 0; i < route.weights.length; i++) {
    const share = travelled / route.weights[i];
    const fraction = clip((share-.08)/.82);
    const eased = 1 - (1-fraction)**1.4;
    path.push(mix(route.points[i], route.points[i+1], eased));
    if (share <= 1) break;
    travelled -= route.weights[i];
  }
  return path;
}

export function shotPosition(route, fraction) {
  const f = clip(fraction);
  const slap = route.style === "slap";
  const t = 1 - (1-f)**(slap ? 2.6 : 1.65);
  const p = mix(route.points.at(-1), route.target, t);
  p[1] -= Math.sin(Math.PI*t) * (slap ? 2 : 17);
  return p;
}

export function shortTrail(path, length = 21) {
  const result = [path.at(-1)];
  for (let i = path.length-2; i >= 0 && length > 0; i--) {
    const next = path[i], last = result[0], d = distance(last, next);
    if (!d) continue;
    result.unshift(mix(last, next, Math.min(1, length/d)));
    length -= d;
  }
  return result;
}
