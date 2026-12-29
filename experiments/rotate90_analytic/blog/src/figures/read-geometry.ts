/** The two repeated writes have unit RMS. On their plane, one unit of
 * RMS is 132 drawing units. The origin is at (162, 166) in the SVG. */
export function readGeometry(degrees: number) {
  const radians = degrees * Math.PI / 180;
  const horizontal = degrees === 90 ? 0 : Math.cos(radians);
  const vertical = degrees === 180 ? 0 : Math.sin(radians);
  const length = Math.hypot(1 + horizontal, vertical);
  const mean = length / 2;
  const readHorizontal = 132 * (1 + horizontal);
  const readVertical = -132 * vertical;
  return {
    mean,
    length,
    readHorizontal,
    readVertical,
    tipHorizontal: 132 * horizontal,
    description: `The two pairs of writes point ${degrees} degrees apart. The mean has RMS ${mean.toFixed(3)}. Doubling it gives a read of RMS ${length.toFixed(3)}.`,
  };
}
