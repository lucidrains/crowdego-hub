import std/math
import nimpy

proc segmentNorm(a, b: seq[float]): float {.inline.} =
  var sumSq = 0.0
  let dims = min(a.len, b.len)
  for j in 0 ..< dims:
    let delta = b[j] - a[j]
    sumSq += delta * delta
  result = sqrt(sumSq)

proc pathLength(points: seq[seq[float]]): float {.exportpy: "path_length".} =
  for i in 1 ..< points.len:
    result += segmentNorm(points[i - 1], points[i])

proc meanSpeed(points: seq[seq[float]], dt: float): float {.exportpy: "mean_speed".} =
  if points.len < 2 or dt <= 0.0:
    return 0.0
  result = pathLength(points) / (float(points.len - 1) * dt)

proc peakSpeed(points: seq[seq[float]], dt: float): float {.exportpy: "peak_speed".} =
  if points.len < 2 or dt <= 0.0:
    return 0.0
  for i in 1 ..< points.len:
    let speed = segmentNorm(points[i - 1], points[i]) / dt
    if speed > result:
      result = speed

proc meanJerk(points: seq[seq[float]], dt: float): float {.exportpy: "mean_jerk".} =
  if points.len < 4 or dt <= 0.0:
    return 0.0
  let invDt3 = 1.0 / (dt * dt * dt)
  var total = 0.0
  let count = points.len - 3
  for i in 0 ..< count:
    let p0 = points[i]
    let p1 = points[i + 1]
    let p2 = points[i + 2]
    let p3 = points[i + 3]
    let dims = min(min(p0.len, p1.len), min(p2.len, p3.len))
    var sumSq = 0.0
    for j in 0 ..< dims:
      let jVal = (p3[j] - 3.0 * p2[j] + 3.0 * p1[j] - p0[j]) * invDt3
      sumSq += jVal * jVal
    total += sqrt(sumSq)
  result = total / float(count)
