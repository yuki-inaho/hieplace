//! Pin-level wirelength and rectangular feasibility kernels.
//!
//! All geometry uses millimetres, centres, and counter-clockwise quarter turns.
//! The local annealer always returns its best feasible incumbent and is a
//! supplementary heuristic, not a replacement for hierarchical MP placement.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Pose = (f64, f64, u8);
type Size = (f64, f64);
type Pin = (usize, f64, f64);
type Obstacle = (f64, f64, f64, f64);
type Rect = (f64, f64, f64, f64);
type Metrics = (f64, f64, f64, usize, f64, usize, f64, usize);
type Refinement = (Vec<Pose>, Vec<(usize, f64)>, usize);
const EPS: f64 = 1e-9;

struct Problem {
    width: f64,
    height: f64,
    sizes: Vec<Size>,
    sides: Vec<u8>,
    nets: Vec<Vec<Pin>>,
    weights: Vec<f64>,
    obstacles: Vec<Obstacle>,
    clearance: f64,
}

impl Problem {
    fn validate(&self, poses: &[Pose]) -> PyResult<()> {
        let n = self.sizes.len();
        if !self.width.is_finite()
            || self.width <= 0.0
            || !self.height.is_finite()
            || self.height <= 0.0
            || !self.clearance.is_finite()
            || self.clearance < 0.0
        {
            return Err(PyValueError::new_err(
                "board extents and clearance are invalid",
            ));
        }
        if poses.len() != n || self.sides.len() != n || self.weights.len() != self.nets.len() {
            return Err(PyValueError::new_err("inconsistent input lengths"));
        }
        for (i, &(w, h)) in self.sizes.iter().enumerate() {
            let (x, y, q) = poses[i];
            if !w.is_finite()
                || !h.is_finite()
                || w <= 0.0
                || h <= 0.0
                || !x.is_finite()
                || !y.is_finite()
                || q > 3
                || self.sides[i] > 1
            {
                return Err(PyValueError::new_err(
                    "invalid component dimensions, side, or pose",
                ));
            }
        }
        for (net, &weight) in self.nets.iter().zip(&self.weights) {
            if !weight.is_finite() || weight <= 0.0 {
                return Err(PyValueError::new_err(
                    "net weights must be finite and positive",
                ));
            }
            for &(i, dx, dy) in net {
                if i >= n || !dx.is_finite() || !dy.is_finite() {
                    return Err(PyValueError::new_err(
                        "invalid pin component index or offset",
                    ));
                }
            }
        }
        for &(x, y, w, h) in &self.obstacles {
            if !x.is_finite()
                || !y.is_finite()
                || !w.is_finite()
                || !h.is_finite()
                || w <= 0.0
                || h <= 0.0
            {
                return Err(PyValueError::new_err("invalid obstacle"));
            }
        }
        Ok(())
    }

    fn wirelength(&self, poses: &[Pose]) -> (f64, f64) {
        let mut hpwl = 0.0;
        let mut weighted = 0.0;
        for (net, weight) in self.nets.iter().zip(&self.weights) {
            if net.is_empty() {
                continue;
            }
            let (mut xmin, mut ymin) = (f64::INFINITY, f64::INFINITY);
            let (mut xmax, mut ymax) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
            for &(i, dx, dy) in net {
                let (x, y, q) = poses[i];
                let (ox, oy) = rotate(dx, dy, q);
                xmin = xmin.min(x + ox);
                xmax = xmax.max(x + ox);
                ymin = ymin.min(y + oy);
                ymax = ymax.max(y + oy);
            }
            let value = (xmax - xmin) + (ymax - ymin);
            hpwl += value;
            weighted += weight * value;
        }
        (hpwl, weighted)
    }

    fn evaluate(&self, poses: &[Pose]) -> Metrics {
        let (hpwl, weighted) = self.wirelength(poses);
        let (mut overlap, mut boundary, mut obstacle_area) = (0.0, 0.0, 0.0);
        let (mut overlap_pairs, mut boundary_violations, mut obstacle_pairs) = (0, 0, 0);
        let boxes: Vec<_> = poses
            .iter()
            .zip(&self.sizes)
            .map(|(&p, &s)| rect(p, s, self.clearance / 2.0))
            .collect();
        for i in 0..poses.len() {
            for j in i + 1..poses.len() {
                if self.sides[i] == self.sides[j] {
                    let a = intersection(boxes[i], boxes[j]);
                    if a > EPS {
                        overlap += a;
                        overlap_pairs += 1;
                    }
                }
            }
            let b = rect(poses[i], self.sizes[i], self.clearance);
            let a = ((b.2 - b.0) * (b.3 - b.1)
                - intersection(b, (0.0, 0.0, self.width, self.height)))
            .max(0.0);
            if a > EPS {
                boundary += a;
                boundary_violations += 1;
            }
            let raw = rect(poses[i], self.sizes[i], 0.0);
            for &(x, y, w, h) in &self.obstacles {
                let a = intersection(raw, rect((x, y, 0), (w, h), self.clearance));
                if a > EPS {
                    obstacle_area += a;
                    obstacle_pairs += 1;
                }
            }
        }
        (
            hpwl,
            weighted,
            overlap,
            overlap_pairs,
            boundary,
            boundary_violations,
            obstacle_area,
            obstacle_pairs,
        )
    }

    // Only the changed components need geometry checks during local refinement.
    fn valid_changes(&self, poses: &[Pose], changed: &[usize]) -> bool {
        for &i in changed {
            let b = rect(poses[i], self.sizes[i], self.clearance);
            let outside = ((b.2 - b.0) * (b.3 - b.1)
                - intersection(b, (0.0, 0.0, self.width, self.height)))
            .max(0.0);
            if outside > EPS {
                return false;
            }
            let b = rect(poses[i], self.sizes[i], self.clearance / 2.0);
            for (j, &pose) in poses.iter().enumerate() {
                if i != j
                    && self.sides[i] == self.sides[j]
                    && intersection(b, rect(pose, self.sizes[j], self.clearance / 2.0)) > EPS
                {
                    return false;
                }
            }
            let raw = rect(poses[i], self.sizes[i], 0.0);
            for &(x, y, w, h) in &self.obstacles {
                if intersection(raw, rect((x, y, 0), (w, h), self.clearance)) > EPS {
                    return false;
                }
            }
        }
        true
    }

    fn refine(
        &self,
        initial: Vec<Pose>,
        fixed: &[bool],
        iterations: usize,
        seed: u64,
    ) -> Refinement {
        let movable: Vec<_> = (0..initial.len()).filter(|&i| !fixed[i]).collect();
        let mut current = initial.clone();
        let mut best = initial;
        let mut cost = self.wirelength(&current).1;
        let mut best_cost = cost;
        let mut trace = vec![(0, best_cost)];
        if movable.is_empty() || iterations == 0 {
            if iterations != 0 {
                trace.push((iterations, best_cost));
            }
            return (best, trace, 0);
        }
        let mut rng = SplitMix64(seed);
        let mut accepted = 0;
        let base_temperature = (cost / self.nets.len().max(1) as f64 * 0.04).max(0.02);
        let board_span = self.width.max(self.height);
        let trace_interval = (iterations / 100).max(1);
        for k in 0..iterations {
            let progress = k as f64 / iterations as f64;
            let temperature = base_temperature * (0.002_f64).powf(progress);
            let span = board_span * (0.12 * (1.0 - progress).powi(2) + 0.0005);
            let i = movable[rng.index(movable.len())];
            let saved_i = current[i];
            let mode = rng.uniform();
            let mut changed = vec![i];
            let mut saved_j = None;
            if mode < 0.12 && movable.len() > 1 {
                let j = movable[rng.index(movable.len())];
                if j == i || self.sides[j] != self.sides[i] {
                    continue;
                }
                saved_j = Some((j, current[j]));
                let (ix, iy, iq) = current[i];
                let (jx, jy, jq) = current[j];
                current[i] = (jx, jy, iq);
                current[j] = (ix, iy, jq);
                changed.push(j);
            } else if mode < 0.24 {
                current[i].2 = (current[i].2 + 1 + rng.index(3) as u8) % 4;
            } else {
                current[i].0 += (2.0 * rng.uniform() - 1.0) * span;
                current[i].1 += (2.0 * rng.uniform() - 1.0) * span;
            }
            if self.valid_changes(&current, &changed) {
                let proposed = self.wirelength(&current).1;
                let delta = proposed - cost;
                if delta <= 0.0 || rng.uniform() < (-delta / temperature).exp() {
                    accepted += 1;
                    cost = proposed;
                    if cost < best_cost {
                        best_cost = cost;
                        best.clone_from(&current);
                    }
                } else {
                    current[i] = saved_i;
                    if let Some((j, p)) = saved_j {
                        current[j] = p;
                    }
                }
            } else {
                current[i] = saved_i;
                if let Some((j, p)) = saved_j {
                    current[j] = p;
                }
            }
            if (k + 1) % trace_interval == 0 || k + 1 == iterations {
                trace.push((k + 1, best_cost));
            }
        }
        if trace.last().map(|x| x.0) != Some(iterations) {
            trace.push((iterations, best_cost));
        }
        (best, trace, accepted)
    }
}

fn rotate(dx: f64, dy: f64, q: u8) -> (f64, f64) {
    match q {
        0 => (dx, dy),
        1 => (-dy, dx),
        2 => (-dx, -dy),
        _ => (dy, -dx),
    }
}

fn rect(p: Pose, size: Size, expansion: f64) -> Rect {
    let (w, h) = if p.2 % 2 == 0 { size } else { (size.1, size.0) };
    (
        p.0 - w / 2.0 - expansion,
        p.1 - h / 2.0 - expansion,
        p.0 + w / 2.0 + expansion,
        p.1 + h / 2.0 + expansion,
    )
}

fn intersection(a: Rect, b: Rect) -> f64 {
    (a.2.min(b.2) - a.0.max(b.0)).max(0.0) * (a.3.min(b.3) - a.1.max(b.1)).max(0.0)
}

/// Explicit PRNG avoids changing results when a dependency updates its sampler.
struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / ((1_u64 << 53) as f64)
    }
    fn index(&mut self, n: usize) -> usize {
        (self.uniform() * n as f64) as usize
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn evaluate_raw(
    width: f64,
    height: f64,
    sizes: Vec<Size>,
    poses: Vec<Pose>,
    sides: Vec<u8>,
    nets: Vec<Vec<Pin>>,
    weights: Vec<f64>,
    obstacles: Vec<Obstacle>,
    clearance: f64,
) -> PyResult<Metrics> {
    let problem = Problem {
        width,
        height,
        sizes,
        sides,
        nets,
        weights,
        obstacles,
        clearance,
    };
    problem.validate(&poses)?;
    Ok(problem.evaluate(&poses))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn refine_raw(
    py: Python<'_>,
    width: f64,
    height: f64,
    sizes: Vec<Size>,
    poses: Vec<Pose>,
    sides: Vec<u8>,
    nets: Vec<Vec<Pin>>,
    weights: Vec<f64>,
    obstacles: Vec<Obstacle>,
    clearance: f64,
    fixed: Vec<bool>,
    iterations: usize,
    seed: u64,
) -> PyResult<Refinement> {
    let problem = Problem {
        width,
        height,
        sizes,
        sides,
        nets,
        weights,
        obstacles,
        clearance,
    };
    problem.validate(&poses)?;
    if fixed.len() != poses.len() {
        return Err(PyValueError::new_err("fixed flags must match components"));
    }
    let initial = problem.evaluate(&poses);
    if initial.3 != 0 || initial.5 != 0 || initial.7 != 0 {
        return Err(PyValueError::new_err(
            "refine requires a geometrically feasible starting placement",
        ));
    }
    Ok(py.allow_threads(move || problem.refine(poses, &fixed, iterations, seed)))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(evaluate_raw, module)?)?;
    module.add_function(wrap_pyfunction!(refine_raw, module)?)?;
    module.add("KERNEL_VERSION", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
