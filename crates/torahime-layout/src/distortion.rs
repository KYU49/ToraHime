use std::f32::consts::PI;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::schema::{FlickDirection, KeyboardLayoutSpec};

/// Per-key geometric & flick distortion parameters for matching user thumb habits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyDistortion {
    /// Shift of the key's effective center in normalized keyboard coordinates `[-0.08, 0.08]`.
    pub center_offset: [f32; 2],
    /// Anisotropic scaling `(sx, sy)` of the Mahalanobis hit ellipse (`[0.6, 1.6]`).
    pub scale: [f32; 2],
    /// Rotation angle (radians) of the ellipse AND flick coordinate frame (`[-0.6, 0.6]`).
    pub rotation_rad: f32,
    /// Power-Voronoi additive weight (positive grows the key's hit territory, negative shrinks it).
    pub voronoi_weight: f32,
    /// 4 sector boundary angles in radians `(right_to_down, down_to_left, left_to_up, up_to_right)`.
    /// Default corresponds to `[+45°, +135°, -135°, -45°]` in screen coords (y-down).
    pub flick_boundaries: [f32; 4],
    /// Deadzone radius in normalized height units before flick direction triggers.
    pub deadzone_radius: f32,
}

impl Default for KeyDistortion {
    fn default() -> Self {
        Self {
            center_offset: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotation_rad: 0.0,
            voronoi_weight: 0.0,
            // Screen coordinates: +x = right (0), +y = down (PI/2), -x = left (±PI), -y = up (-PI/2)
            flick_boundaries: [PI * 0.25, PI * 0.75, -PI * 0.75, -PI * 0.25],
            deadzone_radius: 0.045,
        }
    }
}

/// Bounded online adaptation delta layered on top of a calibrated baseline `KeyDistortion`.
/// Ensures gradual learning NEVER overwrites the user's original calibration (`per_key`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KeyDistortionDelta {
    pub center_offset: [f32; 2],
    pub rotation_rad: f32,
    pub deadzone_delta: f32,
    pub sample_count: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistortionProfile {
    pub layout_id: String,
    pub adaptive_enabled: bool,
    pub learning_rate: f32,
    pub per_key: FxHashMap<String, KeyDistortion>,
    #[serde(default)]
    pub adaptive_delta: FxHashMap<String, KeyDistortionDelta>,
}

impl DistortionProfile {
    pub fn new(layout_id: &str) -> Self {
        Self {
            layout_id: layout_id.to_string(),
            adaptive_enabled: true,
            learning_rate: 0.08,
            per_key: FxHashMap::default(),
            adaptive_delta: FxHashMap::default(),
        }
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Returns the baseline calibrated distortion (without online adaptive delta).
    pub fn get_or_default(&self, key_id: &str) -> KeyDistortion {
        self.per_key.get(key_id).cloned().unwrap_or_default()
    }

    /// Returns the combined effective distortion: calibrated baseline `per_key` + bounded `adaptive_delta`.
    pub fn effective_key(&self, key_id: &str) -> KeyDistortion {
        let mut base = self.get_or_default(key_id);
        if let Some(delta) = self.adaptive_delta.get(key_id) {
            base.center_offset[0] = (base.center_offset[0] + delta.center_offset[0]).clamp(-0.08, 0.08);
            base.center_offset[1] = (base.center_offset[1] + delta.center_offset[1]).clamp(-0.08, 0.08);
            base.rotation_rad = (base.rotation_rad + delta.rotation_rad).clamp(-0.6, 0.6);
            base.deadzone_radius = (base.deadzone_radius + delta.deadzone_delta).clamp(0.015, 0.12);
        }
        base
    }

    pub fn set_key(&mut self, key_id: &str, mut d: KeyDistortion) {
        d.center_offset[0] = d.center_offset[0].clamp(-0.08, 0.08);
        d.center_offset[1] = d.center_offset[1].clamp(-0.08, 0.08);
        d.scale[0] = d.scale[0].clamp(0.6, 1.6);
        d.scale[1] = d.scale[1].clamp(0.6, 1.6);
        d.rotation_rad = d.rotation_rad.clamp(-0.6, 0.6);
        d.voronoi_weight = d.voronoi_weight.clamp(-0.02, 0.02);
        d.deadzone_radius = d.deadzone_radius.clamp(0.015, 0.12);
        self.per_key.insert(key_id.to_string(), d);
    }

    /// Resets ONLY the learned online adaptive overlay, keeping calibrated baseline `per_key` intact.
    pub fn reset_adaptation(&mut self) {
        self.adaptive_delta.clear();
    }

    pub fn reset(&mut self) {
        self.per_key.clear();
        self.adaptive_delta.clear();
    }

    /// Resolves normalized touch `(x, y)` to the closest key under warped Power-Voronoi + Mahalanobis distance.
    /// Produces smooth, gapless distorted hit regions with zero dead pixels.
    pub fn resolve_touch_key<'a>(&self, layout: &'a KeyboardLayoutSpec, x: f32, y: f32) -> Option<&'a str> {
        let mut best_id: Option<&str> = None;
        let mut best_score = f32::INFINITY;
        for key in &layout.keys {
            let has_override =
                self.per_key.contains_key(&key.id) || self.adaptive_delta.contains_key(&key.id);
            let (cx, cy, sx, sy, rot, vw) = if has_override {
                let kd = self.effective_key(&key.id);
                (
                    key.rect.cx() + kd.center_offset[0],
                    key.rect.cy() + kd.center_offset[1],
                    kd.scale[0].max(0.2),
                    kd.scale[1].max(0.2),
                    kd.rotation_rad,
                    kd.voronoi_weight,
                )
            } else {
                (key.rect.cx(), key.rect.cy(), 1.0, 1.0, 0.0, 0.0)
            };
            // Normalize delta relative to nominal key half-size so non-square keys behave naturally.
            let rx = x - cx;
            let ry = y - cy;
            let (sin, cos) = rot.sin_cos();
            let lx = (rx * cos + ry * sin) / (key.rect.w * 0.5 * sx);
            let ly = (-rx * sin + ry * cos) / (key.rect.h * 0.5 * sy);
            // Power-Voronoi metric: squared Mahalanobis distance minus weight bias.
            let score = (lx * lx + ly * ly) - vw * 50.0;
            if score < best_score {
                best_score = score;
                best_id = Some(key.id.as_str());
            }
        }
        best_id
    }

    /// Maps flick displacement `(dx, dy)` (in screen coords, +y down) to a `FlickDirection`
    /// using the key's effective (baseline + adaptive delta) rotation angle, deadzone, and sector boundaries.
    pub fn resolve_flick_direction(&self, key_id: &str, dx: f32, dy: f32) -> FlickDirection {
        let d = self.effective_key(key_id);

        let dist = (dx * dx + dy * dy).sqrt();
        if dist < d.deadzone_radius {
            return FlickDirection::Center;
        }
        // Rotate touch delta inversely by the user's personal flick twist angle.
        let (sin, cos) = (-d.rotation_rad).sin_cos();
        let rx = dx * cos - dy * sin;
        let ry = dx * sin + dy * cos;
        let angle = ry.atan2(rx); // [-PI, PI]

        let [b_rd, b_dl, b_lu, b_ur] = d.flick_boundaries;
        // Classify angle into circular sectors between boundaries:
        // Right: [b_ur, b_rd), Down: [b_rd, b_dl), Left: [b_dl, b_lu), Up: [b_lu, b_ur)
        if in_sector(angle, b_ur, b_rd) {
            FlickDirection::Right
        } else if in_sector(angle, b_rd, b_dl) {
            FlickDirection::Down
        } else if in_sector(angle, b_dl, b_lu) {
            FlickDirection::Left
        } else {
            FlickDirection::Up
        }
    }

    /// Computes distorted cell boundary polygons (grid-sampled convex-ish hull / bounding loop)
    /// for Android visual calibration and optional warped-key rendering.
    pub fn compute_key_polygons(&self, layout: &KeyboardLayoutSpec, grid_w: usize, grid_h: usize) -> Vec<KeyPolygon> {
        let gw = grid_w.max(10);
        let gh = grid_h.max(8);
        let mut owner = vec![usize::MAX; gw * gh];
        for gy in 0..gh {
            let y = (gy as f32 + 0.5) / gh as f32;
            for gx in 0..gw {
                let x = (gx as f32 + 0.5) / gw as f32;
                if let Some(id) = self.resolve_touch_key(layout, x, y) {
                    if let Some(idx) = layout.keys.iter().position(|k| k.id == id) {
                        owner[gy * gw + gx] = idx;
                    }
                }
            }
        }
        let mut polys = Vec::with_capacity(layout.keys.len());
        for (ki, key) in layout.keys.iter().enumerate() {
            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut cnt = 0usize;
            let mut min_x = 1.0f32;
            let mut max_x = 0.0f32;
            let mut min_y = 1.0f32;
            let mut max_y = 0.0f32;
            let mut border_pts: Vec<[f32; 2]> = Vec::new();
            for gy in 0..gh {
                for gx in 0..gw {
                    if owner[gy * gw + gx] != ki {
                        continue;
                    }
                    let px = (gx as f32 + 0.5) / gw as f32;
                    let py = (gy as f32 + 0.5) / gh as f32;
                    sum_x += px;
                    sum_y += py;
                    cnt += 1;
                    min_x = min_x.min(px);
                    max_x = max_x.max(px);
                    min_y = min_y.min(py);
                    max_y = max_y.max(py);
                    let is_edge = gx == 0
                        || gy == 0
                        || gx + 1 == gw
                        || gy + 1 == gh
                        || owner[gy * gw + (gx - 1)] != ki
                        || owner[gy * gw + (gx + 1)] != ki
                        || owner[(gy - 1) * gw + gx] != ki
                        || owner[(gy + 1) * gw + gx] != ki;
                    if is_edge {
                        border_pts.push([px, py]);
                    }
                }
            }
            let centroid = if cnt > 0 {
                [sum_x / cnt as f32, sum_y / cnt as f32]
            } else {
                [key.rect.cx(), key.rect.cy()]
            };
            // Smooth border points using Andrew's monotone chain 2D convex hull so key outlines are crisp and jitter-free.
            let hull = convex_hull_2d(border_pts);
            let eff = self.effective_key(&key.id);
            polys.push(KeyPolygon {
                key_id: key.id.clone(),
                centroid,
                bounds: [min_x, min_y, max_x, max_y],
                vertices: hull,
                flick_boundaries: eff.flick_boundaries,
                rotation_rad: eff.rotation_rad,
            });
        }
        polys
    }

    /// Automatically fits per-key distortion parameters (`center_offset`, `scale`, `rotation_rad`,
    /// `flick_boundaries`, `deadzone_radius`, `voronoi_weight`) from guided user typing/flick strokes.
    /// Unmeasured `KeyRole::Character` keys are smoothly interpolated via inverse-distance weighting (IDW),
    /// while bottom-left `globe` and edge functional keys stay anchored.
    pub fn fit_from_strokes(layout: &KeyboardLayoutSpec, strokes: &[CalibrationStroke]) -> Self {
        let mut prof = Self::new(&layout.id);
        let mut by_key: FxHashMap<String, Vec<&CalibrationStroke>> = FxHashMap::default();
        for s in strokes {
            by_key.entry(s.expected_key_id.clone()).or_default().push(s);
        }

        let mut measured_anchors: Vec<(f32, f32, [f32; 2], f32)> = Vec::new();
        for key in &layout.keys {
            if !is_warped_keypad_key(key) {
                continue;
            }
            let Some(list) = by_key.get(&key.id) else {
                continue;
            };
            if list.is_empty() {
                continue;
            }
            let n = list.len() as f32;
            let mean_x = list.iter().map(|s| s.touch_x).sum::<f32>() / n;
            let mean_y = list.iter().map(|s| s.touch_y).sum::<f32>() / n;
            let ox = (mean_x - key.rect.cx()).clamp(-0.075, 0.075);
            let oy = (mean_y - key.rect.cy()).clamp(-0.075, 0.075);

            // Anisotropic spread -> scale
            let var_x = list.iter().map(|s| (s.touch_x - mean_x).powi(2)).sum::<f32>() / n;
            let var_y = list.iter().map(|s| (s.touch_y - mean_y).powi(2)).sum::<f32>() / n;
            let sx = if list.len() >= 2 {
                (0.92 + (var_x.sqrt() / (key.rect.w * 0.25)) * 0.22).clamp(0.78, 1.40)
            } else {
                1.0
            };
            let sy = if list.len() >= 2 {
                (0.92 + (var_y.sqrt() / (key.rect.h * 0.25)) * 0.22).clamp(0.78, 1.40)
            } else {
                1.0
            };

            // Mild Voronoi weight reflecting touch spread relative to nominal cell size.
            let spread_avg = (var_x.sqrt() + var_y.sqrt()) * 0.5;
            let vw = if list.len() >= 2 {
                ((spread_avg - 0.032) * 0.35).clamp(-0.014, 0.014)
            } else {
                0.0
            };

            // Circular mean angular twist across non-Center strokes.
            let mut sin_sum = 0.0f32;
            let mut cos_sum = 0.0f32;
            let mut flick_dists = Vec::new();
            let mut center_dists = Vec::new();
            for s in list {
                let dist = (s.dx * s.dx + s.dy * s.dy).sqrt();
                if let Some(exp) = ideal_angle(s.expected_dir) {
                    if dist >= 0.025 {
                        let diff = wrap_angle(s.dy.atan2(s.dx) - exp);
                        if diff.abs() < 1.05 {
                            sin_sum += diff.sin();
                            cos_sum += diff.cos();
                        }
                        flick_dists.push(dist);
                    }
                } else {
                    center_dists.push(dist);
                }
            }
            let rotation_rad = if sin_sum != 0.0 || cos_sum != 0.0 {
                sin_sum.atan2(cos_sum).clamp(-0.55, 0.55)
            } else {
                0.0
            };

            // Per-direction mean angles in rotation-compensated frame -> circular angle bisectors.
            let dir_mean = |dir: FlickDirection, fallback: f32| -> f32 {
                let (mut ss, mut cs, mut cnt) = (0.0f32, 0.0f32, 0usize);
                for s in list {
                    if s.expected_dir == dir {
                        let dist = (s.dx * s.dx + s.dy * s.dy).sqrt();
                        if dist >= 0.025 {
                            let (rs, rc) = (-rotation_rad).sin_cos();
                            let rx = s.dx * rc - s.dy * rs;
                            let ry = s.dx * rs + s.dy * rc;
                            let a = ry.atan2(rx);
                            if wrap_angle(a - fallback).abs() < 0.9 {
                                ss += a.sin();
                                cs += a.cos();
                                cnt += 1;
                            }
                        }
                    }
                }
                if cnt > 0 {
                    ss.atan2(cs)
                } else {
                    fallback
                }
            };
            let a_r = dir_mean(FlickDirection::Right, 0.0);
            let a_d = dir_mean(FlickDirection::Down, PI * 0.5);
            let a_l = dir_mean(FlickDirection::Left, PI);
            let a_u = dir_mean(FlickDirection::Up, -PI * 0.5);
            let flick_boundaries = [
                bisect_angle_cw(a_r, a_d),
                bisect_angle_cw(a_d, a_l),
                bisect_angle_cw(a_l, a_u),
                bisect_angle_cw(a_u, a_r),
            ];

            let max_c = center_dists.into_iter().fold(0.015f32, f32::max);
            let min_f = flick_dists.into_iter().fold(0.075f32, f32::min);
            let deadzone_radius = ((max_c + min_f) * 0.5).clamp(0.025, 0.085);

            prof.set_key(
                &key.id,
                KeyDistortion {
                    center_offset: [ox, oy],
                    scale: [sx, sy],
                    rotation_rad,
                    voronoi_weight: vw,
                    flick_boundaries,
                    deadzone_radius,
                },
            );
            measured_anchors.push((key.rect.cx(), key.rect.cy(), [ox, oy], rotation_rad));
        }

        // Smoothly interpolate all unmeasured keys (except anchored `globe`) using inverse-distance weighting (IDW).
        // Side-rail keys use damped offset/rotation so they warp & tilt naturally without drifting off-screen.
        if !measured_anchors.is_empty() {
            for key in &layout.keys {
                if key.role == crate::schema::KeyRole::Globe || prof.per_key.contains_key(&key.id) {
                    continue;
                }
                let is_core = is_warped_keypad_key(key);
                let offset_damp = if is_core { 1.0f32 } else { 0.55f32 };
                let rot_damp = if is_core { 1.0f32 } else { 0.65f32 };
                let (kx, ky) = (key.rect.cx(), key.rect.cy());
                let (mut wsum, mut ox, mut oy, mut rs, mut rc) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for &(ax, ay, off, rot) in &measured_anchors {
                    let d2 = (kx - ax).powi(2) + (ky - ay).powi(2) + 0.01;
                    let w = 1.0 / d2;
                    wsum += w;
                    ox += w * off[0];
                    oy += w * off[1];
                    rs += w * rot.sin();
                    rc += w * rot.cos();
                }
                if wsum > 0.0 {
                    let mut d = KeyDistortion::default();
                    let raw_ox = (ox / wsum) * offset_damp;
                    let raw_oy = (oy / wsum) * offset_damp;
                    let lim_off = if is_core { 0.075 } else { 0.045 };
                    let lim_rot = if is_core { 0.55 } else { 0.35 };
                    d.center_offset = [raw_ox.clamp(-lim_off, lim_off), raw_oy.clamp(-lim_off, lim_off)];
                    d.rotation_rad = ((rs / wsum).atan2(rc / wsum) * rot_damp).clamp(-lim_rot, lim_rot);
                    prof.set_key(&key.id, d);
                }
            }
        }
        prof
    }

    /// Gently updates ONLY the bounded `adaptive_delta` overlay from a confirmed (non-backspaced) stroke.
    /// The user's saved baseline calibration (`per_key`) is NEVER overwritten.
    pub fn record_confirmed_stroke(
        &mut self,
        layout: &KeyboardLayoutSpec,
        key_id: &str,
        touch_x: f32,
        touch_y: f32,
        flick_dir: FlickDirection,
        dx: f32,
        dy: f32,
    ) {
        if !self.adaptive_enabled {
            return;
        }
        let Some(key) = layout.find_key(key_id) else {
            return;
        };
        if !is_warped_keypad_key(key) {
            return;
        }
        let base = self.get_or_default(key_id);
        let lr = (self.learning_rate * 0.35).clamp(0.005, 0.05);
        let delta = self.adaptive_delta.entry(key_id.to_string()).or_default();

        let target_ox = (touch_x - key.rect.cx()).clamp(-0.08, 0.08);
        let target_oy = (touch_y - key.rect.cy()).clamp(-0.08, 0.08);
        let want_dx = target_ox - base.center_offset[0];
        let want_dy = target_oy - base.center_offset[1];
        delta.center_offset[0] = (delta.center_offset[0] + lr * (want_dx - delta.center_offset[0])).clamp(-0.025, 0.025);
        delta.center_offset[1] = (delta.center_offset[1] + lr * (want_dy - delta.center_offset[1])).clamp(-0.025, 0.025);

        if let Some(exp_angle) = ideal_angle(flick_dir) {
            if (dx * dx + dy * dy).sqrt() >= (base.deadzone_radius + delta.deadzone_delta).clamp(0.015, 0.12) * 1.1 {
                let actual = dy.atan2(dx);
                let diff = wrap_angle(actual - exp_angle);
                if diff.abs() < 0.65 {
                    let want_rot = diff - base.rotation_rad;
                    delta.rotation_rad =
                        (delta.rotation_rad + lr * 0.5 * (want_rot - delta.rotation_rad)).clamp(-0.18, 0.18);
                }
            }
        }
        delta.sample_count = delta.sample_count.saturating_add(1);
    }
}

#[inline]
fn is_warped_keypad_key(key: &crate::schema::KeySpec) -> bool {
    key.role == crate::schema::KeyRole::Character || key.id == "modifier"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationStroke {
    pub expected_key_id: String,
    pub expected_dir: FlickDirection,
    pub touch_x: f32,
    pub touch_y: f32,
    pub dx: f32,
    pub dy: f32,
}

#[inline]
fn ideal_angle(dir: FlickDirection) -> Option<f32> {
    match dir {
        FlickDirection::Right => Some(0.0f32),
        FlickDirection::Down => Some(PI * 0.5),
        FlickDirection::Left => Some(PI),
        FlickDirection::Up => Some(-PI * 0.5),
        FlickDirection::Center => None,
    }
}

#[inline]
fn bisect_angle_cw(start: f32, end: f32) -> f32 {
    let mut span = wrap_angle(end - start);
    if span < 0.0 {
        span += 2.0 * PI;
    }
    wrap_angle(start + span * 0.5)
}

/// Andrew's monotone chain 2D convex hull returning CCW-ordered outer vertices.
fn convex_hull_2d(mut pts: Vec<[f32; 2]>) -> Vec<[f32; 2]> {
    if pts.len() <= 3 {
        return pts;
    }
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-6 && (a[1] - b[1]).abs() < 1e-6);
    if pts.len() <= 3 {
        return pts;
    }
    let cross = |o: [f32; 2], a: [f32; 2], b: [f32; 2]| -> f32 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut lower = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeyPolygon {
    pub key_id: String,
    pub centroid: [f32; 2],
    pub bounds: [f32; 4],
    pub vertices: Vec<[f32; 2]>,
    pub flick_boundaries: [f32; 4],
    pub rotation_rad: f32,
}

#[inline]
fn wrap_angle(mut a: f32) -> f32 {
    while a > PI {
        a -= 2.0 * PI;
    }
    while a < -PI {
        a += 2.0 * PI;
    }
    a
}

#[inline]
fn in_sector(angle: f32, start: f32, end: f32) -> bool {
    let a = wrap_angle(angle - start);
    let span = wrap_angle(end - start);
    let a_pos = if a < 0.0 { a + 2.0 * PI } else { a };
    let span_pos = if span < 0.0 { span + 2.0 * PI } else { span };
    a_pos < span_pos
}
