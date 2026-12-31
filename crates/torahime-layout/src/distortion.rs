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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DistortionProfile {
    pub layout_id: String,
    pub adaptive_enabled: bool,
    pub learning_rate: f32,
    pub per_key: FxHashMap<String, KeyDistortion>,
}

impl DistortionProfile {
    pub fn new(layout_id: &str) -> Self {
        Self {
            layout_id: layout_id.to_string(),
            adaptive_enabled: true,
            learning_rate: 0.08,
            per_key: FxHashMap::default(),
        }
    }

    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    pub fn get_or_default(&self, key_id: &str) -> KeyDistortion {
        self.per_key.get(key_id).cloned().unwrap_or_default()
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

    pub fn reset(&mut self) {
        self.per_key.clear();
    }

    /// Resolves normalized touch `(x, y)` to the closest key under warped Power-Voronoi + Mahalanobis distance.
    /// Produces smooth, gapless distorted hit regions with zero dead pixels.
    pub fn resolve_touch_key<'a>(&self, layout: &'a KeyboardLayoutSpec, x: f32, y: f32) -> Option<&'a str> {
        let mut best_id: Option<&str> = None;
        let mut best_score = f32::INFINITY;
        for key in &layout.keys {
            let d = self.per_key.get(&key.id);
            let (cx, cy, sx, sy, rot, vw) = if let Some(kd) = d {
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
    /// using the key's custom rotation angle, deadzone radius, and 4 skewed sector boundaries.
    pub fn resolve_flick_direction(&self, key_id: &str, dx: f32, dy: f32) -> FlickDirection {
        let kd = self.per_key.get(key_id);
        let default_kd = KeyDistortion::default();
        let d = kd.unwrap_or(&default_kd);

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
            // Sort border points angularly around centroid to form a clean closed polygon loop.
            border_pts.sort_by(|a, b| {
                let aa = (a[1] - centroid[1]).atan2(a[0] - centroid[0]);
                let ab = (b[1] - centroid[1]).atan2(b[0] - centroid[0]);
                aa.total_cmp(&ab)
            });
            polys.push(KeyPolygon {
                key_id: key.id.clone(),
                centroid,
                bounds: [min_x, min_y, max_x, max_y],
                vertices: border_pts,
                flick_boundaries: self.get_or_default(&key.id).flick_boundaries,
                rotation_rad: self.get_or_default(&key.id).rotation_rad,
            });
        }
        polys
    }

    /// Gently updates a key's center offset and flick twist angle from a confirmed (non-backspaced) stroke.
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
        let lr = self.learning_rate.clamp(0.01, 0.25);
        let mut d = self.get_or_default(key_id);
        let target_ox = (touch_x - key.rect.cx()).clamp(-0.08, 0.08);
        let target_oy = (touch_y - key.rect.cy()).clamp(-0.08, 0.08);
        d.center_offset[0] += lr * (target_ox - d.center_offset[0]);
        d.center_offset[1] += lr * (target_oy - d.center_offset[1]);

        let expected = match flick_dir {
            FlickDirection::Right => Some(0.0f32),
            FlickDirection::Down => Some(PI * 0.5),
            FlickDirection::Left => Some(PI),
            FlickDirection::Up => Some(-PI * 0.5),
            FlickDirection::Center => None,
        };
        if let Some(exp_angle) = expected {
            if (dx * dx + dy * dy).sqrt() >= d.deadzone_radius * 1.1 {
                let actual = dy.atan2(dx);
                let diff = wrap_angle(actual - exp_angle);
                if diff.abs() < 0.65 {
                    d.rotation_rad = (d.rotation_rad + lr * 0.5 * (diff - d.rotation_rad)).clamp(-0.6, 0.6);
                }
            }
        }
        self.set_key(key_id, d);
    }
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
