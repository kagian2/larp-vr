//! Head-tracked VR through OpenXR (`LARP_VR=1`): the headset's head turns the title's camera, and the
//! headset shows the game around the player, in stereo, at the headset's own rate.
//!
//! - **Head to camera.** Our frame loop keeps the head's latest yaw and pitch. The title's look hook
//!   (`larp_hle::mousehook`) takes the change since its last call ([`take_head_delta`]) and adds it to the
//!   title's heading and pitch, 1:1 radians: looking behind turns the camera behind. The stick still turns
//!   it too, as smooth turning does in VR games.
//! - **The game's frames** (at its present, `crate::vrstereo`): each eye made from the picture and the
//!   title's depth (stereo 3D; `LARP_VR_3D=0` for both alike), and the picture painted into a panorama
//!   around the player where its camera looked.
//! - **The headset's frames** (our loop, on a queue of its own at high priority, at the headset's rate):
//!   each eye's pixel shows the last game frame where that frame's camera saw it, else the panorama, for
//!   the eye's pose now. Turning the head between game frames turns the world, not the picture
//!   (rotational reprojection), and where the game frame does not reach (its edge, behind, a fast turn)
//!   what was last seen there shows instead of black.
//!
//! **Where a frame looked.** The title's camera of each frame (`crate::dlssfg` camera, read at its upscaler
//! dispatch) gives its direction in the game's world; the room's yaw differs from the world's by an offset
//! that follows the stick's turns. The offset is found by pairing the head's yaws given to the camera with
//! the camera's yaws: of the pairings at 0 to 3 hand-outs' lag and either turning sense, the one whose
//! offset is steadiest is taken. Pitch is the camera's own, so the picture sits where the game really
//! looked when it holds the camera's pitch. Without the camera (no DLSS or FSR), the head's turn given to
//! the frame is used.
//!
//! Switches: `LARP_VR_3D_SCALE` (depth strength, 1 life size), `LARP_VR_FOV` (the title's vertical field of
//! view in degrees, where its upscaler does not give it), `LARP_VR_PITCH=0` (pitch stays on the stick),
//! `LARP_VR_RES` (the headset's resolution, times its recommended), `LARP_VR_WORLD_DIM` (brightness of
//! what the panorama shows, 0-1), `LARP_VR_LOADER` (`openxr_loader.dll`'s path; else beside `larp.exe`).
//! The headset runtime (Meta Quest Link / Air Link, Virtual Desktop's VDXR, SteamVR) must be the system's
//! active OpenXR runtime.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use openxr as xr;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::vrstereo::{Eye, HudPanel, Scene, View};

/// The title's camera counts as known while it was read this recently.
const CAMERA_US: u64 = 250_000;
const DEFAULT_FOV_DEGREES: f32 = 55.0;
/// Command allocators of the headset's loop, used in turn.
const ALLOCATORS: usize = 3;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())
}

fn parse_on(value: Option<&str>, default: bool) -> bool {
    match value.map(str::to_ascii_lowercase) {
        None => default,
        Some(v) => !matches!(v.as_str(), "0" | "off" | "false" | "no"),
    }
}

fn parse_in(value: Option<&str>, range: std::ops::RangeInclusive<f32>) -> Option<f32> {
    value.and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite() && range.contains(v))
}

static WANTED: LazyLock<bool> = LazyLock::new(|| parse_on(env("LARP_VR").as_deref(), false));
static PITCH: LazyLock<bool> = LazyLock::new(|| parse_on(env("LARP_VR_PITCH").as_deref(), true));
static STEREO: LazyLock<bool> = LazyLock::new(|| parse_on(env("LARP_VR_3D").as_deref(), true));
static FOV_OVERRIDE: LazyLock<Option<f32>> = LazyLock::new(|| parse_in(env("LARP_VR_FOV").as_deref(), 10.0..=150.0));
static RES_SCALE: LazyLock<f32> = LazyLock::new(|| parse_in(env("LARP_VR_RES").as_deref(), 0.3..=2.0).unwrap_or(1.0));
static DIM: LazyLock<f32> = LazyLock::new(|| parse_in(env("LARP_VR_WORLD_DIM").as_deref(), 0.0..=1.0).unwrap_or(0.85));

/// The options the settings menu changes while the game runs (`larp_hle::settings`, F10; their variables
/// `LARP_VR_COMFORT`, `LARP_VR_3D_SCALE`, `LARP_VR_LEAN`, `LARP_VR_MENU_SCREEN` go through it): how dark the
/// view's edges grow while the stick turns (0-1), the depth's strength (1 life size; 0 flat), whether
/// leaning moves the view, and whether menus show on a flat screen. Floats as bits.
static COMFORT: AtomicU32 = AtomicU32::new(0x3F33_3333); // 0.7
static DEPTH_SCALE: AtomicU32 = AtomicU32::new(0x3F80_0000); // 1.0
static LEAN_ON: AtomicBool = AtomicBool::new(true);
static MENU_SCREEN: AtomicBool = AtomicBool::new(true);
/// The full view's choice ([`ask_wide`]): 0 off, 1 all the headset shows, 2 auto, else degrees tall.
static WIDE: AtomicU32 = AtomicU32::new(WIDE_AUTO);
const WIDE_AUTO: u32 = 2;
/// The frame's render height (the upscaler's input), pixels: what [`wide_target`]'s auto keeps sharp.
static RENDER_HEIGHT: AtomicU32 = AtomicU32::new(0);
/// The game's pixels a degree the auto full view keeps at the frame's middle: about the headset's own
/// (fewer, and thin things shimmer as the head moves).
const SHARP_PIXELS_A_DEGREE: f32 = 22.0;
static HUD_APART: AtomicBool = AtomicBool::new(true);

fn comfort_strength() -> f32 {
    f32::from_bits(COMFORT.load(Ordering::Relaxed))
}

fn depth_scale() -> f32 {
    f32::from_bits(DEPTH_SCALE.load(Ordering::Relaxed))
}

/// The settings' turning comfort (`None`: its default).
pub fn ask_comfort(value: Option<f32>) {
    COMFORT.store(value.filter(|v| v.is_finite()).map_or(0.7, |v| v.clamp(0.0, 1.0)).to_bits(), Ordering::Relaxed);
}

/// The settings' depth strength (`None`: its default).
pub fn ask_depth(value: Option<f32>) {
    DEPTH_SCALE.store(value.filter(|v| v.is_finite()).map_or(1.0, |v| v.clamp(0.0, 20.0)).to_bits(), Ordering::Relaxed);
}

/// The settings' lean switch (`None`: on).
pub fn ask_lean(on: Option<bool>) {
    LEAN_ON.store(on.unwrap_or(true), Ordering::Relaxed);
}

/// The settings' full-field-of-view switch (`None`: on).
/// The settings' full-view choice (`None`: auto): 0 off, 1 on (all the headset shows), 2 auto, or
/// degrees tall.
pub fn ask_wide(value: Option<f64>) {
    let v = match value {
        Some(v) if v == 0.0 || v == 1.0 => v as u32,
        Some(v) if v.is_finite() && (30.0..=150.0).contains(&v) => v.round() as u32,
        _ => WIDE_AUTO,
    };
    WIDE.store(v, Ordering::Relaxed);
}

/// The field of view (degrees tall) the full view draws for `choice`: none when off; `headset`'s
/// for on; the degrees chosen (no more than the headset's); for auto, the most that keeps
/// [`SHARP_PIXELS_A_DEGREE`] at the middle of a frame rendered `render_height` pixels tall (whole
/// degrees, so it holds still: a field of view that moves throws away the upscaler's history).
fn wide_target(choice: u32, headset: f32, render_height: u32) -> Option<f32> {
    match choice {
        0 => None,
        1 => Some(headset),
        WIDE_AUTO => {
            if render_height == 0 {
                return None;
            }
            let focal = SHARP_PIXELS_A_DEGREE * 180.0 / std::f32::consts::PI;
            let tall = (2.0 * (render_height as f32 * 0.5 / focal).atan()).to_degrees().round();
            Some(tall.min(headset))
        }
        degrees => Some((degrees as f32).min(headset)),
    }
}

/// The settings' interface-panel switch (`None`: on).
pub fn ask_hud_panel(on: Option<bool>) {
    HUD_APART.store(on.unwrap_or(true), Ordering::Relaxed);
}

/// Whether the head alone pitches the camera (`LARP_VR_PITCH` on, the headset tracking): the stick's
/// up and down is then left out, as in VR games, so the horizon stays where the eyes see it.
pub fn head_pitches() -> bool {
    *WANTED && *PITCH && RUNNING.load(Ordering::Relaxed)
}

/// Whether this present gives the headset the game's interface apart from its picture (the headset shows,
/// the option is on, the layer's own panel is not over the frame).
pub(crate) fn hud_apart(overlay_shown: bool) -> bool {
    *WANTED && RUNNING.load(Ordering::Acquire) && HUD_APART.load(Ordering::Relaxed) && !overlay_shown
}

/// The settings' menu-screen switch (`None`: on).
pub fn ask_menu_screen(on: Option<bool>) {
    MENU_SCREEN.store(on.unwrap_or(true), Ordering::Relaxed);
}

/// Whether VR was asked for (`LARP_VR=1`).
pub fn wanted() -> bool {
    *WANTED
}

/// Whether the eyes get stereo 3D (`LARP_VR=1`, `LARP_VR_3D` not off, a depth strength above 0).
pub(crate) fn stereo_wanted() -> bool {
    *WANTED && *STEREO && depth_scale() > 0.0
}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

fn now_us() -> u64 {
    START.elapsed().as_micros() as u64 + 1
}

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------- math --

/// Wraps an angle into `[-pi, pi]`.
fn wrap(a: f32) -> f32 {
    let tau = std::f32::consts::TAU;
    let r = (a + std::f32::consts::PI).rem_euclid(tau) - std::f32::consts::PI;
    if r < -std::f32::consts::PI { r + tau } else { r }
}

/// `q` applied to `v`.
fn rotate(q: xr::Quaternionf, v: [f32; 3]) -> [f32; 3] {
    let u = [q.x, q.y, q.z];
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let t = cross(u, v).map(|c| 2.0 * c);
    let ut = cross(u, t);
    [v[0] + q.w * t[0] + ut[0], v[1] + q.w * t[1] + ut[1], v[2] + q.w * t[2] + ut[2]]
}

/// Yaw (about +Y, left positive) and pitch (up positive) of where `q` looks, in OpenXR's frame: Y up, -Z
/// forward, right handed. Roll is dropped.
fn yaw_pitch(q: xr::Quaternionf) -> (f32, f32) {
    let f = rotate(q, [0.0, 0.0, -1.0]);
    ((-f[0]).atan2(-f[2]), f[1].clamp(-1.0, 1.0).asin())
}

/// The orientation that looks at `yaw`, `pitch` with no roll: yaw about Y, then pitch about the turned X.
#[cfg(test)]
fn from_yaw_pitch(yaw: f32, pitch: f32) -> xr::Quaternionf {
    let (sy, cy) = (yaw * 0.5).sin_cos();
    let (sp, cp) = (pitch * 0.5).sin_cos();
    xr::Quaternionf { x: cy * sp, y: sy * cp, z: -sy * sp, w: cy * cp }
}

/// The heading (about the world's up, counterclockwise from +X) and pitch of a camera matrix whose rows
/// are right, up, back and position, in a world with Z up.
fn camera_angles(matrix: &[[f32; 4]; 4]) -> Option<(f32, f32)> {
    let f = [-matrix[2][0], -matrix[2][1], -matrix[2][2]];
    let len = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
    if !len.is_finite() || len < 1e-3 {
        return None;
    }
    let f = f.map(|c| c / len);
    Some((f[1].atan2(f[0]), f[2].clamp(-1.0, 1.0).asin()))
}

/// Per eye (left, right), how far a point 1 m away moves in the picture, in pixels (x right, y down): the
/// eye's side of the camera (half `ipd` times `scale`; `None`: no stereo) and the head's `lean` (meters,
/// right and up; times `scale`, or 1 when flat) seen from a camera of `focal` pixels.
fn eye_vectors(focal: f32, ipd: Option<f32>, scale: f32, lean: [f32; 2]) -> [f32; 4] {
    let half = ipd.map_or(0.0, |ipd| 0.5 * ipd * scale);
    let world = if scale > 0.0 { scale } else { 1.0 };
    let (lx, ly) = (lean[0] * world, lean[1] * world);
    [(half - lx) * focal, ly * focal, (-half - lx) * focal, ly * focal]
}

/// The neck's place (the eyes' middle less a neck of 8 cm back and 7.5 cm down, turned with the head),
/// so that turning the head is no lean.
fn neck(pose: xr::Posef) -> [f32; 3] {
    let e = rotate(pose.orientation, [0.0, 0.075, -0.08]);
    let p = pose.position;
    [p.x - e[0], p.y - e[1], p.z - e[2]]
}

/// The lean (meters, right and up in the head's own heading, at most 35 cm) of the neck at `pose` from
/// where it rests, which follows it slowly (half in about 15 s of `dt` steps) and starts there.
fn lean_of(rest: &mut Option<[f32; 3]>, pose: xr::Posef, dt: f32) -> [f32; 2] {
    let n = neck(pose);
    let r = rest.get_or_insert(n);
    let k = (dt / 20.0).min(1.0);
    for i in 0..3 {
        r[i] += (n[i] - r[i]) * k;
    }
    let d = [n[0] - r[0], n[1] - r[1], n[2] - r[2]];
    let (yaw, _) = yaw_pitch(pose.orientation);
    // The head's right, level: Ry(yaw) (1, 0, 0).
    let right = [yaw.cos(), 0.0, -yaw.sin()];
    let x = d[0] * right[0] + d[2] * right[2];
    [x.clamp(-0.35, 0.35), d[1].clamp(-0.35, 0.35)]
}

// ----------------------------------------------------------- head state --

#[derive(Clone, Copy, Default)]
struct Head {
    yaw: f32,
    pitch: f32,
}

/// The head as the frame loop last located it (None: not tracked).
static HEAD: Mutex<Option<Head>> = Mutex::new(None);
/// The runtime moved the reference space (recentred): the next hand-out starts over.
static RECENTRED: AtomicBool = AtomicBool::new(false);
/// The head's yaw and pitch last given to the title, and the yaws given before (newest first).
static GIVEN: Mutex<Option<(f32, f32)>> = Mutex::new(None);
/// Per hand-out (newest first): the head's yaw plus all the stick's turns so far, its pitch, and the stick's
/// turns so far. The title's heading follows the first exactly, whatever the stick does.
static GIVEN_YAWS: Mutex<VecDeque<(f32, f32, f32)>> = Mutex::new(VecDeque::new());
/// The stick's turns given to the title so far (radians, as the head's yaw counts them).
static STICK: Mutex<f32> = Mutex::new(0.0);
/// When the title last asked for the head (us; 0: never). Not asked for a while: a menu, the map, a
/// cutscene or a loading screen, which the headset shows on a flat screen.
static LAST_TAKE_US: AtomicU64 = AtomicU64::new(0);
const MENU_AFTER_US: u64 = 300_000;
/// The head's lean (meters, right and up, in the head's own heading) from where it rests, as bits.
static LEAN: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
/// Where the flat screen stands in the room (its yaw), while it shows.
static SCREEN_YAW: Mutex<Option<f32>> = Mutex::new(None);

/// The change of the head's yaw and pitch (radians; yaw left and pitch up positive) since the last call,
/// for the title's camera; `None` while the headset is not tracking. `fresh`: the camera was not asked for
/// lately (menus), so the head's motion meanwhile is not given. `hold_pitch` (first person): the camera's
/// pitch is also pulled toward the head's own, once the title's pitch is known to follow it, so that it
/// does not drift from where the head looks.
/// `stick`: the title's own heading change in this hand-out (the stick's), before the head's is added.
pub fn take_head_delta(fresh: bool, hold_pitch: bool, stick: f32) -> Option<(f32, f32)> {
    let head = (*held(&HEAD))?;
    LAST_TAKE_US.store(now_us(), Ordering::Relaxed);
    let mut given = held(&GIVEN);
    let recentred = RECENTRED.swap(false, Ordering::AcqRel);
    let delta = match *given {
        Some((yaw, pitch)) if !fresh && !recentred => (wrap(head.yaw - yaw), head.pitch - pitch),
        _ => (0.0, 0.0),
    };
    *given = Some((head.yaw, head.pitch));
    drop(given);
    let turned = {
        let mut sum = held(&STICK);
        if stick.is_finite() && stick.abs() < 1.0 {
            *sum = wrap(*sum + stick);
        }
        *sum
    };
    let mut given = held(&GIVEN_YAWS);
    given.push_front((wrap(head.yaw + turned), head.pitch, turned));
    given.truncate(8);
    drop(given);
    if !*PITCH {
        return Some((delta.0, 0.0));
    }
    let pull = if hold_pitch { held(&CALIBRATION).take_pitch_error().map_or(0.0, |e| (e * 0.3).clamp(-0.03, 0.03)) } else { 0.0 };
    Some((delta.0, delta.1 + pull))
}

/// The title's vertical field of view (radians, as bits; 0: not seen), from its upscaler dispatch.
static TITLE_FOV: AtomicU32 = AtomicU32::new(0);

/// The vertical field of view (radians) the title gave its upscaler.
pub(crate) fn title_fov(radians: f32, render_height: u32) {
    if radians.is_finite() && radians > 0.0 {
        TITLE_FOV.store(radians.to_bits(), Ordering::Relaxed);
    }
    if render_height > 0 {
        RENDER_HEIGHT.store(render_height, Ordering::Relaxed);
    }
}

// ------------------------------------------------------------ calibration --

/// The title's camera and how its world's yaw meets the room's.
struct Calibration {
    /// The last camera's heading and pitch, and when it was read.
    heading: f32,
    pitch: f32,
    at_us: u64,
    /// Per pairing (sense, lag): the last offset and how much it moves (a running mean).
    last: [[f32; 4]; 2],
    moves: [[f32; 4]; 2],
    seen: u32,
    /// The pairing taken: the sense (1 or -1), the lag, and the offset of the room's yaw over the
    /// panorama's.
    sense: f32,
    lag: usize,
    offset: f32,
    /// The offset of the room's yaw over the panorama's before the stick's turns, held steady (a running
    /// mean of the pairing's offset: the head's timing jitter averaged out); and the stick's turns of the
    /// last camera's hand-out.
    steady: f32,
    stick: f32,
    /// At the lag taken: how much the head's pitch less the camera's moves, and the same with the sum
    /// (the title's pitch the other way), as running means; the last difference, not yet used.
    pitch_moves: [f32; 2],
    pitch_last: [f32; 2],
    pitch_error: Option<f32>,
    /// The pairing was told once (`println`).
    told: bool,
}

impl Calibration {
    const NEW: Calibration = Calibration {
        heading: 0.0,
        pitch: 0.0,
        at_us: 0,
        last: [[0.0; 4]; 2],
        moves: [[0.0; 4]; 2],
        seen: 0,
        sense: 1.0,
        lag: 1,
        offset: 0.0,
        steady: 0.0,
        stick: 0.0,
        pitch_moves: [0.0; 2],
        pitch_last: [0.0; 2],
        pitch_error: None,
        told: false,
    };

    /// The room turned by `jump` (the runtime recentred): every yaw of the room's is moved with it.
    fn recentred(&mut self, jump: f32) {
        self.offset = wrap(self.offset - jump);
        self.steady = wrap(self.steady - jump);
        for row in &mut self.last {
            for o in row {
                *o = wrap(*o - jump);
            }
        }
    }

    /// The head's pitch less the camera's at the last camera read, once the title's pitch is known to
    /// follow the head's (taken once).
    fn take_pitch_error(&mut self) -> Option<f32> {
        let follows = self.seen >= 60 && self.pitch_moves[0] < self.pitch_moves[1] * 0.7;
        self.pitch_error.take().filter(|_| follows)
    }

    /// A camera read: its heading and pitch paired with the yaws and pitches given (newest first).
    fn camera(&mut self, heading: f32, pitch: f32, given: &[(f32, f32, f32)], now: u64) {
        (self.heading, self.pitch, self.at_us) = (heading, pitch, now);
        if given.len() < 4 {
            return;
        }
        for (s, sense) in [1.0f32, -1.0].into_iter().enumerate() {
            for lag in 0..4 {
                let offset = wrap(given[lag].0 - sense * heading);
                let moved = wrap(offset - self.last[s][lag]).abs();
                self.moves[s][lag] = if self.seen == 0 { moved } else { self.moves[s][lag] * 0.97 + moved * 0.03 };
                self.last[s][lag] = offset;
            }
        }
        self.seen = self.seen.saturating_add(1);
        // The steadiest pairing; the first frames keep sense 1, lag 1.
        let (mut best, mut least) = ((0, 1), f32::MAX);
        if self.seen >= 30 {
            for s in 0..2 {
                for lag in 0..4 {
                    if self.moves[s][lag] < least {
                        (best, least) = ((s, lag), self.moves[s][lag]);
                    }
                }
            }
        }
        let sense = if best.0 == 0 { 1.0 } else { -1.0 };
        let changed = sense != self.sense || best.1 != self.lag || self.seen <= 1;
        self.sense = sense;
        self.lag = best.1;
        self.offset = self.last[best.0][best.1];
        self.steady = if changed { self.offset } else { wrap(self.steady + wrap(self.offset - self.steady) * 0.05) };
        self.stick = given[self.lag].2;
        // Pitch at the same lag: the title's own sense is the one whose difference holds still.
        let head = given[self.lag].1;
        for (i, d) in [head - pitch, head + pitch].into_iter().enumerate() {
            let moved = (d - self.pitch_last[i]).abs();
            self.pitch_moves[i] = if self.seen <= 1 { moved } else { self.pitch_moves[i] * 0.97 + moved * 0.03 };
            self.pitch_last[i] = d;
        }
        self.pitch_error = Some(head - pitch);
        if self.seen == 120 && !self.told {
            self.told = true;
            let follows = self.pitch_moves[0] < self.pitch_moves[1] * 0.7;
            tracing::info!(sense = self.sense, lag = self.lag, moves = ?self.moves, pitch_follows = follows, "vr: the game's camera matched to the head");
            println!(
                "vr             camera matched: turning {}, {} hand-out(s) behind, pitch {}",
                if self.sense > 0.0 { "same way" } else { "mirrored" },
                self.lag,
                if follows { "follows the head" } else { "not matched" }
            );
        }
    }
}

static CALIBRATION: Mutex<Calibration> = Mutex::new(Calibration::NEW);

/// The title's camera of the frame whose upscaler dispatch is being recorded (a title thread).
/// A frame's camera, read at its dispatch: where it looked (the title's heading and pitch) and the stick's
/// turns of the hand-out it was made from. (Its roll and bob are left in the picture, as on the flat
/// screen: taking them out moved the whole view with every sway of the camera.)
#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameCamera {
    heading: f32,
    pitch: f32,
    stick: f32,
}

/// At a frame's dispatch (the title's thread): its camera, paired with the head's hand-outs.
pub(crate) fn frame_camera(matrix: &[[f32; 4]; 4]) -> Option<FrameCamera> {
    let (heading, pitch) = camera_angles(matrix)?;
    let given: Vec<(f32, f32, f32)> = held(&GIVEN_YAWS).iter().copied().collect();
    let mut calibration = held(&CALIBRATION);
    calibration.camera(heading, pitch, &given, now_us());
    Some(FrameCamera { heading, pitch, stick: calibration.stick })
}

/// Where the frame now presented looked, in the panorama's directions, and the room's yaw over the
/// panorama's: from its own camera (`camera`), else the last one read, else the head.
fn frame_view(aspect: f32, camera: Option<FrameCamera>, fov: Option<f32>) -> (View, f32) {
    let title = fov.unwrap_or_else(|| f32::from_bits(TITLE_FOV.load(Ordering::Relaxed))).to_degrees();
    let fov = FOV_OVERRIDE
        .or(Some(title).filter(|f| f.is_finite() && (10.0..=150.0).contains(f)))
        .unwrap_or(DEFAULT_FOV_DEGREES);
    let tan_v = (fov.to_radians() * 0.5).tan();
    let tan_h = tan_v * aspect;
    let calibration = held(&CALIBRATION);
    let (sense, steady) = (calibration.sense, calibration.steady);
    if let Some(c) = camera {
        let view = View { yaw: sense * c.heading, pitch: c.pitch, tan_h, tan_v, roll: 0.0 };
        return (view, wrap(steady - c.stick));
    }
    if now_us().saturating_sub(calibration.at_us) < CAMERA_US {
        let view = View { yaw: sense * calibration.heading, pitch: calibration.pitch, tan_h, tan_v, roll: 0.0 };
        return (view, wrap(steady - calibration.stick));
    }
    drop(calibration);
    // No camera: where the head was turned for the frame (the panorama is the room's own).
    let (yaw, pitch) = (*held(&GIVEN)).or_else(|| held(&HEAD).map(|h| (h.yaw, h.pitch))).unwrap_or_default();
    (View { yaw, pitch: if *PITCH { pitch } else { 0.0 }, tan_h, tan_v, roll: 0.0 }, 0.0)
}

/// Whether the head's lean moves the view (its depth is copied for it).
pub(crate) fn lean_wanted() -> bool {
    *WANTED && LEAN_ON.load(Ordering::Relaxed)
}

/// Whether the headset shows the game on a flat screen now: the title has not asked for the head lately.
fn menu_now() -> bool {
    MENU_SCREEN.load(Ordering::Relaxed) && now_us().saturating_sub(LAST_TAKE_US.load(Ordering::Relaxed)) > MENU_AFTER_US
}

/// The flat screen's view, in the room's directions: where the head looked when it came up, level, about
/// 76 degrees wide; `None` while the game shows around the player.
fn screen_view(aspect: f32, overlay: bool) -> Option<View> {
    let mut screen = held(&SCREEN_YAW);
    if !menu_now() && !overlay {
        *screen = None;
        return None;
    }
    let yaw = *screen.get_or_insert_with(|| held(&HEAD).map_or(0.0, |h| h.yaw));
    let tan_h = 0.78f32;
    Some(View { yaw, pitch: 0.0, tan_h, tan_v: tan_h / aspect.max(0.1), roll: 0.0 })
}

// ----------------------------------------------------- field of view --
//
// The game draws about 55 degrees; the headset shows about 100. The title's viewport perspective setter
// (`apps/larp` `view_perspective`) hands us each call's field of view and its caller. Which callers make
// the frame's view is learnt: their stored field of view is the one the frame's upscaler dispatch then
// reports. Those calls get a wider one: the tangent scaled so the usual view fills the headset's height
// (a zoom stays a zoom), which the title's matrices and culling then follow. A caller widened whose wider
// field of view never reaches the frame is given up. Nothing while a menu shows or the option is off.

/// The interface's panel: half its width as a tangent (about 60 degrees wide), its distance (meters), how
/// far below the eyes' line it floats and how far the head looks off it before it follows (radians).
const HUD_TAN: f32 = 0.58;
const HUD_DISTANCE: f32 = 1.8;
const HUD_BELOW: f32 = 0.08;
const HUD_SLACK: f32 = 0.30;

/// The headset's vertical field of view, degrees, with a margin for the head's turn between frames.
static HEADSET_FOV: AtomicU32 = AtomicU32::new(0x42C8_0000); // 100.0
const CALLERS: usize = 32;

/// One caller of the perspective setter: its return address and what was seen of it (as bits of f32
/// where a float): calls whose stored field of view the frame then had, calls whose it did not; since it
/// was widened, the same; given up.
struct Caller {
    at: AtomicUsize,
    hits: AtomicU32,
    misses: AtomicU32,
    wide_hits: AtomicU32,
    wide_misses: AtomicU32,
    banned: AtomicBool,
    /// Its last call's field of view as given and as set (degrees, bits).
    given: AtomicU32,
    set: AtomicU32,
}

static SEEN: [Caller; CALLERS] = [const {
    Caller {
        at: AtomicUsize::new(0),
        hits: AtomicU32::new(0),
        misses: AtomicU32::new(0),
        wide_hits: AtomicU32::new(0),
        wide_misses: AtomicU32::new(0),
        banned: AtomicBool::new(false),
        given: AtomicU32::new(0),
        set: AtomicU32::new(0),
    }
}; CALLERS];
/// The usual field of view of the widened calls (degrees, bits): follows a wider one at once, a narrower
/// (a zoom) over a minute.
static USUAL_FOV: AtomicU32 = AtomicU32::new(0);

fn caller(at: usize) -> Option<&'static Caller> {
    for c in &SEEN {
        let now = c.at.load(Ordering::Relaxed);
        if now == at {
            return Some(c);
        }
        if now == 0 && c.at.compare_exchange(0, at, Ordering::Relaxed, Ordering::Relaxed).map_or_else(|v| v == at, |_| true) {
            return Some(c);
        }
    }
    None
}

/// Whether a caller's calls make the frame's view: most of its stored fields of view were the frame's.
fn makes_the_frame(hits: u32, misses: u32) -> bool {
    hits >= 40 && misses.saturating_mul(8) <= hits
}

/// Whether a call's field of view `fov` is the widened camera's own lens (`usual`, 0 before one is
/// widened). The title sets the frame's camera from several places (its current and previous frame,
/// the passes that keep a history of their own, as the lighting's); once one is widened the frame
/// reports the wider view and the others never match it again, so each is widened by its lens: a
/// camera left narrow while the picture is wide puts every history in the wrong place (smears,
/// textures stuck, most in the dark where the lighting's history counts most).
fn same_lens(fov: f32, usual: f32) -> bool {
    usual > 1.0 && (fov - usual).abs() < 0.05
}

/// The wider field of view (degrees) for `fov`, whose usual is `usual`, to fill `headset` degrees.
fn widened(fov: f32, usual: f32, headset: f32) -> f32 {
    let k = (headset.to_radians() * 0.5).tan() / (usual.max(1.0).to_radians() * 0.5).tan();
    let out = 2.0 * ((fov.to_radians() * 0.5).tan() * k.max(1.0)).atan();
    out.to_degrees().clamp(fov, 150.0)
}

/// Once, a minute into the full view: every caller of the perspective setter, what it gave and was set,
/// and how often its view was the frame's (for a camera left out).
fn report_callers() {
    static SINCE: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.load(Ordering::Relaxed) || f32::from_bits(USUAL_FOV.load(Ordering::Relaxed)) <= 1.0 {
        return;
    }
    let now = now_us();
    let since = SINCE.load(Ordering::Relaxed);
    if since == 0 {
        SINCE.store(now, Ordering::Relaxed);
        return;
    }
    if now.saturating_sub(since) < 60_000_000 || DONE.swap(true, Ordering::Relaxed) {
        return;
    }
    for c in &SEEN {
        let at = c.at.load(Ordering::Relaxed);
        if at == 0 {
            continue;
        }
        tracing::info!(
            caller = format_args!("{at:#x}"),
            given = f32::from_bits(c.given.load(Ordering::Relaxed)),
            set = f32::from_bits(c.set.load(Ordering::Relaxed)),
            hits = c.hits.load(Ordering::Relaxed),
            misses = c.misses.load(Ordering::Relaxed),
            wide_hits = c.wide_hits.load(Ordering::Relaxed),
            wide_misses = c.wide_misses.load(Ordering::Relaxed),
            banned = c.banned.load(Ordering::Relaxed),
            "vr: perspective caller"
        );
    }
}

/// The full view's field of view now: `wanted` once it differs by 2 degrees or more from the one held
/// (or turns on or off), so a render size that varies a little does not move it (each move throws away
/// the upscaler's history: a moment of shimmer).
fn held_target(wanted: Option<f32>) -> Option<f32> {
    static HELD: AtomicU32 = AtomicU32::new(0);
    let held = f32::from_bits(HELD.load(Ordering::Relaxed));
    let next = wanted.unwrap_or(0.0);
    if next == held || (held > 0.0 && next > 0.0 && (next - held).abs() < 2.0) {
        return (held > 0.0).then_some(held);
    }
    HELD.store(next.to_bits(), Ordering::Relaxed);
    if next > 0.0 {
        let render = RENDER_HEIGHT.load(Ordering::Relaxed);
        tracing::info!(degrees = next, render_height = render, "vr: full view");
        println!("vr             full view: up to {next:.0} degrees tall (the game's picture {render} pixels tall)");
    } else {
        println!("vr             full view: off (the game's own field of view)");
    }
    wanted
}

/// At the title's perspective setter, from its return address `at`: the vertical field of view (degrees)
/// to set in place of `fov`.
pub fn view_fov(at: usize, fov: f32, aspect: f32) -> f32 {
    if !*WANTED || !RUNNING.load(Ordering::Relaxed) || menu_now() || !fov.is_finite() || !(15.0..=110.0).contains(&fov) {
        return fov;
    }
    if aspect != 0.0 && !(1.1..=2.7).contains(&aspect) {
        return fov;
    }
    let Some(c) = caller(at) else { return fov };
    let frame = f32::from_bits(TITLE_FOV.load(Ordering::Relaxed)).to_degrees();
    let (hits, misses) = (c.hits.load(Ordering::Relaxed), c.misses.load(Ordering::Relaxed));
    let target = held_target(wide_target(
        WIDE.load(Ordering::Relaxed),
        f32::from_bits(HEADSET_FOV.load(Ordering::Relaxed)),
        RENDER_HEIGHT.load(Ordering::Relaxed),
    ));
    let usual_now = f32::from_bits(USUAL_FOV.load(Ordering::Relaxed));
    let wide = target.is_some()
        && !c.banned.load(Ordering::Relaxed)
        && (makes_the_frame(hits, misses) || same_lens(fov, usual_now));
    let out = if let Some(target) = target.filter(|_| wide) {
        let usual = match f32::from_bits(USUAL_FOV.load(Ordering::Relaxed)) {
            u if u > 1.0 && fov <= u => u + (fov - u) * 0.0005,
            _ => fov,
        };
        USUAL_FOV.store(usual.to_bits(), Ordering::Relaxed);
        widened(fov, usual, target)
    } else {
        fov
    };
    // What the frame reports is a frame or more behind; a mismatch now and then is a change of view.
    let hit = frame.is_finite() && (frame - out).abs() < 0.05;
    let (h, m) = if wide { (&c.wide_hits, &c.wide_misses) } else { (&c.hits, &c.misses) };
    if hit { h.fetch_add(1, Ordering::Relaxed) } else { m.fetch_add(1, Ordering::Relaxed) };
    if h.load(Ordering::Relaxed) + m.load(Ordering::Relaxed) > 400 {
        h.store(h.load(Ordering::Relaxed) / 2, Ordering::Relaxed);
        m.store(m.load(Ordering::Relaxed) / 2, Ordering::Relaxed);
    }
    if wide {
        let (wh, wm) = (c.wide_hits.load(Ordering::Relaxed), c.wide_misses.load(Ordering::Relaxed));
        if wh + wm >= 120 && wh * 5 < wh + wm {
            c.banned.store(true, Ordering::Relaxed);
            tracing::warn!(caller = format_args!("{at:#x}"), "vr: a widened view never reached the frame; that caller keeps the game's field of view");
        } else if wh == 60 && wm < 30 {
            static ONCE: AtomicBool = AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                tracing::info!(fov, out, "vr: the game's view widened to the headset's");
                println!("vr             full view: the game now draws {out:.0} degrees (it drew {fov:.0})");
            }
        }
    }
    c.given.store(fov.to_bits(), Ordering::Relaxed);
    c.set.store(out.to_bits(), Ordering::Relaxed);
    report_callers();
    out
}

// ------------------------------------------------------------- the scene --

/// A frame the present finished: the scene it is in, which of its two frames, where it looked, the room's
/// offset, and the value of [`Fences::scene`] the host's graphics queue signals once it is written.
#[derive(Clone)]
struct Published {
    scene: Arc<Scene>,
    frame: usize,
    view: View,
    offset: f32,
    /// The frame is the flat screen's (its view in the room's directions).
    screen: bool,
    /// The frame's interface was drawn apart.
    hud: bool,
    written: u64,
}

static PUBLISHED: Mutex<Option<Published>> = Mutex::new(None);
/// The scene the present writes.
static SCENE: Mutex<Option<Arc<Scene>>> = Mutex::new(None);

/// The fences between the host's graphics queue and the headset's queue.
struct Fences {
    /// Signalled on the graphics queue behind each present's passes.
    scene: ID3D12Fence,
    scene_value: AtomicU64,
    /// Signalled on the headset's queue behind each of its lists; per scene frame, the value behind the
    /// last list that read it.
    headset: ID3D12Fence,
    read: [AtomicU64; 2],
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Fences {}
// SAFETY: as above.
unsafe impl Sync for Fences {}

static FENCES: OnceLock<Fences> = OnceLock::new();
/// The session runs: the present writes the scene.
static RUNNING: AtomicBool = AtomicBool::new(false);
static STARTED: AtomicBool = AtomicBool::new(false);
/// The distance between the eyes, meters (as bits), as the runtime places them.
static IPD: AtomicU32 = AtomicU32::new(0x3D83_126F); // 0.064

/// What one present gives the headset.
pub(crate) struct Mirror {
    scene: Arc<Scene>,
    frame: usize,
    view: View,
    offset: f32,
    screen: bool,
    hud: bool,
    /// [`record`] wrote the frame.
    recorded: bool,
    /// The frame's dispatch: its camera and depth.
    inputs: Option<crate::vrstereo::FrameInputs>,
}

/// Starts VR at the first present and, while the headset shows, picks the scene's frame this present
/// writes: the one the headset's loop is not reading, the host's `queue` made to wait until its last read
/// has run. Then [`record`] and [`mirror_end`].
pub(crate) fn mirror_begin(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    overlay: bool,
) -> Option<Mirror> {
    if !*WANTED {
        return None;
    }
    start(device);
    if !RUNNING.load(Ordering::Acquire) {
        return None;
    }
    let fences = FENCES.get()?;
    let scene = crate::vrstereo::scene_for(device, &mut held(&SCENE), [width, height], format)?;
    let frame = held(&PUBLISHED).as_ref().filter(|p| Arc::ptr_eq(&p.scene, &scene)).map_or(0, |p| 1 - p.frame);
    let read = fences.read[frame].load(Ordering::Acquire);
    if read != 0 {
        // SAFETY: our fence, at a value whose signal is on the headset's queue.
        if let Err(e) = unsafe { queue.Wait(&fences.headset, read) } {
            tracing::warn!(error = %e, "vr: the graphics queue could not wait for the headset's");
            return None;
        }
    }
    if format != DXGI_FORMAT_R8G8B8A8_UNORM && format != DXGI_FORMAT_B8G8R8A8_UNORM {
        static ONCE: AtomicBool = AtomicBool::new(false);
        if !ONCE.swap(true, Ordering::Relaxed) {
            tracing::warn!(format = format.0, "vr: the picture is not 8-bit SDR; colors in the headset may be off (turn HDR off)");
        }
    }
    let aspect = width as f32 / height.max(1) as f32;
    let inputs = crate::vrstereo::take_submitted();
    let (view, offset) = frame_view(aspect, inputs.and_then(|i| i.camera), inputs.map(|i| i.fov));
    let (view, screen) = screen_view(aspect, overlay).map_or((view, false), |v| (v, true));
    Some(Mirror { scene, frame, view, offset, screen, hud: false, recorded: false, inputs })
}

/// Records the present's passes on `list` from `back` (in `COPY_SOURCE`, left so).
///
/// # Safety
/// `list` is open and is submitted to the queue of [`mirror_begin`] before [`mirror_end`].
pub(crate) unsafe fn record(device: &ID3D12Device, list: &ID3D12GraphicsCommandList, back: &ID3D12Resource, mirror: &mut Mirror) {
    let height = mirror.scene.eye[1] as f32;
    let vectors = if mirror.screen {
        [0.0; 4]
    } else {
        let focal = height * 0.5 / mirror.view.tan_v.max(1e-3);
        let lean =
            if LEAN_ON.load(Ordering::Relaxed) { LEAN.each_ref().map(|l| f32::from_bits(l.load(Ordering::Relaxed))) } else { [0.0; 2] };
        eye_vectors(focal, stereo_wanted().then(|| f32::from_bits(IPD.load(Ordering::Relaxed))), depth_scale(), lean)
    };
    // SAFETY: the caller's open list; the frame not read until the list has run (`mirror_begin`'s wait).
    let done = unsafe {
        crate::vrstereo::record_present(
            device,
            list,
            back,
            &mirror.scene,
            mirror.frame,
            vectors,
            mirror.view,
            !mirror.screen,
            mirror.inputs,
        )
    };
    mirror.recorded = done.is_some();
    static ONCE: AtomicBool = AtomicBool::new(false);
    if done == Some(true) && stereo_wanted() && !ONCE.swap(true, Ordering::Relaxed) {
        tracing::info!(?vectors, "vr: stereo 3D from the title's depth");
        println!("vr             stereo 3D from the game's depth");
    }
}

/// After [`record`]: the game's interface planes (texture, format to view it as) drawn apart for the
/// headset, as the window shows them on a picture of `size` and `format` (the back buffer's).
///
/// # Safety
/// As [`record`]; the planes are readable by a pixel shader.
pub(crate) unsafe fn record_hud(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    mirror: &mut Mirror,
    planes: &[(&ID3D12Resource, DXGI_FORMAT)],
    size: [u32; 2],
    format: DXGI_FORMAT,
) {
    if !mirror.recorded || planes.is_empty() {
        return;
    }
    // SAFETY: forwarded.
    unsafe { crate::vrstereo::record_hud(host, list, &mirror.scene, mirror.frame, planes, size, format) };
    mirror.hud = true;
}

/// After the list of [`record`] was submitted to `queue`: the frame goes to the headset.
pub(crate) fn mirror_end(queue: &ID3D12CommandQueue, mirror: Mirror) {
    let Some(fences) = FENCES.get() else { return };
    if !mirror.recorded {
        return;
    }
    let value = fences.scene_value.fetch_add(1, Ordering::AcqRel) + 1;
    // SAFETY: our fence on the queue the frame's list was submitted to.
    if unsafe { queue.Signal(&fences.scene, value) }.is_err() {
        return;
    }
    *held(&PUBLISHED) =
        Some(Published {
            scene: mirror.scene,
            frame: mirror.frame,
            view: mirror.view,
            offset: mirror.offset,
            screen: mirror.screen,
            hud: mirror.hud,
            written: value,
        });
}

// --------------------------------------------------------------- session --

fn entry() -> Result<xr::Entry, String> {
    let mut tried = Vec::new();
    let mut places: Vec<std::path::PathBuf> = env("LARP_VR_LOADER").map(Into::into).into_iter().collect();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        places.push(dir.join("openxr_loader.dll"));
        if let Some(up) = dir.parent() {
            places.push(up.join("openxr_loader.dll"));
        }
    }
    places.push("openxr_loader.dll".into());
    for place in places {
        // SAFETY: the Khronos loader, which provides every core entry point.
        match unsafe { xr::Entry::load_from(&place, &()) } {
            Ok(entry) => return Ok(entry),
            Err(e) => tried.push(format!("{}: {e}", place.display())),
        }
    }
    Err(format!("openxr_loader.dll not found (put it beside larp.exe or set LARP_VR_LOADER); tried {}", tried.join("; ")))
}

fn start(device: &ID3D12Device) {
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let device = device.clone();
    let spawned = std::thread::Builder::new().name("larp vr".into()).spawn(move || {
        match run(&device) {
            Ok(()) => tracing::info!("vr: the OpenXR session ended"),
            Err(e) => {
                tracing::warn!("vr: {e}");
                println!("vr             off: {e}");
            }
        }
        RUNNING.store(false, Ordering::Release);
        *held(&HEAD) = None;
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "vr: no thread for the OpenXR frame loop");
    }
}

/// The headset loop's own GPU objects.
struct Gpu {
    queue: ID3D12CommandQueue,
    allocators: Vec<ID3D12CommandAllocator>,
    list: ID3D12GraphicsCommandList,
    /// Per allocator: the headset fence's value behind its last list, and the scene that list read (kept
    /// until it has run).
    behind: Vec<(u64, Option<Arc<Scene>>)>,
    value: u64,
    turn: usize,
}

fn gpu(device: &ID3D12Device) -> Result<Gpu, String> {
    // SAFETY: plain creation.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                ..Default::default()
            })
            .map_err(|e| format!("queue ({e})"))?;
        let mut allocators = Vec::new();
        for _ in 0..ALLOCATORS {
            allocators.push(
                device
                    .CreateCommandAllocator::<ID3D12CommandAllocator>(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .map_err(|e| format!("allocator ({e})"))?,
            );
        }
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocators[0], None)
            .map_err(|e| format!("list ({e})"))?;
        list.Close().map_err(|e| format!("list ({e})"))?;
        let scene: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("fence ({e})"))?;
        let headset: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("fence ({e})"))?;
        let _ = FENCES.set(Fences { scene, scene_value: AtomicU64::new(0), headset, read: [AtomicU64::new(0), AtomicU64::new(0)] });
        Ok(Gpu { queue, allocators, list, behind: (0..ALLOCATORS).map(|_| (0, None)).collect(), value: 0, turn: 0 })
    }
}

fn run(device: &ID3D12Device) -> Result<(), String> {
    let mut gpu = gpu(device).map_err(|e| format!("the headset's GPU objects: {e}"))?;
    let fences = FENCES.get().ok_or("no fences")?;
    let entry = entry()?;
    let available = entry.enumerate_extensions().map_err(|e| format!("extensions: {e}"))?;
    if !available.khr_d3d12_enable {
        return Err("the active OpenXR runtime has no D3D12 support (XR_KHR_D3D12_enable)".into());
    }
    let mut extensions = xr::ExtensionSet::default();
    extensions.khr_d3d12_enable = true;
    let instance = entry
        .create_instance(
            &xr::ApplicationInfo {
                application_name: "larp",
                application_version: 1,
                engine_name: "larp",
                engine_version: 1,
                api_version: xr::Version::new(1, 0, 0),
            },
            &extensions,
            &[],
            &(),
        )
        .map_err(|e| format!("instance: {e}"))?;
    let runtime = instance.properties().map(|p| p.runtime_name).unwrap_or_default();
    // The headset may not be connected yet (Link starting): ask again.
    let system = loop {
        match instance.system(xr::FormFactor::HEAD_MOUNTED_DISPLAY) {
            Ok(system) => break system,
            Err(xr::sys::Result::ERROR_FORM_FACTOR_UNAVAILABLE) => std::thread::sleep(std::time::Duration::from_secs(2)),
            Err(e) => return Err(format!("no headset: {e}")),
        }
    };
    // The extension requires asking before the session is made.
    let requirements =
        instance.graphics_requirements::<xr::D3D12>(system).map_err(|e| format!("graphics requirements: {e}"))?;
    // SAFETY: a plain query of a live device.
    let luid = unsafe { device.GetAdapterLuid() };
    let ours = (u64::from(luid.HighPart as u32) << 32) | u64::from(luid.LowPart);
    // SAFETY: LUID is two plain integers on both sides.
    let theirs: u64 = unsafe { std::mem::transmute_copy(&requirements.adapter_luid) };
    if ours != theirs {
        tracing::warn!(ours, theirs, "vr: the headset runtime wants another GPU than the one larp renders on");
    }
    let views = instance
        .enumerate_view_configuration_views(system, xr::ViewConfigurationType::PRIMARY_STEREO)
        .map_err(|e| format!("views: {e}"))?;
    let first = views.first().ok_or("no views")?;
    let eye = [
        ((first.recommended_image_rect_width as f32 * *RES_SCALE) as u32).clamp(256, first.max_image_rect_width.max(256)),
        ((first.recommended_image_rect_height as f32 * *RES_SCALE) as u32).clamp(256, first.max_image_rect_height.max(256)),
    ];
    // SAFETY: a live device and our own queue, which outlive the session (kept for the process).
    let (session, mut waiter, mut stream) = unsafe {
        instance.create_session::<xr::D3D12>(
            system,
            &xr::d3d::SessionCreateInfoD3D12 { device: device.as_raw().cast(), queue: gpu.queue.as_raw().cast() },
        )
    }
    .map_err(|e| format!("session: {e}"))?;
    let local = session
        .create_reference_space(xr::ReferenceSpaceType::LOCAL, xr::Posef::IDENTITY)
        .map_err(|e| format!("local space: {e}"))?;
    let view_space = session
        .create_reference_space(xr::ReferenceSpaceType::VIEW, xr::Posef::IDENTITY)
        .map_err(|e| format!("view space: {e}"))?;
    let formats = session.enumerate_swapchain_formats().map_err(|e| format!("swapchain formats: {e}"))?;
    let format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
    if !formats.contains(&(format.0 as u32)) {
        return Err("the headset runtime takes no 8-bit sRGB swapchain".into());
    }
    let mut swapchain = session
        .create_swapchain(&xr::SwapchainCreateInfo::<xr::D3D12> {
            create_flags: xr::SwapchainCreateFlags::EMPTY,
            usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT | xr::SwapchainUsageFlags::TRANSFER_DST,
            format: format.0 as u32,
            sample_count: 1,
            width: eye[0] * 2,
            height: eye[1],
            face_count: 1,
            array_size: 1,
            mip_count: 1,
        })
        .map_err(|e| format!("swapchain: {e}"))?;
    let images: Vec<ID3D12Resource> = swapchain
        .enumerate_images()
        .map_err(|e| format!("swapchain images: {e}"))?
        .into_iter()
        .filter_map(|raw| {
            let raw: *mut std::ffi::c_void = raw.cast();
            // SAFETY: the runtime's live images; cloning adds a reference.
            unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned()
        })
        .collect();
    let output = crate::vrstereo::make(
        device,
        &crate::vrstereo::texture_desc([eye[0] * 2, eye[1]], DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )
    .ok_or("the headset's output texture")?;
    tracing::info!(%runtime, width = eye[0], height = eye[1], "vr: OpenXR session made");
    println!(
        "vr             on: {runtime}; {}x{} per eye, {}, pitch {}",
        eye[0],
        eye[1],
        if *STEREO { format!("stereo 3D x{}", depth_scale()) } else { "no stereo".into() },
        if *PITCH { "tracked" } else { "off" }
    );

    let mut events = xr::EventDataBuffer::new();
    let mut running = false;
    // The last offset, when (us), and the vignette's strength.
    let mut comfort = (0.0f32, now_us(), 0.0f32);
    // Where the neck rests in the room (the lean is measured from it; it follows slowly).
    let mut rest: Option<[f32; 3]> = None;
    // Where the interface's panel floats (room yaw, pitch); it follows the head lazily.
    let mut panel: Option<(f32, f32)> = None;
    loop {
        while let Some(event) = instance.poll_event(&mut events).map_err(|e| format!("events: {e}"))? {
            match event {
                xr::Event::SessionStateChanged(changed) => match changed.state() {
                    xr::SessionState::READY => {
                        session.begin(xr::ViewConfigurationType::PRIMARY_STEREO).map_err(|e| format!("begin: {e}"))?;
                        running = true;
                    }
                    xr::SessionState::STOPPING => {
                        session.end().map_err(|e| format!("end: {e}"))?;
                        running = false;
                        *held(&HEAD) = None;
                    }
                    xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => return Ok(()),
                    _ => {}
                },
                xr::Event::ReferenceSpaceChangePending(change) => {
                    RECENTRED.store(true, Ordering::Release);
                    rest = None;
                    panel = None;
                    if change.pose_valid() {
                        // The new room's yaw is the old one's less the turn between them.
                        let jump = yaw_pitch(change.pose_in_previous_space().orientation).0;
                        held(&CALIBRATION).recentred(jump);
                        for g in held(&GIVEN_YAWS).iter_mut() {
                            g.0 = wrap(g.0 - jump);
                        }
                        if let Some(y) = held(&SCREEN_YAW).as_mut() {
                            *y = wrap(*y - jump);
                        }
                        if let Some(p) = held(&PUBLISHED).as_mut() {
                            p.offset = wrap(p.offset - jump);
                            if p.screen {
                                p.view.yaw = wrap(p.view.yaw - jump);
                            }
                        }
                        comfort.0 = wrap(comfort.0 - jump);
                    }
                    tracing::info!("vr: recentred");
                }
                xr::Event::InstanceLossPending(_) => return Ok(()),
                _ => {}
            }
        }
        RUNNING.store(running, Ordering::Release);
        if !running {
            std::thread::sleep(std::time::Duration::from_millis(50));
            continue;
        }
        let state = waiter.wait().map_err(|e| format!("wait frame: {e}"))?;
        stream.begin().map_err(|e| format!("begin frame: {e}"))?;
        let time = state.predicted_display_time;
        let location = view_space
            .locate(&local, time)
            .ok()
            .filter(|l| l.location_flags.contains(xr::SpaceLocationFlags::ORIENTATION_VALID));
        *held(&HEAD) = location.map(|l| {
            let (yaw, pitch) = yaw_pitch(l.pose.orientation);
            Head { yaw, pitch }
        });
        if let Some(l) = location.filter(|l| l.location_flags.contains(xr::SpaceLocationFlags::POSITION_VALID)) {
            let lean = lean_of(&mut rest, l.pose, 1.0 / 90.0);
            for (a, v) in LEAN.iter().zip(lean) {
                a.store(v.to_bits(), Ordering::Relaxed);
            }
        }
        let located = session
            .locate_views(xr::ViewConfigurationType::PRIMARY_STEREO, time, &local)
            .ok()
            .filter(|(flags, v)| flags.contains(xr::ViewStateFlags::ORIENTATION_VALID) && v.len() >= 2);
        let published = held(&PUBLISHED).clone();
        let (Some((_, located)), Some(published), true) = (located, published, state.should_render) else {
            stream.end(time, xr::EnvironmentBlendMode::OPAQUE, &[]).map_err(|e| format!("end frame: {e}"))?;
            continue;
        };
        let (l, r) = (located[0].pose.position, located[1].pose.position);
        let ipd = ((l.x - r.x).powi(2) + (l.y - r.y).powi(2) + (l.z - r.z).powi(2)).sqrt();
        if (0.04..=0.09).contains(&ipd) {
            IPD.store(ipd.to_bits(), Ordering::Relaxed);
        }
        let tall = located.iter().take(2).map(|v| (v.fov.angle_up - v.fov.angle_down).abs().to_degrees()).fold(0.0f32, f32::max);
        if (40.0..=170.0).contains(&tall) {
            HEADSET_FOV.store((tall + 4.0).clamp(60.0, 140.0).to_bits(), Ordering::Relaxed);
        }

        let index = swapchain.acquire_image().map_err(|e| format!("acquire: {e}"))? as usize;
        swapchain.wait_image(xr::Duration::INFINITE).map_err(|e| format!("wait image: {e}"))?;
        let image = images.get(index).ok_or("swapchain image index")?;
        let turn = gpu.turn;
        gpu.turn = (gpu.turn + 1) % ALLOCATORS;
        // SAFETY: plain fence queries; our allocator once its last list has run; our list.
        unsafe {
            while fences.headset.GetCompletedValue() < gpu.behind[turn].0 {
                std::thread::yield_now();
            }
            gpu.allocators[turn].Reset().map_err(|e| format!("allocator reset: {e}"))?;
            gpu.list.Reset(&gpu.allocators[turn], None).map_err(|e| format!("list reset: {e}"))?;
        }
        let eyes = [0, 1].map(|i| {
            let v = &located[i];
            let q = v.pose.orientation;
            Eye {
                orientation: [q.x, q.y, q.z, q.w],
                tans: [v.fov.angle_left.tan(), v.fov.angle_right.tan(), v.fov.angle_up.tan(), v.fov.angle_down.tan()],
            }
        });
        // Comfort: the stick's turn moves the room's offset over the world; while it does, the view's
        // edges darken (a tunnel), which keeps artificial turning from making the player sick.
        let now = now_us();
        let dt = (now.saturating_sub(comfort.1) as f32 * 1e-6).clamp(1e-4, 0.1);
        let rate = wrap(published.offset - comfort.0).abs() / dt;
        let target = if published.screen { 0.0 } else { comfort_strength() * ((rate - 0.25) / 1.0).clamp(0.0, 1.0) };
        comfort.2 += (target - comfort.2) * if target > comfort.2 { (dt * 12.0).min(1.0) } else { (dt * 3.0).min(1.0) };
        comfort.0 = published.offset;
        comfort.1 = now;
        let list = &gpu.list;
        // SAFETY: our open list; the output in unordered access between lists; the image in
        // `RENDER_TARGET` as OpenXR hands it, left so.
        unsafe {
            crate::vrstereo::record_compose(
                device,
                list,
                &published.scene,
                Some((published.frame, published.view)),
                eyes,
                published.offset,
                &output,
                eye,
                *DIM,
                comfort.2,
                published.screen,
                published.hud.then(|| {
                    let head = held(&HEAD).unwrap_or_default();
                    let (yaw, pitch) = panel.get_or_insert((head.yaw, head.pitch - HUD_BELOW));
                    let (dy, dp) = (wrap(head.yaw - *yaw), head.pitch - HUD_BELOW - *pitch);
                    // Still within a comfortable look of it: it stays; past that, it glides after the head.
                    let pull = if dy.hypot(dp) > HUD_SLACK { (dt * 3.0).min(1.0) } else { (dt * 0.3).min(1.0) };
                    *yaw = wrap(*yaw + dy * pull);
                    *pitch += dp * pull;
                    let ipd = f32::from_bits(IPD.load(Ordering::Relaxed));
                    HudPanel { yaw: *yaw, pitch: *pitch, tan_h: HUD_TAN, tan_v: HUD_TAN * 9.0 / 16.0, shift: 0.5 * ipd / HUD_DISTANCE }
                }),
            )
            .ok_or("the headset's passes")?;
            list.ResourceBarrier(&[
                crate::host::transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE),
                crate::host::transition(image, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST),
            ]);
            list.CopyResource(image, &output);
            list.ResourceBarrier(&[
                crate::host::transition(&output, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                crate::host::transition(image, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET),
            ]);
            list.Close().map_err(|e| format!("list close: {e}"))?;
            // Behind the present that wrote the frame; then our list; then our fence.
            gpu.queue.Wait(&fences.scene, published.written).map_err(|e| format!("queue wait: {e}"))?;
            gpu.queue.ExecuteCommandLists(&[Some(list.cast().map_err(|e| format!("list: {e}"))?)]);
            gpu.value += 1;
            gpu.queue.Signal(&fences.headset, gpu.value).map_err(|e| format!("queue signal: {e}"))?;
        }
        fences.read[published.frame].store(gpu.value, Ordering::Release);
        gpu.behind[turn] = (gpu.value, Some(published.scene.clone()));
        swapchain.release_image().map_err(|e| format!("release: {e}"))?;

        let rect = |i: i32| xr::Rect2Di {
            offset: xr::Offset2Di { x: i * eye[0] as i32, y: 0 },
            extent: xr::Extent2Di { width: eye[0] as i32, height: eye[1] as i32 },
        };
        let projection = [0, 1].map(|i| {
            xr::CompositionLayerProjectionView::new()
                .pose(located[i].pose)
                .fov(located[i].fov)
                .sub_image(xr::SwapchainSubImage::new().swapchain(&swapchain).image_rect(rect(i as i32)).image_array_index(0))
        });
        let layer = xr::CompositionLayerProjection::new().space(&local).views(&projection);
        stream.end(time, xr::EnvironmentBlendMode::OPAQUE, &[&layer]).map_err(|e| format!("end frame: {e}"))?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn yaw_pitch_round_trips_and_keeps_signs() {
        for &(yaw, pitch) in &[(0.0, 0.0), (0.5, 0.2), (-2.0, -0.7), (3.0, 1.2), (-0.1, 0.0)] {
            let (y, p) = yaw_pitch(from_yaw_pitch(yaw, pitch));
            assert!(close(y, yaw) && close(p, pitch), "{yaw} {pitch} -> {y} {p}");
        }
        // Turning left (+yaw) looks toward -X; up (+pitch) toward +Y.
        let f = rotate(from_yaw_pitch(std::f32::consts::FRAC_PI_2, 0.0), [0.0, 0.0, -1.0]);
        assert!(close(f[0], -1.0) && close(f[2], 0.0));
        let f = rotate(from_yaw_pitch(0.0, 0.3), [0.0, 0.0, -1.0]);
        assert!(f[1] > 0.0);
    }

    #[test]
    fn leaning_moves_near_things_against_the_head_and_turning_is_no_lean() {
        // Left eye of a 64 mm pair, life size, focal 1000 px: a point 1 m away moves 32 px right.
        let v = eye_vectors(1000.0, Some(0.064), 1.0, [0.0, 0.0]);
        assert!(close(v[0], 32.0) && close(v[2], -32.0) && close(v[1], 0.0));
        // Leaning 10 cm right moves near things left in both eyes; rising moves them down.
        let v = eye_vectors(1000.0, None, 1.0, [0.1, 0.05]);
        assert!(close(v[0], -100.0) && close(v[2], -100.0) && close(v[1], 50.0) && close(v[3], 50.0));

        let mut rest = None;
        let at = |q: xr::Quaternionf, p: [f32; 3]| {
            let e = rotate(q, [0.0, 0.075, -0.08]);
            xr::Posef { orientation: q, position: xr::Vector3f { x: p[0] + e[0], y: p[1] + e[1], z: p[2] + e[2] } }
        };
        let straight = from_yaw_pitch(0.0, 0.0);
        assert_eq!(lean_of(&mut rest, at(straight, [0.0, 1.2, 0.0]), 0.0), [0.0, 0.0]);
        // The head turned about the neck: no lean.
        let turned = lean_of(&mut rest, at(from_yaw_pitch(1.2, -0.3), [0.0, 1.2, 0.0]), 0.0);
        assert!(close(turned[0], 0.0) && close(turned[1], 0.0), "{turned:?}");
        // Facing left (yaw +90 degrees), a step toward -Z is a lean to the right.
        let side = lean_of(&mut rest, at(from_yaw_pitch(std::f32::consts::FRAC_PI_2, 0.0), [0.0, 1.2, -0.1]), 0.0);
        assert!(close(side[0], 0.1) && close(side[1], 0.0), "{side:?}");
    }

    #[test]
    fn recentring_moves_the_offset_with_the_room() {
        let mut c = Calibration::NEW;
        c.offset = 0.5;
        c.last[0][1] = 0.5;
        c.recentred(0.2);
        assert!(close(c.offset, 0.3) && close(c.last[0][1], 0.3));
    }

    #[test]
    fn the_auto_full_view_stays_as_sharp_as_the_headset() {
        // Off, on, degrees (no more than the headset's).
        assert_eq!(wide_target(0, 103.0, 1440), None);
        assert_eq!(wide_target(1, 103.0, 1440), Some(103.0));
        assert_eq!(wide_target(80, 103.0, 1440), Some(80.0));
        assert_eq!(wide_target(120, 103.0, 1440), Some(103.0));
        // Auto: 4K at DLSS quality (1440 tall) about 60 degrees, DLAA at 4K about 81, 5120x2880 DLAA
        // about 98, 6400x3600 all the headset's; none before a frame is seen.
        assert_eq!(wide_target(WIDE_AUTO, 103.0, 1440), Some(59.0));
        assert_eq!(wide_target(WIDE_AUTO, 103.0, 2160), Some(81.0));
        assert_eq!(wide_target(WIDE_AUTO, 103.0, 2880), Some(98.0));
        assert_eq!(wide_target(WIDE_AUTO, 103.0, 3600), Some(103.0));
        assert_eq!(wide_target(WIDE_AUTO, 103.0, 0), None);
        // At the middle, those keep about 22 of the game's pixels a degree.
        for h in [1440u32, 2160, 2880] {
            let tall = wide_target(WIDE_AUTO, 150.0, h).expect("auto");
            let focal = h as f32 * 0.5 / (tall.to_radians() * 0.5).tan();
            let per_degree = focal * std::f32::consts::PI / 180.0;
            assert!((per_degree - SHARP_PIXELS_A_DEGREE).abs() < 0.5, "{h}: {per_degree}");
        }
    }

    #[test]
    fn every_call_of_the_widened_cameras_lens_is_widened() {
        // Before any is widened: none by its lens.
        assert!(!same_lens(54.0, 0.0));
        // The lens widened (54 degrees): another caller giving it is the same camera; a zoom or another
        // camera is not.
        assert!(same_lens(54.0, 54.0));
        assert!(same_lens(54.02, 54.0));
        assert!(!same_lens(40.0, 54.0));
        assert!(!same_lens(70.0, 54.0));
    }

    #[test]
    fn the_full_views_choice_reads_its_values() {
        for (value, wide) in [(Some(0.0), 0), (Some(1.0), 1), (Some(2.0), WIDE_AUTO), (None, WIDE_AUTO), (Some(80.0), 80), (Some(5.0), WIDE_AUTO)] {
            ask_wide(value);
            assert_eq!(WIDE.load(Ordering::Relaxed), wide, "{value:?}");
        }
        ask_wide(None);
    }

    #[test]
    fn widening_fills_the_headset_and_keeps_a_zoom() {
        // The usual 55 degrees becomes the headset's 100; a zoom to 30 stays narrower than that.
        assert!(close(widened(55.0, 55.0, 100.0), 100.0));
        let zoom = widened(30.0, 55.0, 100.0);
        assert!(zoom > 30.0 && zoom < 70.0, "{zoom}");
        // Never narrower than asked, never past 150.
        assert!(close(widened(80.0, 80.0, 60.0), 80.0));
        assert!(widened(109.0, 50.0, 140.0) <= 150.0);
        assert!(makes_the_frame(40, 5) && !makes_the_frame(40, 6) && !makes_the_frame(39, 0));
    }

    #[test]
    fn wrap_takes_the_short_way_round() {
        assert!(close(wrap(0.1), 0.1));
        assert!(close(wrap(std::f32::consts::TAU - 0.1), -0.1));
        assert!(close(wrap(-std::f32::consts::TAU + 0.1), 0.1));
        assert!(close(wrap(-3.1 - 3.1), std::f32::consts::TAU - 6.2));
    }

    #[test]
    fn camera_angles_read_the_back_row() {
        // Looking along +Y, level: back is -Y.
        let m = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
        let (heading, pitch) = camera_angles(&m).unwrap();
        assert!(close(heading, std::f32::consts::FRAC_PI_2) && close(pitch, 0.0));
        // Looking down 30 degrees along +X: back is (-cos, 0, sin).
        let (s, c) = 0.5236f32.sin_cos();
        let m = [[0.0; 4], [0.0; 4], [-c, 0.0, s, 0.0], [0.0; 4]];
        let (heading, pitch) = camera_angles(&m).unwrap();
        assert!(close(heading, 0.0) && close(pitch, -0.5236));
    }

    #[test]
    fn calibration_finds_the_pairing_whose_offset_holds_still() {
        let mut c = Calibration::NEW;
        // The head sweeps; the camera follows it one hand-out late, turned the other way, 1 rad apart.
        // Pitch follows the head the same way, 0.1 rad low.
        // The stick turns the player steadily meanwhile: the title's heading follows head and stick.
        let mut given: VecDeque<(f32, f32, f32)> = VecDeque::new();
        for i in 0..200 {
            let t = i as f32 * 0.05;
            let stick = wrap(i as f32 * 0.01);
            given.push_front((wrap(t.sin() + stick), 0.5 * (t * 0.7).sin(), stick));
            given.truncate(8);
            if given.len() < 2 {
                continue;
            }
            let heading = -(given[1].0 - 1.0);
            let pitch = given[1].1 - 0.1;
            let list: Vec<(f32, f32, f32)> = given.iter().copied().collect();
            c.camera(heading, pitch, &list, i);
        }
        assert_eq!(c.sense, -1.0);
        assert_eq!(c.lag, 1);
        assert!(close(c.offset, 1.0), "offset {}", c.offset);
        assert!(close(c.steady, 1.0), "steady {}", c.steady);
        assert!(close(c.stick, given[1].2), "stick {}", c.stick);
        let error = c.take_pitch_error().expect("pitch follows");
        assert!(close(error, 0.1), "pitch error {error}");
        assert!(c.take_pitch_error().is_none(), "taken once");
    }

    #[test]
    fn switches_parse() {
        assert!(!parse_on(None, false));
        assert!(parse_on(Some("1"), false));
        assert!(!parse_on(Some("off"), true));
        assert_eq!(parse_in(Some("2.5"), 0.3..=50.0), Some(2.5));
        assert_eq!(parse_in(Some("nan"), 0.3..=50.0), None);
        assert_eq!(parse_in(Some("500"), 0.3..=50.0), None);
    }
}
