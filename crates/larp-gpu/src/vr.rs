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
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use openxr as xr;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use crate::vrstereo::{Eye, Scene, View};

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
static WORLD_SCALE: LazyLock<f32> =
    LazyLock::new(|| parse_in(env("LARP_VR_3D_SCALE").as_deref(), 0.0..=20.0).unwrap_or(1.0));
static FOV_OVERRIDE: LazyLock<Option<f32>> = LazyLock::new(|| parse_in(env("LARP_VR_FOV").as_deref(), 10.0..=150.0));
static RES_SCALE: LazyLock<f32> = LazyLock::new(|| parse_in(env("LARP_VR_RES").as_deref(), 0.3..=2.0).unwrap_or(1.0));
static DIM: LazyLock<f32> = LazyLock::new(|| parse_in(env("LARP_VR_WORLD_DIM").as_deref(), 0.0..=1.0).unwrap_or(0.85));
/// How dark the edges of the view grow while the stick turns the player (`LARP_VR_COMFORT`, 0-1; 0 off).
static COMFORT: LazyLock<f32> = LazyLock::new(|| match env("LARP_VR_COMFORT").as_deref() {
    Some(v) if !parse_on(Some(v), true) => 0.0,
    v => parse_in(v, 0.0..=1.0).unwrap_or(0.7),
});

/// Whether VR was asked for (`LARP_VR=1`).
pub fn wanted() -> bool {
    *WANTED
}

/// Whether the eyes get stereo 3D (`LARP_VR=1`, `LARP_VR_3D` not off).
pub(crate) fn stereo_wanted() -> bool {
    *WANTED && *STEREO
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
static GIVEN_YAWS: Mutex<VecDeque<(f32, f32)>> = Mutex::new(VecDeque::new());

/// The change of the head's yaw and pitch (radians; yaw left and pitch up positive) since the last call,
/// for the title's camera; `None` while the headset is not tracking. `fresh`: the camera was not asked for
/// lately (menus), so the head's motion meanwhile is not given. `hold_pitch` (first person): the camera's
/// pitch is also pulled toward the head's own, once the title's pitch is known to follow it, so that it
/// does not drift from where the head looks.
pub fn take_head_delta(fresh: bool, hold_pitch: bool) -> Option<(f32, f32)> {
    let head = (*held(&HEAD))?;
    let mut given = held(&GIVEN);
    let recentred = RECENTRED.swap(false, Ordering::AcqRel);
    let delta = match *given {
        Some((yaw, pitch)) if !fresh && !recentred => (wrap(head.yaw - yaw), head.pitch - pitch),
        _ => (0.0, 0.0),
    };
    *given = Some((head.yaw, head.pitch));
    drop(given);
    let mut given = held(&GIVEN_YAWS);
    given.push_front((head.yaw, head.pitch));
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
pub(crate) fn title_fov(radians: f32) {
    if radians.is_finite() && radians > 0.0 {
        TITLE_FOV.store(radians.to_bits(), Ordering::Relaxed);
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
        pitch_moves: [0.0; 2],
        pitch_last: [0.0; 2],
        pitch_error: None,
        told: false,
    };

    /// The head's pitch less the camera's at the last camera read, once the title's pitch is known to
    /// follow the head's (taken once).
    fn take_pitch_error(&mut self) -> Option<f32> {
        let follows = self.seen >= 60 && self.pitch_moves[0] < self.pitch_moves[1] * 0.7;
        self.pitch_error.take().filter(|_| follows)
    }

    /// A camera read: its heading and pitch paired with the yaws and pitches given (newest first).
    fn camera(&mut self, heading: f32, pitch: f32, given: &[(f32, f32)], now: u64) {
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
        self.sense = if best.0 == 0 { 1.0 } else { -1.0 };
        self.lag = best.1;
        self.offset = self.last[best.0][best.1];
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
pub(crate) fn frame_camera(matrix: &[[f32; 4]; 4]) {
    let Some((heading, pitch)) = camera_angles(matrix) else { return };
    let given: Vec<(f32, f32)> = held(&GIVEN_YAWS).iter().copied().collect();
    held(&CALIBRATION).camera(heading, pitch, &given, now_us());
}

/// Where the frame now presented looked, in the panorama's directions, and the room's yaw over the
/// panorama's.
fn frame_view(aspect: f32) -> (View, f32) {
    let title = f32::from_bits(TITLE_FOV.load(Ordering::Relaxed)).to_degrees();
    let fov = FOV_OVERRIDE
        .or(Some(title).filter(|f| f.is_finite() && (10.0..=150.0).contains(f)))
        .unwrap_or(DEFAULT_FOV_DEGREES);
    let tan_v = (fov.to_radians() * 0.5).tan();
    let tan_h = tan_v * aspect;
    let calibration = held(&CALIBRATION);
    if now_us().saturating_sub(calibration.at_us) < CAMERA_US {
        let view = View { yaw: calibration.sense * calibration.heading, pitch: calibration.pitch, tan_h, tan_v };
        return (view, calibration.offset);
    }
    drop(calibration);
    // No camera: where the head was turned for the frame (the panorama is the room's own).
    let (yaw, pitch) = (*held(&GIVEN)).or_else(|| held(&HEAD).map(|h| (h.yaw, h.pitch))).unwrap_or_default();
    (View { yaw, pitch: if *PITCH { pitch } else { 0.0 }, tan_h, tan_v }, 0.0)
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
    /// [`record`] wrote the frame.
    recorded: bool,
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
    let (view, offset) = frame_view(width as f32 / height.max(1) as f32);
    Some(Mirror { scene, frame, view, offset, recorded: false })
}

/// Records the present's passes on `list` from `back` (in `COPY_SOURCE`, left so).
///
/// # Safety
/// `list` is open and is submitted to the queue of [`mirror_begin`] before [`mirror_end`].
pub(crate) unsafe fn record(device: &ID3D12Device, list: &ID3D12GraphicsCommandList, back: &ID3D12Resource, mirror: &mut Mirror) {
    let height = mirror.scene.eye[1] as f32;
    // Half the eyes' distance times the focal length in pixels: a point at z meters moves shift / z.
    let shift = if stereo_wanted() {
        let ipd = f32::from_bits(IPD.load(Ordering::Relaxed));
        0.5 * ipd * *WORLD_SCALE * (height * 0.5 / mirror.view.tan_v.max(1e-3))
    } else {
        0.0
    };
    // SAFETY: the caller's open list; the frame not read until the list has run (`mirror_begin`'s wait).
    let done = unsafe { crate::vrstereo::record_present(device, list, back, &mirror.scene, mirror.frame, shift, mirror.view) };
    mirror.recorded = done.is_some();
    static ONCE: AtomicBool = AtomicBool::new(false);
    if done == Some(true) && !ONCE.swap(true, Ordering::Relaxed) {
        tracing::info!(shift, "vr: stereo 3D from the title's depth");
        println!("vr             stereo 3D from the game's depth");
    }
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
        Some(Published { scene: mirror.scene, frame: mirror.frame, view: mirror.view, offset: mirror.offset, written: value });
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
        if *STEREO { format!("stereo 3D x{}", *WORLD_SCALE) } else { "no stereo".into() },
        if *PITCH { "tracked" } else { "off" }
    );

    let mut events = xr::EventDataBuffer::new();
    let mut running = false;
    // The last offset, when (us), and the vignette's strength.
    let mut comfort = (0.0f32, now_us(), 0.0f32);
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
                xr::Event::ReferenceSpaceChangePending(_) => RECENTRED.store(true, Ordering::Release),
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
        *held(&HEAD) = view_space
            .locate(&local, time)
            .ok()
            .filter(|l| l.location_flags.contains(xr::SpaceLocationFlags::ORIENTATION_VALID))
            .map(|l| {
                let (yaw, pitch) = yaw_pitch(l.pose.orientation);
                Head { yaw, pitch }
            });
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
        let target = *COMFORT * ((rate - 0.25) / 1.0).clamp(0.0, 1.0);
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
        let mut given: VecDeque<(f32, f32)> = VecDeque::new();
        for i in 0..200 {
            let t = i as f32 * 0.05;
            given.push_front((t.sin(), 0.5 * (t * 0.7).sin()));
            given.truncate(8);
            if given.len() < 2 {
                continue;
            }
            let heading = -(given[1].0 - 1.0);
            let pitch = given[1].1 - 0.1;
            let list: Vec<(f32, f32)> = given.iter().copied().collect();
            c.camera(heading, pitch, &list, i);
        }
        assert_eq!(c.sense, -1.0);
        assert_eq!(c.lag, 1);
        assert!(close(c.offset, 1.0), "offset {}", c.offset);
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
