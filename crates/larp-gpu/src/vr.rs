//! Head-tracked VR through OpenXR (`LARP_VR=1`): the headset's head turns
//! the title's camera, and the presented frame is shown in the headset as a
//! flat screen.
//!
//! - **Head to camera.** A thread of ours runs the OpenXR frame loop and
//!   keeps the head's latest yaw and pitch. The title's look hook
//!   (`larp_hle::mousehook`) takes the change since its last call
//!   ([`take_head_delta`]) and adds it to the title's heading and pitch, as
//!   the mouse camera does: 1:1 radians, no stick, no smoothing.
//! - **Frame to headset.** At each present ([`mirror_begin`] /
//!   [`mirror_end`]) the back buffer is copied into an OpenXR swapchain image
//!   on the graphics queue the session was made with. The frame loop shows
//!   the last image as a quad layer.
//! - **Anchored screen** (default, `LARP_VR_SCREEN=anchored`): the quad is
//!   placed in the room where the head looked when the camera of that frame
//!   was taken, so between the title's frames the compositor keeps the world
//!   still while the head moves (rotational reprojection; the screen's edge
//!   shows when the head outruns the title). `LARP_VR_SCREEN=locked` keeps it
//!   fixed in front of the eyes instead.
//!
//! The screen's vertical size is the title's own vertical field of view
//! (from its upscaler dispatch, when DLSS or FSR is on) so that turning
//! the head moves the world at the right speed; `LARP_VR_FOV` (degrees)
//! overrides it. `LARP_VR_DISTANCE` (meters, default 2) only changes the
//! screen's stereo depth. `LARP_VR_PITCH=0` leaves pitch to the stick.
//!
//! The OpenXR loader (`openxr_loader.dll`, Khronos OpenXR SDK) is not part of
//! this repository: put it beside `larp.exe` or name it with
//! `LARP_VR_LOADER`. The headset runtime (Meta Quest Link / Air Link, Virtual
//! Desktop's VDXR, SteamVR) must be the system's active OpenXR runtime.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::Instant;

use openxr as xr;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

/// The look hook counts the camera as live while it was asked for this
/// recently; otherwise the screen follows the head (menus, the map).
const LIVE_US: u64 = 100_000;
const DEFAULT_FOV_DEGREES: f32 = 55.0;
const DEFAULT_DISTANCE: f32 = 2.0;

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
static LOCKED: LazyLock<bool> =
    LazyLock::new(|| env("LARP_VR_SCREEN").is_some_and(|v| v.eq_ignore_ascii_case("locked")));
static FOV_OVERRIDE: LazyLock<Option<f32>> =
    LazyLock::new(|| parse_in(env("LARP_VR_FOV").as_deref(), 10.0..=150.0));
static DISTANCE: LazyLock<f32> =
    LazyLock::new(|| parse_in(env("LARP_VR_DISTANCE").as_deref(), 0.3..=50.0).unwrap_or(DEFAULT_DISTANCE));

/// Whether VR was asked for (`LARP_VR=1`).
pub fn wanted() -> bool {
    *WANTED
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

/// Yaw (about +Y, left positive) and pitch (up positive) of where `q` looks,
/// in OpenXR's frame: Y up, -Z forward, right handed. Roll is dropped.
fn yaw_pitch(q: xr::Quaternionf) -> (f32, f32) {
    let f = rotate(q, [0.0, 0.0, -1.0]);
    let yaw = (-f[0]).atan2(-f[2]);
    let pitch = f[1].clamp(-1.0, 1.0).asin();
    (yaw, pitch)
}

/// The orientation that looks at `yaw`, `pitch` with no roll: yaw about Y,
/// then pitch about the turned X.
fn from_yaw_pitch(yaw: f32, pitch: f32) -> xr::Quaternionf {
    let (sy, cy) = (yaw * 0.5).sin_cos();
    let (sp, cp) = (pitch * 0.5).sin_cos();
    // (0, sy, 0, cy) * (sp, 0, 0, cp)
    xr::Quaternionf { x: cy * sp, y: sy * cp, z: -sy * sp, w: cy * cp }
}

/// The quad's size at `distance` for a vertical field of view and aspect.
fn quad_size(fov_degrees: f32, aspect: f32, distance: f32) -> xr::Extent2Df {
    let height = 2.0 * distance * (fov_degrees.to_radians() * 0.5).tan();
    xr::Extent2Df { width: height * aspect, height }
}

// --------------------------------------------------------- shared state --

#[derive(Clone, Copy, Default)]
struct Head {
    yaw: f32,
    pitch: f32,
    position: [f32; 3],
}

/// The head as the frame loop last located it (None: not tracked).
static HEAD: Mutex<Option<Head>> = Mutex::new(None);
/// The runtime moved the reference space (recentred): the next hand-out
/// starts over instead of turning the camera by the jump.
static RECENTRED: AtomicBool = AtomicBool::new(false);
/// The head's yaw and pitch last given to the title, and when.
static GIVEN: Mutex<Option<(f32, f32)>> = Mutex::new(None);
static GIVEN_US: AtomicU64 = AtomicU64::new(0);

/// Where the screen of the image last released goes: the head's yaw and
/// pitch when its camera was taken, and its vertical field of view.
#[derive(Clone, Copy)]
struct Shown {
    yaw: f32,
    pitch: f32,
    fov_degrees: f32,
    aspect: f32,
}

static SHOWN: Mutex<Option<Shown>> = Mutex::new(None);

/// The title's vertical field of view (radians, as bits; 0: not seen), from
/// its upscaler dispatch (`crate::dlssfg::dispatched`).
static TITLE_FOV: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The vertical field of view (radians) the title gave its upscaler.
pub(crate) fn title_fov(radians: f32) {
    if radians.is_finite() && radians > 0.0 {
        TITLE_FOV.store(radians.to_bits(), Ordering::Relaxed);
    }
}

/// The change of the head's yaw and pitch (radians; yaw left and pitch up
/// positive) since the last call, for the title's camera; `None` while the
/// headset is not tracking. `fresh`: the camera was not asked for lately
/// (menus), so the head's motion meanwhile is not given.
pub fn take_head_delta(fresh: bool) -> Option<(f32, f32)> {
    let head = (*held(&HEAD))?;
    let mut given = held(&GIVEN);
    let recentred = RECENTRED.swap(false, Ordering::AcqRel);
    let delta = match *given {
        Some((yaw, pitch)) if !fresh && !recentred => (wrap(head.yaw - yaw), head.pitch - pitch),
        _ => (0.0, 0.0),
    };
    *given = Some((head.yaw, head.pitch));
    GIVEN_US.store(now_us(), Ordering::Release);
    Some(if *PITCH { delta } else { (delta.0, 0.0) })
}

// --------------------------------------------------------------- session --

struct Chain {
    swapchain: xr::Swapchain<xr::D3D12>,
    images: Vec<ID3D12Resource>,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    /// An image was released: the layer may name the swapchain.
    released: bool,
}

struct Shared {
    session: xr::Session<xr::D3D12>,
    /// Formats the runtime takes, as DXGI values.
    formats: Vec<u32>,
    chain: Option<Chain>,
    /// Swapchains of an earlier size, kept: a copy into one may still run.
    retired: Vec<xr::Swapchain<xr::D3D12>>,
    running: bool,
}

// SAFETY: OpenXR handles may be used from any thread when calls on one
// handle are externally synchronized, which the mutex does; the D3D12
// resources are free-threaded.
unsafe impl Send for Shared {}

static SHARED: Mutex<Option<Shared>> = Mutex::new(None);
static STARTED: AtomicBool = AtomicBool::new(false);

/// The swapchain format for a back buffer's: the sRGB twin of an 8-bit
/// format (the back buffer holds gamma-encoded values, which a UNORM
/// swapchain would encode again), else the same.
fn xr_format(back: DXGI_FORMAT) -> DXGI_FORMAT {
    match back {
        DXGI_FORMAT_R8G8B8A8_UNORM => DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        DXGI_FORMAT_B8G8R8A8_UNORM => DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        other => other,
    }
}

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
    Err(format!(
        "openxr_loader.dll not found (put it beside larp.exe or set LARP_VR_LOADER); tried {}",
        tried.join("; ")
    ))
}

fn start(device: &ID3D12Device, queue: &ID3D12CommandQueue) {
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let (device, queue) = (device.clone(), queue.clone());
    let spawned = std::thread::Builder::new().name("larp vr".into()).spawn(move || {
        match run(&device, &queue) {
            Ok(()) => tracing::info!("vr: the OpenXR session ended"),
            Err(e) => {
                tracing::warn!("vr: {e}");
                println!("vr             off: {e}");
            }
        }
        *held(&HEAD) = None;
        *held(&SHARED) = None;
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "vr: no thread for the OpenXR frame loop");
    }
}

fn run(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> Result<(), String> {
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
    let theirs = requirements.adapter_luid;
    // SAFETY: LUID is two plain integers on both sides.
    let theirs: u64 = unsafe { std::mem::transmute_copy(&theirs) };
    if ours != theirs {
        tracing::warn!(ours, theirs, "vr: the headset runtime wants another GPU than the one larp renders on");
    }
    // SAFETY: a live device and its graphics queue, which outlive the session
    // (they are the host's, kept for the process).
    let (session, mut waiter, mut stream) = unsafe {
        instance.create_session::<xr::D3D12>(
            system,
            &xr::d3d::SessionCreateInfoD3D12 { device: device.as_raw().cast(), queue: queue.as_raw().cast() },
        )
    }
    .map_err(|e| format!("session: {e}"))?;
    let identity = xr::Posef::IDENTITY;
    let local = session
        .create_reference_space(xr::ReferenceSpaceType::LOCAL, identity)
        .map_err(|e| format!("local space: {e}"))?;
    let view = session
        .create_reference_space(xr::ReferenceSpaceType::VIEW, identity)
        .map_err(|e| format!("view space: {e}"))?;
    let formats = session.enumerate_swapchain_formats().map_err(|e| format!("swapchain formats: {e}"))?;
    *held(&SHARED) = Some(Shared { session: session.clone(), formats, chain: None, retired: Vec::new(), running: false });
    tracing::info!(%runtime, "vr: OpenXR session made");
    println!(
        "vr             on: {runtime}; screen {}, distance {:.1} m, pitch {}",
        if *LOCKED { "locked to the head" } else { "anchored (reprojected)" },
        *DISTANCE,
        if *PITCH { "tracked" } else { "off" }
    );

    let mut events = xr::EventDataBuffer::new();
    let mut running = false;
    loop {
        while let Some(event) = instance.poll_event(&mut events).map_err(|e| format!("events: {e}"))? {
            match event {
                xr::Event::SessionStateChanged(changed) => match changed.state() {
                    xr::SessionState::READY => {
                        session
                            .begin(xr::ViewConfigurationType::PRIMARY_STEREO)
                            .map_err(|e| format!("begin: {e}"))?;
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
        if let Some(shared) = held(&SHARED).as_mut() {
            shared.running = running;
        }
        if !running {
            std::thread::sleep(std::time::Duration::from_millis(50));
            continue;
        }
        let state = waiter.wait().map_err(|e| format!("wait frame: {e}"))?;
        stream.begin().map_err(|e| format!("begin frame: {e}"))?;
        let time = state.predicted_display_time;
        let located = view.locate(&local, time).ok().filter(|l| {
            l.location_flags.contains(xr::SpaceLocationFlags::ORIENTATION_VALID)
        });
        let head = located.map(|l| {
            let (yaw, pitch) = yaw_pitch(l.pose.orientation);
            let p = l.pose.position;
            Head { yaw, pitch, position: [p.x, p.y, p.z] }
        });
        *held(&HEAD) = head;

        let shared = held(&SHARED);
        let chain = shared.as_ref().and_then(|s| s.chain.as_ref()).filter(|c| c.released);
        let shown = *held(&SHOWN);
        let ended = match (state.should_render, chain, shown, head) {
            (true, Some(chain), Some(shown), Some(head)) => {
                let size = quad_size(shown.fov_degrees, shown.aspect, *DISTANCE);
                let rect = xr::Rect2Di {
                    offset: xr::Offset2Di { x: 0, y: 0 },
                    extent: xr::Extent2Di { width: chain.width as i32, height: chain.height as i32 },
                };
                let sub = xr::SwapchainSubImage::new().swapchain(&chain.swapchain).image_rect(rect).image_array_index(0);
                let (space, pose) = if *LOCKED {
                    (&view, xr::Posef {
                        orientation: xr::Quaternionf::IDENTITY,
                        position: xr::Vector3f { x: 0.0, y: 0.0, z: -*DISTANCE },
                    })
                } else {
                    let orientation = from_yaw_pitch(shown.yaw, if *PITCH { shown.pitch } else { 0.0 });
                    let f = rotate(orientation, [0.0, 0.0, -*DISTANCE]);
                    let p = head.position;
                    (&local, xr::Posef {
                        orientation,
                        position: xr::Vector3f { x: p[0] + f[0], y: p[1] + f[1], z: p[2] + f[2] },
                    })
                };
                let quad = xr::CompositionLayerQuad::new()
                    .space(space)
                    .eye_visibility(xr::EyeVisibility::BOTH)
                    .sub_image(sub)
                    .pose(pose)
                    .size(size);
                stream.end(time, xr::EnvironmentBlendMode::OPAQUE, &[&quad])
            }
            _ => stream.end(time, xr::EnvironmentBlendMode::OPAQUE, &[]),
        };
        drop(shared);
        ended.map_err(|e| format!("end frame: {e}"))?;
    }
}

// ---------------------------------------------------------------- mirror --

/// A swapchain image acquired for one present's copy.
pub(crate) struct Mirror {
    pub(crate) image: ID3D12Resource,
    shown: Shown,
}

/// Starts VR at the first present and, while the session runs, acquires a
/// swapchain image of the back buffer's size for the present to copy into
/// (from `COPY_SOURCE`; the image is in `RENDER_TARGET` and must be left so).
/// Release it with [`mirror_end`] once the list that copies is submitted to
/// `queue`.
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
    start(device, queue);
    let mut guard = held(&SHARED);
    let shared = guard.as_mut()?;
    if !shared.running {
        return None;
    }
    let want = xr_format(format);
    let stale = shared.chain.as_ref().is_some_and(|c| (c.width, c.height, c.format) != (width, height, want));
    if stale && let Some(old) = shared.chain.take() {
        shared.retired.push(old.swapchain);
    }
    if shared.chain.is_none() {
        if !shared.formats.contains(&(want.0 as u32)) {
            static ONCE: AtomicBool = AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    format = want.0,
                    taken = ?shared.formats,
                    "vr: the headset runtime takes no swapchain of the back buffer's format (turn HDR off)"
                );
            }
            return None;
        }
        if want != DXGI_FORMAT_R8G8B8A8_UNORM_SRGB && want != DXGI_FORMAT_B8G8R8A8_UNORM_SRGB {
            tracing::warn!(format = want.0, "vr: the back buffer is not 8-bit SDR; colors in the headset may be off (turn HDR off)");
        }
        let info = xr::SwapchainCreateInfo::<xr::D3D12> {
            create_flags: xr::SwapchainCreateFlags::EMPTY,
            usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT | xr::SwapchainUsageFlags::TRANSFER_DST,
            format: want.0 as u32,
            sample_count: 1,
            width,
            height,
            face_count: 1,
            array_size: 1,
            mip_count: 1,
        };
        let swapchain = match shared.session.create_swapchain(&info) {
            Ok(s) => s,
            Err(e) => {
                tracing::warn!(error = %e, width, height, "vr: no swapchain");
                return None;
            }
        };
        let images = swapchain
            .enumerate_images()
            .ok()?
            .into_iter()
            // SAFETY: the runtime's live images; cloning adds a reference.
            .filter_map(|raw| {
                let raw: *mut std::ffi::c_void = raw.cast();
                // SAFETY: as above.
                unsafe { ID3D12Resource::from_raw_borrowed(&raw) }.cloned()
            })
            .collect();
        tracing::info!(width, height, format = want.0, "vr: swapchain made");
        shared.chain = Some(Chain { swapchain, images, width, height, format: want, released: false });
    }
    let chain = shared.chain.as_mut()?;
    let index = chain.swapchain.acquire_image().ok()? as usize;
    if chain.swapchain.wait_image(xr::Duration::from_nanos(100_000_000)).is_err() {
        return None;
    }
    let image = chain.images.get(index)?.clone();
    drop(guard);

    // The head the camera of this frame was turned by; while the camera is
    // not asked for (menus), the head now.
    let live = now_us().saturating_sub(GIVEN_US.load(Ordering::Acquire)) < LIVE_US;
    let (yaw, pitch) = match (live, *held(&GIVEN), *held(&HEAD)) {
        (true, Some(given), _) => given,
        (_, _, Some(head)) => (head.yaw, head.pitch),
        (_, Some(given), None) => given,
        _ => (0.0, 0.0),
    };
    let title = f32::from_bits(TITLE_FOV.load(Ordering::Relaxed));
    let fov_degrees = FOV_OVERRIDE
        .or_else(|| Some(title.to_degrees()).filter(|f| f.is_finite() && (10.0..=150.0).contains(f)))
        .unwrap_or(DEFAULT_FOV_DEGREES);
    let shown = Shown { yaw, pitch, fov_degrees, aspect: width as f32 / height.max(1) as f32 };
    Some(Mirror { image, shown })
}

/// Releases the image of [`mirror_begin`], whose copy was submitted to the
/// session's queue: the headset shows it from the next frame on.
pub(crate) fn mirror_end(mirror: Mirror) {
    let mut guard = held(&SHARED);
    let Some(chain) = guard.as_mut().and_then(|s| s.chain.as_mut()) else {
        return;
    };
    if chain.swapchain.release_image().is_ok() {
        chain.released = true;
        *held(&SHOWN) = Some(mirror.shown);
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
        // Head crossing +-pi: a small turn, not a full one.
        assert!(close(wrap(-3.1 - 3.1), std::f32::consts::TAU - 6.2));
    }

    #[test]
    fn quad_matches_the_field_of_view() {
        let size = quad_size(90.0, 16.0 / 9.0, 2.0);
        assert!(close(size.height, 4.0));
        assert!(close(size.width, 4.0 * 16.0 / 9.0));
    }

    #[test]
    fn eight_bit_back_buffers_get_srgb_swapchains() {
        assert_eq!(xr_format(DXGI_FORMAT_R8G8B8A8_UNORM), DXGI_FORMAT_R8G8B8A8_UNORM_SRGB);
        assert_eq!(xr_format(DXGI_FORMAT_B8G8R8A8_UNORM), DXGI_FORMAT_B8G8R8A8_UNORM_SRGB);
        assert_eq!(xr_format(DXGI_FORMAT_R16G16B16A16_FLOAT), DXGI_FORMAT_R16G16B16A16_FLOAT);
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
