//! The headset's GPU passes (`vrstereo.hlsl`) and the textures they share (`crate::vr` drives them).
//!
//! At the title's upscaler dispatch ([`dispatched`], from `crate::dlssfg::dispatched`) its depth is copied
//! into a texture of ours with that frame's planes and render size, and its camera is read
//! (`crate::vr::frame_camera`). Without an upscaler (DLSS or FSR) there is neither: both eyes get the same
//! picture, placed where the head looked.
//!
//! At the title's present ([`record_present`], on the host's graphics queue): the back buffer is copied
//! into a picture of ours, the stereo pass writes both eyes into one of two [`Scene::frames`] (ping-pong,
//! so the headset's loop reads one while the next is written) and the world pass paints the picture into
//! [`Scene::pano`], the panorama around the player.
//!
//! In the headset's frame loop ([`record_compose`], on the session's own queue): each eye is composed from
//! the last frame and the panorama, for the eye's pose now.
//!
//! The scene's textures are made for simultaneous access, so the two queues need no barriers for them;
//! the order between the queues is kept by fences (`crate::vr`).

use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::dlssfg::Dispatched;
use crate::host::{HostList, transition};

const SOURCE: &str = include_str!("vrstereo.hlsl");
const CONSTANTS: u32 = 28;
/// Descriptors in a table: t0, t1, u0, u1.
const TABLE: u32 = 5;
/// Tables per user of the heap (the present's passes, the headset's loop), each a ring.
const RING: u32 = 32;

const STEREO: usize = 0;
const WORLD: usize = 1;
const COMPOSE: usize = 2;
const PASSES: usize = 3;

const F_DEPTH_INVERTED: u32 = 1;
const F_NO_DEPTH: u32 = 2;

/// The state the depth copy and the picture rest in.
const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// The panorama's size: about 11 pixels a degree.
pub(crate) const PANO: [u32; 2] = [8192, 4096];

fn held<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// A format a shader reads a texture of `format` through (as `crate::mvfg`).
fn read_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_UNORM,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        other => other,
    }
}

pub(crate) fn make(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a resource.
    match unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) } {
        Ok(()) => made,
        Err(e) => {
            tracing::warn!(error = %e, "vr: a texture could not be made");
            None
        }
    }
}

pub(crate) fn texture_desc(size: [u32; 2], format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0].max(1)),
        Height: size[1].max(1),
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    }
}

/// Root constants of any pass: 28 dwords, each pass reading its own layout.
#[derive(Clone, Copy, Default)]
struct Words([u32; CONSTANTS as usize]);

impl Words {
    fn put(&mut self, at: usize, values: &[f32]) {
        for (i, v) in values.iter().enumerate() {
            self.0[at + i] = v.to_bits();
        }
    }
}

// ------------------------------------------------------------------ depth --

/// Depth copies in flight: a frame's dispatch may be recorded before the frame before it is presented.
const DEPTHS: usize = 4;

/// Our copies of the dispatched frames' depth, used in turn.
struct Depth {
    textures: Vec<ID3D12Resource>,
    /// The title's texture's width, height and format, the copies' too.
    made_for: (u64, u32, DXGI_FORMAT),
    next: usize,
}

/// What a frame's dispatch leaves for its present: its camera (`crate::vr::FrameCamera`), the depth
/// copy it wrote, the part of it in use, its planes and whether it is inverted.
#[derive(Clone, Copy)]
pub(crate) struct FrameInputs {
    pub(crate) camera: Option<crate::vr::FrameCamera>,
    depth: Option<usize>,
    render: [u32; 2],
    planes: [f32; 2],
    inverted: bool,
    /// Its vertical field of view, radians.
    pub(crate) fov: f32,
}

/// Inputs by the title list their dispatch was recorded into, until it is submitted; then the last
/// submitted, until a present takes it (as `crate::dlssfg` pairs its own).
static PENDING: Mutex<Vec<(usize, FrameInputs)>> = Mutex::new(Vec::new());
static SUBMITTED: Mutex<Option<FrameInputs>> = Mutex::new(None);

/// The title submits `lists`, in this order: a dispatch among them is the next present's frame.
pub(crate) fn submitted(lists: &[crate::object::This]) {
    if !crate::vr::wanted() {
        return;
    }
    let mut pending = held(&PENDING);
    if pending.is_empty() {
        return;
    }
    for &list in lists {
        if let Some(i) = pending.iter().position(|(key, _)| *key == list as usize) {
            *held(&SUBMITTED) = Some(pending.remove(i).1);
        }
    }
}

/// The inputs of the frame this present shows, if its dispatch was seen.
/// Kept, not taken: a frame presented again (no new one submitted between) keeps its camera and depth,
/// else it shows flat and the picture flickers between 3D and flat.
pub(crate) fn take_submitted() -> Option<FrameInputs> {
    *held(&SUBMITTED)
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Depth {}

static DEPTH: Mutex<Option<Depth>> = Mutex::new(None);

/// At the title's upscaler dispatch on `list` (a title thread): its camera for the headset, and its depth
/// copied for the next present's stereo.
pub(crate) fn dispatched(list: &HostList, title_list: crate::object::This, d: &Dispatched) {
    if !crate::vr::wanted() {
        return;
    }
    let camera = crate::dlssfg::camera_here().and_then(|camera| crate::vr::frame_camera(&camera.matrix));
    let mut inputs =
        FrameInputs { camera, depth: None, render: d.render, planes: d.planes, inverted: d.depth_inverted, fov: d.fov };
    let pend = |inputs: FrameInputs| {
        let mut pending = held(&PENDING);
        pending.retain(|(key, _)| *key != title_list as usize);
        if pending.len() >= 8 {
            pending.remove(0);
        }
        pending.push((title_list as usize, inputs));
    };
    let copied = copy_depth(list, d);
    inputs.depth = copied;
    pend(inputs);
}

/// The dispatch's depth into the next of our copies, on `list`; which one.
fn copy_depth(list: &HostList, d: &Dispatched) -> Option<usize> {
    if !crate::vr::stereo_wanted() && !crate::vr::lean_wanted() {
        return None;
    }
    let depth = crate::resource::host_resource(d.depth)?;
    let host = crate::host::host()?;
    // SAFETY: a live resource.
    let desc = unsafe { depth.GetDesc() };
    let key = (desc.Width, desc.Height, desc.Format);
    let mut slot = held(&DEPTH);
    if slot.as_ref().is_none_or(|s| s.made_for != key) {
        let mut like = desc;
        like.Alignment = 0;
        like.Flags &= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        let textures: Option<Vec<ID3D12Resource>> = (0..DEPTHS).map(|_| make(&host.device, &like, REST)).collect();
        let Some(textures) = textures else {
            *slot = None;
            return None;
        };
        if let Some(old) = slot.take() {
            crate::host::retire(old.textures);
        }
        tracing::info!(width = key.0, height = key.1, format = key.2.0, "vr: stereo from the title's depth");
        *slot = Some(Depth { textures, made_for: key, next: 0 });
    }
    let ours = slot.as_mut()?;
    let index = ours.next;
    ours.next = (ours.next + 1) % DEPTHS;
    let texture = &ours.textures[index];
    const COPY_SOURCE: u32 = 0x800;
    crate::list::uses(list, d.depth, COPY_SOURCE);
    // SAFETY: an open host list; the title's depth in a layout a copy reads (as `crate::dlssfg`); ours at rest.
    unsafe {
        list.list.ResourceBarrier(&[transition(texture, REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
        list.list.CopyResource(texture, depth);
        list.list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, REST)]);
    }
    Some(index)
}

// ----------------------------------------------------------------- passes --

struct Passes {
    root: ID3D12RootSignature,
    pipelines: Vec<ID3D12PipelineState>,
    heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    /// The next table of each ring: the present's, the headset loop's.
    next: [std::sync::atomic::AtomicU32; 2],
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Passes {}
// SAFETY: as above.
unsafe impl Sync for Passes {}

fn passes(device: &ID3D12Device) -> Option<&'static Passes> {
    static MADE: OnceLock<Option<Passes>> = OnceLock::new();
    MADE.get_or_init(|| match Passes::new(device) {
        Ok(p) => Some(p),
        Err(e) => {
            tracing::warn!("vr: no headset passes: {e}");
            println!("vr             no headset passes: {e}");
            None
        }
    })
    .as_ref()
}

impl Passes {
    fn new(device: &ID3D12Device) -> Result<Passes, String> {
        let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: count,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 3)];
        let params = [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let sampler = |register, mode| D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: mode,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: register,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        let samplers = [sampler(0, D3D12_TEXTURE_ADDRESS_MODE_CLAMP), sampler(1, D3D12_TEXTURE_ADDRESS_MODE_WRAP)];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: samplers.len() as u32,
            pStaticSamplers: samplers.as_ptr(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: the description points at live parameters, ranges and samplers; the blob is read before it
        // is dropped; plain creation and queries.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("root signature ({e})"))?;
            let blob = blob.ok_or("root signature (no blob)")?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature =
                device.CreateRootSignature(0, bytes).map_err(|e| format!("root signature ({e})"))?;
            let mut pipelines = Vec::with_capacity(PASSES);
            for pass in 0..PASSES {
                let code = crate::host::compile(&source(pass), windows::core::s!("main"), windows::core::s!("cs_5_1"))
                    .map_err(|e| format!("pass {pass} ({e})"))?;
                let pso: ID3D12PipelineState = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                        ..Default::default()
                    })
                    .map_err(|e| format!("pass {pass}'s pipeline ({e})"))?;
                pipelines.push(pso);
            }
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: TABLE * RING * 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("heap ({e})"))?;
            Ok(Passes {
                cpu: heap.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: heap.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                heap,
                root,
                pipelines,
                next: [std::sync::atomic::AtomicU32::new(0), std::sync::atomic::AtomicU32::new(0)],
            })
        }
    }

    /// A table of `ring` (0: the present's, 1: the headset loop's) with t0 to t2, u0, u1 as given (a
    /// `None` texture is a null view of that format).
    fn table(
        &self,
        device: &ID3D12Device,
        ring: usize,
        srvs: [(Option<&ID3D12Resource>, DXGI_FORMAT); 3],
        uavs: [(Option<&ID3D12Resource>, DXGI_FORMAT); 2],
    ) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        let index = self.next[ring].fetch_add(1, std::sync::atomic::Ordering::Relaxed) % RING + ring as u32 * RING;
        let slot = index * TABLE;
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + ((slot + at) * self.step) as usize };
        for (at, (resource, format)) in srvs.into_iter().enumerate() {
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: read_format(format),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
                },
            };
            // SAFETY: a live resource or a null view, into a slot of our heap.
            unsafe { device.CreateShaderResourceView(resource, Some(&desc), cpu(at as u32)) };
        }
        for (at, (resource, format)) in uavs.into_iter().enumerate() {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
            };
            // SAFETY: as above.
            unsafe { device.CreateUnorderedAccessView(resource, None::<&ID3D12Resource>, Some(&desc), cpu(3 + at as u32)) };
        }
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.gpu + u64::from(slot * self.step) }
    }

    /// # Safety
    /// `list` is open.
    unsafe fn run(
        &self,
        list: &ID3D12GraphicsCommandList,
        pass: usize,
        words: &Words,
        table: D3D12_GPU_DESCRIPTOR_HANDLE,
        groups: [u32; 2],
    ) {
        // SAFETY: the caller's open list; our heap, root signature and pipelines.
        unsafe {
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pipelines[pass]);
            list.SetComputeRoot32BitConstants(0, CONSTANTS, words.0.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, table);
            list.Dispatch(groups[0].max(1), groups[1].max(1), 1);
        }
    }
}

fn source(pass: usize) -> String {
    format!("#define PASS {pass}\n{SOURCE}")
}

// ------------------------------------------------------------------ scene --

/// What the present writes and the headset's loop reads: the last frames' eyes (two, ping-pong) and the
/// panorama.
pub(crate) struct Scene {
    /// One eye's size: the picture's.
    pub(crate) eye: [u32; 2],
    frames: [ID3D12Resource; 2],
    pano: ID3D12Resource,
    /// The game's interface (its own display plane: HUD, menus, map) of each frame, drawn as the window
    /// shows it, for the headset to lay apart from the world; the back buffer's size and format.
    huds: [ID3D12Resource; 2],
    /// The present's copy of the back buffer, and its format.
    picture: ID3D12Resource,
    format: DXGI_FORMAT,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Scene {}
// SAFETY: as above.
unsafe impl Sync for Scene {}

impl Scene {
    fn new(device: &ID3D12Device, eye: [u32; 2], format: DXGI_FORMAT) -> Option<Scene> {
        let shared = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
        let rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
        let frame = || make(device, &texture_desc([eye[0] * 2, eye[1]], rgba, shared), D3D12_RESOURCE_STATE_COMMON);
        let target = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
        let hud = || make(device, &texture_desc(eye, format, target), D3D12_RESOURCE_STATE_COMMON);
        Some(Scene {
            eye,
            frames: [frame()?, frame()?],
            pano: make(device, &texture_desc(PANO, rgba, shared), D3D12_RESOURCE_STATE_COMMON)?,
            huds: [hud()?, hud()?],
            picture: make(device, &texture_desc(eye, format, D3D12_RESOURCE_FLAG_NONE), REST)?,
            format,
        })
    }

    fn fits(&self, eye: [u32; 2], format: DXGI_FORMAT) -> bool {
        self.eye == eye && self.format == format
    }
}

/// The scene the present writes, made again at another size or format (the old one is retired; the
/// headset's loop holds its own `Arc` until its lists have run).
pub(crate) fn scene_for(device: &ID3D12Device, slot: &mut Option<Arc<Scene>>, eye: [u32; 2], format: DXGI_FORMAT) -> Option<Arc<Scene>> {
    if slot.as_ref().is_none_or(|s| !s.fits(eye, format)) {
        let made = Arc::new(Scene::new(device, eye, format)?);
        if let Some(old) = slot.replace(made) {
            crate::host::retire(old);
        }
        tracing::info!(width = eye[0], height = eye[1], "vr: headset scene made");
    }
    slot.clone()
}

/// Where a frame's camera looked, in the panorama's directions, and its half field of view as tangents.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct View {
    pub(crate) yaw: f32,
    pub(crate) pitch: f32,
    pub(crate) tan_h: f32,
    pub(crate) tan_v: f32,
    /// Its turn about where it looks (radians; its right side up positive).
    pub(crate) roll: f32,
}

/// Records the present's passes on `list`: `back` (the scene's eye size and format, in `COPY_SOURCE`, left
/// so) into `scene`'s frame `into`, both eyes (stereo by `shift`: half the eyes' distance in meters times the
/// focal length in pixels; 0 for both alike), and painted into the panorama where `view` looked. Whether
/// the eyes differ (the title's depth was there); `None` if the passes cannot run.
///
/// # Safety
/// `list` is open; `back` is live and in `COPY_SOURCE`; nothing reads the frame `into` until the list has
/// run.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_present(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    scene: &Scene,
    into: usize,
    vectors: [f32; 4],
    view: View,
    paint_world: bool,
    inputs: Option<FrameInputs>,
) -> Option<bool> {
    let passes = passes(device)?;
    let [width, height] = scene.eye;
    let slot = held(&DEPTH);
    // The frame's own depth copy; without its dispatch seen, none (a picture of another frame's depth
    // tears at every edge).
    let depth = slot
        .as_ref()
        .zip(inputs)
        .and_then(|(s, i)| Some((s.textures.get(i.depth?)?, i.render, i.planes, i.inverted, s.made_for.2)));
    let most = vectors[0].hypot(vectors[1]).max(vectors[2].hypot(vectors[3]));
    let stereo = depth.is_some() && most > 0.0;

    let mut words = Words::default();
    let rsz = depth.map_or([1, 1], |d| [d.1[0].max(1), d.1[1].max(1)]);
    words.0[..4].copy_from_slice(&[width, height, rsz[0], rsz[1]]);
    words.put(4, &vectors);
    words.put(8, &[
        (most / 0.5).clamp(1.0, width as f32 / 16.0),
        depth.map_or(0.1, |d| d.2[0]),
        depth.map_or(1000.0, |d| d.2[1]),
    ]);
    words.0[11] = if stereo { 0 } else { F_NO_DEPTH } | if depth.is_some_and(|d| d.3) { F_DEPTH_INVERTED } else { 0 };
    let rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
    let depth_view = depth.map_or((None, DXGI_FORMAT_R32_FLOAT), |d| (Some(d.0), d.4));
    let stereo_table =
        passes.table(
        device,
        0,
        [(Some(&scene.picture), scene.format), depth_view, (None, rgba)],
        [(Some(&scene.frames[into]), rgba), (None, rgba)],
    );
    let mut world = Words::default();
    world.put(0, &[view.yaw, view.pitch, view.tan_h, view.tan_v, view.roll]);
    let world_table = passes.table(
        device,
        0,
        [(Some(&scene.picture), scene.format), (None, DXGI_FORMAT_R32_FLOAT), (None, rgba)],
        [(None, rgba), (Some(&scene.pano), rgba)],
    );
    // SAFETY: the caller's open list and states; the picture at rest between lists; the scene's shared
    // textures promoted at their first use in the list.
    unsafe {
        list.ResourceBarrier(&[transition(&scene.picture, REST, D3D12_RESOURCE_STATE_COPY_DEST)]);
        list.CopyResource(&scene.picture, back);
        list.ResourceBarrier(&[transition(&scene.picture, D3D12_RESOURCE_STATE_COPY_DEST, REST)]);
        passes.run(list, STEREO, &words, stereo_table, [(width * 2).div_ceil(8), height.div_ceil(8)]);
        if paint_world && view.tan_h > 0.0 {
            passes.run(list, WORLD, &world, world_table, [PANO[0].div_ceil(8), PANO[1].div_ceil(8)]);
        }
    }
    Some(stereo)
}

/// Where the interface's panel floats, in the room's directions: its middle's yaw and pitch, half its
/// size as tangents, and how far apart the eyes see it (the tangent of half the eyes' distance over its
/// distance).
#[derive(Clone, Copy, Debug)]
pub(crate) struct HudPanel {
    pub(crate) yaw: f32,
    pub(crate) pitch: f32,
    pub(crate) tan_h: f32,
    pub(crate) tan_v: f32,
    pub(crate) shift: f32,
}

/// Draws the game's interface planes (`planes`: texture and the format to view it as) into `scene`'s
/// interface of frame `into`, as the window shows them over a cleared picture of `size` and `format`.
///
/// # Safety
/// `list` is open on the host's graphics queue; the planes are readable by a pixel shader; nothing reads
/// that interface until the list has run.
pub(crate) unsafe fn record_hud(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    scene: &Scene,
    into: usize,
    planes: &[(&ID3D12Resource, DXGI_FORMAT)],
    size: [u32; 2],
    format: DXGI_FORMAT,
) {
    let hud = &scene.huds[into];
    // SAFETY: the caller's open list; ours, shared, at rest in common between lists.
    unsafe {
        list.ResourceBarrier(&[transition(hud, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        let view = D3D12_RENDER_TARGET_VIEW_DESC {
            Format: read_format(format),
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let target = host.rtv(0, Some(hud), Some(&view));
        list.ClearRenderTargetView(target, &[0.0; 4], None);
    }
    for (plane, viewed) in planes {
        crate::planes::record(host, list, hud, size, format, plane, *viewed, true);
    }
    // SAFETY: as above.
    unsafe { list.ResourceBarrier(&[transition(hud, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COMMON)]) };
}

/// One eye for [`record_compose`]: its orientation in the room (x, y, z, w) and its field of view's
/// tangents (left, right, up, down; OpenXR's angles, the tangent of each).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Eye {
    pub(crate) orientation: [f32; 4],
    pub(crate) tans: [f32; 4],
}

/// Records the headset loop's compose on `list`: both eyes side by side into `output` (2 `size[0]` x
/// `size[1]`, `R8G8B8A8_UNORM`, in `UNORDERED_ACCESS`, left so) from `scene`: its frame (`frame`: which,
/// and where it looked; `None`: the panorama alone) and its panorama. `offset`: the room's yaw minus the
/// panorama's. `dim`: the panorama's brightness.
///
/// # Safety
/// `list` is open; `output` is live.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn record_compose(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    scene: &Scene,
    frame: Option<(usize, View)>,
    eyes: [Eye; 2],
    offset: f32,
    output: &ID3D12Resource,
    size: [u32; 2],
    dim: f32,
    vignette: f32,
    screen: bool,
    hud: Option<HudPanel>,
) -> Option<()> {
    let passes = passes(device)?;
    let rgba = DXGI_FORMAT_R8G8B8A8_UNORM;
    let frames = &scene.frames[frame.map_or(0, |f| f.0)];
    let view = frame.map(|f| f.1).unwrap_or_default();
    for (index, eye) in eyes.iter().enumerate() {
        let table =
            passes.table(
                device,
                1,
                [(Some(frames), rgba), (Some(&scene.pano), rgba), (hud.map(|_| &scene.huds[frame.map_or(0, |f| f.0)]), scene.format)],
                [(Some(output), rgba), (None, rgba)],
            );
        let mut words = Words::default();
        words.put(0, &eye.orientation);
        words.put(4, &eye.tans);
        words.put(8, &[offset, view.yaw, view.pitch, if frame.is_some() { view.tan_h } else { 0.0 }, view.tan_v]);
        words.0[13] = index as u32;
        words.0[14] = size[0];
        words.0[15] = size[1];
        words.put(16, &[dim, vignette]);
        words.0[18] = u32::from(screen);
        if let Some(h) = hud {
            words.0[19] = 1;
            words.put(20, &[h.yaw, h.pitch, h.tan_h, h.tan_v, h.shift]);
        }
        words.put(25, &[view.roll]);
        // SAFETY: the caller's open list; the scene shared; the output in unordered access.
        unsafe { passes.run(list, COMPOSE, &words, table, [size[0].div_ceil(8), size[1].div_ceil(8)]) };
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pass_compiles() {
        for pass in 0..PASSES {
            crate::host::compile(&source(pass), windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .unwrap_or_else(|e| panic!("pass {pass}: {e}"));
        }
    }

    #[test]
    fn depth_formats_read_as_their_data() {
        assert_eq!(read_format(DXGI_FORMAT_R32_TYPELESS), DXGI_FORMAT_R32_FLOAT);
        assert_eq!(read_format(DXGI_FORMAT_D24_UNORM_S8_UINT), DXGI_FORMAT_R24_UNORM_X8_TYPELESS);
        assert_eq!(read_format(DXGI_FORMAT_R8G8B8A8_UNORM), DXGI_FORMAT_R8G8B8A8_UNORM);
    }
}
