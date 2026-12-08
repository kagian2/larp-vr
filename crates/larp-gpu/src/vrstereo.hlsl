// The headset's passes (`vrstereo.rs`), by PASS:
//
// 0 stereo (at the title's present): the picture and its depth into two eyes side by side, each the
//   picture's size. Each eye sees the world from half the eyes' distance (times the world scale) to its
//   side of the title's camera: a point at distance z moves by shift / z pixels, right in the left eye and
//   left in the right one; at infinity nothing moves. Gather: for an output pixel x, the source pixel s
//   with s + sign * disparity(s) == x is searched along the row; of several (occlusion) the nearest wins;
//   where none lands (a gap beside a near edge), the fixed point from x, which settles on what lies behind.
//
// 1 world (at the title's present): the picture painted into the panorama around the player, an
//   equirectangular texture in the game world's directions (yaw about up, pitch), where the frame's camera
//   looked. What it does not cover keeps what earlier frames painted there.
//
// 2 compose (the headset's frame loop, at its own rate): each eye's pixel looks along its ray (the eye's
//   pose and field of view now); inside the last frame's camera it shows that frame's eye, outside it the
//   panorama, the seam feathered. Turning the head between the title's frames turns the world, not the
//   picture: rotational reprojection at the headset's rate.
//
// Directions: yaw a positive to the left about +Y (up), pitch b positive up; forward is -Z. Ry(a) and Rx(b)
// as in `vr.rs` (`from_yaw_pitch`).

SamplerState linearClamp : register(s0);
SamplerState linearWrap : register(s1);

float3 ry(float3 v, float a)
{
    const float c = cos(a), s = sin(a);
    return float3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}
float3 rx(float3 v, float b)
{
    const float c = cos(b), s = sin(b);
    return float3(v.x, v.y * c - v.z * s, v.y * s + v.z * c);
}
// Of a world direction, its place in the frame whose camera looks at (yaw, pitch): (x, y) on the image
// plane in tangents, and whether it is in front.
float3 in_frame(float3 d, float yaw, float pitch)
{
    const float3 q = rx(ry(d, -yaw), -pitch);
    return float3(q.x / max(-q.z, 1e-6), q.y / max(-q.z, 1e-6), q.z < 0.0 ? 1.0 : 0.0);
}
float2 pano_uv(float3 d)
{
    const float yaw = atan2(-d.x, -d.z);
    const float pitch = asin(clamp(d.y, -1.0, 1.0));
    return float2(0.5 - yaw / 6.28318530718, 0.5 - pitch / 3.14159265359);
}

#if PASS == 0 // ------------------------------------------------------------------ stereo

cbuffer Constants : register(b0)
{
    uint2 osz;     // one eye's size: the picture's
    uint2 rsz;     // the part of the depth texture in use
    float shift;   // half the eye distance times the focal length in pixels: disparity = shift / meters
    float maxpx;   // the most a pixel moves
    float nearp;   // the title's two plane distances, in its order
    float farp;
    uint flags;
};

#define F_DEPTH_INVERTED 1u
#define F_NO_DEPTH 2u
#define STEPS 48

Texture2D<float4> picture : register(t0);
Texture2D<float> depth : register(t1);
RWTexture2D<unorm float4> output : register(u0);

float rz_of(float d) { return (flags & F_DEPTH_INVERTED) != 0u ? d : 1.0 - d; }

// As `mvfg.hlsl`: rz is 1 at the near plane and 0 at the far one.
float meters(float rz)
{
    const float n = min(nearp, farp), f = max(nearp, farp);
    const float far_inf = n / max(rz, 1e-9);
    const float finite = n * f / (n + max(rz, 0.0) * (f - n));
    return rz <= 0.0 ? 1e5 : ((f > 1e6 || f <= n) ? far_inf : finite);
}

float disparity(float x, float y)
{
    if ((flags & F_NO_DEPTH) != 0u) {
        return 0.0;
    }
    const float2 uv = float2((clamp(x, 0.0, osz.x - 1.0) + 0.5) / osz.x, (y + 0.5) / osz.y);
    const int2 p = min(int2(uv * rsz), int2(rsz) - 1);
    const float z = meters(rz_of(depth.Load(int3(p, 0))));
    return min(shift / max(z, 1e-3), maxpx);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= osz.x * 2u || id.y >= osz.y) {
        return;
    }
    const uint eye = id.x >= osz.x ? 1u : 0u;
    const float x = float(id.x - eye * osz.x);
    const float y = float(id.y);
    const float sign = eye == 0u ? 1.0 : -1.0;

    float found = x;
    float nearest = -1.0;
    const float step = maxpx / STEPS;
    const float near_enough = step * 0.5 + 0.5;
    [loop] for (int k = 0; k <= STEPS; k++) {
        const float s = x - sign * step * k;
        const float d = disparity(s, y);
        if (abs(s + sign * d - x) <= near_enough && d > nearest) {
            nearest = d;
            found = s;
        }
    }
    if (nearest < 0.0) {
        float s = x;
        [unroll] for (int i = 0; i < 4; i++) {
            s = x - sign * disparity(s, y);
        }
        found = s;
    }
    const float2 uv = float2((clamp(found, 0.0, osz.x - 1.0) + 0.5) / osz.x, (y + 0.5) / osz.y);
    output[id.xy] = float4(picture.SampleLevel(linearClamp, uv, 0).rgb, 1.0);
}

#elif PASS == 1 // ---------------------------------------------------------------- world

cbuffer Constants : register(b0)
{
    float yaw;     // where the frame's camera looked, in the panorama's directions
    float pitch;
    float tan_h;   // half its field of view, as tangents
    float tan_v;
};

Texture2D<float4> picture : register(t0);
RWTexture2D<unorm float4> pano : register(u1);

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint w, h;
    pano.GetDimensions(w, h);
    if (id.x >= w || id.y >= h) {
        return;
    }
    const float lon = (0.5 - (id.x + 0.5) / w) * 6.28318530718;
    const float lat = (0.5 - (id.y + 0.5) / h) * 3.14159265359;
    const float3 d = float3(-sin(lon) * cos(lat), sin(lat), -cos(lon) * cos(lat));
    const float3 p = in_frame(d, yaw, pitch);
    const float2 t = p.xy / float2(tan_h, tan_v);
    if (p.z == 0.0 || abs(t.x) >= 1.0 || abs(t.y) >= 1.0) {
        return;
    }
    pano[id.xy] = float4(picture.SampleLevel(linearClamp, float2(0.5 + 0.5 * t.x, 0.5 - 0.5 * t.y), 0).rgb, 1.0);
}

#elif PASS == 2 // -------------------------------------------------------------- compose

cbuffer Constants : register(b0)
{
    float4 eye_q;    // the eye's orientation in the room (x, y, z, w)
    float4 tans;     // its field of view: tangents left, right, up, down
    float offset;    // the room's yaw minus the panorama's: d_world = Ry(-offset) d_room
    float yaw;       // the last frame's camera, in the panorama's directions
    float pitch;
    float tan_h;     // its half field of view, as tangents (0: no frame yet)
    float tan_v;
    uint eye;        // which eye: its half of `frames` and of the output
    uint2 osz;       // one eye's part of the output
    float dim;       // the panorama's brightness (what it shows is older)
    float vignette;  // 0-1: the view's edges darkened while the stick turns the player (comfort)
};

Texture2D<float4> frames : register(t0);
Texture2D<float4> pano : register(t1);
RWTexture2D<unorm float4> output : register(u0);

float3 rotate(float4 q, float3 v)
{
    const float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= osz.x || id.y >= osz.y) {
        return;
    }
    const float2 f = (float2(id.xy) + 0.5) / float2(osz);
    const float3 ray = normalize(float3(lerp(tans.x, tans.y, f.x), lerp(tans.z, tans.w, f.y), -1.0));
    const float3 d = ry(rotate(eye_q, ray), -offset);

    float3 color = pano.SampleLevel(linearWrap, pano_uv(d), 0).rgb * dim;
    if (tan_h > 0.0) {
        const float3 p = in_frame(d, yaw, pitch);
        const float2 t = p.xy / float2(tan_h, tan_v);
        const float edge = 1.0 - max(abs(t.x), abs(t.y));
        if (p.z > 0.0 && edge > 0.0) {
            uint fw, fh;
            frames.GetDimensions(fw, fh);
            const float half_w = fw * 0.5;
            const float u = (eye * half_w + clamp(0.5 + 0.5 * t.x, 0.5 / half_w, 1.0 - 0.5 / half_w) * half_w) / fw;
            const float3 now = frames.SampleLevel(linearClamp, float2(u, 0.5 - 0.5 * t.y), 0).rgb;
            color = lerp(color, now, saturate(edge / 0.03));
        }
    }
    if (vignette > 0.0) {
        // Around the eye's own straight ahead, so the tunnel stays centred in each lens.
        const float r = length(ray.xy / -ray.z) / max(max(abs(tans.x), tans.y), max(tans.z, abs(tans.w)));
        color *= 1.0 - vignette * smoothstep(0.25, 0.85, r);
    }
    output[uint2(id.x + eye * osz.x, id.y)] = float4(color, 1.0);
}

#endif
