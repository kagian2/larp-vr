// The headset's passes (`vrstereo.rs`), by PASS:
//
// 0 stereo (at the title's present): the picture and its depth into two eyes side by side, each the
//   picture's size. Each eye sees the world from its own place beside the title's camera: half the eyes'
//   distance (times the world scale) to its side, plus the head's lean. A point at distance z moves by
//   vector / z pixels (the eye's vector: right in the left eye, left in the right one, against the lean);
//   at infinity nothing moves. Gather: for an output pixel x, the source pixel s with
//   s + dir * disparity(s) == x is searched along the vector's line; of several (occlusion) the nearest
//   wins; where none lands (a gap beside a near edge), the fixed point from x, which settles on what lies
//   behind.
//
// 1 world (at the title's present): the picture painted into the panorama around the player, an
//   equirectangular texture in the game world's directions (yaw about up, pitch), where the frame's camera
//   looked. What it does not cover keeps what earlier frames painted there.
//
// 2 compose (the headset's frame loop, at its own rate): each eye's pixel looks along its ray (the eye's
//   pose and field of view now); inside the last frame's camera it shows that frame's eye, outside it the
//   panorama, the seam feathered. Turning the head between the title's frames turns the world, not the
//   picture: rotational reprojection at the headset's rate. The game's interface (its own plane, apart
//   from the picture the eyes are made of) goes over it: its middle (the crosshair, markers near it) where
//   the frame looked, so it stays on what it marks; the rest on a panel floating in front of the player
//   at about 1.8 m, which follows the head lazily. On the flat screen, over the screen.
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
// Of a world direction, its place in the frame whose camera looks at (yaw, pitch), turned by roll about
// where it looks (its right side up positive): (x, y) on the image
// plane in tangents, and whether it is in front.
float3 in_frame(float3 d, float yaw, float pitch, float roll)
{
    const float3 q = rx(ry(d, -yaw), -pitch);
    const float c = cos(roll), s = sin(roll);
    const float2 r = float2(q.x * c + q.y * s, q.y * c - q.x * s);
    return float3(r.x / max(-q.z, 1e-6), r.y / max(-q.z, 1e-6), q.z < 0.0 ? 1.0 : 0.0);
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
    float4 vecs;   // per eye (left xy, right xy), pixels a point 1 m away moves: disparity = vec / meters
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

// How far the point seen at s moves along the eye's vector of length m, in pixels.
// The depth is the nearest of the 2x2 texels around s: the title's depth is jittered a part of a pixel
// each frame (its anti-aliasing) and the picture is not, so a single texel flips between an edge's two
// sides from frame to frame and the edge shimmers; the nearest of four holds the edge still.
float disparity(float2 s, float m)
{
    uint tw, th;
    depth.GetDimensions(tw, th);
    const float2 uv = (clamp(s, 0.0, float2(osz) - 1.0) + 0.5) / float2(osz);
    const float2 p = clamp(uv * float2(rsz), 1.0, float2(rsz) - 1.0);
    const float4 g = depth.GatherRed(linearClamp, p / float2(tw, th));
    const float rz = max(max(rz_of(g.x), rz_of(g.y)), max(rz_of(g.z), rz_of(g.w)));
    const float z = meters(rz);
    return min(m / max(z, 1e-3), maxpx);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= osz.x * 2u || id.y >= osz.y) {
        return;
    }
    const uint eye = id.x >= osz.x ? 1u : 0u;
    const float2 x = float2(id.x - eye * osz.x, id.y);
    const float2 vec = eye == 0u ? vecs.xy : vecs.zw;
    const float m = length(vec);

    float2 found = x;
    if ((flags & F_NO_DEPTH) == 0u && m > 1e-4) {
        const float2 dir = vec / m;
        float nearest = -1.0;
        const float step = maxpx / STEPS;
        const float near_enough = step * 0.5 + 0.5;
        // The first point on the line that lands short of x: the surface behind a gap (what a near
        // edge uncovered), whose edge is stretched over the gap.
        bool behind_seen = false;
        float2 behind = x;
        // s on the line back from x: s + dir * d lands on x when d is k steps.
        [loop] for (int k = 0; k <= STEPS; k++) {
            const float2 s = x - dir * (step * k);
            const float d = disparity(s, m);
            if (abs(d - step * k) <= near_enough && d > nearest) {
                nearest = d;
                found = s;
            }
            if (!behind_seen && d < step * k - near_enough) {
                behind_seen = true;
                // A pixel further in, away from the near edge's own (blended) pixels.
                behind = s - dir * 1.5;
            }
        }
        if (nearest >= 0.0) {
            // The search lands within a step; settle on the exact point (a slope such as the ground
            // otherwise moves in steps, row by row: waves). Not across an edge: no farther than a step.
            float2 s = found;
            [unroll] for (int i = 0; i < 3; i++) {
                const float2 t = x - dir * disparity(s, m);
                if (length(t - found) > step + 1.0) {
                    break;
                }
                s = t;
            }
            found = s;
        } else if (behind_seen) {
            // A gap: the surface behind it, stretched (never a copy of the near edge: a halo).
            found = behind;
        } else {
            float2 s = x;
            [unroll] for (int i = 0; i < 4; i++) {
                s = x - dir * disparity(s, m);
            }
            found = s;
        }
    }
    const float2 uv = (clamp(found, 0.0, float2(osz) - 1.0) + 0.5) / float2(osz);
    output[id.xy] = float4(picture.SampleLevel(linearClamp, uv, 0).rgb, 1.0);
}

#elif PASS == 1 // ---------------------------------------------------------------- world

cbuffer Constants : register(b0)
{
    float yaw;     // where the frame's camera looked, in the panorama's directions
    float pitch;
    float tan_h;   // half its field of view, as tangents
    float tan_v;
    float roll;    // its turn about where it looks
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
    const float3 p = in_frame(d, yaw, pitch, roll);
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
    uint screen;     // the frame is a flat screen standing in the room (yaw, pitch in the room's directions)
    uint hud_on;     // the interface is given (t2)
    float4 hud_view; // its panel: yaw, pitch (the room's directions), half its size as tangents
    float hud_shift; // the tangent each eye sees the panel moved by (half the eyes' distance over its distance)
    float roll;      // the last frame's camera's turn about where it looked
};

// The part of the interface (as a part of half the screen) kept where the frame looked.
#define HUD_MIDDLE 0.22

Texture2D<float4> hud : register(t2);

// Premultiplied, over.
float3 over(float3 under, float4 top) { return under * (1.0 - top.a) + top.rgb; }
float2 screen_uv(float2 t) { return float2(0.5 + 0.5 * t.x, 0.5 - 0.5 * t.y); }

Texture2D<float4> frames : register(t0);
Texture2D<float4> pano : register(t1);
RWTexture2D<unorm float4> output : register(u0);

float3 rotate(float4 q, float3 v)
{
    const float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// The room's direction of the output pixel at px (in the eye's pixels).
float3 room_of(float2 px)
{
    const float2 f = px / float2(osz);
    return rotate(eye_q, normalize(float3(lerp(tans.x, tans.y, f.x), lerp(tans.z, tans.w, f.y), -1.0)));
}
// Where the output pixel at px is on the last frame's image plane, over its half field of view.
float2 frame_t(float2 px)
{
    const float3 room = room_of(px);
    const float3 p = in_frame(screen != 0u ? room : ry(room, -offset), yaw, pitch, roll);
    return p.xy / float2(tan_h, tan_v);
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= osz.x || id.y >= osz.y) {
        return;
    }
    const float2 f = (float2(id.xy) + 0.5) / float2(osz);
    const float3 ray = normalize(float3(lerp(tans.x, tans.y, f.x), lerp(tans.z, tans.w, f.y), -1.0));
    const float3 room = rotate(eye_q, ray);
    const float3 d = ry(room, -offset);

    // Around a flat screen, the world faintly (it is not moving with the screen's picture).
    float3 color = pano.SampleLevel(linearWrap, pano_uv(d), 0).rgb * dim * (screen != 0u ? 0.2 : 1.0);
    if (tan_h > 0.0) {
        const float3 p = in_frame(screen != 0u ? room : d, yaw, pitch, roll);
        const float2 t = p.xy / float2(tan_h, tan_v);
        const float edge = 1.0 - max(abs(t.x), abs(t.y));
        if (p.z > 0.0 && edge > 0.0) {
            uint fw, fh;
            frames.GetDimensions(fw, fh);
            const float half_w = fw * 0.5;
            // The output pixel's footprint on the frame (its neighbours' places): where many of the
            // frame's pixels fall in one (the frame finer than the headset, as at its wide edges or at a
            // high resolution), several samples over it, so the picture does not shimmer.
            const float2 px = float2(id.xy) + 0.5;
            const float2 to_texels = float2(half_w, fh) * 0.5;
            const float2 dx = (frame_t(px + float2(1.0, 0.0)) - t) * to_texels;
            const float2 dy = (frame_t(px + float2(0.0, 1.0)) - t) * to_texels;
            const uint n = (uint)clamp(ceil(max(length(dx), length(dy))), 1.0, 4.0);
            float3 now = 0.0;
            [loop] for (uint j = 0; j < n; j++) {
                [loop] for (uint i = 0; i < n; i++) {
                    const float2 o = ((float2(i, j) + 0.5) / n - 0.5);
                    const float2 tt = t + (o.x * dx + o.y * dy) / to_texels;
                    const float u = (eye * half_w + clamp(0.5 + 0.5 * tt.x, 0.5 / half_w, 1.0 - 0.5 / half_w) * half_w) / fw;
                    now += frames.SampleLevel(linearClamp, float2(u, 0.5 - 0.5 * tt.y), 0).rgb;
                }
            }
            now /= n * n;
            color = lerp(color, now, saturate(edge / (screen != 0u ? 0.004 : 0.03)));
        }
    }
    if (hud_on != 0u && tan_h > 0.0) {
        const float3 p = in_frame(screen != 0u ? room : d, yaw, pitch, roll);
        const float2 t = p.xy / float2(tan_h, tan_v);
        const bool inside = p.z > 0.0 && abs(t.x) < 1.0 && abs(t.y) < 1.0;
        if (screen != 0u) {
            if (inside) {
                color = over(color, hud.SampleLevel(linearClamp, screen_uv(t), 0));
            }
        } else {
            if (inside && length(t) < HUD_MIDDLE) {
                color = over(color, hud.SampleLevel(linearClamp, screen_uv(t), 0));
            }
            const float3 q = in_frame(room, hud_view.x, hud_view.y, 0.0);
            float2 s = q.xy;
            s.x -= eye == 0u ? hud_shift : -hud_shift;
            s /= hud_view.zw;
            if (q.z > 0.0 && abs(s.x) < 1.0 && abs(s.y) < 1.0 && length(s) >= HUD_MIDDLE) {
                color = over(color, hud.SampleLevel(linearClamp, screen_uv(s), 0));
            }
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
