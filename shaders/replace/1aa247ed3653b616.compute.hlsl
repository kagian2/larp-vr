// 1aa247ed3653b616, compute: water_shading:CS_TransmissionVolumetrics_GenerateTiles, the lists of water tiles
// that the local lights and the volume slices read. Each group of 8 x 8 threads is one console wave of 64, one
// thread per 8 x 8 block of pixels of the half-size image (tile = group * 8 + thread, lane = y * 8 + x).
//
// The text: written by hand from the console listing (addresses below), with the layer's translation read beside
// it for the views' types and for how each one is addressed.
//
// What it does.
// - Entry (0x0-0xb0): a tile is live within B+0xc0 [0x90] << 3 in x and [0x94] << 2 in y, and when its bit is set
//   in the input mask (a 32-bit word covers 8 x 4 tiles; the bit is (y & 3) * 8 + (x & 7)). A dead tile stores
//   nothing (0x7a4).
// - The cell (0xb4-0x28c): the tile's pixel (x * 8, y * 8) is scaled by B+0xc0 [0x18], [0x1c] and by B+0x0
//   [0x44], [0x48] (the console's multiply, a zero operand gives zero), cut by the cell size A+0x1e0 [0x518]
//   (the console's division sequence) into the cell (x_cell, y_cell). The cell's depth is A+0x5a0's green at the
//   cell, the median of it, B+0x0 [0x34] and the half-float at element 1024 of A+0xc0. The last slice to visit is
//   min(slices - 1, slices * saturate(B+0x40's red at the tile / that median)), slices being A+0x1e0 [0x514].
// - The slice loop (0x288-0x694): slice i of the cell is element ((x_cell * s16 + y_cell) * s17 + i) * 13 of
//   A+0x2c0, s16 = A+0x1e0 [0x510], s17 = [0x514]. The slice is lit when its first word is not zero and, going
//   through bits 0 to 11 of that word, a bit that is clear or a word at element + bit + 1 that is zero is met
//   before the end; or, with all of those present, when bit 12 is set and the word at element + 13 is not zero.
//   The loop ends at the first lit slice or after the last one.
// - The lists (0x698-0x77c): a tile whose loop ended on a lit slice goes to the local list, the others to the main
//   list. Both lists live in the buffer at B+0x80 and their counters in the one at B+0x60: the main list counts up
//   from element 0 with its counter at byte 0 (0x6dc); the local list counts down from the end with its counter at
//   byte 32 (0x740), entry = B+0xc0 [0xbc] - 1 - n (0x74c-0x774).
// - The entry (0x780-0x794): x * 8 in the low 16 bits, y * 8 in the high 16, in all four components. Then the
//   tile's bit is or-ed into the output mask at B+0xa0 (0x79c), so the output mask equals the input mask.
//
// Why this file exists. The console reserves the slots once per wave of 64, after the loop, with one atomic by
// the first lane and the others' ranks from the lane masks. The translation does it inside the loop's exit,
// once per host wave and per exit iteration, with an elected lane, a ballot and a lane read of the base. On an
// RTX 4080 under vkd3d-proton (32-lane waves, 2026-12-06) the water lit by local lights then came out dark,
// except the tiles at bits 0 and 16 of each mask word: the lanes that always make their own reservation. With
// this file the same view, all 853 of its tiles in the local list, is lit right. Here every tile takes its slot
// with one atomic add on its own, and no wave operation is used. The order of the entries inside a list is not
// the console's, which no reader depends on; the set of entries and the final counters are the same.
//
// Bindings: the user data's 8 dwords (the two table words are dwords 4 and 5), the table lists (t252) and the
// views' shifts (t253), as the translation.

#include "view_heap_layout.hlsli"

#define P precise

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

static const uint MAX_BYTE = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;

// ---- views ----
uint entry(uint table, uint b) { return table_lists.Load(((table + b) >> 5u) << 2u); }   // below 2^29: no bound
uint tbl_a(uint b) { return entry(ud[1].x, b); }   // table A (user-data dword 4, s[4:5])
uint tbl_b(uint b) { return entry(ud[1].y, b); }   // table B (user-data dword 5, s[52:53])

// A constant view (README "Descriptors"): its dwords as raw bytes.
struct Cbv { uint slot; uint base; };
Cbv cbv(uint e)
{
    Cbv c;
    bool placed = (e >> 31u) != 0u;
    c.slot = min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    c.base = placed ? (e << 4u) : 0u;
    return c;
}
uint cbv_u(Cbv c, uint off)
{
    ByteAddressBuffer b = ResourceDescriptorHeap[c.slot];
    return b.Load((min(c.base + off, MAX_BYTE) >> 2u) << 2u);
}
float cbv_f(Cbv c, uint off) { return asfloat(cbv_u(c, off)); }

// A buffer view read or written by scalar accesses: a constant view where the word is placed (bit 31), else a
// raw view at the console's byte offset plus the view's shift (t253).
struct Raw { uint slot; uint shift; };
Raw raw(uint e)
{
    Raw r;
    bool placed = (e >> 31u) != 0u;
    r.slot = min(placed ? HEAP_VIEW_SLOT : e, NULL_SLOT);
    r.shift = placed ? (e << 4u) : view_shifts.Load(min(min(e, 2097151u) << 2u, MAX_BYTE));
    return r;
}
uint raw_at(Raw r, uint off)
{
    uint a = off + r.shift;
    return (min(a < r.shift ? off : a, MAX_BYTE) >> 2u) << 2u;
}
uint raw_u(Raw r, uint off)
{
    ByteAddressBuffer b = ResourceDescriptorHeap[r.slot];
    return b.Load(raw_at(r, off));
}
float raw_f(Raw r, uint off) { return asfloat(raw_u(r, off)); }
uint raw_add(Raw r, uint off)
{
    RWByteAddressBuffer b = ResourceDescriptorHeap[r.slot];
    uint n;
    b.InterlockedAdd(raw_at(r, off), 1u, n);
    return n;
}

// ---- the console's arithmetic ----
float lmul(float a, float b) { P float r = a * b; return (a == 0.0f || b == 0.0f) ? 0.0f : r; }   // v_mul_legacy_f32
float rcp_c(float x) { P float r = 1.0f / x; return r; }
float sat(float x) { P float r = saturate(x); return r; }

// v_med3_f32: with a NaN among the three the least of them (as the translation).
float med3(float a, float b, float c)
{
    P float lo = min(a, b);
    P float r = (isnan(a) || isnan(b) || isnan(c)) ? min(lo, c) : max(lo, min(max(a, b), c));
    return r;
}

uint mulhi_u32(uint a, uint b) { return uint((uint64_t(a) * uint64_t(b)) >> 32u); }

// The console's unsigned division sequence (0x178-0x224: v_rcp_iflag_f32 of the divisor, two corrections).
uint udiv_c(uint n, uint d)
{
    P float r = rcp_c(float(d));
    uint k = uint(lmul(asfloat(0x4f7ffffeu), r));
    k += mulhi_u32(k, (0u - d) * k);
    uint q = mulhi_u32(n, k);
    uint rem = n - q * d;
    if (rem >= d) { rem -= d; q += 1u; }
    if (rem >= d) q += 1u;
    return q;
}

// ---- the slices ----
uint cell_word(Buffer<float4> cells, uint i) { return asuint(cells.Load(int(min(i, MAX_ELEMENT))).x); }

// 0x2b0-0x670: the console's flag of a slice, 1 when the lights reach the tile there.
bool slice_lit(Buffer<float4> cells, uint first)
{
    uint bits = cell_word(cells, first);
    if (bits == 0u) return false;
    for (uint i = 0u; i < 12u; i++) {
        uint w = ((bits >> i) & 1u) != 0u ? cell_word(cells, first + i + 1u) : 0u;
        if (w == 0u) return true;
    }
    return ((bits >> 12u) & 1u) != 0u && cell_word(cells, first + 13u) != 0u;
}

// 0x288-0x694: whether a slice of the cell's column, from the first to the last, is lit; the loop ends at the
// first one.
bool any_slice_lit(Buffer<float4> cells, uint column, uint last)
{
    for (uint slice = 0u; ; ) {
        bool lit = slice_lit(cells, (column + slice) * 13u);
        slice++;
        if (lit || slice > last) return lit;
    }
}

// 0x698-0x77c: the tile's own slot from its list's counter, no ranks over the wave. The local list counts down
// from the end of the buffer (0x740, 0x74c-0x774), the main list up from its start (0x6dc).
uint reserve_slot(Cbv frame, Raw counters, bool lit)
{
    if (lit) return cbv_u(frame, 0xbcu) - 1u - raw_add(counters, 32u);
    return raw_add(counters, 0u);
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint idx : SV_GroupIndex)
{
    uint x = (gid.x << 3u) + (idx & 7u);
    uint y = (gid.y << 3u) + ((idx >> 3u) & 7u);

    Cbv frame = cbv(tbl_b(0xc0u));
    uint wide = cbv_u(frame, 0x90u) << 3u;   // 0x4c
    uint high = cbv_u(frame, 0x94u) << 2u;   // 0x50
    if (wide <= x || high <= y) return;      // 0x54-0x6c

    uint bit = 1u << (((y << 3u) & 24u) | (x & 7u));   // 0x78-0x90
    Texture2D<float4> in_mask = ResourceDescriptorHeap[min(tbl_b(0x20u), NULL_SLOT)];
    if ((asuint(in_mask.Load(int3(int(x >> 3u), int(y >> 2u), 0)).x) & bit) == 0u) return;   // 0x9c-0xb0

    Raw scale = raw(tbl_b(0x0u));
    Raw grid = raw(tbl_a(0x1e0u));
    uint rows = raw_u(grid, 0x510u);     // s16, 0x144
    uint slices = raw_u(grid, 0x514u);   // s17, 0x144
    uint cell = raw_u(grid, 0x518u);     // the divisor, 0x144

    // 0x118-0x1fc: the cell of the tile's pixel.
    P float fx = float(x << 3u) + 0.5f;
    P float fy = float(y << 3u) + 0.5f;
    uint cx = udiv_c(uint(lmul(raw_f(scale, 0x44u), lmul(cbv_f(frame, 0x18u), fx))), cell);
    uint cy = udiv_c(uint(lmul(raw_f(scale, 0x48u), lmul(cbv_f(frame, 0x1cu), fy))), cell);

    // 0x228-0x27c: the last slice to visit.
    Texture2D<float4> cell_depth = ResourceDescriptorHeap[min(tbl_a(0x5a0u), NULL_SLOT)];
    Buffer<float4> limits = ResourceDescriptorHeap[min(tbl_a(0xc0u), NULL_SLOT)];
    Texture2D<float4> tile_depth = ResourceDescriptorHeap[min(tbl_b(0x40u), NULL_SLOT)];
    float deep = f16tof32(asuint(limits.Load(1024).x) & 0xffffu);
    float range = med3(cell_depth.Load(int3(int(cx), int(cy), 0)).y, raw_f(scale, 0x34u), deep);
    float depth = tile_depth.Load(int3(int(x & 0x1fffffffu), int(y & 0x1fffffffu), 0)).x;
    float reach = sat(lmul(depth, rcp_c(range)));
    uint last = min(slices - 1u, uint(lmul(float(slices), reach)));

    Buffer<float4> cells = ResourceDescriptorHeap[min(tbl_a(0x2c0u), NULL_SLOT)];
    bool lit = any_slice_lit(cells, slices * cx * rows + slices * cy, last);
    uint slot = reserve_slot(frame, raw(tbl_b(0x60u)), lit);

    // 0x780-0x794: the entry, the tile's pixel in both halves, in the four components.
    RWBuffer<float4> entries = ResourceDescriptorHeap[min(tbl_b(0x80u), NULL_SLOT)];
    entries[min(slot, MAX_ELEMENT)] = asfloat((y << 19u) | (x << 3u)).xxxx;

    // 0x79c: the tile's bit in the output mask.
    RWTexture2D<uint> out_mask = ResourceDescriptorHeap[min(tbl_b(0xa0u), NULL_SLOT)];
    uint was;
    InterlockedOr(out_mask[uint2(x >> 3u, y >> 2u)], bit, was);
}
