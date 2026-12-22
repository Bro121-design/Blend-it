// Blend It v3.0 — Zero-GPU C++17 Studio Path Tracer, À-Trous Denoiser & AI Diagnostic Engine
// Features:
//  - Versioned A3DM v2 binary mesh loader (materials, textures, per-triangle part_id, UVs, vcol)
//  - Scene-scale normalization (handles 1 mm fasteners to 100 m buildings identically)
//  - Guarded 8-bucket Binned SAH BVH with object-median fallback & signed invD
//  - Multi-bounce Monte Carlo Path Tracing with NEE + MIS, GGX VNDF, Clearcoat, Transmission, Emission
//  - True finite-difference 3D fBm micro-bump (UB-free uint32 hash) & shadow-terminator smoothing
//  - Curved studio cyclorama + 4 calibrated lighting presets + optional Radiance .hdr loader
//  - Edge-stopping 3-pass À-Trous denoiser using albedo/normal/depth AOVs
//  - Blender AgX tone mapping + exact IEC 61966-2-1 sRGB encoding
//  - AI Inspection Sheet (Front 3/4, Rear 3/4, Top/Cutaway, Diagnostics w/ Magenta Back-faces & 1px AA Wireframe)
//  - Live --clip-plane cutaway, --hero, --turnaround, and numeric QA JSON output (--metrics-out)

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static constexpr float PI = 3.14159265358979323846f;
static constexpr float INV_PI = 0.31830988618379067154f;

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3() = default;
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

inline Vec3 operator*(float s, const Vec3& v) { return {v.x * s, v.y * s, v.z * s}; }
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float lengthSq(const Vec3& a) { return dot(a, a); }
inline float length(const Vec3& a) { return std::sqrt(lengthSq(a)); }
inline Vec3 normalize(const Vec3& a) {
    float l = length(a);
    return l > 1e-12f ? a / l : Vec3(0.0f, 1.0f, 0.0f);
}
inline Vec3 vmin(const Vec3& a, const Vec3& b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}
inline Vec3 vmax(const Vec3& a, const Vec3& b) {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}
inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline Vec3 lerpv(const Vec3& a, const Vec3& b, float t) { return a * (1.0f - t) + b * t; }
inline Vec3 reflect(const Vec3& v, const Vec3& n) { return v - n * (2.0f * dot(v, n)); }
inline float luma(const Vec3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
inline float maxComp(const Vec3& c) { return std::max({c.x, c.y, c.z}); }
inline bool isFiniteVec(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline void makeONB(const Vec3& n, Vec3& t, Vec3& b) {
    float s = std::copysign(1.0f, n.z);
    float a = -1.0f / (s + n.z);
    float bb = n.x * n.y * a;
    t = Vec3(1.0f + s * n.x * n.x * a, s * bb, -s * n.x);
    b = Vec3(bb, s + n.y * n.y * a, -n.y);
}

inline float srgbToLinear(float c) {
    c = clampf(c, 0.0f, 1.0f);
    return c <= 0.04045f ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
}

inline float linearToSrgb(float c) {
    c = clampf(c, 0.0f, 1.0f);
    return c <= 0.0031308f ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

// Blender-style AgX Tone Mapping (inset -> sigmoid contrast -> outset)
inline Vec3 agxDefaultContrastApprox(const Vec3& x) {
    auto f = [](float v) {
        float x2 = v * v;
        float x4 = x2 * x2;
        return 15.5f * x4 * x2 - 40.14f * x4 * v + 31.96f * x4 - 6.868f * x2 * v + 0.4298f * x2 + 0.1191f * v - 0.00232f;
    };
    return {f(x.x), f(x.y), f(x.z)};
}

inline Vec3 agxToneMap(const Vec3& val) {
    Vec3 c(std::max(val.x, 1e-10f), std::max(val.y, 1e-10f), std::max(val.z, 1e-10f));
    // AgX inset matrix (sRGB linear -> AgX log space)
    Vec3 m(
        0.842479062253094f * c.x + 0.0784335999999992f * c.y + 0.0792237451477643f * c.z,
        0.0423282422610123f * c.x + 0.878468636469772f * c.y + 0.0791661274605434f * c.z,
        0.0423756549057051f * c.x + 0.0784336f * c.y + 0.879142973793104f * c.z
    );
    const float minEv = -12.47393f;
    const float maxEv = 4.026069f;
    auto toLog = [&](float v) {
        float lv = std::log2(std::max(v, 1e-10f));
        return clampf((lv - minEv) / (maxEv - minEv), 0.0f, 1.0f);
    };
    Vec3 logv(toLog(m.x), toLog(m.y), toLog(m.z));
    Vec3 curved = agxDefaultContrastApprox(logv);
    // Punchy look (mild contrast + saturation boost matching Blender AgX Base/Medium High)
    auto punch = [](float v) { return std::pow(clampf(v, 0.0f, 1.0f), 1.12f); };
    curved = Vec3(punch(curved.x), punch(curved.y), punch(curved.z));
    float lum = luma(curved);
    curved = lerpv(Vec3(lum, lum, lum), curved, 1.08f);
    // AgX outset matrix back to linear sRGB
    Vec3 out(
        1.19687900512017f * curved.x - 0.0980208811401368f * curved.y - 0.0990297440797205f * curved.z,
        -0.0528968517574562f * curved.x + 1.15190312990417f * curved.y - 0.0989611768448433f * curved.z,
        -0.0529716355144438f * curved.x - 0.0980434501171241f * curved.y + 1.15107367264116f * curved.z
    );
    return {clampf(out.x, 0.0f, 1.0f), clampf(out.y, 0.0f, 1.0f), clampf(out.z, 0.0f, 1.0f)};
}

// Deterministic PCG / hash RNG (strictly uint32, zero signed overflow UB)
inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

struct RNG {
    uint32_t state;
    explicit RNG(uint32_t seed) : state(hash32(seed)) {}
    float next() {
        state = state * 747796405u + 2891336453u;
        uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        word = (word >> 22u) ^ word;
        return (word & 0x00FFFFFFu) / 16777216.0f;
    }
};

// R2 quasirandom 2D sequence + Cranley-Patterson shift
inline void r2Sample(int idx, float shiftX, float shiftY, float& u, float& v) {
    static constexpr float a1 = 0.7548776662466927f;
    static constexpr float a2 = 0.5698402909980532f;
    u = std::fmod(shiftX + a1 * (idx + 1), 1.0f);
    v = std::fmod(shiftY + a2 * (idx + 1), 1.0f);
}

// UB-free smooth 3D trilinear value noise + fBm
inline float vhash(int ix, int iy, int iz) {
    uint32_t ux = static_cast<uint32_t>(ix) * 73856093u;
    uint32_t uy = static_cast<uint32_t>(iy) * 19349663u;
    uint32_t uz = static_cast<uint32_t>(iz) * 83492791u;
    return static_cast<float>(hash32(ux ^ uy ^ uz) & 0xFFFFu) / 65535.0f;
}

inline float smoothNoise3(float x, float y, float z) {
    int ix = static_cast<int>(std::floor(x));
    int iy = static_cast<int>(std::floor(y));
    int iz = static_cast<int>(std::floor(z));
    float fx = x - static_cast<float>(ix);
    float fy = y - static_cast<float>(iy);
    float fz = z - static_cast<float>(iz);
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    fz = fz * fz * (3.0f - 2.0f * fz);
    float c00 = lerpf(vhash(ix, iy, iz), vhash(ix + 1, iy, iz), fx);
    float c10 = lerpf(vhash(ix, iy + 1, iz), vhash(ix + 1, iy + 1, iz), fx);
    float c01 = lerpf(vhash(ix, iy, iz + 1), vhash(ix + 1, iy, iz + 1), fx);
    float c11 = lerpf(vhash(ix, iy + 1, iz + 1), vhash(ix + 1, iy + 1, iz + 1), fx);
    return lerpf(lerpf(c00, c10, fy), lerpf(c01, c11, fy), fz);
}

inline float fbm2(float x, float y, float z) {
    return 0.65f * smoothNoise3(x, y, z) + 0.35f * smoothNoise3(x * 2.31f, y * 2.31f, z * 2.31f);
}

// True finite-difference 3D normal micro-bump
inline Vec3 applyMicroBump(const Vec3& n, const Vec3& p, float freq, float strength) {
    float h = 0.002f;
    float f0 = fbm2(p.x * freq, p.y * freq, p.z * freq);
    float dx = (fbm2((p.x + h) * freq, p.y * freq, p.z * freq) - f0) / h;
    float dy = (fbm2(p.x * freq, (p.y + h) * freq, p.z * freq) - f0) / h;
    float dz = (fbm2(p.x * freq, p.y * freq, (p.z + h) * freq) - f0) / h;
    Vec3 grad(dx, dy, dz);
    Vec3 surfGrad = grad - n * dot(grad, n);
    return normalize(n - surfGrad * (strength / std::max(freq, 1.0f)));
}

// Deterministic high-contrast Part-ID color
inline Vec3 partIdColor(uint32_t pid) {
    float hue = std::fmod(0.61803398875f * static_cast<float>(pid + 1), 1.0f);
    float s = 0.68f, v = 0.88f;
    float h6 = hue * 6.0f;
    int i = static_cast<int>(std::floor(h6)) % 6;
    float f = h6 - std::floor(h6);
    float p = v * (1.0f - s);
    float q = v * (1.0f - f * s);
    float t = v * (1.0f - (1.0f - f) * s);
    switch (i) {
        case 0: return {v, t, p};
        case 1: return {q, v, p};
        case 2: return {p, v, t};
        case 3: return {p, q, v};
        case 4: return {t, p, v};
        default: return {v, p, q};
    }
}

struct Texture {
    uint32_t w = 0, h = 0;
    bool isSrgb = true;
    std::vector<uint8_t> rgba;

    void sample(float u, float v, Vec3& rgb, float& alpha) const {
        if (w == 0 || h == 0 || rgba.empty()) {
            rgb = {1.0f, 1.0f, 1.0f};
            alpha = 1.0f;
            return;
        }
        u = u - std::floor(u);
        v = v - std::floor(v);
        float fx = u * static_cast<float>(w) - 0.5f;
        float fy = v * static_cast<float>(h) - 0.5f;
        int x0 = static_cast<int>(std::floor(fx));
        int y0 = static_cast<int>(std::floor(fy));
        float tx = fx - static_cast<float>(x0);
        float ty = fy - static_cast<float>(y0);
        auto wrap = [](int i, int m) {
            int r = i % m;
            return r < 0 ? r + m : r;
        };
        int x1 = wrap(x0 + 1, static_cast<int>(w));
        int y1 = wrap(y0 + 1, static_cast<int>(h));
        x0 = wrap(x0, static_cast<int>(w));
        y0 = wrap(y0, static_cast<int>(h));

        auto fetch = [&](int x, int y, Vec3& outC, float& outA) {
            size_t idx = (static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 4u;
            float r = rgba[idx + 0] / 255.0f;
            float g = rgba[idx + 1] / 255.0f;
            float b = rgba[idx + 2] / 255.0f;
            outA = rgba[idx + 3] / 255.0f;
            if (isSrgb) {
                outC = {srgbToLinear(r), srgbToLinear(g), srgbToLinear(b)};
            } else {
                outC = {r, g, b};
            }
        };
        Vec3 c00, c10, c01, c11;
        float a00, a10, a01, a11;
        fetch(x0, y0, c00, a00);
        fetch(x1, y0, c10, a10);
        fetch(x0, y1, c01, a01);
        fetch(x1, y1, c11, a11);
        Vec3 c0 = lerpv(c00, c10, tx);
        Vec3 c1 = lerpv(c01, c11, tx);
        rgb = lerpv(c0, c1, ty);
        alpha = lerpf(lerpf(a00, a10, tx), lerpf(a01, a11, tx), ty);
    }
};

struct Material {
    Vec3 baseColor{0.72f, 0.72f, 0.75f};
    float alpha = 1.0f;
    Vec3 emissive{0.0f, 0.0f, 0.0f};
    float metallic = 0.0f;
    float roughness = 0.55f;
    float transmission = 0.0f;
    float ior = 1.5f;
    float clearcoat = 0.0f;
    int32_t baseColorTex = -1;
    int32_t mrTex = -1;
    uint32_t flags = 0; // bit0: doubleSided, bit1: alphaMask, bit2: alphaBlend
    float alphaCutoff = 0.5f;

    bool doubleSided() const { return (flags & 1u) != 0; }
    bool alphaMask() const { return (flags & 2u) != 0; }
    bool alphaBlend() const { return (flags & 4u) != 0; }
};

struct Tri {
    Vec3 v0, e1, e2;
    Vec3 n0, n1, n2;
    Vec3 geoN;
    float uv0[2], uv1[2], uv2[2];
    Vec3 vcol{1.0f, 1.0f, 1.0f};
    uint32_t matId = 0;
    uint32_t partId = 0;
    Vec3 c, bmin, bmax;
};

struct ClipPlane {
    bool enabled = false;
    int axis = 0; // 0=x, 1=y, 2=z
    float valueNorm = 0.0f;
    float sign = 1.0f; // discard p[axis]*sign > valueNorm*sign
    bool isClipped(const Vec3& p) const {
        if (!enabled) return false;
        return (p[axis] - valueNorm) * sign > 0.0f;
    }
};

struct BVHNode {
    Vec3 bmin, bmax;
    int left = -1, right = -1, start = 0, count = 0;
};

struct BVH {
    std::vector<Tri> tris;
    std::vector<int> idx;
    std::vector<BVHNode> nodes;
    std::vector<Material> mats;
    std::vector<Texture> texs;

    static float boxArea(const Vec3& bmin, const Vec3& bmax) {
        Vec3 e = vmax(bmax - bmin, Vec3(0.0f, 0.0f, 0.0f));
        return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }

    int build(int start, int count) {
        int nid = static_cast<int>(nodes.size());
        nodes.push_back({});
        Vec3 bmin(1e30f, 1e30f, 1e30f), bmax(-1e30f, -1e30f, -1e30f);
        Vec3 cmin(1e30f, 1e30f, 1e30f), cmax(-1e30f, -1e30f, -1e30f);
        for (int i = 0; i < count; ++i) {
            const Tri& t = tris[idx[start + i]];
            bmin = vmin(bmin, t.bmin);
            bmax = vmax(bmax, t.bmax);
            cmin = vmin(cmin, t.c);
            cmax = vmax(cmax, t.c);
        }
        nodes[nid].bmin = bmin;
        nodes[nid].bmax = bmax;
        if (count <= 4) {
            nodes[nid].start = start;
            nodes[nid].count = count;
            return nid;
        }

        int mid = start + count / 2;
        bool usedSah = false;

        if (count > 16) {
            constexpr int NBINS = 8;
            float bestCost = 1e30f;
            int bestAxis = -1;
            int bestSplit = -1;
            Vec3 cext = cmax - cmin;
            for (int axis = 0; axis < 3; ++axis) {
                if (cext[axis] < 1e-7f) continue;
                Vec3 binMin[NBINS], binMax[NBINS];
                int binCnt[NBINS] = {0};
                for (int b = 0; b < NBINS; ++b) {
                    binMin[b] = Vec3(1e30f, 1e30f, 1e30f);
                    binMax[b] = Vec3(-1e30f, -1e30f, -1e30f);
                }
                float invExt = static_cast<float>(NBINS) / cext[axis];
                for (int i = 0; i < count; ++i) {
                    const Tri& t = tris[idx[start + i]];
                    int b = static_cast<int>((t.c[axis] - cmin[axis]) * invExt);
                    b = std::max(0, std::min(NBINS - 1, b));
                    binCnt[b]++;
                    binMin[b] = vmin(binMin[b], t.bmin);
                    binMax[b] = vmax(binMax[b], t.bmax);
                }
                float leftArea[NBINS - 1], rightArea[NBINS - 1];
                int leftCnt[NBINS - 1], rightCnt[NBINS - 1];
                Vec3 lmin(1e30f, 1e30f, 1e30f), lmax(-1e30f, -1e30f, -1e30f);
                int lsum = 0;
                for (int b = 0; b < NBINS - 1; ++b) {
                    if (binCnt[b] > 0) {
                        lmin = vmin(lmin, binMin[b]);
                        lmax = vmax(lmax, binMax[b]);
                        lsum += binCnt[b];
                    }
                    leftCnt[b] = lsum;
                    leftArea[b] = lsum > 0 ? boxArea(lmin, lmax) : 0.0f;
                }
                Vec3 rmin(1e30f, 1e30f, 1e30f), rmax(-1e30f, -1e30f, -1e30f);
                int rsum = 0;
                for (int b = NBINS - 1; b > 0; --b) {
                    if (binCnt[b] > 0) {
                        rmin = vmin(rmin, binMin[b]);
                        rmax = vmax(rmax, binMax[b]);
                        rsum += binCnt[b];
                    }
                    rightCnt[b - 1] = rsum;
                    rightArea[b - 1] = rsum > 0 ? boxArea(rmin, rmax) : 0.0f;
                }
                for (int b = 0; b < NBINS - 1; ++b) {
                    if (leftCnt[b] == 0 || rightCnt[b] == 0) continue;
                    float cost = leftCnt[b] * leftArea[b] + rightCnt[b] * rightArea[b];
                    if (cost < bestCost) {
                        bestCost = cost;
                        bestAxis = axis;
                        bestSplit = b;
                    }
                }
            }
            if (bestAxis >= 0) {
                float splitPos = cmin[bestAxis] + (cext[bestAxis] * static_cast<float>(bestSplit + 1)) / static_cast<float>(NBINS);
                auto it = std::partition(idx.begin() + start, idx.begin() + start + count,
                    [&](int ti) { return tris[ti].c[bestAxis] < splitPos; });
                int candMid = static_cast<int>(it - idx.begin());
                if (candMid > start && candMid < start + count) {
                    mid = candMid;
                    usedSah = true;
                }
            }
        }

        if (!usedSah) {
            Vec3 ext = cmax - cmin;
            int axis = (ext.y > ext.x) ? 1 : 0;
            if (ext.z > ext[axis]) axis = 2;
            mid = start + count / 2;
            std::nth_element(idx.begin() + start, idx.begin() + mid, idx.begin() + start + count,
                [&](int a, int b) { return tris[a].c[axis] < tris[b].c[axis]; });
        }

        int l = build(start, mid - start);
        int r = build(mid, start + count - mid);
        nodes[nid].left = l;
        nodes[nid].right = r;
        return nid;
    }

    static inline float hitAABB(const Vec3& ro, const Vec3& invD, const Vec3& bmin, const Vec3& bmax, float tmax) {
        float t1 = (bmin.x - ro.x) * invD.x, t2 = (bmax.x - ro.x) * invD.x;
        float tmin = std::min(t1, t2);
        tmax = std::min(tmax, std::max(t1, t2));
        t1 = (bmin.y - ro.y) * invD.y;
        t2 = (bmax.y - ro.y) * invD.y;
        tmin = std::max(tmin, std::min(t1, t2));
        tmax = std::min(tmax, std::max(t1, t2));
        t1 = (bmin.z - ro.z) * invD.z;
        t2 = (bmax.z - ro.z) * invD.z;
        tmin = std::max(tmin, std::min(t1, t2));
        tmax = std::min(tmax, std::max(t1, t2));
        return (tmax >= std::max(0.0f, tmin)) ? tmin : 1e30f;
    }

    bool intersect(const Vec3& ro, const Vec3& rd, float& outT, int& outTri, float& outU, float& outV,
                   const ClipPlane& clip, bool anyHit = false, float maxT = 1e30f) const {
        if (nodes.empty()) return false;
        Vec3 invD(
            1.0f / (std::abs(rd.x) < 1e-8f ? std::copysign(1e-8f, rd.x) : rd.x),
            1.0f / (std::abs(rd.y) < 1e-8f ? std::copysign(1e-8f, rd.y) : rd.y),
            1.0f / (std::abs(rd.z) < 1e-8f ? std::copysign(1e-8f, rd.z) : rd.z)
        );
        int stack[128];
        int sp = 0;
        if (hitAABB(ro, invD, nodes[0].bmin, nodes[0].bmax, maxT) >= maxT) return false;
        stack[sp++] = 0;
        bool hit = false;
        outT = maxT;
        constexpr float TMIN = 1e-5f;

        while (sp > 0) {
            const BVHNode& n = nodes[stack[--sp]];
            if (n.count > 0) {
                for (int i = 0; i < n.count; ++i) {
                    int ti = idx[n.start + i];
                    const Tri& t = tris[ti];
                    Vec3 p = cross(rd, t.e2);
                    float det = dot(t.e1, p);
                    if (std::abs(det) < 1e-10f) continue;
                    float invDet = 1.0f / det;
                    Vec3 tv = ro - t.v0;
                    float u = dot(tv, p) * invDet;
                    if (u < 0.0f || u > 1.0f) continue;
                    Vec3 q = cross(tv, t.e1);
                    float v = dot(rd, q) * invDet;
                    if (v < 0.0f || u + v > 1.0f) continue;
                    float dist = dot(t.e2, q) * invDet;
                    if (dist <= TMIN || dist >= outT) continue;

                    if (clip.enabled) {
                        Vec3 hp = ro + rd * dist;
                        if (clip.isClipped(hp)) continue;
                    }

                    // Alpha mask cutout test
                    if (t.matId < mats.size() && mats[t.matId].alphaMask()) {
                        const Material& m = mats[t.matId];
                        float a = m.alpha;
                        if (m.baseColorTex >= 0 && static_cast<size_t>(m.baseColorTex) < texs.size()) {
                            float bw = 1.0f - u - v;
                            float tu = t.uv0[0] * bw + t.uv1[0] * u + t.uv2[0] * v;
                            float tvv = t.uv0[1] * bw + t.uv1[1] * u + t.uv2[1] * v;
                            Vec3 dummy;
                            float ta = 1.0f;
                            texs[m.baseColorTex].sample(tu, tvv, dummy, ta);
                            a *= ta;
                        }
                        if (a < m.alphaCutoff) continue;
                    }

                    outT = dist;
                    outTri = ti;
                    outU = u;
                    outV = v;
                    hit = true;
                    if (anyHit) return true;
                }
            } else {
                float dl = hitAABB(ro, invD, nodes[n.left].bmin, nodes[n.left].bmax, outT);
                float dr = hitAABB(ro, invD, nodes[n.right].bmin, nodes[n.right].bmax, outT);
                if (dl < dr) {
                    if (dr < outT && sp < 126) stack[sp++] = n.right;
                    if (dl < outT && sp < 126) stack[sp++] = n.left;
                } else {
                    if (dl < outT && sp < 126) stack[sp++] = n.left;
                    if (dr < outT && sp < 126) stack[sp++] = n.right;
                }
            }
        }
        return hit;
    }
};

// Optional Radiance .hdr (RGBE) environment map loader
struct EnvMap {
    int w = 0, h = 0;
    std::vector<Vec3> pixels;

    bool loadHDR(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        std::string line;
        bool valid = false;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("#?RADIANCE", 0) == 0 || line.rfind("#?RGBE", 0) == 0) valid = true;
            if (line.empty()) break;
        }
        if (!valid) return false;
        if (!std::getline(f, line)) return false;
        int rw = 0, rh = 0;
        if (std::sscanf(line.c_str(), "-Y %d +X %d", &rh, &rw) != 2) return false;
        if (rw <= 0 || rh <= 0 || rw > 8192 || rh > 4096) return false;

        w = rw;
        h = rh;
        pixels.assign(static_cast<size_t>(w) * h, Vec3(0, 0, 0));
        std::vector<uint8_t> scan(static_cast<size_t>(w) * 4);

        for (int y = 0; y < h; ++y) {
            uint8_t hdr[4];
            f.read(reinterpret_cast<char*>(hdr), 4);
            if (!f.good()) return false;
            if (hdr[0] == 2 && hdr[1] == 2 && (hdr[2] & 0x80) == 0 && (((hdr[2] << 8) | hdr[3]) == w)) {
                for (int ch = 0; ch < 4; ++ch) {
                    int x = 0;
                    while (x < w) {
                        uint8_t code = 0;
                        f.read(reinterpret_cast<char*>(&code), 1);
                        if (!f.good()) return false;
                        if (code > 128) {
                            int cnt = code - 128;
                            uint8_t val = 0;
                            f.read(reinterpret_cast<char*>(&val), 1);
                            if (!f.good() || x + cnt > w) return false;
                            for (int k = 0; k < cnt; ++k) scan[(x + k) * 4 + ch] = val;
                            x += cnt;
                        } else {
                            int cnt = code;
                            if (cnt == 0 || x + cnt > w) return false;
                            for (int k = 0; k < cnt; ++k) {
                                uint8_t val = 0;
                                f.read(reinterpret_cast<char*>(&val), 1);
                                scan[(x + k) * 4 + ch] = val;
                            }
                            x += cnt;
                        }
                    }
                }
            } else {
                scan[0] = hdr[0]; scan[1] = hdr[1]; scan[2] = hdr[2]; scan[3] = hdr[3];
                if (w > 1) f.read(reinterpret_cast<char*>(scan.data() + 4), (w - 1) * 4);
                if (!f.good()) return false;
            }
            for (int x = 0; x < w; ++x) {
                uint8_t e = scan[x * 4 + 3];
                if (e == 0) {
                    pixels[static_cast<size_t>(y) * w + x] = Vec3(0, 0, 0);
                } else {
                    float sc = std::ldexp(1.0f, static_cast<int>(e) - 128 - 8);
                    pixels[static_cast<size_t>(y) * w + x] = Vec3(
                        scan[x * 4 + 0] * sc,
                        scan[x * 4 + 1] * sc,
                        scan[x * 4 + 2] * sc
                    );
                }
            }
        }
        return true;
    }

    Vec3 sample(const Vec3& d) const {
        float u = 0.5f + std::atan2(d.z, d.x) * (0.5f * INV_PI);
        float v = std::acos(clampf(d.y, -1.0f, 1.0f)) * INV_PI;
        int x = std::max(0, std::min(w - 1, static_cast<int>(u * w)));
        int y = std::max(0, std::min(h - 1, static_cast<int>(v * h)));
        return pixels[static_cast<size_t>(y) * w + x];
    }
};

// Physical rectangular area softbox light
struct AreaLight {
    Vec3 center;
    Vec3 uAxis; // half-extent along U
    Vec3 vAxis; // half-extent along V
    Vec3 normal;
    Vec3 radiance;
    float area;

    static AreaLight make(const Vec3& pos, const Vec3& target, float width, float height, const Vec3& rad) {
        AreaLight l{};
        l.center = pos;
        l.normal = normalize(target - pos);
        Vec3 up = std::abs(l.normal.y) < 0.95f ? Vec3(0, 1, 0) : Vec3(1, 0, 0);
        Vec3 right = normalize(cross(up, l.normal));
        Vec3 lUp = cross(l.normal, right);
        l.uAxis = right * (width * 0.5f);
        l.vAxis = lUp * (height * 0.5f);
        l.radiance = rad;
        l.area = width * height;
        return l;
    }

    bool intersect(const Vec3& ro, const Vec3& rd, float maxT, float& outT) const {
        float denom = dot(rd, normal);
        if (denom >= -1e-6f) return false; // one-sided emitter
        float t = dot(center - ro, normal) / denom;
        if (t <= 1e-5f || t >= maxT) return false;
        Vec3 p = ro + rd * t - center;
        float uLen2 = lengthSq(uAxis);
        float vLen2 = lengthSq(vAxis);
        float u = dot(p, uAxis) / uLen2;
        float v = dot(p, vAxis) / vLen2;
        if (std::abs(u) <= 1.0f && std::abs(v) <= 1.0f) {
            outT = t;
            return true;
        }
        return false;
    }
};

struct StudioRig {
    std::vector<AreaLight> lights;
    Vec3 floorAlbedo{0.34f, 0.35f, 0.38f};
    float floorRoughness = 0.42f;
    Vec3 envZenith{0.28f, 0.31f, 0.37f};
    Vec3 envHorizon{0.16f, 0.17f, 0.20f};
    Vec3 envGround{0.08f, 0.085f, 0.095f};
    EnvMap hdr;

    static StudioRig build(const std::string& preset) {
        StudioRig rig;
        Vec3 aim(0.0f, 0.32f, 0.0f);
        if (preset == "studio_dark") {
            rig.floorAlbedo = {0.065f, 0.070f, 0.082f};
            rig.floorRoughness = 0.24f;
            rig.envZenith = {0.09f, 0.11f, 0.15f};
            rig.envHorizon = {0.04f, 0.045f, 0.06f};
            rig.envGround = {0.02f, 0.02f, 0.025f};
            rig.lights.push_back(AreaLight::make({1.8f, 2.1f, 1.5f}, aim, 1.3f, 1.0f, {7.5f, 6.9f, 6.2f}));
            rig.lights.push_back(AreaLight::make({-2.0f, 1.1f, -1.6f}, aim, 0.9f, 1.5f, {4.0f, 5.2f, 7.2f}));
            rig.lights.push_back(AreaLight::make({0.0f, 2.8f, 0.1f}, aim, 1.6f, 1.0f, {3.0f, 3.1f, 3.3f}));
        } else if (preset == "daylight") {
            rig.floorAlbedo = {0.48f, 0.47f, 0.45f};
            rig.floorRoughness = 0.52f;
            rig.envZenith = {0.32f, 0.48f, 0.78f};
            rig.envHorizon = {0.58f, 0.65f, 0.75f};
            rig.envGround = {0.18f, 0.17f, 0.16f};
            rig.lights.push_back(AreaLight::make({2.5f, 3.2f, 1.8f}, aim, 0.8f, 0.8f, {16.0f, 14.8f, 12.6f}));
            rig.lights.push_back(AreaLight::make({-2.4f, 1.8f, 1.4f}, aim, 2.4f, 1.8f, {1.8f, 2.2f, 2.8f}));
        } else if (preset == "rim_dramatic") {
            rig.floorAlbedo = {0.09f, 0.095f, 0.11f};
            rig.floorRoughness = 0.28f;
            rig.envZenith = {0.08f, 0.09f, 0.12f};
            rig.envHorizon = {0.035f, 0.04f, 0.05f};
            rig.envGround = {0.015f, 0.015f, 0.02f};
            rig.lights.push_back(AreaLight::make({-1.9f, 1.7f, -1.8f}, aim, 0.9f, 1.6f, {9.0f, 10.5f, 13.0f}));
            rig.lights.push_back(AreaLight::make({2.0f, 1.6f, 1.2f}, aim, 0.9f, 1.1f, {8.5f, 6.8f, 5.2f}));
            rig.lights.push_back(AreaLight::make({0.2f, 2.9f, -0.4f}, aim, 1.2f, 0.6f, {3.5f, 3.6f, 3.8f}));
        } else {
            // Default: studio_soft (clean neutral product photography cyclorama)
            rig.floorAlbedo = {0.36f, 0.37f, 0.40f};
            rig.floorRoughness = 0.38f;
            rig.envZenith = {0.26f, 0.29f, 0.35f};
            rig.envHorizon = {0.16f, 0.17f, 0.20f};
            rig.envGround = {0.09f, 0.095f, 0.105f};
            rig.lights.push_back(AreaLight::make({1.9f, 2.2f, 1.6f}, aim, 1.6f, 1.2f, {5.6f, 5.2f, 4.7f}));
            rig.lights.push_back(AreaLight::make({-2.2f, 1.5f, 1.2f}, aim, 1.8f, 1.4f, {2.3f, 2.6f, 3.1f}));
            rig.lights.push_back(AreaLight::make({-0.8f, 1.8f, -2.1f}, aim, 1.3f, 1.0f, {3.6f, 3.8f, 4.3f}));
            rig.lights.push_back(AreaLight::make({0.0f, 2.9f, 0.0f}, aim, 2.0f, 1.4f, {2.1f, 2.1f, 2.15f}));
        }
        return rig;
    }

    Vec3 evalEnv(const Vec3& d) const {
        if (hdr.w > 0 && hdr.h > 0) return hdr.sample(d);
        float y = clampf(d.y, -1.0f, 1.0f);
        Vec3 base = y >= 0.0f ? lerpv(envHorizon, envZenith, std::pow(y, 0.65f))
                              : lerpv(envHorizon, envGround, std::pow(-y, 0.7f));
        // Soft overhead studio strip reflection highlight
        if (d.y > 0.68f) {
            float k = (d.y - 0.68f) / 0.32f;
            base += Vec3(0.75f, 0.74f, 0.72f) * (k * k);
        }
        return base;
    }
};

// Curved studio cyclorama (flat floor y=0 transitioning into smooth cove dome at radius R)
struct CycloramaHit {
    bool hit = false;
    float t = 1e30f;
    Vec3 p;
    Vec3 n;
};

inline CycloramaHit intersectCyclorama(const Vec3& ro, const Vec3& rd, float maxT) {
    CycloramaHit res;
    constexpr float floorY = -0.0005f;
    constexpr float domeR = 4.2f;

    // 1. Flat floor disk within radius domeR
    if (rd.y < -1e-6f) {
        float tf = (floorY - ro.y) / rd.y;
        if (tf > 1e-5f && tf < maxT) {
            Vec3 p = ro + rd * tf;
            float r2 = p.x * p.x + p.z * p.z;
            if (r2 <= domeR * domeR) {
                res.hit = true;
                res.t = tf;
                res.p = p;
                res.n = Vec3(0.0f, 1.0f, 0.0f);
                maxT = tf;
            }
        }
    }

    // 2. Surrounding studio cove cylinder/sphere bowl (smooth vertical backdrop sweep)
    // Sphere centered at (0, domeR * 0.55, 0) with radius domeR * 1.15 gives a seamless curved cove
    Vec3 sc(0.0f, domeR * 0.55f, 0.0f);
    float sr = domeR * 1.15f;
    Vec3 oc = ro - sc;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - sr * sr;
    float disc = b * b - c;
    if (disc > 0.0f) {
        float sq = std::sqrt(disc);
        float ts = -b + sq; // far intersection (inside the studio dome)
        if (ts > 1e-5f && ts < maxT) {
            Vec3 p = ro + rd * ts;
            if (p.y >= floorY - 0.01f && p.y <= domeR * 1.1f) {
                res.hit = true;
                res.t = ts;
                res.p = p;
                res.n = normalize(sc - p);
            }
        }
    }
    return res;
}

// GGX microfacet math (VNDF sampling + Smith correlated G + Schlick Fresnel)
inline float ggxD(float ndh, float a) {
    float a2 = a * a;
    float d = ndh * ndh * (a2 - 1.0f) + 1.0f;
    return a2 / std::max(PI * d * d, 1e-7f);
}

inline float smithG1(float ndx, float a) {
    float a2 = a * a;
    float ndx2 = std::max(ndx * ndx, 1e-7f);
    return 2.0f / (1.0f + std::sqrt(1.0f + a2 * (1.0f - ndx2) / ndx2));
}

inline float smithG2(float ndv, float ndl, float a) {
    float a2 = a * a;
    float gv = ndl * std::sqrt(ndv * ndv * (1.0f - a2) + a2);
    float gl = ndv * std::sqrt(ndl * ndl * (1.0f - a2) + a2);
    return 2.0f * ndv * ndl / std::max(gv + gl, 1e-7f);
}

inline Vec3 schlickF(const Vec3& f0, float cosT) {
    float m = clampf(1.0f - cosT, 0.0f, 1.0f);
    float m2 = m * m;
    float m5 = m2 * m2 * m;
    return f0 + (Vec3(1.0f, 1.0f, 1.0f) - f0) * m5;
}

// Heitz 2018 GGX VNDF sampling in local space (+Z = normal)
inline Vec3 sampleGGXVNDF(const Vec3& ve, float alpha, float u1, float u2) {
    Vec3 vh = normalize(Vec3(alpha * ve.x, alpha * ve.y, std::max(ve.z, 1e-5f)));
    float lensq = vh.x * vh.x + vh.y * vh.y;
    Vec3 t1 = lensq > 1e-12f ? Vec3(-vh.y, vh.x, 0.0f) / std::sqrt(lensq) : Vec3(1.0f, 0.0f, 0.0f);
    Vec3 t2 = cross(vh, t1);
    float r = std::sqrt(clampf(u1, 0.0f, 0.999999f));
    float phi = 2.0f * PI * u2;
    float p1 = r * std::cos(phi);
    float p2 = r * std::sin(phi);
    float s = 0.5f * (1.0f + vh.z);
    p2 = (1.0f - s) * std::sqrt(std::max(0.0f, 1.0f - p1 * p1)) + s * p2;
    Vec3 nh = t1 * p1 + t2 * p2 + vh * std::sqrt(std::max(0.0f, 1.0f - p1 * p1 - p2 * p2));
    return normalize(Vec3(alpha * nh.x, alpha * nh.y, std::max(0.0f, nh.z)));
}

inline Vec3 sampleCosineHemi(float u1, float u2) {
    float r = std::sqrt(clampf(u1, 0.0f, 1.0f));
    float phi = 2.0f * PI * u2;
    return {r * std::cos(phi), r * std::sin(phi), std::sqrt(std::max(0.0f, 1.0f - u1))};
}

struct ShadingPoint {
    Vec3 albedo{0.7f, 0.7f, 0.7f};
    Vec3 emissive{0.0f, 0.0f, 0.0f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    float clearcoat = 0.0f;
    float transmission = 0.0f;
    float ior = 1.5f;
};

inline Vec3 evalBSDF(const ShadingPoint& sp, const Vec3& n, const Vec3& wo, const Vec3& wi, float& outPdf) {
    float ndv = dot(n, wo);
    float ndl = dot(n, wi);
    if (ndv <= 1e-5f || ndl <= 1e-5f) {
        outPdf = 0.0f;
        return {0.0f, 0.0f, 0.0f};
    }
    float rough = clampf(sp.roughness, 0.04f, 0.99f);
    float a = rough * rough;
    Vec3 h = normalize(wo + wi);
    float ndh = clampf(dot(n, h), 0.0f, 1.0f);
    float vdh = clampf(dot(wo, h), 0.0f, 1.0f);

    Vec3 f0 = lerpv(Vec3(0.04f, 0.04f, 0.04f), sp.albedo, sp.metallic);
    Vec3 F = schlickF(f0, vdh);
    float D = ggxD(ndh, a);
    float G = smithG2(ndv, ndl, a);

    // Multi-scattering energy compensation approximation for rough conductors
    Vec3 msComp = Vec3(1.0f, 1.0f, 1.0f) + f0 * (0.28f * rough * rough);
    Vec3 spec = (F * (D * G / std::max(4.0f * ndv * ndl, 1e-6f))) * msComp;
    Vec3 diff = sp.albedo * ((1.0f - sp.metallic) * (1.0f - sp.transmission) * INV_PI) * (Vec3(1, 1, 1) - F);

    Vec3 total = diff + spec;

    // Optional clearcoat lobe
    float pCoat = 0.0f;
    float pdfCoat = 0.0f;
    if (sp.clearcoat > 0.01f) {
        float ac = 0.06f * 0.06f;
        float Dc = ggxD(ndh, ac);
        float Gc = smithG2(ndv, ndl, ac);
        float Fc = 0.04f + 0.96f * std::pow(clampf(1.0f - vdh, 0.0f, 1.0f), 5.0f);
        float coatTerm = sp.clearcoat * Fc * Dc * Gc / std::max(4.0f * ndv * ndl, 1e-6f);
        total = total * (1.0f - sp.clearcoat * Fc) + Vec3(coatTerm, coatTerm, coatTerm);
        pCoat = 0.25f * sp.clearcoat;
        pdfCoat = Dc * smithG1(ndv, ac) / std::max(4.0f * ndv, 1e-6f);
    }

    float pSpec = clampf(lerpf(0.25f, 0.92f, sp.metallic), 0.15f, 0.95f) * (1.0f - pCoat);
    float pDiff = std::max(0.0f, 1.0f - pSpec - pCoat);
    float pdfSpec = D * smithG1(ndv, a) / std::max(4.0f * ndv, 1e-6f);
    float pdfDiff = ndl * INV_PI;
    outPdf = pDiff * pdfDiff + pSpec * pdfSpec + pCoat * pdfCoat;
    return total;
}

inline float powerHeuristic(float pdfA, float pdfB) {
    float a2 = pdfA * pdfA;
    float b2 = pdfB * pdfB;
    return a2 / std::max(a2 + b2, 1e-12f);
}

// Shadow terminator offset (prevents hard triangle facets on smooth-shaded curved meshes)
inline Vec3 offsetShadowTerminator(const Vec3& p, const Tri& tr, float bw, float bu, float bv) {
    Vec3 v0 = tr.v0;
    Vec3 v1 = tr.v0 + tr.e1;
    Vec3 v2 = tr.v0 + tr.e2;
    Vec3 tmp0 = p - v0;
    Vec3 tmp1 = p - v1;
    Vec3 tmp2 = p - v2;
    float d0 = std::min(0.0f, dot(tmp0, tr.n0));
    float d1 = std::min(0.0f, dot(tmp1, tr.n1));
    float d2 = std::min(0.0f, dot(tmp2, tr.n2));
    Vec3 proj0 = p - tr.n0 * d0;
    Vec3 proj1 = p - tr.n1 * d1;
    Vec3 proj2 = p - tr.n2 * d2;
    Vec3 pSmooth = proj0 * bw + proj1 * bu + proj2 * bv;
    return lerpv(p, pSmooth, 0.5f);
}

struct Camera {
    Vec3 pos, target, fwd, right, up;
    float fovScaleX = 0.35f, fovScaleY = 0.35f;
    float focalDist = 2.0f;
    float apertureRadius = 0.0f;
    int width = 512, height = 512;

    static Camera autoFrame(const Vec3& bmin, const Vec3& bmax, float azDeg, float elDeg,
                            float focalMm, float fstop, int W, int H) {
        Camera c;
        c.width = W;
        c.height = H;
        float aspect = static_cast<float>(W) / static_cast<float>(std::max(1, H));
        // 36mm full-frame sensor width -> vertical sensor height = 36 / aspect (or 24mm for 3:2, square uses 36mm)
        float sensorH = 36.0f / std::max(aspect, 1.0f);
        float vfov = 2.0f * std::atan(sensorH / (2.0f * std::max(focalMm, 12.0f)));
        c.fovScaleY = std::tan(vfov * 0.5f);
        c.fovScaleX = c.fovScaleY * aspect;

        float az = azDeg * PI / 180.0f;
        float el = clampf(elDeg, -85.0f, 89.0f) * PI / 180.0f;
        Vec3 dir(std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az));
        dir = normalize(dir);

        Vec3 center = (bmin + bmax) * 0.5f;
        c.target = center;
        Vec3 worldUp = std::abs(dir.y) > 0.98f ? Vec3(0.0f, 0.0f, -1.0f) : Vec3(0.0f, 1.0f, 0.0f);
        c.fwd = -dir;
        c.right = normalize(cross(c.fwd, worldUp));
        c.up = cross(c.right, c.fwd);

        // Project all 8 bbox corners onto camera basis to solve exact distance for ~80% frame fill
        constexpr float fillTarget = 0.80f;
        float reqDist = 0.5f;
        for (int i = 0; i < 8; ++i) {
            Vec3 corner(
                (i & 1) ? bmax.x : bmin.x,
                (i & 2) ? bmax.y : bmin.y,
                (i & 4) ? bmax.z : bmin.z
            );
            Vec3 rel = corner - center;
            float px = std::abs(dot(rel, c.right));
            float py = std::abs(dot(rel, c.up));
            float pz = dot(rel, dir); // closer to camera is positive
            float dx = pz + px / (c.fovScaleX * fillTarget);
            float dy = pz + py / (c.fovScaleY * fillTarget);
            reqDist = std::max({reqDist, dx, dy});
        }

        c.pos = center + dir * reqDist;
        c.focalDist = reqDist;
        c.apertureRadius = (fstop > 0.1f) ? (0.018f / fstop) : 0.0f;
        return c;
    }

    void generateRay(float px, float py, float dofU, float dofV, Vec3& ro, Vec3& rd) const {
        float ndcX = (px / static_cast<float>(width) * 2.0f - 1.0f) * fovScaleX;
        float ndcY = (1.0f - py / static_cast<float>(height) * 2.0f) * fovScaleY;
        Vec3 dir = normalize(fwd + right * ndcX + up * ndcY);
        if (apertureRadius > 1e-6f) {
            float r = apertureRadius * std::sqrt(dofU);
            float th = 2.0f * PI * dofV;
            Vec3 offset = right * (r * std::cos(th)) + up * (r * std::sin(th));
            Vec3 focusPt = pos + dir * (focalDist / std::max(dot(dir, fwd), 0.1f));
            ro = pos + offset;
            rd = normalize(focusPt - ro);
        } else {
            ro = pos;
            rd = dir;
        }
    }

    bool projectToPixel(const Vec3& worldP, float& sx, float& sy) const {
        Vec3 rel = worldP - pos;
        float z = dot(rel, fwd);
        if (z <= 1e-5f) return false;
        float x = dot(rel, right) / (z * fovScaleX);
        float y = dot(rel, up) / (z * fovScaleY);
        sx = (x * 0.5f + 0.5f) * static_cast<float>(width);
        sy = (0.5f - y * 0.5f) * static_cast<float>(height);
        return true;
    }
};

// Euclidean distance from 2D point (px,py) to line segment (ax,ay)-(bx,by)
inline float distPointSeg2D(float px, float py, float ax, float ay, float bx, float by) {
    float vx = bx - ax, vy = by - ay;
    float wx = px - ax, wy = py - ay;
    float c1 = vx * wx + vy * wy;
    if (c1 <= 0.0f) return std::hypot(px - ax, py - ay);
    float c2 = vx * vx + vy * vy;
    if (c2 <= c1) return std::hypot(px - bx, py - by);
    float t = c1 / std::max(c2, 1e-12f);
    return std::hypot(px - (ax + t * vx), py - (ay + t * vy));
}

inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

struct TileBuffers {
    int w = 0, h = 0;
    std::vector<Vec3> beauty;
    std::vector<Vec3> albedo;
    std::vector<Vec3> normal;
    std::vector<float> depth;
    std::vector<uint8_t> hitMask;

    void resize(int w_, int h_) {
        w = w_;
        h = h_;
        size_t n = static_cast<size_t>(w) * h;
        beauty.assign(n, {0, 0, 0});
        albedo.assign(n, {0, 0, 0});
        normal.assign(n, {0, 0, 0});
        depth.assign(n, 0.0f);
        hitMask.assign(n, 0);
    }
};

// 3-pass Edge-Stopping À-Trous Wavelet Denoiser (preserves bevels, shadows, and textures)
static void denoiseATrous(TileBuffers& tb, int passes = 3) {
    static constexpr float kWeight[5] = {1.0f / 16.0f, 1.0f / 4.0f, 3.0f / 8.0f, 1.0f / 4.0f, 1.0f / 16.0f};
    std::vector<Vec3> src = tb.beauty;
    std::vector<Vec3> dst(src.size(), {0, 0, 0});

    for (int pass = 0; pass < passes; ++pass) {
        int step = 1 << pass;
        float sigmaC = 0.90f / static_cast<float>(1 << pass);
        float sigmaN = 0.14f;
        float sigmaD = 0.045f;
        float sigmaA = 0.18f;

        unsigned int nThreads = std::max(1u, std::thread::hardware_concurrency());
        std::vector<std::thread> threads;
        for (unsigned int tid = 0; tid < nThreads; ++tid) {
            threads.emplace_back([&, tid]() {
                for (int y = static_cast<int>(tid); y < tb.h; y += static_cast<int>(nThreads)) {
                    for (int x = 0; x < tb.w; ++x) {
                        size_t cIdx = static_cast<size_t>(y) * tb.w + x;
                        const Vec3& cVal = src[cIdx];
                        const Vec3& nVal = tb.normal[cIdx];
                        const Vec3& aVal = tb.albedo[cIdx];
                        float dVal = tb.depth[cIdx];
                        uint8_t mVal = tb.hitMask[cIdx];

                        Vec3 sum(0, 0, 0);
                        float wSum = 0.0f;

                        for (int dy = -2; dy <= 2; ++dy) {
                            int ny = std::max(0, std::min(tb.h - 1, y + dy * step));
                            for (int dx = -2; dx <= 2; ++dx) {
                                int nx = std::max(0, std::min(tb.w - 1, x + dx * step));
                                size_t nIdx = static_cast<size_t>(ny) * tb.w + nx;
                                if (tb.hitMask[nIdx] != mVal) continue;

                                Vec3 dc = src[nIdx] - cVal;
                                float wc = std::exp(-lengthSq(dc) / (sigmaC * sigmaC + 1e-6f));

                                Vec3 dn = tb.normal[nIdx] - nVal;
                                float wn = std::exp(-lengthSq(dn) / (sigmaN * sigmaN + 1e-6f));

                                Vec3 da = tb.albedo[nIdx] - aVal;
                                float wa = std::exp(-lengthSq(da) / (sigmaA * sigmaA + 1e-6f));

                                float dd = tb.depth[nIdx] - dVal;
                                float wd = std::exp(-(dd * dd) / (sigmaD * sigmaD + 1e-6f));

                                float w = kWeight[dx + 2] * kWeight[dy + 2] * wc * wn * wa * wd;
                                sum += src[nIdx] * w;
                                wSum += w;
                            }
                        }
                        dst[cIdx] = wSum > 1e-7f ? (sum / wSum) : cVal;
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        src.swap(dst);
    }
    tb.beauty.swap(src);
}

static ShadingPoint evalMaterialAtHit(const BVH& bvh, const Tri& tr, float bw, float bu, float bv,
                                      const Vec3& pNorm, Vec3& shadingN) {
    ShadingPoint sp;
    const Material& m = (tr.matId < bvh.mats.size()) ? bvh.mats[tr.matId] : Material{};
    sp.albedo = m.baseColor * tr.vcol;
    sp.emissive = m.emissive;
    sp.metallic = clampf(m.metallic, 0.0f, 1.0f);
    sp.roughness = clampf(m.roughness, 0.04f, 0.99f);
    sp.clearcoat = clampf(m.clearcoat, 0.0f, 1.0f);
    sp.transmission = clampf(m.transmission, 0.0f, 1.0f);
    if (m.alphaBlend() && m.alpha < 0.95f && sp.transmission < 0.05f) {
        sp.transmission = clampf(1.0f - m.alpha, 0.0f, 0.96f);
    }
    sp.ior = clampf(m.ior, 1.02f, 2.5f);

    float tu = tr.uv0[0] * bw + tr.uv1[0] * bu + tr.uv2[0] * bv;
    float tv = tr.uv0[1] * bw + tr.uv1[1] * bu + tr.uv2[1] * bv;

    bool hasBaseTex = (m.baseColorTex >= 0 && static_cast<size_t>(m.baseColorTex) < bvh.texs.size());
    if (hasBaseTex) {
        Vec3 tc;
        float ta = 1.0f;
        bvh.texs[m.baseColorTex].sample(tu, tv, tc, ta);
        sp.albedo = sp.albedo * tc;
        if (m.alphaBlend() && ta * m.alpha < 0.95f) {
            sp.transmission = std::max(sp.transmission, clampf(1.0f - ta * m.alpha, 0.0f, 0.96f));
        }
    }
    if (m.mrTex >= 0 && static_cast<size_t>(m.mrTex) < bvh.texs.size()) {
        Vec3 mr;
        float dummy = 1.0f;
        bvh.texs[m.mrTex].sample(tu, tv, mr, dummy);
        // glTF 2.0: G = roughness, B = metallic
        sp.roughness = clampf(sp.roughness * mr.y, 0.04f, 0.99f);
        sp.metallic = clampf(sp.metallic * mr.z, 0.0f, 1.0f);
    }

    // True finite-difference normal micro-bump on untextured matte/textured dielectrics
    if (!hasBaseTex && sp.roughness > 0.48f && sp.metallic < 0.25f && sp.transmission < 0.1f) {
        shadingN = applyMicroBump(shadingN, pNorm, 38.0f, 0.10f * (sp.roughness - 0.42f));
    }
    return sp;
}

static Vec3 tracePath(const BVH& bvh, const StudioRig& rig, const ClipPlane& clip,
                      Vec3 ro, Vec3 rd, int maxBounces, RNG& rng, bool clayOverride,
                      Vec3& outAlbedo, Vec3& outNormal, float& outDepth, uint8_t& outHitMask,
                      bool& outPrimaryMeshHit, bool& outPrimaryBackface) {
    Vec3 radiance(0.0f, 0.0f, 0.0f);
    Vec3 throughput(1.0f, 1.0f, 1.0f);
    float prevBsdfPdf = 0.0f;
    bool prevSpecular = true;

    outAlbedo = {0.0f, 0.0f, 0.0f};
    outNormal = {0.0f, 0.0f, 1.0f};
    outDepth = 10.0f;
    outHitMask = 0;
    outPrimaryMeshHit = false;
    outPrimaryBackface = false;

    for (int bounce = 0; bounce <= maxBounces; ++bounce) {
        float tMesh = 1e30f, bu = 0.0f, bv = 0.0f;
        int triId = -1;
        bool hitMesh = bvh.intersect(ro, rd, tMesh, triId, bu, bv, clip);

        CycloramaHit cyc = intersectCyclorama(ro, rd, hitMesh ? tMesh : 1e30f);

        // Check direct hit against area lights (hidden from primary camera rays so softboxes don't block view)
        float tLight = hitMesh ? tMesh : (cyc.hit ? cyc.t : 1e30f);
        int hitLightIdx = -1;
        if (bounce > 0) {
            for (size_t li = 0; li < rig.lights.size(); ++li) {
                float tl = 1e30f;
                if (rig.lights[li].intersect(ro, rd, tLight, tl)) {
                    tLight = tl;
                    hitLightIdx = static_cast<int>(li);
                }
            }
        }

        if (hitLightIdx >= 0) {
            const AreaLight& l = rig.lights[hitLightIdx];
            Vec3 contrib = l.radiance;
            if (!prevSpecular && prevBsdfPdf > 1e-6f) {
                float cosL = std::max(-dot(rd, l.normal), 1e-5f);
                float lightPdf = (tLight * tLight) / (l.area * cosL * static_cast<float>(rig.lights.size()));
                contrib = contrib * powerHeuristic(prevBsdfPdf, lightPdf);
            }
            if (bounce > 1) {
                float mc = maxComp(contrib * throughput);
                if (mc > 4.0f) contrib = contrib * (4.0f / mc);
            }
            radiance += throughput * contrib;
            break;
        }

        if (!hitMesh && !cyc.hit) {
            Vec3 env = rig.evalEnv(rd);
            if (bounce > 0) {
                float mc = maxComp(env * throughput);
                if (mc > 4.0f) env = env * (4.0f / mc);
            }
            radiance += throughput * env;
            if (bounce == 0) {
                outAlbedo = env;
                outNormal = -rd;
                outDepth = 10.0f;
                outHitMask = 0;
            }
            break;
        }

        Vec3 hitP, geomN, shadeN;
        ShadingPoint sp;
        bool isMeshSurface = hitMesh && (!cyc.hit || tMesh <= cyc.t);

        if (isMeshSurface) {
            const Tri& tr = bvh.tris[triId];
            float bw = 1.0f - bu - bv;
            hitP = ro + rd * tMesh;
            geomN = tr.geoN;
            shadeN = normalize(tr.n0 * bw + tr.n1 * bu + tr.n2 * bv);
            bool backFace = dot(geomN, rd) > 0.0f;
            bool isDoubleSided = (tr.matId < bvh.mats.size()) && bvh.mats[tr.matId].doubleSided();

            if (bounce == 0) {
                outPrimaryMeshHit = true;
                outPrimaryBackface = backFace && !isDoubleSided && !clip.enabled;
            }

            if (backFace) {
                geomN = -geomN;
                shadeN = -shadeN;
            } else if (dot(shadeN, geomN) < 0.0f) {
                shadeN = -shadeN;
            }

            if (clayOverride) {
                sp.albedo = {0.72f, 0.74f, 0.78f};
                sp.metallic = 0.0f;
                sp.roughness = 0.62f;
                sp.clearcoat = 0.0f;
                sp.transmission = 0.0f;
                sp.emissive = {0, 0, 0};
            } else if (clip.enabled && backFace) {
                // Distinct cross-section interior shading when cutaway slices open a solid
                sp.albedo = {0.78f, 0.34f, 0.22f};
                sp.metallic = 0.0f;
                sp.roughness = 0.55f;
            } else {
                sp = evalMaterialAtHit(bvh, tr, bw, bu, bv, hitP, shadeN);
            }

            // Smooth terminator offset for shadow & bounce origins
            hitP = offsetShadowTerminator(hitP, tr, bw, bu, bv);

            if (bounce == 0) {
                outAlbedo = sp.albedo;
                outNormal = shadeN;
                outDepth = tMesh;
                outHitMask = 1;
            }
        } else {
            hitP = cyc.p;
            geomN = cyc.n;
            shadeN = cyc.n;
            sp.albedo = rig.floorAlbedo;
            sp.roughness = rig.floorRoughness;
            sp.metallic = 0.0f;
            sp.clearcoat = 0.0f;
            sp.transmission = 0.0f;
            if (bounce == 0) {
                outAlbedo = sp.albedo;
                outNormal = shadeN;
                outDepth = cyc.t;
                outHitMask = 2;
            }
        }

        // Emissive contribution
        if (maxComp(sp.emissive) > 1e-5f) {
            radiance += throughput * sp.emissive;
        }

        Vec3 wo = -rd;
        if (dot(shadeN, wo) < 1e-4f) shadeN = geomN;
        constexpr float EPS = 2e-4f;

        // Handle thin-glass / dielectric transmission via Fresnel split
        if (!clayOverride && sp.transmission > 0.05f && rng.next() < sp.transmission) {
            float cosI = clampf(dot(wo, shadeN), 0.0f, 1.0f);
            float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
            float fr = f0 + (1.0f - f0) * std::pow(1.0f - cosI, 5.0f);
            if (rng.next() < fr) {
                rd = normalize(reflect(-wo, shadeN));
                ro = hitP + geomN * EPS;
            } else {
                // Thin-wall refractive transmission with slight roughness scatter & tint
                float eta = 1.0f / sp.ior;
                float k = 1.0f - eta * eta * (1.0f - cosI * cosI);
                Vec3 refr = k > 0.0f ? normalize(-wo * eta + shadeN * (eta * cosI - std::sqrt(k))) : -wo;
                if (sp.roughness > 0.06f) {
                    Vec3 t, b;
                    makeONB(refr, t, b);
                    Vec3 hemi = sampleCosineHemi(rng.next(), rng.next());
                    float spread = sp.roughness * sp.roughness * 0.35f;
                    refr = normalize(refr + (t * hemi.x + b * hemi.y) * spread);
                }
                throughput = throughput * lerpv(Vec3(1, 1, 1), sp.albedo, 0.35f);
                ro = hitP - geomN * EPS;
                rd = refr;
            }
            prevSpecular = true;
            prevBsdfPdf = 0.0f;
            continue;
        }

        // Next Event Estimation (NEE) — sample one rectangular softbox light with MIS
        if (!rig.lights.empty()) {
            size_t li = std::min(rig.lights.size() - 1, static_cast<size_t>(rng.next() * static_cast<float>(rig.lights.size())));
            const AreaLight& l = rig.lights[li];
            float lu = rng.next() * 2.0f - 1.0f;
            float lv = rng.next() * 2.0f - 1.0f;
            Vec3 lp = l.center + l.uAxis * lu + l.vAxis * lv;
            Vec3 toL = lp - hitP;
            float dist2 = lengthSq(toL);
            float dist = std::sqrt(dist2);
            Vec3 wi = toL / std::max(dist, 1e-6f);
            float ndl = dot(shadeN, wi);
            float cosL = -dot(wi, l.normal);

            if (ndl > 1e-4f && cosL > 1e-4f) {
                float tt, uu, vv;
                int tid;
                bool occluded = bvh.intersect(hitP + geomN * EPS, wi, tt, tid, uu, vv, clip, true, dist - 2.0f * EPS);
                if (!occluded) {
                    float bsdfPdf = 0.0f;
                    Vec3 f = evalBSDF(sp, shadeN, wo, wi, bsdfPdf);
                    float lightPdf = dist2 / (l.area * cosL * static_cast<float>(rig.lights.size()));
                    float misW = powerHeuristic(lightPdf, bsdfPdf);
                    Vec3 direct = throughput * f * l.radiance * (ndl * misW / std::max(lightPdf, 1e-6f));
                    if (bounce > 0) {
                        float mc = maxComp(direct);
                        if (mc > 4.0f) direct = direct * (4.0f / mc);
                    }
                    if (isFiniteVec(direct)) radiance += direct;
                }
            }
        }

        if (bounce == maxBounces) break;

        // Russian roulette after bounce 1
        if (bounce >= 1) {
            float pSurv = clampf(maxComp(throughput), 0.10f, 0.95f);
            if (rng.next() > pSurv) break;
            throughput = throughput / pSurv;
        }

        // Sample next direction from BSDF (Diffuse / GGX VNDF / Clearcoat)
        Vec3 tAxis, bAxis;
        makeONB(shadeN, tAxis, bAxis);
        float pCoat = sp.clearcoat > 0.01f ? (0.25f * sp.clearcoat) : 0.0f;
        float pSpec = clampf(lerpf(0.25f, 0.92f, sp.metallic), 0.15f, 0.95f) * (1.0f - pCoat);
        float sel = rng.next();

        Vec3 wi;
        if (sel < pCoat) {
            Vec3 woLocal(dot(wo, tAxis), dot(wo, bAxis), dot(wo, shadeN));
            Vec3 hLocal = sampleGGXVNDF(woLocal, 0.06f * 0.06f, rng.next(), rng.next());
            Vec3 h = normalize(tAxis * hLocal.x + bAxis * hLocal.y + shadeN * hLocal.z);
            wi = normalize(reflect(-wo, h));
        } else if (sel < pCoat + pSpec) {
            float a = sp.roughness * sp.roughness;
            Vec3 woLocal(dot(wo, tAxis), dot(wo, bAxis), dot(wo, shadeN));
            Vec3 hLocal = sampleGGXVNDF(woLocal, a, rng.next(), rng.next());
            Vec3 h = normalize(tAxis * hLocal.x + bAxis * hLocal.y + shadeN * hLocal.z);
            wi = normalize(reflect(-wo, h));
        } else {
            Vec3 lLocal = sampleCosineHemi(rng.next(), rng.next());
            wi = normalize(tAxis * lLocal.x + bAxis * lLocal.y + shadeN * lLocal.z);
        }

        float ndl = dot(shadeN, wi);
        if (ndl <= 1e-5f || dot(geomN, wi) <= 1e-5f) break;

        float bsdfPdf = 0.0f;
        Vec3 f = evalBSDF(sp, shadeN, wo, wi, bsdfPdf);
        if (bsdfPdf <= 1e-6f) break;

        Vec3 stepWeight = f * (ndl / bsdfPdf);
        float mc = maxComp(stepWeight);
        if (mc > 6.0f) stepWeight = stepWeight * (6.0f / mc);
        throughput = throughput * stepWeight;

        ro = hitP + geomN * EPS;
        rd = wi;
        prevBsdfPdf = bsdfPdf;
        prevSpecular = (sp.roughness < 0.06f);
    }

    return radiance;
}

struct TileStats {
    uint64_t totalPixels = 0;
    uint64_t meshPixels = 0;
    uint64_t backfacePixels = 0;
    uint64_t specClipPixels = 0;
    int minX = 1000000, maxX = -1;
    int minY = 1000000, maxY = -1;
    int tileW = 0, tileH = 0;
    double lumaSum = 0.0;
};

static void renderBeautyTile(const BVH& bvh, const StudioRig& rig, const Camera& cam, const ClipPlane& clip,
                             int spp, int maxBounces, bool denoise, bool clayOverride,
                             std::vector<uint8_t>& outRgb, TileStats* stats = nullptr) {
    TileBuffers tb;
    tb.resize(cam.width, cam.height);

    std::vector<TileStats> threadStats;
    unsigned int nThreads = std::max(1u, std::thread::hardware_concurrency());
    threadStats.resize(nThreads);

    std::vector<std::thread> threads;
    for (unsigned int tid = 0; tid < nThreads; ++tid) {
        threads.emplace_back([&, tid]() {
            TileStats localStats;
            for (int y = static_cast<int>(tid); y < cam.height; y += static_cast<int>(nThreads)) {
                for (int x = 0; x < cam.width; ++x) {
                    uint32_t pixSeed = hash32(static_cast<uint32_t>(y * 4099 + x * 131 + 17));
                    RNG rng(pixSeed);
                    float shiftX = rng.next();
                    float shiftY = rng.next();

                    Vec3 radSum(0, 0, 0), albSum(0, 0, 0), nrmSum(0, 0, 0);
                    float depSum = 0.0f;
                    int meshHits = 0;
                    int backHits = 0;
                    uint8_t domMask = 0;

                    for (int s = 0; s < spp; ++s) {
                        float jx, jy;
                        r2Sample(s, shiftX, shiftY, jx, jy);
                        Vec3 ro, rd;
                        cam.generateRay(static_cast<float>(x) + jx, static_cast<float>(y) + jy,
                                        rng.next(), rng.next(), ro, rd);

                        Vec3 a, n;
                        float d = 10.0f;
                        uint8_t hm = 0;
                        bool pmHit = false, pmBack = false;
                        Vec3 r = tracePath(bvh, rig, clip, ro, rd, maxBounces, rng, clayOverride,
                                           a, n, d, hm, pmHit, pmBack);
                        if (isFiniteVec(r)) radSum += r;
                        albSum += a;
                        nrmSum += n;
                        depSum += d;
                        if (pmHit) {
                            meshHits++;
                            domMask = 1;
                        } else if (domMask == 0 && hm == 2) {
                            domMask = 2;
                        }
                        if (pmBack) backHits++;
                    }

                    float invSpp = 1.0f / static_cast<float>(spp);
                    size_t idx = static_cast<size_t>(y) * cam.width + x;
                    tb.beauty[idx] = radSum * invSpp;
                    tb.albedo[idx] = albSum * invSpp;
                    tb.normal[idx] = normalize(nrmSum * invSpp);
                    tb.depth[idx] = depSum * invSpp;
                    tb.hitMask[idx] = domMask;

                    localStats.totalPixels++;
                    if (meshHits * 2 >= spp) {
                        localStats.meshPixels++;
                        localStats.minX = std::min(localStats.minX, x);
                        localStats.maxX = std::max(localStats.maxX, x);
                        localStats.minY = std::min(localStats.minY, y);
                        localStats.maxY = std::max(localStats.maxY, y);
                    }
                    if (backHits * 2 >= spp) localStats.backfacePixels++;
                }
            }
            threadStats[tid] = localStats;
        });
    }
    for (auto& th : threads) th.join();

    if (denoise && spp >= 4) {
        denoiseATrous(tb, spp >= 16 ? 3 : 2);
    }

    outRgb.resize(static_cast<size_t>(cam.width) * cam.height * 3u);
    TileStats agg;
    agg.tileW = cam.width;
    agg.tileH = cam.height;
    for (const auto& ts : threadStats) {
        agg.totalPixels += ts.totalPixels;
        agg.meshPixels += ts.meshPixels;
        agg.backfacePixels += ts.backfacePixels;
        if (ts.maxX >= 0) {
            agg.minX = std::min(agg.minX, ts.minX);
            agg.maxX = std::max(agg.maxX, ts.maxX);
            agg.minY = std::min(agg.minY, ts.minY);
            agg.maxY = std::max(agg.maxY, ts.maxY);
        }
    }

    for (size_t i = 0; i < tb.beauty.size(); ++i) {
        Vec3 c = agxToneMap(tb.beauty[i] * 1.05f);
        float lum = luma(c);
        agg.lumaSum += lum;
        if (tb.hitMask[i] == 1 && maxComp(c) > 0.985f) agg.specClipPixels++;
        outRgb[i * 3 + 0] = static_cast<uint8_t>(clampf(linearToSrgb(c.x) * 255.0f + 0.5f, 0.0f, 255.0f));
        outRgb[i * 3 + 1] = static_cast<uint8_t>(clampf(linearToSrgb(c.y) * 255.0f + 0.5f, 0.0f, 255.0f));
        outRgb[i * 3 + 2] = static_cast<uint8_t>(clampf(linearToSrgb(c.z) * 255.0f + 0.5f, 0.0f, 255.0f));
    }

    if (stats) *stats = agg;
}

// Diagnostic Tile: World Normals (linear) / Part-ID / Uniform 1px Screen-Space Wireframe / Hybrid
static void renderDiagnosticTile(const BVH& bvh, const Camera& cam, const ClipPlane& clip,
                                 const std::string& diagMode, std::vector<uint8_t>& outRgb,
                                 TileStats* stats = nullptr) {
    outRgb.resize(static_cast<size_t>(cam.width) * cam.height * 3u);
    Vec3 keyDir = normalize(Vec3(0.55f, 0.85f, 0.42f));
    Vec3 darkBg(0.055f, 0.062f, 0.080f);
    bool encodeSrgb = (diagMode != "normals");

    unsigned int nThreads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<TileStats> threadStats(nThreads);
    std::vector<std::thread> threads;

    for (unsigned int tid = 0; tid < nThreads; ++tid) {
        threads.emplace_back([&, tid]() {
            TileStats ls;
            for (int y = static_cast<int>(tid); y < cam.height; y += static_cast<int>(nThreads)) {
                for (int x = 0; x < cam.width; ++x) {
                    Vec3 acc(0, 0, 0);
                    int meshHits = 0;
                    int backHits = 0;

                    for (int sy = 0; sy < 2; ++sy) {
                        for (int sx = 0; sx < 2; ++sx) {
                            float px = static_cast<float>(x) + (sx + 0.5f) * 0.5f;
                            float py = static_cast<float>(y) + (sy + 0.5f) * 0.5f;
                            Vec3 ro, rd;
                            cam.generateRay(px, py, 0.5f, 0.5f, ro, rd);

                            float tHit = 1e30f, bu = 0, bv = 0;
                            int triId = -1;
                            if (!bvh.intersect(ro, rd, tHit, triId, bu, bv, clip)) {
                                acc += darkBg;
                                continue;
                            }
                            meshHits++;
                            const Tri& tr = bvh.tris[triId];
                            float bw = 1.0f - bu - bv;
                            Vec3 nRaw = normalize(tr.n0 * bw + tr.n1 * bu + tr.n2 * bv);
                            bool isDoubleSided = (tr.matId < bvh.mats.size()) && bvh.mats[tr.matId].doubleSided();
                            bool backFace = dot(tr.geoN, rd) > 0.0f;
                            if (backFace && !isDoubleSided && !clip.enabled) backHits++;

                            Vec3 nShade = backFace ? -nRaw : nRaw;
                            float ndl = clampf(dot(nShade, keyDir), 0.0f, 1.0f);

                            // Uniform 1px screen-space AA wireframe
                            float wire = 0.0f;
                            if (diagMode == "wire" || diagMode == "hybrid") {
                                float x0, y0, x1, y1, x2, y2;
                                if (cam.projectToPixel(tr.v0, x0, y0) &&
                                    cam.projectToPixel(tr.v0 + tr.e1, x1, y1) &&
                                    cam.projectToPixel(tr.v0 + tr.e2, x2, y2)) {
                                    float d0 = distPointSeg2D(px, py, x0, y0, x1, y1);
                                    float d1 = distPointSeg2D(px, py, x1, y1, x2, y2);
                                    float d2 = distPointSeg2D(px, py, x2, y2, x0, y0);
                                    float minD = std::min({d0, d1, d2});
                                    wire = 1.0f - smoothstep(0.42f, 1.25f, minD);
                                }
                            }

                            Vec3 col;
                            if (diagMode == "normals") {
                                if (backFace && !isDoubleSided && !clip.enabled) {
                                    // Unmistakable magenta hatch on inverted winding
                                    bool hatch = (((x + y) / 4) & 1) != 0;
                                    col = hatch ? Vec3(1.0f, 0.05f, 0.85f) : Vec3(0.45f, 0.0f, 0.35f);
                                } else {
                                    col = nRaw * 0.5f + Vec3(0.5f, 0.5f, 0.5f);
                                }
                            } else if (diagMode == "partid") {
                                Vec3 pidC = partIdColor(tr.partId);
                                col = pidC * (0.42f + 0.58f * ndl);
                            } else if (diagMode == "wire") {
                                Vec3 base = Vec3(0.08f, 0.13f, 0.21f) * (0.45f + 0.55f * ndl);
                                col = lerpv(base, Vec3(0.24f, 0.85f, 1.0f), wire * 0.80f);
                            } else {
                                // Hybrid AI diagnostic: Part-ID tinted shading + 1px AA wireframe + magenta back-face alert
                                if (backFace && !isDoubleSided && !clip.enabled) {
                                    bool hatch = (((x + y) / 4) & 1) != 0;
                                    col = hatch ? Vec3(1.0f, 0.08f, 0.82f) : Vec3(0.50f, 0.02f, 0.38f);
                                } else {
                                    Vec3 pidC = partIdColor(tr.partId);
                                    Vec3 base = pidC * (0.35f + 0.65f * ndl);
                                    col = lerpv(base, Vec3(0.92f, 0.98f, 1.0f), wire * 0.55f);
                                }
                            }
                            acc += col;
                        }
                    }

                    Vec3 c = acc * 0.25f;
                    size_t off = (static_cast<size_t>(y) * cam.width + x) * 3u;
                    if (encodeSrgb) {
                        outRgb[off + 0] = static_cast<uint8_t>(clampf(linearToSrgb(c.x) * 255.0f + 0.5f, 0.0f, 255.0f));
                        outRgb[off + 1] = static_cast<uint8_t>(clampf(linearToSrgb(c.y) * 255.0f + 0.5f, 0.0f, 255.0f));
                        outRgb[off + 2] = static_cast<uint8_t>(clampf(linearToSrgb(c.z) * 255.0f + 0.5f, 0.0f, 255.0f));
                    } else {
                        outRgb[off + 0] = static_cast<uint8_t>(clampf(c.x * 255.0f + 0.5f, 0.0f, 255.0f));
                        outRgb[off + 1] = static_cast<uint8_t>(clampf(c.y * 255.0f + 0.5f, 0.0f, 255.0f));
                        outRgb[off + 2] = static_cast<uint8_t>(clampf(c.z * 255.0f + 0.5f, 0.0f, 255.0f));
                    }
                    ls.totalPixels++;
                    if (meshHits >= 2) ls.meshPixels++;
                    if (backHits >= 2) ls.backfacePixels++;
                }
            }
            threadStats[tid] = ls;
        });
    }
    for (auto& th : threads) th.join();

    if (stats) {
        TileStats agg;
        for (const auto& ts : threadStats) {
            agg.totalPixels += ts.totalPixels;
            agg.meshPixels += ts.meshPixels;
            agg.backfacePixels += ts.backfacePixels;
        }
        *stats = agg;
    }
}

static bool loadA3DM(const std::string& path, BVH& bvh, Vec3& outMin, Vec3& outMax, float& outScale) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "ERROR: Cannot open mesh file: " << path << "\n";
        return false;
    }
    char magic[4] = {0};
    in.read(magic, 4);
    if (!in.good()) {
        std::cerr << "ERROR: Truncated mesh file\n";
        return false;
    }

    uint32_t nTris = 0;
    std::vector<Tri> rawTris;

    if (std::memcmp(magic, "A3DM", 4) == 0) {
        uint32_t ver = 0, nMats = 0, nTexs = 0, flags = 0;
        in.read(reinterpret_cast<char*>(&ver), 4);
        in.read(reinterpret_cast<char*>(&nTris), 4);
        in.read(reinterpret_cast<char*>(&nMats), 4);
        in.read(reinterpret_cast<char*>(&nTexs), 4);
        in.read(reinterpret_cast<char*>(&flags), 4);
        if (!in.good() || ver != 2) {
            std::cerr << "ERROR: Unsupported A3DM version: " << ver << "\n";
            return false;
        }
        bvh.texs.resize(nTexs);
        for (uint32_t i = 0; i < nTexs; ++i) {
            uint32_t w = 0, h = 0, ch = 0, isSrgb = 1;
            in.read(reinterpret_cast<char*>(&w), 4);
            in.read(reinterpret_cast<char*>(&h), 4);
            in.read(reinterpret_cast<char*>(&ch), 4);
            in.read(reinterpret_cast<char*>(&isSrgb), 4);
            if (!in.good() || ch != 4 || w > 8192 || h > 8192) {
                std::cerr << "ERROR: Invalid texture entry " << i << "\n";
                return false;
            }
            bvh.texs[i].w = w;
            bvh.texs[i].h = h;
            bvh.texs[i].isSrgb = (isSrgb != 0);
            bvh.texs[i].rgba.resize(static_cast<size_t>(w) * h * 4u);
            in.read(reinterpret_cast<char*>(bvh.texs[i].rgba.data()), static_cast<std::streamsize>(bvh.texs[i].rgba.size()));
            if (!in.good()) return false;
        }
        bvh.mats.resize(nMats);
        for (uint32_t i = 0; i < nMats; ++i) {
            uint32_t raw[16];
            in.read(reinterpret_cast<char*>(raw), sizeof(raw));
            if (!in.good()) return false;
            auto f = [&](int k) {
                float val;
                std::memcpy(&val, &raw[k], 4);
                return val;
            };
            Material& m = bvh.mats[i];
            m.baseColor = {f(0), f(1), f(2)};
            m.alpha = f(3);
            m.emissive = {f(4), f(5), f(6)};
            m.metallic = f(7);
            m.roughness = f(8);
            m.transmission = f(9);
            m.ior = f(10);
            m.clearcoat = f(11);
            std::memcpy(&m.baseColorTex, &raw[12], 4);
            std::memcpy(&m.mrTex, &raw[13], 4);
            m.flags = raw[14];
            m.alphaCutoff = f(15);
        }
        rawTris.resize(nTris);
        for (uint32_t i = 0; i < nTris; ++i) {
            uint32_t raw[29];
            in.read(reinterpret_cast<char*>(raw), sizeof(raw));
            if (!in.good()) return false;
            auto f = [&](int k) {
                float val;
                std::memcpy(&val, &raw[k], 4);
                return val;
            };
            Tri& t = rawTris[i];
            Vec3 v0{f(0), f(1), f(2)};
            Vec3 v1{f(3), f(4), f(5)};
            Vec3 v2{f(6), f(7), f(8)};
            t.v0 = v0;
            t.e1 = v1 - v0;
            t.e2 = v2 - v0;
            t.n0 = normalize({f(9), f(10), f(11)});
            t.n1 = normalize({f(12), f(13), f(14)});
            t.n2 = normalize({f(15), f(16), f(17)});
            t.uv0[0] = f(18); t.uv0[1] = f(19);
            t.uv1[0] = f(20); t.uv1[1] = f(21);
            t.uv2[0] = f(22); t.uv2[1] = f(23);
            t.vcol = {f(24), f(25), f(26)};
            t.matId = raw[27];
            t.partId = raw[28];
        }
    } else {
        // Legacy v1 binary format backwards compatibility
        std::memcpy(&nTris, magic, 4);
        rawTris.resize(nTris);
        bvh.mats.resize(nTris);
        for (uint32_t i = 0; i < nTris; ++i) {
            float buf[23];
            in.read(reinterpret_cast<char*>(buf), sizeof(buf));
            if (!in.good()) return false;
            Tri& t = rawTris[i];
            Vec3 v0{buf[0], buf[1], buf[2]};
            Vec3 v1{buf[3], buf[4], buf[5]};
            Vec3 v2{buf[6], buf[7], buf[8]};
            t.v0 = v0;
            t.e1 = v1 - v0;
            t.e2 = v2 - v0;
            t.n0 = normalize({buf[9], buf[10], buf[11]});
            t.n1 = normalize({buf[12], buf[13], buf[14]});
            t.n2 = normalize({buf[15], buf[16], buf[17]});
            t.matId = i;
            t.partId = 0;
            bvh.mats[i].baseColor = {buf[18], buf[19], buf[20]};
            bvh.mats[i].metallic = buf[21];
            bvh.mats[i].roughness = buf[22];
        }
    }

    if (bvh.mats.empty()) bvh.mats.push_back(Material{});

    // Compute world bounds & skip non-finite / zero-area degenerate triangles
    outMin = Vec3(1e30f, 1e30f, 1e30f);
    outMax = Vec3(-1e30f, -1e30f, -1e30f);
    std::vector<Tri> validTris;
    validTris.reserve(rawTris.size());

    for (auto& t : rawTris) {
        Vec3 v1 = t.v0 + t.e1;
        Vec3 v2 = t.v0 + t.e2;
        if (!isFiniteVec(t.v0) || !isFiniteVec(v1) || !isFiniteVec(v2)) continue;
        Vec3 gn = cross(t.e1, t.e2);
        if (lengthSq(gn) < 1e-24f) continue;
        t.geoN = normalize(gn);
        outMin = vmin(outMin, vmin(t.v0, vmin(v1, v2)));
        outMax = vmax(outMax, vmax(t.v0, vmax(v1, v2)));
        validTris.push_back(t);
    }

    if (validTris.empty()) {
        outMin = Vec3(-0.5f, 0.0f, -0.5f);
        outMax = Vec3(0.5f, 1.0f, 0.5f);
        outScale = 1.0f;
        return true;
    }

    Vec3 size = outMax - outMin;
    outScale = std::max({size.x, size.y, size.z, 1e-6f});
    Vec3 origin((outMin.x + outMax.x) * 0.5f, outMin.y, (outMin.z + outMax.z) * 0.5f);
    float invScale = 1.0f / outScale;

    bvh.tris.reserve(validTris.size());
    bvh.idx.reserve(validTris.size());
    for (size_t i = 0; i < validTris.size(); ++i) {
        Tri t = validTris[i];
        t.v0 = (t.v0 - origin) * invScale;
        t.e1 = t.e1 * invScale;
        t.e2 = t.e2 * invScale;
        Vec3 v1 = t.v0 + t.e1;
        Vec3 v2 = t.v0 + t.e2;
        t.c = (t.v0 + v1 + v2) * (1.0f / 3.0f);
        t.bmin = vmin(t.v0, vmin(v1, v2));
        t.bmax = vmax(t.v0, vmax(v1, v2));
        bvh.tris.push_back(t);
        bvh.idx.push_back(static_cast<int>(i));
    }

    bvh.build(0, static_cast<int>(bvh.tris.size()));
    return true;
}

static bool writePPM(const std::string& path, int W, int H, const std::vector<uint8_t>& rgb) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "P6\n" << W << " " << H << "\n255\n";
    out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return out.good();
}

static void blitTile(std::vector<uint8_t>& canvas, int cw, int dstX, int dstY,
                     const std::vector<uint8_t>& tile, int tw, int th) {
    for (int y = 0; y < th; ++y) {
        const uint8_t* srcRow = tile.data() + static_cast<size_t>(y) * tw * 3u;
        uint8_t* dstRow = canvas.data() + (static_cast<size_t>(dstY + y) * cw + static_cast<size_t>(dstX)) * 3u;
        std::memcpy(dstRow, srcRow, static_cast<size_t>(tw) * 3u);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: aether3d_rt <mesh.bin> <out.ppm> [--mode sheet|hero|turnaround|classic] "
                  << "[--preset draft|studio|hero] [--spp N] [--size PX] [--lighting NAME] [--hdr PATH] "
                  << "[--camera AZ,EL] [--focal MM] [--dof FSTOP] [--clip-plane x|y|z=VAL|mid] "
                  << "[--diag-mode hybrid|normals|partid|wire] [--metrics-out FILE.json]\n";
        return 1;
    }

    std::string meshPath = argv[1];
    std::string outPath = argv[2];
    std::string mode = "sheet";
    std::string preset = "studio";
    std::string lighting = "studio_soft";
    std::string hdrPath;
    std::string diagMode = "hybrid";
    std::string metricsPath;
    std::string clipSpec;
    int sppOverride = -1;
    int sizeOverride = -1, widthOverride = -1, heightOverride = -1;
    float camAz = 38.0f, camEl = 26.0f;
    float focalMm = 50.0f;
    float dofFstop = 0.0f;

    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        auto nextVal = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (a == "--mode") mode = nextVal();
        else if (a == "--preset") preset = nextVal();
        else if (a == "--lighting") lighting = nextVal();
        else if (a == "--hdr") hdrPath = nextVal();
        else if (a == "--diag-mode") diagMode = nextVal();
        else if (a == "--metrics-out") metricsPath = nextVal();
        else if (a == "--clip-plane") clipSpec = nextVal();
        else if (a == "--spp") sppOverride = std::atoi(nextVal().c_str());
        else if (a == "--size") sizeOverride = std::atoi(nextVal().c_str());
        else if (a == "--width") widthOverride = std::atoi(nextVal().c_str());
        else if (a == "--height") heightOverride = std::atoi(nextVal().c_str());
        else if (a == "--focal") focalMm = std::strtof(nextVal().c_str(), nullptr);
        else if (a == "--dof") dofFstop = std::strtof(nextVal().c_str(), nullptr);
        else if (a == "--camera") {
            std::string cv = nextVal();
            auto comma = cv.find(',');
            if (comma != std::string::npos) {
                camAz = std::strtof(cv.substr(0, comma).c_str(), nullptr);
                camEl = std::strtof(cv.substr(comma + 1).c_str(), nullptr);
            }
        }
    }

    int tileSz = 480;
    int spp = 16;
    int maxBounces = 3;
    bool denoise = true;
    if (preset == "draft") {
        tileSz = 320; spp = 4; maxBounces = 2; denoise = true;
    } else if (preset == "hero") {
        tileSz = (mode == "hero") ? 960 : 600; spp = 48; maxBounces = 4; denoise = true;
    } else {
        tileSz = (mode == "hero") ? 640 : 480; spp = 16; maxBounces = 3; denoise = true;
    }
    if (sppOverride > 0) spp = std::max(1, sppOverride);
    if (sizeOverride > 0) tileSz = std::max(64, std::min(2048, sizeOverride));

    auto t0 = std::chrono::steady_clock::now();

    BVH bvh;
    Vec3 worldMin, worldMax;
    float worldScale = 1.0f;
    if (!loadA3DM(meshPath, bvh, worldMin, worldMax, worldScale)) return 2;

    Vec3 worldOrigin((worldMin.x + worldMax.x) * 0.5f, worldMin.y, (worldMin.z + worldMax.z) * 0.5f);
    Vec3 normMin = (worldMin - worldOrigin) / worldScale;
    Vec3 normMax = (worldMax - worldOrigin) / worldScale;

    ClipPlane clip;
    if (!clipSpec.empty()) {
        auto eq = clipSpec.find('=');
        if (eq != std::string::npos && eq >= 1) {
            char ax = clipSpec[0];
            std::string vs = clipSpec.substr(eq + 1);
            clip.enabled = true;
            if (ax == 'x' || ax == 'X') clip.axis = 0;
            else if (ax == 'y' || ax == 'Y') clip.axis = 1;
            else clip.axis = 2;
            clip.sign = (clipSpec.size() > 1 && clipSpec[1] == '-') ? -1.0f : 1.0f;
            if (vs == "mid") {
                clip.valueNorm = 0.5f * (normMin[clip.axis] + normMax[clip.axis]);
            } else {
                float wVal = std::strtof(vs.c_str(), nullptr);
                clip.valueNorm = (wVal - worldOrigin[clip.axis]) / worldScale;
            }
        }
    }

    StudioRig rig = StudioRig::build(lighting);
    if (!hdrPath.empty()) {
        if (!rig.hdr.loadHDR(hdrPath)) {
            std::cerr << "WARNING: Failed to load HDRI '" << hdrPath << "', falling back to studio rig.\n";
        }
    }

    int outW = (widthOverride > 0) ? std::max(64, std::min(3840, widthOverride)) : tileSz;
    int outH = (heightOverride > 0) ? std::max(64, std::min(2160, heightOverride)) : tileSz;
    std::vector<uint8_t> finalRgb;
    TileStats mainStats;

    if (mode == "hero") {
        Camera cam = Camera::autoFrame(normMin, normMax, camAz, camEl, focalMm, dofFstop, outW, outH);
        renderBeautyTile(bvh, rig, cam, clip, spp, maxBounces, denoise, false, finalRgb, &mainStats);
    } else if (mode == "turnaround") {
        outW = tileSz * 4;
        outH = tileSz;
        finalRgb.assign(static_cast<size_t>(outW) * outH * 3u, 0);
        const float azs[4] = {camAz, camAz + 90.0f, camAz + 180.0f, camAz + 270.0f};
        const float els[4] = {camEl, camEl, camEl, 55.0f};
        for (int i = 0; i < 4; ++i) {
            Camera cam = Camera::autoFrame(normMin, normMax, azs[i], els[i], focalMm, 0.0f, tileSz, tileSz);
            std::vector<uint8_t> tile;
            TileStats ts;
            renderBeautyTile(bvh, rig, cam, clip, spp, maxBounces, denoise, false, tile, &ts);
            blitTile(finalRgb, outW, i * tileSz, 0, tile, tileSz, tileSz);
            if (i == 0) mainStats = ts;
        }
    } else if (mode == "classic") {
        outW = tileSz * 4;
        outH = tileSz;
        finalRgb.assign(static_cast<size_t>(outW) * outH * 3u, 0);
        Camera cam = Camera::autoFrame(normMin, normMax, camAz, camEl, focalMm, 0.0f, tileSz, tileSz);
        std::vector<uint8_t> t0rgb, t1rgb, t2rgb, t3rgb;
        TileStats s0, s1;
        renderBeautyTile(bvh, rig, cam, clip, spp, maxBounces, denoise, false, t0rgb, &s0);
        renderDiagnosticTile(bvh, cam, clip, "normals", t1rgb, &s1);
        renderDiagnosticTile(bvh, cam, clip, "wire", t2rgb, nullptr);
        renderBeautyTile(bvh, rig, cam, clip, std::max(4, spp / 2), 2, denoise, true, t3rgb, nullptr);
        blitTile(finalRgb, outW, 0 * tileSz, 0, t0rgb, tileSz, tileSz);
        blitTile(finalRgb, outW, 1 * tileSz, 0, t1rgb, tileSz, tileSz);
        blitTile(finalRgb, outW, 2 * tileSz, 0, t2rgb, tileSz, tileSz);
        blitTile(finalRgb, outW, 3 * tileSz, 0, t3rgb, tileSz, tileSz);
        mainStats = s0;
        mainStats.backfacePixels = s1.backfacePixels;
    } else {
        // Default: AI Multi-Angle Inspection Sheet (Front 3/4, Rear 3/4, Top/Cutaway, Diagnostics)
        outW = tileSz * 4;
        outH = tileSz;
        finalRgb.assign(static_cast<size_t>(outW) * outH * 3u, 0);
        Camera cFront = Camera::autoFrame(normMin, normMax, camAz, camEl, focalMm, 0.0f, tileSz, tileSz);
        Camera cRear = Camera::autoFrame(normMin, normMax, camAz + 180.0f, camEl, focalMm, 0.0f, tileSz, tileSz);
        Camera cTop = Camera::autoFrame(normMin, normMax, clip.enabled ? (camAz + 90.0f) : camAz,
                                        clip.enabled ? 18.0f : 72.0f, focalMm, 0.0f, tileSz, tileSz);

        std::vector<uint8_t> tFront, tRear, tTop, tDiag;
        TileStats sFront, sRear, sDiag;
        ClipPlane noClip;
        renderBeautyTile(bvh, rig, cFront, noClip, spp, maxBounces, denoise, false, tFront, &sFront);
        renderBeautyTile(bvh, rig, cRear, noClip, std::max(4, spp / 2), maxBounces, denoise, false, tRear, &sRear);
        renderBeautyTile(bvh, rig, cTop, clip, std::max(4, spp / 2), maxBounces, denoise, false, tTop, nullptr);
        renderDiagnosticTile(bvh, cFront, noClip, diagMode, tDiag, &sDiag);

        blitTile(finalRgb, outW, 0 * tileSz, 0, tFront, tileSz, tileSz);
        blitTile(finalRgb, outW, 1 * tileSz, 0, tRear, tileSz, tileSz);
        blitTile(finalRgb, outW, 2 * tileSz, 0, tTop, tileSz, tileSz);
        blitTile(finalRgb, outW, 3 * tileSz, 0, tDiag, tileSz, tileSz);

        mainStats = sFront;
        mainStats.backfacePixels = std::max(sFront.backfacePixels, sRear.backfacePixels);
        mainStats.backfacePixels = std::max(mainStats.backfacePixels, sDiag.backfacePixels);
    }

    if (!writePPM(outPath, outW, outH, finalRgb)) {
        std::cerr << "ERROR: Failed to write output PPM: " << outPath << "\n";
        return 3;
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (!metricsPath.empty()) {
        double frameCov = mainStats.totalPixels > 0
            ? (100.0 * static_cast<double>(mainStats.meshPixels) / static_cast<double>(mainStats.totalPixels))
            : 0.0;
        double backPct = mainStats.meshPixels > 0
            ? (100.0 * static_cast<double>(mainStats.backfacePixels) / static_cast<double>(mainStats.meshPixels))
            : 0.0;
        double clipPct = mainStats.meshPixels > 0
            ? (100.0 * static_cast<double>(mainStats.specClipPixels) / static_cast<double>(mainStats.meshPixels))
            : 0.0;
        double meanLum = mainStats.totalPixels > 0
            ? (mainStats.lumaSum / static_cast<double>(mainStats.totalPixels))
            : 0.0;
        double bboxSpanPct = 0.0;
        if (mainStats.maxX >= 0 && mainStats.tileW > 0 && mainStats.tileH > 0) {
            double spanW = 100.0 * static_cast<double>(mainStats.maxX - mainStats.minX + 1) / static_cast<double>(mainStats.tileW);
            double spanH = 100.0 * static_cast<double>(mainStats.maxY - mainStats.minY + 1) / static_cast<double>(mainStats.tileH);
            bboxSpanPct = std::max(spanW, spanH);
        }

        Vec3 sz = worldMax - worldMin;
        std::ofstream mf(metricsPath);
        mf << std::fixed << std::setprecision(4);
        mf << "{\n"
           << "  \"empty_scene\": " << (bvh.tris.empty() ? "true" : "false") << ",\n"
           << "  \"tris_rendered\": " << bvh.tris.size() << ",\n"
           << "  \"bvh_nodes\": " << bvh.nodes.size() << ",\n"
           << "  \"mode\": \"" << mode << "\",\n"
           << "  \"preset\": \"" << preset << "\",\n"
           << "  \"lighting\": \"" << lighting << "\",\n"
           << "  \"spp\": " << spp << ",\n"
           << "  \"width\": " << outW << ",\n"
           << "  \"height\": " << outH << ",\n"
           << "  \"render_ms\": " << ms << ",\n"
           << "  \"frame_coverage_pct\": " << frameCov << ",\n"
           << "  \"bbox_span_pct\": " << bboxSpanPct << ",\n"
           << "  \"backface_pixel_pct\": " << backPct << ",\n"
           << "  \"specular_clip_pct\": " << clipPct << ",\n"
           << "  \"mean_luminance\": " << meanLum << ",\n"
           << "  \"bbox_min\": [" << worldMin.x << ", " << worldMin.y << ", " << worldMin.z << "],\n"
           << "  \"bbox_max\": [" << worldMax.x << ", " << worldMax.y << ", " << worldMax.z << "],\n"
           << "  \"size_world\": [" << sz.x << ", " << sz.y << ", " << sz.z << "]\n"
           << "}\n";
    }
    return 0;
}
