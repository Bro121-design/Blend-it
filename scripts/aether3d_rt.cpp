// Blend It v5.0 — High-Performance Zero-GPU C++17 Studio Path Tracer, Wide SIMD BVH4,
// Full Shadow Engine (All-Light NEE, Colored Glass Shadows, HDRI CDF, Shadow Catcher),
// Albedo-Demodulated À-Trous Denoiser & Batch Frame Streamer

#include <algorithm>
#include <array>
#include <atomic>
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
#ifdef A3D_USE_ZLIB
#include <zlib.h>
#endif

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <immintrin.h>
#define A3D_USE_SSE2 1
#else
#define A3D_USE_SSE2 0
#endif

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

// Fast exp(-x) for x >= 0 (used in À-Trous denoiser; ~5x faster than std::exp)
inline float fastExpNeg(float x) {
    if (x >= 16.0f) return 0.0f;
    float d = 1.0f + x * (1.0f + x * (0.5f + x * (0.1666667f + x * 0.0416667f)));
    return 1.0f / d;
}

// Wächter & Binder (Ray Tracing Gems Ch. 6) adaptive self-intersection ray origin offset
inline Vec3 offsetRay(const Vec3& p, const Vec3& n) {
    constexpr float origin = 1.0f / 32.0f;
    constexpr float floatScale = 1.0f / 65536.0f;
    constexpr float intScale = 256.0f;
    auto shiftCoord = [&](float coord, float nComp) -> float {
        int32_t of = static_cast<int32_t>(intScale * nComp);
        int32_t bits;
        std::memcpy(&bits, &coord, 4);
        bits += (coord < 0.0f ? -of : of);
        float p_i;
        std::memcpy(&p_i, &bits, 4);
        return std::abs(coord) < origin ? (coord + floatScale * nComp) : p_i;
    };
    return Vec3(shiftCoord(p.x, n.x), shiftCoord(p.y, n.y), shiftCoord(p.z, n.z));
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

// Blender-style AgX Tone Mapping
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
    auto punch = [](float v) { return std::pow(clampf(v, 0.0f, 1.0f), 1.12f); };
    curved = Vec3(punch(curved.x), punch(curved.y), punch(curved.z));
    float lum = luma(curved);
    curved = lerpv(Vec3(lum, lum, lum), curved, 1.08f);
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
    float x = shiftX + a1 * (idx + 1);
    float y = shiftY + a2 * (idx + 1);
    u = x - std::floor(x);
    v = y - std::floor(y);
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
    bool isTransparentShadow() const {
        return alphaMask() || alphaBlend() || transmission > 0.05f;
    }
};

// Hot triangle geometry (48 bytes, preordered contiguously in BVH leaf order)
struct alignas(16) HotTri {
    Vec3 v0;
    uint32_t matId = 0;
    Vec3 e1;
    uint32_t attribIdx = 0;
    Vec3 e2;
    uint32_t matFlags = 0; // bit0: alphaMask, bit1: transShadow
};

// Cold shading attributes (only touched on final closest hit or alpha-mask test)
struct TriAttrib {
    Vec3 n0, n1, n2;
    Vec3 geoN;
    float uv0[2], uv1[2], uv2[2];
    Vec3 vcol{1.0f, 1.0f, 1.0f};
    uint32_t matId = 0;
    uint32_t partId = 0;
};

struct BuildTri {
    Vec3 v0, e1, e2;
    TriAttrib attr;
    Vec3 c, bmin, bmax;
};

struct ClipPlane {
    bool enabled = false;
    int axis = 0; // 0=x, 1=y, 2=z
    float valueNorm = 0.0f;
    float sign = 1.0f;
    bool isClipped(const Vec3& p) const {
        if (!enabled) return false;
        return (p[axis] - valueNorm) * sign > 0.0f;
    }
};

struct BVH2Node {
    Vec3 bmin, bmax;
    int left = -1, right = -1, start = 0, count = 0;
};

// 4-wide SoA BVH4 node (128 bytes = 2 cache lines) for SSE2/AVX2 4-box SIMD traversal
struct alignas(64) BVH4Node {
    float minX[4], maxX[4];
    float minY[4], maxY[4];
    float minZ[4], maxZ[4];
    int32_t child[4]; // internal BVH4Node index (when count[k]==0 && child[k]>=0) or leaf start (when count[k]>0)
    int32_t count[4]; // >0 for leaf, 0 for internal/empty
};

struct BVH {
    std::vector<HotTri> hotTris;
    std::vector<TriAttrib> attribs;
    std::vector<BVH4Node> nodes4;
    std::vector<Material> mats;
    std::vector<Texture> texs;
    Vec3 rootMin{1e30f, 1e30f, 1e30f}, rootMax{-1e30f, -1e30f, -1e30f};
    bool hasTransparentMats = false;

    static float boxArea(const Vec3& bmin, const Vec3& bmax) {
        Vec3 e = vmax(bmax - bmin, Vec3(0.0f, 0.0f, 0.0f));
        return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }

    int buildBVH2(const std::vector<BuildTri>& btris, std::vector<int>& idx, std::vector<BVH2Node>& nodes2,
                  int start, int count) {
        int nid = static_cast<int>(nodes2.size());
        nodes2.push_back({});
        Vec3 bmin(1e30f, 1e30f, 1e30f), bmax(-1e30f, -1e30f, -1e30f);
        Vec3 cmin(1e30f, 1e30f, 1e30f), cmax(-1e30f, -1e30f, -1e30f);
        for (int i = 0; i < count; ++i) {
            const BuildTri& t = btris[idx[start + i]];
            bmin = vmin(bmin, t.bmin);
            bmax = vmax(bmax, t.bmax);
            cmin = vmin(cmin, t.c);
            cmax = vmax(cmax, t.c);
        }
        nodes2[nid].bmin = bmin;
        nodes2[nid].bmax = bmax;
        if (count <= 4) {
            nodes2[nid].start = start;
            nodes2[nid].count = count;
            return nid;
        }

        int mid = start + count / 2;
        bool usedSah = false;

        if (count > 12) {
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
                    const BuildTri& t = btris[idx[start + i]];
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
                    [&](int ti) { return btris[ti].c[bestAxis] < splitPos; });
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
                [&](int a, int b) { return btris[a].c[axis] < btris[b].c[axis]; });
        }

        int l = buildBVH2(btris, idx, nodes2, start, mid - start);
        int r = buildBVH2(btris, idx, nodes2, mid, start + count - mid);
        nodes2[nid].left = l;
        nodes2[nid].right = r;
        return nid;
    }

    int collapseToBVH4(const std::vector<BVH2Node>& nodes2, int n2Idx) {
        int id4 = static_cast<int>(nodes4.size());
        nodes4.push_back({});

        // Gather up to 4 children by greedily expanding the largest internal child
        int c2[4];
        int nCh = 0;
        if (nodes2[n2Idx].count > 0) {
            c2[nCh++] = n2Idx;
        } else {
            c2[nCh++] = nodes2[n2Idx].left;
            c2[nCh++] = nodes2[n2Idx].right;
            while (nCh < 4) {
                int bestIdx = -1;
                float bestArea = -1.0f;
                for (int i = 0; i < nCh; ++i) {
                    if (nodes2[c2[i]].count == 0) {
                        float a = boxArea(nodes2[c2[i]].bmin, nodes2[c2[i]].bmax);
                        if (a > bestArea) {
                            bestArea = a;
                            bestIdx = i;
                        }
                    }
                }
                if (bestIdx < 0) break;
                int expNode = c2[bestIdx];
                c2[bestIdx] = nodes2[expNode].left;
                c2[nCh++] = nodes2[expNode].right;
            }
        }

        BVH4Node node;
        for (int k = 0; k < 4; ++k) {
            if (k < nCh) {
                const BVH2Node& cn = nodes2[c2[k]];
                node.minX[k] = cn.bmin.x; node.maxX[k] = cn.bmax.x;
                node.minY[k] = cn.bmin.y; node.maxY[k] = cn.bmax.y;
                node.minZ[k] = cn.bmin.z; node.maxZ[k] = cn.bmax.z;
                if (cn.count > 0) {
                    node.child[k] = cn.start;
                    node.count[k] = cn.count;
                } else {
                    node.count[k] = 0;
                    node.child[k] = -1; // filled below after recursion
                }
            } else {
                node.minX[k] = 1e30f; node.maxX[k] = -1e30f;
                node.minY[k] = 1e30f; node.maxY[k] = -1e30f;
                node.minZ[k] = 1e30f; node.maxZ[k] = -1e30f;
                node.child[k] = -1;
                node.count[k] = 0;
            }
        }
        nodes4[id4] = node;

        for (int k = 0; k < nCh; ++k) {
            if (nodes2[c2[k]].count == 0) {
                int sub = collapseToBVH4(nodes2, c2[k]);
                nodes4[id4].child[k] = sub;
            }
        }
        return id4;
    }

    void buildFromTriangles(const std::vector<BuildTri>& btris) {
        hotTris.clear();
        attribs.clear();
        nodes4.clear();
        hasTransparentMats = false;
        for (const auto& m : mats) {
            if (m.isTransparentShadow()) hasTransparentMats = true;
        }
        if (btris.empty()) return;

        std::vector<int> idx(btris.size());
        for (size_t i = 0; i < btris.size(); ++i) idx[i] = static_cast<int>(i);

        std::vector<BVH2Node> nodes2;
        nodes2.reserve(btris.size() * 2);
        buildBVH2(btris, idx, nodes2, 0, static_cast<int>(btris.size()));
        rootMin = nodes2[0].bmin;
        rootMax = nodes2[0].bmax;

        // Preorder triangles in leaf order for zero-indirection cache-friendly traversal
        hotTris.resize(btris.size());
        attribs.resize(btris.size());
        for (size_t i = 0; i < btris.size(); ++i) {
            const BuildTri& bt = btris[idx[i]];
            HotTri& ht = hotTris[i];
            ht.v0 = bt.v0;
            ht.e1 = bt.e1;
            ht.e2 = bt.e2;
            ht.matId = bt.attr.matId;
            ht.attribIdx = static_cast<uint32_t>(i);
            uint32_t mf = 0;
            if (ht.matId < mats.size()) {
                if (mats[ht.matId].alphaMask()) mf |= 1u;
                if (mats[ht.matId].isTransparentShadow()) mf |= 2u;
            }
            ht.matFlags = mf;
            attribs[i] = bt.attr;
        }

        nodes4.reserve(nodes2.size() / 2 + 16);
        collapseToBVH4(nodes2, 0);
    }

    static inline bool hitRootAABB(const Vec3& ro, const Vec3& invD, const Vec3& bmin, const Vec3& bmax, float tmax) {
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
        return tmax >= std::max(0.0f, tmin);
    }

    static inline int intersect4AABBs(const BVH4Node& n, const Vec3& ro, const Vec3& invD,
                                      float maxT, float outDists[4]) {
#if A3D_USE_SSE2
        __m128 roX = _mm_set1_ps(ro.x), roY = _mm_set1_ps(ro.y), roZ = _mm_set1_ps(ro.z);
        __m128 iX = _mm_set1_ps(invD.x), iY = _mm_set1_ps(invD.y), iZ = _mm_set1_ps(invD.z);

        __m128 tx1 = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(n.minX), roX), iX);
        __m128 tx2 = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(n.maxX), roX), iX);
        __m128 tmin = _mm_min_ps(tx1, tx2);
        __m128 tmax = _mm_max_ps(tx1, tx2);

        __m128 ty1 = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(n.minY), roY), iY);
        __m128 ty2 = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(n.maxY), roY), iY);
        tmin = _mm_max_ps(tmin, _mm_min_ps(ty1, ty2));
        tmax = _mm_min_ps(tmax, _mm_max_ps(ty1, ty2));

        __m128 tz1 = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(n.minZ), roZ), iZ);
        __m128 tz2 = _mm_mul_ps(_mm_sub_ps(_mm_load_ps(n.maxZ), roZ), iZ);
        tmin = _mm_max_ps(tmin, _mm_min_ps(tz1, tz2));
        tmax = _mm_min_ps(tmax, _mm_max_ps(tz1, tz2));

        tmin = _mm_max_ps(tmin, _mm_setzero_ps());
        __m128 tMaxV = _mm_set1_ps(maxT);
        __m128 hitMask = _mm_and_ps(_mm_cmple_ps(tmin, tmax), _mm_cmplt_ps(tmin, tMaxV));
        _mm_storeu_ps(outDists, tmin);
        return _mm_movemask_ps(hitMask);
#else
        int mask = 0;
        for (int k = 0; k < 4; ++k) {
            float t1 = (n.minX[k] - ro.x) * invD.x, t2 = (n.maxX[k] - ro.x) * invD.x;
            float tmin = std::min(t1, t2);
            float tmax = std::max(t1, t2);
            t1 = (n.minY[k] - ro.y) * invD.y; t2 = (n.maxY[k] - ro.y) * invD.y;
            tmin = std::max(tmin, std::min(t1, t2));
            tmax = std::min(tmax, std::max(t1, t2));
            t1 = (n.minZ[k] - ro.z) * invD.z; t2 = (n.maxZ[k] - ro.z) * invD.z;
            tmin = std::max(tmin, std::min(t1, t2));
            tmax = std::min(tmax, std::max(t1, t2));
            tmin = std::max(0.0f, tmin);
            outDists[k] = tmin;
            if (tmin <= tmax && tmin < maxT) mask |= (1 << k);
        }
        return mask;
#endif
    }

    bool evalAlphaMaskPass(const HotTri& t, float u, float v) const {
        const Material& m = mats[t.matId];
        float a = m.alpha;
        if (m.baseColorTex >= 0 && static_cast<size_t>(m.baseColorTex) < texs.size()) {
            const TriAttrib& at = attribs[t.attribIdx];
            float bw = 1.0f - u - v;
            float tu = at.uv0[0] * bw + at.uv1[0] * u + at.uv2[0] * v;
            float tvv = at.uv0[1] * bw + at.uv1[1] * u + at.uv2[1] * v;
            Vec3 dummy;
            float ta = 1.0f;
            texs[m.baseColorTex].sample(tu, tvv, dummy, ta);
            a *= ta;
        }
        return a >= m.alphaCutoff;
    }

    // Closest-hit BVH4 SIMD intersection
    bool intersect(const Vec3& ro, const Vec3& rd, float& outT, int& outTri, float& outU, float& outV,
                   const ClipPlane& clip, float maxT = 1e30f) const {
        if (nodes4.empty()) return false;
        Vec3 invD(
            1.0f / (std::abs(rd.x) < 1e-8f ? std::copysign(1e-8f, rd.x) : rd.x),
            1.0f / (std::abs(rd.y) < 1e-8f ? std::copysign(1e-8f, rd.y) : rd.y),
            1.0f / (std::abs(rd.z) < 1e-8f ? std::copysign(1e-8f, rd.z) : rd.z)
        );
        if (!hitRootAABB(ro, invD, rootMin, rootMax, maxT)) return false;

        int stackNode[128];
        float stackDist[128];
        int sp = 0;
        stackNode[sp] = 0;
        stackDist[sp] = 0.0f;
        sp++;

        bool hit = false;
        outT = maxT;
        constexpr float TMIN = 1e-5f;

        while (sp > 0) {
            --sp;
            if (stackDist[sp] >= outT) continue;
            const BVH4Node& n = nodes4[stackNode[sp]];

            float dists[4];
            int mask = intersect4AABBs(n, ro, invD, outT, dists);
            if (mask == 0) continue;

            // Collect hit internal nodes to sort front-to-back; test leaves immediately
            int intNodes[4];
            float intDists[4];
            int nInt = 0;

            for (int k = 0; k < 4; ++k) {
                if (!(mask & (1 << k))) continue;
                if (n.count[k] > 0) {
                    int start = n.child[k];
                    int end = start + n.count[k];
                    for (int ti = start; ti < end; ++ti) {
                        const HotTri& t = hotTris[ti];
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

                        if (clip.enabled && clip.isClipped(ro + rd * dist)) continue;
                        if ((t.matFlags & 1u) && !evalAlphaMaskPass(t, u, v)) continue;

                        outT = dist;
                        outTri = ti;
                        outU = u;
                        outV = v;
                        hit = true;
                    }
                } else if (n.child[k] >= 0) {
                    intNodes[nInt] = n.child[k];
                    intDists[nInt] = dists[k];
                    nInt++;
                }
            }

            // Sort internal children descending by distance so closest is popped first
            for (int i = 1; i < nInt; ++i) {
                int kn = intNodes[i];
                float kd = intDists[i];
                int j = i - 1;
                while (j >= 0 && intDists[j] < kd) {
                    intNodes[j + 1] = intNodes[j];
                    intDists[j + 1] = intDists[j];
                    --j;
                }
                intNodes[j + 1] = kn;
                intDists[j + 1] = kd;
            }
            for (int i = 0; i < nInt; ++i) {
                if (intDists[i] < outT && sp < 127) {
                    stackNode[sp] = intNodes[i];
                    stackDist[sp] = intDists[i];
                    sp++;
                }
            }
        }
        return hit;
    }

    // Dedicated Shadow Transmittance Traversal:
    // - Opaque hit => immediate {0, 0, 0} early-exit
    // - Alpha-masked cutout => passes through transparent texels
    // - Glass / transmission / alphaBlend => colored translucent shadow attenuation
    Vec3 traceShadow(const Vec3& ro, const Vec3& rd, float maxT, const ClipPlane& clip) const {
        if (nodes4.empty()) return {1.0f, 1.0f, 1.0f};
        Vec3 invD(
            1.0f / (std::abs(rd.x) < 1e-8f ? std::copysign(1e-8f, rd.x) : rd.x),
            1.0f / (std::abs(rd.y) < 1e-8f ? std::copysign(1e-8f, rd.y) : rd.y),
            1.0f / (std::abs(rd.z) < 1e-8f ? std::copysign(1e-8f, rd.z) : rd.z)
        );
        if (!hitRootAABB(ro, invD, rootMin, rootMax, maxT)) return {1.0f, 1.0f, 1.0f};

        int stack[128];
        int sp = 0;
        stack[sp++] = 0;

        Vec3 transmittance(1.0f, 1.0f, 1.0f);
        constexpr float TMIN = 1e-5f;

        while (sp > 0) {
            const BVH4Node& n = nodes4[stack[--sp]];
            float dists[4];
            int mask = intersect4AABBs(n, ro, invD, maxT, dists);
            if (mask == 0) continue;

            for (int k = 0; k < 4; ++k) {
                if (!(mask & (1 << k))) continue;
                if (n.count[k] > 0) {
                    int start = n.child[k];
                    int end = start + n.count[k];
                    for (int ti = start; ti < end; ++ti) {
                        const HotTri& t = hotTris[ti];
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
                        if (dist <= TMIN || dist >= maxT) continue;

                        if (clip.enabled && clip.isClipped(ro + rd * dist)) continue;

                        // Fast path for opaque materials
                        if ((t.matFlags & 2u) == 0) {
                            return {0.0f, 0.0f, 0.0f};
                        }

                        const Material& m = mats[t.matId];
                        if (m.alphaMask() && !evalAlphaMaskPass(t, u, v)) continue;

                        // Glass / alpha-blend colored shadow transmittance
                        float trans = m.transmission;
                        Vec3 col = m.baseColor;
                        if (m.alphaBlend()) {
                            float a = m.alpha;
                            if (m.baseColorTex >= 0 && static_cast<size_t>(m.baseColorTex) < texs.size()) {
                                const TriAttrib& at = attribs[t.attribIdx];
                                float bw = 1.0f - u - v;
                                float tu = at.uv0[0] * bw + at.uv1[0] * u + at.uv2[0] * v;
                                float tvv = at.uv0[1] * bw + at.uv1[1] * u + at.uv2[1] * v;
                                Vec3 tc;
                                float ta = 1.0f;
                                texs[m.baseColorTex].sample(tu, tvv, tc, ta);
                                col = col * tc;
                                a *= ta;
                            }
                            trans = std::max(trans, clampf(1.0f - a, 0.0f, 0.96f));
                        }
                        if (trans <= 0.05f) return {0.0f, 0.0f, 0.0f};

                        // Per-surface tinted attenuation (front + back of glass yields realistic caustics shadow)
                        Vec3 tint = lerpv(Vec3(1.0f, 1.0f, 1.0f), col, 0.42f);
                        float att = std::sqrt(clampf(trans, 0.05f, 0.96f)) * 0.88f;
                        transmittance = transmittance * (tint * att);
                        if (maxComp(transmittance) < 1e-3f) return {0.0f, 0.0f, 0.0f};
                    }
                } else if (n.child[k] >= 0 && sp < 127) {
                    stack[sp++] = n.child[k];
                }
            }
        }
        return transmittance;
    }
};

// Radiance .hdr (RGBE) environment map loader + 2D sin(theta)-weighted CDF importance sampling
struct EnvMap {
    int w = 0, h = 0;
    std::vector<Vec3> pixels;
    std::vector<float> marginalCdf;    // size h + 1
    std::vector<float> conditionalCdf; // size h * (w + 1)
    float totalWeight = 0.0f;

    void buildCDF() {
        marginalCdf.assign(static_cast<size_t>(h) + 1, 0.0f);
        conditionalCdf.assign(static_cast<size_t>(h) * (static_cast<size_t>(w) + 1), 0.0f);
        totalWeight = 0.0f;
        for (int y = 0; y < h; ++y) {
            float theta = (static_cast<float>(y) + 0.5f) * PI / static_cast<float>(h);
            float sinT = std::max(std::sin(theta), 1e-4f);
            float rowSum = 0.0f;
            size_t rowOff = static_cast<size_t>(y) * (static_cast<size_t>(w) + 1);
            conditionalCdf[rowOff] = 0.0f;
            for (int x = 0; x < w; ++x) {
                float lum = std::max(luma(pixels[static_cast<size_t>(y) * w + x]), 1e-5f);
                rowSum += lum * sinT;
                conditionalCdf[rowOff + x + 1] = rowSum;
            }
            if (rowSum > 0.0f) {
                float invRow = 1.0f / rowSum;
                for (int x = 1; x <= w; ++x) conditionalCdf[rowOff + x] *= invRow;
                conditionalCdf[rowOff + w] = 1.0f;
            }
            totalWeight += rowSum;
            marginalCdf[y + 1] = totalWeight;
        }
        if (totalWeight > 0.0f) {
            float invTot = 1.0f / totalWeight;
            for (int y = 1; y <= h; ++y) marginalCdf[y] *= invTot;
            marginalCdf[h] = 1.0f;
        }
    }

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
        buildCDF();
        return true;
    }

    Vec3 sample(const Vec3& d) const {
        float u = 0.5f + std::atan2(d.z, d.x) * (0.5f * INV_PI);
        float v = std::acos(clampf(d.y, -1.0f, 1.0f)) * INV_PI;
        int x = std::max(0, std::min(w - 1, static_cast<int>(u * w)));
        int y = std::max(0, std::min(h - 1, static_cast<int>(v * h)));
        return pixels[static_cast<size_t>(y) * w + x];
    }

    float pdfDir(const Vec3& d) const {
        if (w <= 0 || h <= 0 || totalWeight <= 0.0f) return 0.0f;
        float u = 0.5f + std::atan2(d.z, d.x) * (0.5f * INV_PI);
        float v = std::acos(clampf(d.y, -1.0f, 1.0f)) * INV_PI;
        int x = std::max(0, std::min(w - 1, static_cast<int>(u * w)));
        int y = std::max(0, std::min(h - 1, static_cast<int>(v * h)));
        float sinT = std::max(std::sqrt(std::max(0.0f, 1.0f - d.y * d.y)), 1e-4f);
        float lum = std::max(luma(pixels[static_cast<size_t>(y) * w + x]), 1e-5f);
        float pMap = (lum * sinT / totalWeight) * static_cast<float>(w * h);
        return pMap / (2.0f * PI * PI * sinT);
    }

    void sampleImportance(float u1, float u2, Vec3& outDir, Vec3& outRad, float& outPdf) const {
        auto itY = std::upper_bound(marginalCdf.begin(), marginalCdf.end(), u1);
        int y = std::max(0, std::min(h - 1, static_cast<int>(itY - marginalCdf.begin()) - 1));
        size_t rowOff = static_cast<size_t>(y) * (static_cast<size_t>(w) + 1);
        auto rowBegin = conditionalCdf.begin() + static_cast<ptrdiff_t>(rowOff);
        auto itX = std::upper_bound(rowBegin, rowBegin + w + 1, u2);
        int x = std::max(0, std::min(w - 1, static_cast<int>(itX - rowBegin) - 1));

        float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
        float phi = (u - 0.5f) * 2.0f * PI;
        float theta = v * PI;
        float sinT = std::max(std::sin(theta), 1e-4f);
        outDir = Vec3(sinT * std::cos(phi), std::cos(theta), sinT * std::sin(phi));
        outRad = pixels[static_cast<size_t>(y) * w + x];
        float lum = std::max(luma(outRad), 1e-5f);
        float pMap = (lum * sinT / std::max(totalWeight, 1e-8f)) * static_cast<float>(w * h);
        outPdf = pMap / (2.0f * PI * PI * sinT);
    }
};

struct AreaLight {
    Vec3 center;
    Vec3 uAxis;
    Vec3 vAxis;
    Vec3 normal;
    Vec3 radiance;
    float area;
    float power;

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
        l.power = std::max(luma(rad) * l.area, 1e-5f);
        return l;
    }

    bool intersect(const Vec3& ro, const Vec3& rd, float maxT, float& outT) const {
        float denom = dot(rd, normal);
        if (denom >= -1e-6f) return false;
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
    std::vector<float> lightCdf;
    std::vector<float> lightProb;
    float totalPower = 0.0f;
    Vec3 floorAlbedo{0.34f, 0.35f, 0.38f};
    float floorRoughness = 0.42f;
    Vec3 envZenith{0.28f, 0.31f, 0.37f};
    Vec3 envHorizon{0.16f, 0.17f, 0.20f};
    Vec3 envGround{0.08f, 0.085f, 0.095f};
    EnvMap hdr;

    void rebuildLightCDF() {
        lightCdf.clear();
        lightProb.clear();
        totalPower = 0.0f;
        for (const auto& l : lights) totalPower += l.power;
        float acc = 0.0f;
        for (const auto& l : lights) {
            float p = (totalPower > 0.0f) ? (l.power / totalPower) : (1.0f / std::max<size_t>(1, lights.size()));
            lightProb.push_back(p);
            acc += p;
            lightCdf.push_back(acc);
        }
        if (!lightCdf.empty()) lightCdf.back() = 1.0f;
    }

    size_t sampleLightIndex(float u, float& outProb) const {
        for (size_t i = 0; i < lightCdf.size(); ++i) {
            if (u <= lightCdf[i] || i + 1 == lightCdf.size()) {
                outProb = lightProb[i];
                return i;
            }
        }
        outProb = 1.0f;
        return 0;
    }

    static StudioRig build(const std::string& preset) {
        StudioRig rig;
        Vec3 aim(0.0f, 0.32f, 0.0f);
        if (preset == "studio_dark") {
            rig.floorAlbedo = {0.065f, 0.070f, 0.082f};
            rig.floorRoughness = 0.24f;
            rig.envZenith = {0.08f, 0.10f, 0.14f};
            rig.envHorizon = {0.035f, 0.04f, 0.055f};
            rig.envGround = {0.015f, 0.015f, 0.02f};
            // Tighter key softbox for crisp, sculpted studio shadows
            rig.lights.push_back(AreaLight::make({1.85f, 2.25f, 1.45f}, aim, 0.95f, 0.85f, {11.5f, 10.6f, 9.5f}));
            rig.lights.push_back(AreaLight::make({-2.0f, 1.15f, -1.6f}, aim, 0.85f, 1.35f, {3.8f, 4.9f, 6.8f}));
            rig.lights.push_back(AreaLight::make({0.0f, 2.85f, 0.1f}, aim, 1.4f, 0.9f, {2.4f, 2.5f, 2.7f}));
        } else if (preset == "daylight") {
            rig.floorAlbedo = {0.48f, 0.47f, 0.45f};
            rig.floorRoughness = 0.52f;
            rig.envZenith = {0.32f, 0.48f, 0.78f};
            rig.envHorizon = {0.58f, 0.65f, 0.75f};
            rig.envGround = {0.18f, 0.17f, 0.16f};
            rig.lights.push_back(AreaLight::make({2.5f, 3.2f, 1.8f}, aim, 0.55f, 0.55f, {28.0f, 25.8f, 22.0f}));
            rig.lights.push_back(AreaLight::make({-2.4f, 1.8f, 1.4f}, aim, 2.2f, 1.6f, {1.4f, 1.8f, 2.4f}));
        } else if (preset == "rim_dramatic") {
            rig.floorAlbedo = {0.09f, 0.095f, 0.11f};
            rig.floorRoughness = 0.28f;
            rig.envZenith = {0.07f, 0.08f, 0.11f};
            rig.envHorizon = {0.03f, 0.035f, 0.045f};
            rig.envGround = {0.015f, 0.015f, 0.02f};
            rig.lights.push_back(AreaLight::make({-1.9f, 1.7f, -1.8f}, aim, 0.8f, 1.4f, {10.5f, 12.0f, 14.8f}));
            rig.lights.push_back(AreaLight::make({2.0f, 1.7f, 1.2f}, aim, 0.75f, 0.95f, {10.8f, 8.6f, 6.6f}));
            rig.lights.push_back(AreaLight::make({0.2f, 2.9f, -0.4f}, aim, 1.1f, 0.6f, {2.8f, 2.9f, 3.1f}));
        } else {
            // Default: studio_soft — calibrated 3:1 key-to-fill ratio for crisp, grounded studio shadows
            rig.floorAlbedo = {0.36f, 0.37f, 0.40f};
            rig.floorRoughness = 0.38f;
            rig.envZenith = {0.20f, 0.22f, 0.27f};
            rig.envHorizon = {0.13f, 0.14f, 0.165f};
            rig.envGround = {0.07f, 0.075f, 0.085f};
            // Primary directional key softbox (compact enough for defined penumbra)
            rig.lights.push_back(AreaLight::make({1.95f, 2.45f, 1.55f}, aim, 0.95f, 0.85f, {13.5f, 12.6f, 11.4f}));
            // Gentle cool fill opposite key (does not wash out primary shadow)
            rig.lights.push_back(AreaLight::make({-2.25f, 1.55f, 1.25f}, aim, 1.75f, 1.35f, {1.55f, 1.75f, 2.15f}));
            // Subtle rim light for metallic edge separation
            rig.lights.push_back(AreaLight::make({-0.85f, 1.85f, -2.15f}, aim, 1.15f, 0.90f, {3.4f, 3.6f, 4.1f}));
            // Soft overhead fill
            rig.lights.push_back(AreaLight::make({0.0f, 2.95f, 0.0f}, aim, 1.8f, 1.3f, {1.45f, 1.45f, 1.50f}));
        }
        rig.rebuildLightCDF();
        return rig;
    }

    Vec3 evalEnv(const Vec3& d) const {
        if (hdr.w > 0 && hdr.h > 0) return hdr.sample(d);
        float y = clampf(d.y, -1.0f, 1.0f);
        Vec3 base = y >= 0.0f ? lerpv(envHorizon, envZenith, std::pow(y, 0.65f))
                              : lerpv(envHorizon, envGround, std::pow(-y, 0.7f));
        if (d.y > 0.68f) {
            float k = (d.y - 0.68f) / 0.32f;
            base += Vec3(0.60f, 0.59f, 0.58f) * (k * k);
        }
        return base;
    }
};

struct CycloramaHit {
    bool hit = false;
    float t = 1e30f;
    Vec3 p;
    Vec3 n;
    bool isFlatFloor = false;
};

inline CycloramaHit intersectCyclorama(const Vec3& ro, const Vec3& rd, float maxT) {
    CycloramaHit res;
    constexpr float floorY = 0.0f; // Exact y=0 contact plane for crisp grounded contact shadows
    constexpr float domeR = 4.2f;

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
                res.isFlatFloor = true;
                maxT = tf;
            }
        }
    }

    Vec3 sc(0.0f, domeR * 0.55f, 0.0f);
    float sr = domeR * 1.15f;
    Vec3 oc = ro - sc;
    float b = dot(oc, rd);
    float c = dot(oc, oc) - sr * sr;
    float disc = b * b - c;
    if (disc > 0.0f) {
        float sq = std::sqrt(disc);
        float ts = -b + sq;
        if (ts > 1e-5f && ts < maxT) {
            Vec3 p = ro + rd * ts;
            if (p.y >= floorY - 0.01f && p.y <= domeR * 1.1f) {
                res.hit = true;
                res.t = ts;
                res.p = p;
                res.n = normalize(sc - p);
                res.isFlatFloor = false;
            }
        }
    }
    return res;
}

// GGX microfacet math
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


// Anisotropic GGX distribution (Burley / Heitz) for brushed CNC metals & lathe-turned brass
inline float ggxAnisoD(const Vec3& hLocal, float ax, float ay) {
    float x2 = (hLocal.x * hLocal.x) / std::max(ax * ax, 1e-6f);
    float y2 = (hLocal.y * hLocal.y) / std::max(ay * ay, 1e-6f);
    float d = x2 + y2 + hLocal.z * hLocal.z;
    return 1.0f / std::max(PI * ax * ay * d * d, 1e-7f);
}

// Ray-traced optical edge bevel shader (Blender ShaderNodeBevel equivalent for sharp CAD edges)
inline Vec3 evalRayTracedBevel(const BVH& bvh, const ClipPlane& clip, const Vec3& hitP,
                               const Vec3& geomN, const Vec3& shadeN, float radius, RNG& rng) {
    if (radius <= 1e-6f) return shadeN;
    Vec3 tAxis, bAxis;
    makeONB(geomN, tAxis, bAxis);
    Vec3 accumN = shadeN * 1.5f;
    float wSum = 1.5f;
    constexpr int NPROBES = 3;
    float baseAng = rng.next() * 2.0f * PI;
    for (int i = 0; i < NPROBES; ++i) {
        float ang = baseAng + static_cast<float>(i) * (2.0f * PI / static_cast<float>(NPROBES));
        Vec3 off = (tAxis * std::cos(ang) + bAxis * std::sin(ang)) * radius;
        Vec3 ro = hitP + geomN * (radius * 1.2f) + off;
        Vec3 rd = -geomN;
        float t = 1e30f, u = 0.0f, v = 0.0f;
        int triId = -1;
        if (bvh.intersect(ro, rd, t, triId, u, v, clip, radius * 2.6f)) {
            const TriAttrib& at = bvh.attribs[bvh.hotTris[triId].attribIdx];
            Vec3 pn = normalize(at.n0 * (1.0f - u - v) + at.n1 * u + at.n2 * v);
            if (dot(pn, geomN) > 0.05f) {
                accumN += pn;
                wSum += 1.0f;
            }
        }
    }
    return normalize(accumN / wSum);
}

inline Vec3 schlickF(const Vec3& f0, float cosT) {
    float m = clampf(1.0f - cosT, 0.0f, 1.0f);
    float m2 = m * m;
    float m5 = m2 * m2 * m;
    return f0 + (Vec3(1.0f, 1.0f, 1.0f) - f0) * m5;
}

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
    float anisotropy = 0.0f;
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
    if (sp.anisotropy > 0.02f) {
        Vec3 tA, bA;
        makeONB(n, tA, bA);
        Vec3 hLoc(dot(h, tA), dot(h, bA), ndh);
        float aspect = std::sqrt(std::max(0.05f, 1.0f - 0.85f * sp.anisotropy));
        float ax = std::max(0.02f, a / aspect);
        float ay = std::max(0.02f, a * aspect);
        D = ggxAnisoD(hLoc, ax, ay);
    }
    float G = smithG2(ndv, ndl, a);

    Vec3 msComp = Vec3(1.0f, 1.0f, 1.0f) + f0 * (0.28f * rough * rough);
    Vec3 spec = (F * (D * G / std::max(4.0f * ndv * ndl, 1e-6f))) * msComp;
    Vec3 diff = sp.albedo * ((1.0f - sp.metallic) * (1.0f - sp.transmission) * INV_PI) * (Vec3(1, 1, 1) - F);

    Vec3 total = diff + spec;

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

// Clamped shadow terminator offset (smooth curved meshes without thin-wall light leaks)
inline Vec3 offsetShadowTerminator(const Vec3& p, const HotTri& ht, const TriAttrib& at,
                                   const Vec3& geomN, float bw, float bu, float bv) {
    Vec3 v0 = ht.v0;
    Vec3 v1 = ht.v0 + ht.e1;
    Vec3 v2 = ht.v0 + ht.e2;
    Vec3 tmp0 = p - v0;
    Vec3 tmp1 = p - v1;
    Vec3 tmp2 = p - v2;
    float d0 = std::min(0.0f, dot(tmp0, at.n0));
    float d1 = std::min(0.0f, dot(tmp1, at.n1));
    float d2 = std::min(0.0f, dot(tmp2, at.n2));
    Vec3 proj0 = p - at.n0 * d0;
    Vec3 proj1 = p - at.n1 * d1;
    Vec3 proj2 = p - at.n2 * d2;
    Vec3 pSmooth = proj0 * bw + proj1 * bu + proj2 * bv;
    Vec3 delta = (pSmooth - p) * 0.5f;
    // Clamp push into geometric-normal half-space and limit magnitude to prevent thin-wall leaks
    float nProj = dot(delta, geomN);
    if (nProj < 0.0f) return p;
    float len = length(delta);
    if (len > 0.004f) delta = delta * (0.004f / len);
    return p + delta;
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
            float pz = dot(rel, dir);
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
    std::vector<float> shadowAov;      // [0..1] direct-light shadow visibility AOV
    std::vector<float> shadowCatcherA; // [0..1] shadow catcher alpha (only used in --shadow-catcher mode)
    std::vector<uint8_t> hitMask;      // 0=sky, 1=mesh, 2=cyclorama floor/cove

    void resize(int w_, int h_) {
        w = w_;
        h = h_;
        size_t n = static_cast<size_t>(w) * h;
        beauty.assign(n, {0, 0, 0});
        albedo.assign(n, {0, 0, 0});
        normal.assign(n, {0, 0, 0});
        depth.assign(n, 0.0f);
        shadowAov.assign(n, 1.0f);
        shadowCatcherA.assign(n, 0.0f);
        hitMask.assign(n, 0);
    }
};

// Fast Albedo-Demodulated, Shadow-Preserving Edge-Stopping À-Trous Wavelet Denoiser
static void denoiseATrous(TileBuffers& tb, int passes = 3, bool shadowCatcher = false) {
    static constexpr float kWeight[5] = {1.0f / 16.0f, 1.0f / 4.0f, 3.0f / 8.0f, 1.0f / 4.0f, 1.0f / 16.0f};
    const size_t N = tb.beauty.size();
    std::vector<Vec3> src(N);
    std::vector<Vec3> dst(N, {0, 0, 0});
    std::vector<float> scSrc, scDst;
    if (shadowCatcher) {
        scSrc = tb.shadowCatcherA;
        scDst.assign(N, 0.0f);
    }

    // Safe albedo demodulation (0.22 floor prevents specular amplification fireflies on dark metals)
    constexpr float ALB_EPS = 0.22f;
    for (size_t i = 0; i < N; ++i) {
        if (tb.hitMask[i] > 0) {
            Vec3 a(std::max(tb.albedo[i].x, ALB_EPS),
                   std::max(tb.albedo[i].y, ALB_EPS),
                   std::max(tb.albedo[i].z, ALB_EPS));
            src[i] = Vec3(tb.beauty[i].x / a.x, tb.beauty[i].y / a.y, tb.beauty[i].z / a.z);
        } else {
            src[i] = tb.beauty[i];
        }
    }

    unsigned int nThreads = std::max(1u, std::thread::hardware_concurrency());
    constexpr int TILE = 32;
    int tilesX = (tb.w + TILE - 1) / TILE;
    int tilesY = (tb.h + TILE - 1) / TILE;
    int totalTiles = tilesX * tilesY;

    for (int pass = 0; pass < passes; ++pass) {
        int step = 1 << pass;
        float invSigC2 = 1.0f / (0.85f * 0.85f / static_cast<float>(1 << (2 * pass)) + 1e-6f);
        float invSigN2 = 1.0f / (0.14f * 0.14f);
        float invSigD2 = 1.0f / (0.045f * 0.045f);
        float invSigA2 = 1.0f / (0.18f * 0.18f);
        float invSigS2 = 1.0f / (0.14f * 0.14f); // Tight shadow edge-stopping on floor & contact zones

        std::atomic<int> nextTile{0};
        std::vector<std::thread> threads;
        threads.reserve(nThreads);
        for (unsigned int tid = 0; tid < nThreads; ++tid) {
            threads.emplace_back([&]() {
                while (true) {
                    int tIdx = nextTile.fetch_add(1, std::memory_order_relaxed);
                    if (tIdx >= totalTiles) break;
                    int tx = (tIdx % tilesX) * TILE;
                    int ty = (tIdx / tilesX) * TILE;
                    int xEnd = std::min(tb.w, tx + TILE);
                    int yEnd = std::min(tb.h, ty + TILE);

                    for (int y = ty; y < yEnd; ++y) {
                        for (int x = tx; x < xEnd; ++x) {
                            size_t cIdx = static_cast<size_t>(y) * tb.w + x;
                            const Vec3& cVal = src[cIdx];
                            const Vec3& nVal = tb.normal[cIdx];
                            const Vec3& aVal = tb.albedo[cIdx];
                            float dVal = tb.depth[cIdx];
                            float sVal = tb.shadowAov[cIdx];
                            uint8_t mVal = tb.hitMask[cIdx];

                            Vec3 sum(0, 0, 0);
                            float scSum = 0.0f;
                            float wSum = 0.0f;

                            for (int dy = -2; dy <= 2; ++dy) {
                                int ny = std::max(0, std::min(tb.h - 1, y + dy * step));
                                float ky = kWeight[dy + 2];
                                size_t rowOff = static_cast<size_t>(ny) * tb.w;
                                for (int dx = -2; dx <= 2; ++dx) {
                                    int nx = std::max(0, std::min(tb.w - 1, x + dx * step));
                                    size_t nIdx = rowOff + nx;
                                    if (tb.hitMask[nIdx] != mVal) continue;

                                    Vec3 dc = src[nIdx] - cVal;
                                    Vec3 dn = tb.normal[nIdx] - nVal;
                                    Vec3 da = tb.albedo[nIdx] - aVal;
                                    float dd = tb.depth[nIdx] - dVal;
                                    float ds = tb.shadowAov[nIdx] - sVal;

                                    float expArg = lengthSq(dc) * invSigC2
                                                 + lengthSq(dn) * invSigN2
                                                 + lengthSq(da) * invSigA2
                                                 + (dd * dd) * invSigD2
                                                 + (ds * ds) * invSigS2;
                                    float w = kWeight[dx + 2] * ky * fastExpNeg(expArg);
                                    sum += src[nIdx] * w;
                                    if (shadowCatcher) scSum += scSrc[nIdx] * w;
                                    wSum += w;
                                }
                            }
                            if (wSum > 1e-7f) {
                                float invW = 1.0f / wSum;
                                dst[cIdx] = sum * invW;
                                if (shadowCatcher) scDst[cIdx] = scSum * invW;
                            } else {
                                dst[cIdx] = cVal;
                                if (shadowCatcher) scDst[cIdx] = scSrc[cIdx];
                            }
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        src.swap(dst);
        if (shadowCatcher) scSrc.swap(scDst);
    }

    // Remodulate albedo back
    for (size_t i = 0; i < N; ++i) {
        if (tb.hitMask[i] > 0) {
            Vec3 a(std::max(tb.albedo[i].x, ALB_EPS),
                   std::max(tb.albedo[i].y, ALB_EPS),
                   std::max(tb.albedo[i].z, ALB_EPS));
            tb.beauty[i] = Vec3(src[i].x * a.x, src[i].y * a.y, src[i].z * a.z);
        } else {
            tb.beauty[i] = src[i];
        }
    }
    if (shadowCatcher) tb.shadowCatcherA.swap(scSrc);
}

static ShadingPoint evalMaterialAtHit(const BVH& bvh, const TriAttrib& tr, float bw, float bu, float bv,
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
        sp.roughness = clampf(sp.roughness * mr.y, 0.04f, 0.99f);
        sp.metallic = clampf(sp.metallic * mr.z, 0.0f, 1.0f);
    }

    if (!hasBaseTex && sp.roughness > 0.48f && sp.metallic < 0.25f && sp.transmission < 0.1f) {
        shadingN = applyMicroBump(shadingN, pNorm, 38.0f, 0.10f * (sp.roughness - 0.42f));
    }
    return sp;
}

static Vec3 tracePath(const BVH& bvh, const StudioRig& rig, const ClipPlane& clip,
                      Vec3 ro, Vec3 rd, int maxBounces, RNG& rng, bool clayOverride,
                      bool shadowCatcher, float bevelRadius, float metalAniso,
                      Vec3& outAlbedo, Vec3& outNormal, float& outDepth, float& outShadowVis,
                      float& outShadowCatcherAlpha, uint8_t& outHitMask,
                      bool& outPrimaryMeshHit, bool& outPrimaryBackface) {
    Vec3 radiance(0.0f, 0.0f, 0.0f);
    Vec3 throughput(1.0f, 1.0f, 1.0f);
    float prevBsdfPdf = 0.0f;
    bool prevSpecular = true;
    int prevLightStrat = 0; // 0=single CDF, 1=all lights, 2=key+1
    bool hasHdr = (rig.hdr.w > 0 && rig.hdr.h > 0 && rig.hdr.totalWeight > 0.0f);

    outAlbedo = {0.0f, 0.0f, 0.0f};
    outNormal = {0.0f, 0.0f, 1.0f};
    outDepth = 10.0f;
    outShadowVis = 1.0f;
    outShadowCatcherAlpha = 0.0f;
    outHitMask = 0;
    outPrimaryMeshHit = false;
    outPrimaryBackface = false;

    for (int bounce = 0; bounce <= maxBounces; ++bounce) {
        float tMesh = 1e30f, bu = 0.0f, bv = 0.0f;
        int triId = -1;
        bool hitMesh = bvh.intersect(ro, rd, tMesh, triId, bu, bv, clip);

        CycloramaHit cyc = intersectCyclorama(ro, rd, hitMesh ? tMesh : 1e30f);

        float tLight = hitMesh ? tMesh : (cyc.hit ? cyc.t : 1e30f);
        int hitLightIdx = -1;
        if (bounce > 0 && !rig.lights.empty()) {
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
                float selProb = rig.lightProb[hitLightIdx];
                if (prevLightStrat == 1) selProb = 1.0f;
                else if (prevLightStrat == 2) {
                    if (hitLightIdx == 0) selProb = 1.0f;
                    else selProb = rig.lights[hitLightIdx].power / std::max(rig.totalPower - rig.lights[0].power, 1e-6f);
                }
                float lightPdf = (tLight * tLight) * selProb / (l.area * cosL);
                contrib = contrib * powerHeuristic(prevBsdfPdf, lightPdf);
            }
            if (bounce > 1) {
                float mc = maxComp(contrib * throughput);
                if (mc > 2.5f) contrib = contrib * (2.5f / mc);
            }
            radiance += throughput * contrib;
            break;
        }

        if (!hitMesh && !cyc.hit) {
            Vec3 env = rig.evalEnv(rd);
            if (bounce > 0 && hasHdr && !prevSpecular && prevBsdfPdf > 1e-6f) {
                float envPdf = rig.hdr.pdfDir(rd);
                env = env * powerHeuristic(prevBsdfPdf, envPdf);
            }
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
        bool hitBackFace = false;

        if (isMeshSurface) {
            const HotTri& ht = bvh.hotTris[triId];
            const TriAttrib& tr = bvh.attribs[ht.attribIdx];
            float bw = 1.0f - bu - bv;
            hitP = ro + rd * tMesh;
            geomN = tr.geoN;
            shadeN = normalize(tr.n0 * bw + tr.n1 * bu + tr.n2 * bv);
            bool backFace = dot(geomN, rd) > 0.0f;
            hitBackFace = backFace;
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
                sp.albedo = {0.78f, 0.34f, 0.22f};
                sp.metallic = 0.0f;
                sp.roughness = 0.55f;
            } else {
                sp = evalMaterialAtHit(bvh, tr, bw, bu, bv, hitP, shadeN);
                if (metalAniso > 0.01f && sp.metallic > 0.55f && sp.roughness > 0.08f && sp.roughness < 0.65f) {
                    sp.anisotropy = metalAniso;
                }
            }

            if (bounce == 0 && bevelRadius > 1e-5f && !clayOverride) {
                shadeN = evalRayTracedBevel(bvh, clip, hitP, geomN, shadeN, bevelRadius, rng);
            }

            hitP = offsetShadowTerminator(hitP, ht, tr, geomN, bw, bu, bv);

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

        if (maxComp(sp.emissive) > 1e-5f) {
            radiance += throughput * sp.emissive;
        }

        Vec3 wo = -rd;
        if (dot(shadeN, wo) < 1e-4f) shadeN = geomN;
        Vec3 rayOriginPos = offsetRay(hitP, geomN);

        // Volumetric dielectric glass (Beer-Lambert absorption + entry/exit refraction + TIR)
        if (!clayOverride && sp.transmission > 0.05f && rng.next() < sp.transmission) {
            bool exiting = hitBackFace;
            if (exiting && isMeshSurface) {
                Vec3 sigmaA = (Vec3(1.0f, 1.0f, 1.0f) - sp.albedo) * 4.5f;
                throughput = throughput * Vec3(
                    std::exp(-sigmaA.x * tMesh),
                    std::exp(-sigmaA.y * tMesh),
                    std::exp(-sigmaA.z * tMesh)
                );
            }
            float eta = exiting ? sp.ior : (1.0f / sp.ior);
            float cosI = clampf(dot(wo, shadeN), 0.0f, 1.0f);
            float sin2T = eta * eta * std::max(0.0f, 1.0f - cosI * cosI);
            float f0 = std::pow((1.0f - sp.ior) / (1.0f + sp.ior), 2.0f);
            float fr = f0 + (1.0f - f0) * std::pow(1.0f - cosI, 5.0f);
            if (sin2T >= 1.0f || rng.next() < fr) {
                // Reflection or Total Internal Reflection
                rd = normalize(reflect(-wo, shadeN));
                ro = rayOriginPos;
            } else {
                Vec3 refr = normalize(-wo * eta + shadeN * (eta * cosI - std::sqrt(1.0f - sin2T)));
                if (sp.roughness > 0.06f) {
                    Vec3 t, b;
                    makeONB(refr, t, b);
                    Vec3 hemi = sampleCosineHemi(rng.next(), rng.next());
                    float spread = sp.roughness * sp.roughness * 0.35f;
                    refr = normalize(refr + (t * hemi.x + b * hemi.y) * spread);
                }
                if (!exiting) {
                    throughput = throughput * lerpv(Vec3(1.0f, 1.0f, 1.0f), sp.albedo, 0.18f);
                }
                ro = offsetRay(hitP, -geomN);
                rd = refr;
            }
            prevSpecular = true;
            prevBsdfPdf = 0.0f;
            prevLightStrat = 0;
            continue;
        }

        // Next Event Estimation (NEE):
        // Bounce 0 with <=4 studio lights evaluates ALL lights (zero light-selection shadow noise!)
        // Bounce >=1 uses power-weighted CDF single-light sampling.
        float directUnoccSum = 0.0f;
        float directOccSum = 0.0f;
        bool evalAllLights = (bounce == 0 && !rig.lights.empty() && rig.lights.size() <= 2);
        bool evalKeyPlusOne = (bounce == 0 && rig.lights.size() > 2);

        auto evalOneAreaLight = [&](size_t li, float selProb) {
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
                float bsdfPdf = 0.0f;
                Vec3 f = evalBSDF(sp, shadeN, wo, wi, bsdfPdf);
                float lightPdf = dist2 * selProb / (l.area * cosL);
                float misW = powerHeuristic(lightPdf, bsdfPdf);
                Vec3 unocc = throughput * f * l.radiance * (ndl * misW / std::max(lightPdf, 1e-6f));
                if (bounce == 0) directUnoccSum += luma(unocc);

                Vec3 trans = bvh.traceShadow(rayOriginPos, wi, dist - 5e-4f, clip);
                if (maxComp(trans) > 1e-4f) {
                    Vec3 direct = unocc * trans;
                    if (bounce == 0) directOccSum += luma(direct);
                    if (bounce > 0) {
                        float mc = maxComp(direct);
                        if (mc > 2.5f) direct = direct * (2.5f / mc);
                    }
                    if (isFiniteVec(direct)) radiance += direct;
                }
            }
        };

        if (!rig.lights.empty()) {
            if (evalAllLights) {
                for (size_t li = 0; li < rig.lights.size(); ++li) {
                    evalOneAreaLight(li, 1.0f);
                }
            } else if (evalKeyPlusOne) {
                // Always sample primary key light (li=0) for rock-solid shadows + 1 weighted fill/rim light
                evalOneAreaLight(0, 1.0f);
                float remPower = std::max(rig.totalPower - rig.lights[0].power, 1e-6f);
                float uRem = rng.next() * remPower;
                float acc = 0.0f;
                size_t pick = 1;
                for (size_t li = 1; li < rig.lights.size(); ++li) {
                    acc += rig.lights[li].power;
                    if (uRem <= acc || li + 1 == rig.lights.size()) {
                        pick = li;
                        break;
                    }
                }
                evalOneAreaLight(pick, rig.lights[pick].power / remPower);
            } else {
                float selProb = 1.0f;
                size_t li = rig.sampleLightIndex(rng.next(), selProb);
                evalOneAreaLight(li, selProb);
            }
        }

        // HDRI Environment Map Importance-Sampled NEE (gives crisp sun/softbox shadows from .hdr files)
        if (hasHdr) {
            Vec3 wi, envRad;
            float envPdf = 0.0f;
            rig.hdr.sampleImportance(rng.next(), rng.next(), wi, envRad, envPdf);
            float ndl = dot(shadeN, wi);
            if (ndl > 1e-4f && envPdf > 1e-6f) {
                float bsdfPdf = 0.0f;
                Vec3 f = evalBSDF(sp, shadeN, wo, wi, bsdfPdf);
                float misW = powerHeuristic(envPdf, bsdfPdf);
                Vec3 unocc = throughput * f * envRad * (ndl * misW / envPdf);
                if (bounce == 0) directUnoccSum += luma(unocc);

                Vec3 trans = bvh.traceShadow(rayOriginPos, wi, 1e20f, clip);
                if (maxComp(trans) > 1e-4f) {
                    Vec3 direct = unocc * trans;
                    if (bounce == 0) directOccSum += luma(direct);
                    if (bounce > 0) {
                        float mc = maxComp(direct);
                        if (mc > 2.5f) direct = direct * (2.5f / mc);
                    }
                    if (isFiniteVec(direct)) radiance += direct;
                }
            }
        }

        // Record primary direct-shadow visibility AOV & shadow-catcher alpha
        if (bounce == 0) {
            if (directUnoccSum > 1e-5f) {
                outShadowVis = clampf(directOccSum / directUnoccSum, 0.0f, 1.0f);
            } else {
                outShadowVis = 1.0f;
            }
            if (shadowCatcher && !isMeshSurface) {
                // Only catch shadows on the flat floor around the object (fade out toward cyclorama wall)
                if (cyc.isFlatFloor) {
                    float r2 = hitP.x * hitP.x + hitP.z * hitP.z;
                    float edgeFade = 1.0f - smoothstep(1.8f * 1.8f, 3.6f * 3.6f, r2);
                    outShadowCatcherAlpha = clampf((1.0f - outShadowVis) * 0.88f * edgeFade, 0.0f, 0.92f);
                } else {
                    outShadowCatcherAlpha = 0.0f;
                }
                // In shadow-catcher mode, floor needs no further indirect bounces
                break;
            }
        }

        if (bounce == maxBounces) break;

        // Russian roulette after bounce 1
        if (bounce >= 1) {
            float pSurv = clampf(maxComp(throughput), 0.10f, 0.95f);
            if (rng.next() > pSurv) break;
            throughput = throughput / pSurv;
        }

        // Sample next direction from BSDF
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

        ro = rayOriginPos;
        rd = wi;
        prevBsdfPdf = bsdfPdf;
        prevSpecular = (sp.roughness < 0.06f);
        prevLightStrat = evalAllLights ? 1 : (evalKeyPlusOne ? 2 : 0);
    }

    return radiance;
}

struct TileStats {
    uint64_t totalPixels = 0;
    uint64_t meshPixels = 0;
    uint64_t backfacePixels = 0;
    uint64_t specClipPixels = 0;
    uint64_t totalSamples = 0;
    int minX = 1000000, maxX = -1;
    int minY = 1000000, maxY = -1;
    int tileW = 0, tileH = 0;
    double lumaSum = 0.0;
};


struct TemporalHistory {
    bool valid = false;
    Camera prevCam;
    int w = 0, h = 0;
    std::vector<Vec3> beauty;
    std::vector<float> depth;
    std::vector<uint8_t> hitMask;
};


// ============================================================================
// Blend It v6.0: Ultra-Fast Shadow-Mapped PBR Software Rasterizer + Fast PNG
// ============================================================================

struct RasterTri {
    Vec3 v0, v1, v2;
    Vec3 n0, n1, n2;
    Vec3 geoN;
    uint32_t matId = 0;
    uint32_t partId = 0;
};

struct RasterScene {
    std::vector<RasterTri> tris;
    std::vector<Material> mats;
    Vec3 normMin{-0.5f, 0.0f, -0.5f};
    Vec3 normMax{0.5f, 1.0f, 0.5f};
    Vec3 worldMin{-0.5f, 0.0f, -0.5f};
    Vec3 worldMax{0.5f, 1.0f, 0.5f};
    float worldScale = 1.0f;
};

struct ShadowMap {
    int res = 512;
    std::vector<float> depth;
    Vec3 lightDir;
    Vec3 right, up, center;
    float halfExtent = 1.0f;

    void build(const RasterScene& sc, const Vec3& keyDir, int resolution = 512) {
        res = resolution;
        depth.assign(static_cast<size_t>(res) * res, 1e30f);
        lightDir = normalize(keyDir);
        Vec3 worldUp = std::abs(lightDir.y) > 0.95f ? Vec3(1.0f, 0.0f, 0.0f) : Vec3(0.0f, 1.0f, 0.0f);
        right = normalize(cross(worldUp, lightDir));
        up = cross(lightDir, right);
        center = (sc.normMin + sc.normMax) * 0.5f;
        Vec3 ext = (sc.normMax - sc.normMin) * 0.5f;
        float rad = std::sqrt(ext.x * ext.x + ext.y * ext.y + ext.z * ext.z) + 0.25f;
        halfExtent = std::max(rad * 1.15f, 0.35f);

        const float invSpan = 0.5f * static_cast<float>(res) / halfExtent;
        const float halfRes = 0.5f * static_cast<float>(res);

        for (const auto& t : sc.tris) {
            auto proj = [&](const Vec3& p, float& sx, float& sy, float& sz) {
                Vec3 r = p - center;
                sx = dot(r, right) * invSpan + halfRes;
                sy = dot(r, up) * invSpan + halfRes;
                sz = -dot(r, lightDir);
            };
            float x0, y0, z0, x1, y1, z1, x2, y2, z2;
            proj(t.v0, x0, y0, z0);
            proj(t.v1, x1, y1, z1);
            proj(t.v2, x2, y2, z2);

            float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
            if (std::abs(area) < 1e-5f) continue;
            float invArea = 1.0f / area;

            int minX = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
            int maxX = std::min(res - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
            int minY = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
            int maxY = std::min(res - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
            if (minX > maxX || minY > maxY) continue;

            float dy12 = y1 - y2, dx12 = x2 - x1;
            float dy20 = y2 - y0, dx20 = x0 - x2;
            float dy01 = y0 - y1, dx01 = x1 - x0;
            bool flip = (area < 0.0f);

            for (int py = minY; py <= maxY; ++py) {
                float fy = static_cast<float>(py) + 0.5f;
                float fx0 = static_cast<float>(minX) + 0.5f;
                float w0 = (fx0 - x1) * dy12 + (fy - y1) * dx12;
                float w1 = (fx0 - x2) * dy20 + (fy - y2) * dx20;
                float w2 = (fx0 - x0) * dy01 + (fy - y0) * dx01;
                float* row = depth.data() + static_cast<size_t>(py) * res;
                for (int px = minX; px <= maxX; ++px) {
                    bool inside = flip ? (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f)
                                       : (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f);
                    if (inside) {
                        float b0 = w0 * invArea;
                        float b1 = w1 * invArea;
                        float b2 = 1.0f - b0 - b1;
                        float z = b0 * z0 + b1 * z1 + b2 * z2;
                        if (z < row[px]) row[px] = z;
                    }
                    w0 += dy12;
                    w1 += dy20;
                    w2 += dy01;
                }
            }
        }
    }

    inline float samplePCF(const Vec3& worldP, float bias) const {
        Vec3 r = worldP - center;
        float invSpan = 0.5f * static_cast<float>(res) / halfExtent;
        float sx = dot(r, right) * invSpan + 0.5f * static_cast<float>(res) - 0.5f;
        float sy = dot(r, up) * invSpan + 0.5f * static_cast<float>(res) - 0.5f;
        float sz = -dot(r, lightDir) - bias;
        int x0 = static_cast<int>(std::floor(sx));
        int y0 = static_cast<int>(std::floor(sy));
        if (x0 < 0 || y0 < 0 || x0 >= res - 1 || y0 >= res - 1) return 1.0f;
        float fx = sx - static_cast<float>(x0);
        float fy = sy - static_cast<float>(y0);
        auto tap = [&](int x, int y) -> float {
            float d = depth[static_cast<size_t>(y) * res + x];
            return (sz <= d) ? 1.0f : 0.0f;
        };
        float s00 = tap(x0, y0);
        float s10 = tap(x0 + 1, y0);
        float s01 = tap(x0, y0 + 1);
        float s11 = tap(x0 + 1, y0 + 1);
        return lerpf(lerpf(s00, s10, fx), lerpf(s01, s11, fx), fy);
    }
};

static void renderRasterTile(const RasterScene& sc, const ShadowMap& smap, const StudioRig& rig,
                             const Camera& cam, bool diagMode,
                             std::vector<uint8_t>& outRgb, TileStats* stats = nullptr) {
    const int W = cam.width;
    const int H = cam.height;
    const size_t N = static_cast<size_t>(W) * H;
    outRgb.resize(N * 3u);

    std::vector<float> zbuf(N, 1e30f);
    std::vector<int32_t> triBuf(N, -1);
    std::vector<float> b1Buf(N, 0.0f);
    std::vector<float> b2Buf(N, 0.0f);

    const float invFovX = 1.0f / cam.fovScaleX;
    const float invFovY = 1.0f / cam.fovScaleY;
    const float halfW = 0.5f * static_cast<float>(W);
    const float halfH = 0.5f * static_cast<float>(H);

    for (int ti = 0; ti < static_cast<int>(sc.tris.size()); ++ti) {
        const RasterTri& t = sc.tris[ti];
        Vec3 r0 = t.v0 - cam.pos;
        Vec3 r1 = t.v1 - cam.pos;
        Vec3 r2 = t.v2 - cam.pos;
        float z0 = dot(r0, cam.fwd);
        float z1 = dot(r1, cam.fwd);
        float z2 = dot(r2, cam.fwd);
        if (z0 <= 1e-4f || z1 <= 1e-4f || z2 <= 1e-4f) continue;

        float iz0 = 1.0f / z0, iz1 = 1.0f / z1, iz2 = 1.0f / z2;
        float x0 = (dot(r0, cam.right) * iz0 * invFovX + 1.0f) * halfW;
        float y0 = (1.0f - dot(r0, cam.up) * iz0 * invFovY) * halfH;
        float x1 = (dot(r1, cam.right) * iz1 * invFovX + 1.0f) * halfW;
        float y1 = (1.0f - dot(r1, cam.up) * iz1 * invFovY) * halfH;
        float x2 = (dot(r2, cam.right) * iz2 * invFovX + 1.0f) * halfW;
        float y2 = (1.0f - dot(r2, cam.up) * iz2 * invFovY) * halfH;

        float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (std::abs(area) < 1e-5f) continue;
        float invArea = 1.0f / area;
        bool flip = (area < 0.0f);

        int minX = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
        int maxX = std::min(W - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
        int minY = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
        int maxY = std::min(H - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));
        if (minX > maxX || minY > maxY) continue;

        float dy12 = y1 - y2, dx12 = x2 - x1;
        float dy20 = y2 - y0, dx20 = x0 - x2;
        float dy01 = y0 - y1, dx01 = x1 - x0;

        for (int py = minY; py <= maxY; ++py) {
            float fy = static_cast<float>(py) + 0.5f;
            float fx0 = static_cast<float>(minX) + 0.5f;
            float w0 = (fx0 - x1) * dy12 + (fy - y1) * dx12;
            float w1 = (fx0 - x2) * dy20 + (fy - y2) * dx20;
            float w2 = (fx0 - x0) * dy01 + (fy - y0) * dx01;
            size_t rowOff = static_cast<size_t>(py) * W;
            for (int px = minX; px <= maxX; ++px) {
                bool inside = flip ? (w0 <= 0.0f && w1 <= 0.0f && w2 <= 0.0f)
                                   : (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f);
                if (inside) {
                    float a0 = w0 * invArea;
                    float a1 = w1 * invArea;
                    float a2 = 1.0f - a0 - a1;
                    float invZ = a0 * iz0 + a1 * iz1 + a2 * iz2;
                    float z = 1.0f / std::max(invZ, 1e-8f);
                    size_t idx = rowOff + px;
                    if (z < zbuf[idx]) {
                        zbuf[idx] = z;
                        triBuf[idx] = ti;
                        b1Buf[idx] = (a1 * iz1) * z;
                        b2Buf[idx] = (a2 * iz2) * z;
                    }
                }
                w0 += dy12;
                w1 += dy20;
                w2 += dy01;
            }
        }
    }

    Vec3 keyDir = smap.lightDir;
    Vec3 fillDir = normalize(Vec3(-0.62f, 0.48f, 0.36f));
    Vec3 rimDir = normalize(Vec3(-0.25f, 0.55f, -0.80f));
    unsigned int nThreads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<TileStats> tStats(nThreads);
    std::vector<std::thread> threads;
    threads.reserve(nThreads);

    auto shadeRows = [&](unsigned int tid, int y0, int y1) {
        TileStats ls;
        ls.tileW = W; ls.tileH = H;
        for (int y = y0; y < y1; ++y) {
            float ndcY = (1.0f - (static_cast<float>(y) + 0.5f) / static_cast<float>(H) * 2.0f) * cam.fovScaleY;
            for (int x = 0; x < W; ++x) {
                size_t idx = static_cast<size_t>(y) * W + x;
                float ndcX = ((static_cast<float>(x) + 0.5f) / static_cast<float>(W) * 2.0f - 1.0f) * cam.fovScaleX;
                Vec3 rd = normalize(cam.fwd + cam.right * ndcX + cam.up * ndcY);

                int32_t ti = triBuf[idx];
                Vec3 col;
                if (ti >= 0) {
                    const RasterTri& t = sc.tris[ti];
                    float bu = clampf(b1Buf[idx], 0.0f, 1.0f);
                    float bv = clampf(b2Buf[idx], 0.0f, 1.0f);
                    float bw = std::max(0.0f, 1.0f - bu - bv);
                    Vec3 p = t.v0 * bw + t.v1 * bu + t.v2 * bv;
                    Vec3 n = normalize(t.n0 * bw + t.n1 * bu + t.n2 * bv);
                    Vec3 gn = t.geoN;
                    bool backFace = dot(gn, rd) > 0.0f;
                    const Material& mat = (t.matId < sc.mats.size()) ? sc.mats[t.matId] : sc.mats[0];
                    if (backFace && !mat.doubleSided()) ls.backfacePixels++;
                    if (backFace) { n = -n; gn = -gn; }

                    float zc = zbuf[idx];
                    float ao = 1.0f;
                    float edgeFactor = 0.0f;
                    if (x > 0 && x + 1 < W && y > 0 && y + 1 < H) {
                        float zl = zbuf[idx - 1], zr = zbuf[idx + 1];
                        float zu = zbuf[idx - W], zd = zbuf[idx + W];
                        int occ = 0;
                        float thresh = 0.012f * zc;
                        if (zl < zc - thresh) occ++;
                        if (zr < zc - thresh) occ++;
                        if (zu < zc - thresh) occ++;
                        if (zd < zc - thresh) occ++;
                        ao = 1.0f - 0.11f * static_cast<float>(occ);
                        float maxJump = std::max({std::abs(zl - zc), std::abs(zr - zc), std::abs(zu - zc), std::abs(zd - zc)});
                        if (maxJump > 0.045f * zc) edgeFactor = 0.28f;
                        if (diagMode) {
                            int32_t tl = triBuf[idx - 1], tu = triBuf[idx - W];
                            if (tl >= 0 && dot(sc.tris[tl].geoN, gn) < 0.86f) edgeFactor = 0.72f;
                            if (tu >= 0 && dot(sc.tris[tu].geoN, gn) < 0.86f) edgeFactor = 0.72f;
                        }
                    }

                    if (diagMode) {
                        float h = std::fmod(static_cast<float>(t.partId) * 0.6180339f + 0.12f, 1.0f);
                        Vec3 pCol = {
                            0.45f + 0.40f * std::cos(6.28318f * (h + 0.00f)),
                            0.45f + 0.40f * std::cos(6.28318f * (h + 0.33f)),
                            0.45f + 0.40f * std::cos(6.28318f * (h + 0.67f))
                        };
                        float ndl = 0.35f + 0.65f * std::max(0.0f, dot(n, keyDir));
                        col = pCol * (ndl * ao);
                        col = lerpv(col, Vec3(0.05f, 0.06f, 0.08f), edgeFactor);
                    } else {
                        Vec3 V = -rd;
                        float ndv = std::max(0.001f, dot(n, V));
                        float ndl = std::max(0.0f, dot(n, keyDir));
                        float bias = lerpf(0.009f, 0.0025f, ndl);
                        float sh = smap.samplePCF(p + gn * 0.003f, bias);
                        float rough = clampf(mat.roughness, 0.08f, 0.96f);
                        float metal = clampf(mat.metallic, 0.0f, 1.0f);

                        Vec3 F0 = lerpv(Vec3(0.04f, 0.04f, 0.04f), mat.baseColor, metal);
                        Vec3 H = normalize(keyDir + V);
                        float ndh = std::max(0.0f, dot(n, H));
                        float vdh = std::max(0.0f, dot(V, H));
                        float a = rough * rough;
                        float a2 = a * a;
                        float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
                        float D = a2 / (PI * denom * denom + 1e-6f);
                        float k = (rough + 1.0f) * (rough + 1.0f) * 0.125f;
                        float G = (ndv / (ndv * (1.0f - k) + k)) * (ndl / (ndl * (1.0f - k) + k + 1e-6f));
                        float omv = 1.0f - vdh;
                        float omv2 = omv * omv;
                        Vec3 F = F0 + (Vec3(1.0f, 1.0f, 1.0f) - F0) * (omv2 * omv2 * omv);
                        Vec3 spec = F * (D * G / (4.0f * ndv * ndl + 1e-4f));
                        Vec3 kd = (Vec3(1.0f, 1.0f, 1.0f) - F) * (1.0f - metal);
                        Vec3 direct = (kd * mat.baseColor * (1.0f / PI) + spec) * (ndl * sh * 3.1f);

                        float fillNdl = std::max(0.0f, dot(n, fillDir));
                        float omndv = 1.0f - ndv;
                        float rim = (omndv * omndv * omndv) * std::max(0.15f, dot(n, rimDir));
                        Vec3 R = reflect(rd, n);
                        // Fast analytic studio softbox reflection (no expensive env loop)
                        float skyT = clampf(R.y * 0.5f + 0.5f, 0.0f, 1.0f);
                        float softbox = (R.y > 0.35f && R.x > -0.2f && R.x < 0.75f) ? 1.55f : 0.0f;
                        Vec3 envCol = lerpv(Vec3(0.24f, 0.26f, 0.30f), Vec3(0.95f, 0.97f, 1.02f), skyT * skyT) + Vec3(softbox, softbox * 0.98f, softbox * 0.94f);
                        Vec3 env = envCol * lerpf(0.22f, 0.88f, metal) * (1.0f - 0.50f * rough);
                        Vec3 amb = mat.baseColor * (0.14f + 0.22f * fillNdl) * (1.0f - 0.72f * metal);
                        col = (direct + amb + env * lerpv(Vec3(1, 1, 1), mat.baseColor, metal) + Vec3(0.45f, 0.48f, 0.54f) * (rim * 0.45f)) * ao + mat.emissive;
                        col = col * (1.0f - edgeFactor * 0.35f);
                    }

                    ls.meshPixels++;
                    ls.minX = std::min(ls.minX, x); ls.maxX = std::max(ls.maxX, x);
                    ls.minY = std::min(ls.minY, y); ls.maxY = std::max(ls.maxY, y);
                } else {
                    if (!diagMode && rd.y < -1e-4f) {
                        float tFloor = -cam.pos.y / rd.y;
                        Vec3 fp = cam.pos + rd * tFloor;
                        float r2 = fp.x * fp.x + fp.z * fp.z;
                        if (r2 < 14.0f) {
                            float sh = smap.samplePCF(fp + Vec3(0.0f, 0.002f, 0.0f), 0.004f);
                            float shadowTone = lerpf(0.40f, 1.0f, sh);
                            float vig = clampf(1.0f - r2 * 0.055f, 0.68f, 1.0f);
                            col = rig.floorAlbedo * (shadowTone * (std::max(0.0f, keyDir.y) * 0.95f + 0.42f) * vig);
                        } else {
                            float gy = clampf(static_cast<float>(y) / static_cast<float>(H), 0.0f, 1.0f);
                            col = lerpv(Vec3(0.56f, 0.59f, 0.64f), Vec3(0.76f, 0.78f, 0.81f), gy);
                        }
                    } else if (diagMode) {
                        float gy = static_cast<float>(y) / static_cast<float>(H);
                        col = lerpv(Vec3(0.92f, 0.94f, 0.96f), Vec3(0.84f, 0.87f, 0.91f), gy);
                    } else {
                        float gy = clampf(static_cast<float>(y) / static_cast<float>(H), 0.0f, 1.0f);
                        col = lerpv(Vec3(0.56f, 0.59f, 0.64f), Vec3(0.76f, 0.78f, 0.81f), gy);
                    }
                }

                static uint8_t srgbLut[1025];
                static bool lutInit = []() {
                    for (int i = 0; i <= 1024; ++i) {
                        float lin = static_cast<float>(i) * (1.0f / 1024.0f);
                        srgbLut[i] = static_cast<uint8_t>(clampf(linearToSrgb(lin) * 255.0f + 0.5f, 0.0f, 255.0f));
                    }
                    return true;
                }();
                (void)lutInit;
                Vec3 xCol = col * 1.05f;
                auto acesFast = [](float v) {
                    return clampf((v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f), 0.0f, 1.0f);
                };
                Vec3 c{acesFast(xCol.x), acesFast(xCol.y), acesFast(xCol.z)};
                ls.lumaSum += luma(c);
                ls.totalPixels++;
                ls.totalSamples++;
                size_t off = idx * 3u;
                outRgb[off + 0] = srgbLut[static_cast<int>(clampf(c.x, 0.0f, 1.0f) * 1024.0f)];
                outRgb[off + 1] = srgbLut[static_cast<int>(clampf(c.y, 0.0f, 1.0f) * 1024.0f)];
                outRgb[off + 2] = srgbLut[static_cast<int>(clampf(c.z, 0.0f, 1.0f) * 1024.0f)];
            }
        }
        tStats[tid] = ls;
    };

    int rowsPerThread = (H + static_cast<int>(nThreads) - 1) / static_cast<int>(nThreads);
    for (unsigned int tid = 0; tid < nThreads; ++tid) {
        int y0 = static_cast<int>(tid) * rowsPerThread;
        int y1 = std::min(H, y0 + rowsPerThread);
        if (y0 < y1) threads.emplace_back(shadeRows, tid, y0, y1);
    }
    for (auto& th : threads) th.join();

    if (stats) {
        TileStats agg;
        agg.tileW = W; agg.tileH = H;
        for (const auto& ts : tStats) {
            agg.totalPixels += ts.totalPixels; agg.meshPixels += ts.meshPixels;
            agg.backfacePixels += ts.backfacePixels; agg.totalSamples += ts.totalSamples;
            agg.lumaSum += ts.lumaSum;
            if (ts.maxX >= 0) {
                agg.minX = std::min(agg.minX, ts.minX); agg.maxX = std::max(agg.maxX, ts.maxX);
                agg.minY = std::min(agg.minY, ts.minY); agg.maxY = std::max(agg.maxY, ts.maxY);
            }
        }
        *stats = agg;
    }
}

static uint32_t pngCrc32(const uint8_t* data, size_t len) {
    static uint32_t tbl[256];
    static bool inited = false;
    if (!inited) {
        for (uint32_t n = 0; n < 256; ++n) {
            uint32_t c = n;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            tbl[n] = c;
        }
        inited = true;
    }
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < len; ++i) c = tbl[(c ^ data[i]) & 0xffu] ^ (c >> 8);
    return c ^ 0xffffffffu;
}

static bool writeFastPNG(const std::string& path, int W, int H, const std::vector<uint8_t>& rgb) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    auto putBE32 = [&](uint32_t v) {
        uint8_t b[4] = {
            static_cast<uint8_t>((v >> 24) & 0xff), static_cast<uint8_t>((v >> 16) & 0xff),
            static_cast<uint8_t>((v >> 8) & 0xff), static_cast<uint8_t>(v & 0xff)
        };
        out.write(reinterpret_cast<const char*>(b), 4);
    };
    auto writeChunk = [&](const char type[4], const uint8_t* payload, size_t len) {
        putBE32(static_cast<uint32_t>(len));
        out.write(type, 4);
        if (len > 0) out.write(reinterpret_cast<const char*>(payload), static_cast<std::streamsize>(len));
        std::vector<uint8_t> crcBuf(4 + len);
        std::memcpy(crcBuf.data(), type, 4);
        if (len > 0) std::memcpy(crcBuf.data() + 4, payload, len);
        putBE32(pngCrc32(crcBuf.data(), crcBuf.size()));
    };

    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    out.write(reinterpret_cast<const char*>(sig), 8);

    uint8_t ihdr[13] = {
        static_cast<uint8_t>((W >> 24) & 0xff), static_cast<uint8_t>((W >> 16) & 0xff),
        static_cast<uint8_t>((W >> 8) & 0xff), static_cast<uint8_t>(W & 0xff),
        static_cast<uint8_t>((H >> 24) & 0xff), static_cast<uint8_t>((H >> 16) & 0xff),
        static_cast<uint8_t>((H >> 8) & 0xff), static_cast<uint8_t>(H & 0xff),
        8, 2, 0, 0, 0
    };
    writeChunk("IHDR", ihdr, 13);

    size_t rowBytes = static_cast<size_t>(W) * 3u;
    std::vector<uint8_t> raw(static_cast<size_t>(H) * (rowBytes + 1u));
    for (int y = 0; y < H; ++y) {
        uint8_t* dst = raw.data() + static_cast<size_t>(y) * (rowBytes + 1u);
        dst[0] = 0;
        std::memcpy(dst + 1, rgb.data() + static_cast<size_t>(y) * rowBytes, rowBytes);
    }

    std::vector<uint8_t> zbuf;
#ifdef A3D_USE_ZLIB
    uLongf zlen = compressBound(static_cast<uLong>(raw.size()));
    zbuf.resize(zlen);
    if (compress2(zbuf.data(), &zlen, raw.data(), static_cast<uLong>(raw.size()), Z_BEST_SPEED) != Z_OK) return false;
    zbuf.resize(zlen);
#else
    zbuf.reserve(raw.size() + (raw.size() / 65535u + 1u) * 5u + 6u);
    zbuf.push_back(0x78); zbuf.push_back(0x01);
    uint32_t s1 = 1, s2 = 0;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t chunk = std::min<size_t>(65535u, raw.size() - pos);
        bool last = (pos + chunk >= raw.size());
        zbuf.push_back(last ? 0x01 : 0x00);
        uint16_t len16 = static_cast<uint16_t>(chunk);
        uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zbuf.push_back(len16 & 0xff); zbuf.push_back((len16 >> 8) & 0xff);
        zbuf.push_back(nlen16 & 0xff); zbuf.push_back((nlen16 >> 8) & 0xff);
        for (size_t i = 0; i < chunk; ++i) {
            uint8_t b = raw[pos + i];
            zbuf.push_back(b);
            s1 = (s1 + b) % 65521u;
            s2 = (s2 + s1) % 65521u;
        }
        pos += chunk;
    }
    uint32_t adler = (s2 << 16) | s1;
    zbuf.push_back((adler >> 24) & 0xff); zbuf.push_back((adler >> 16) & 0xff);
    zbuf.push_back((adler >> 8) & 0xff); zbuf.push_back(adler & 0xff);
#endif
    writeChunk("IDAT", zbuf.data(), zbuf.size());
    writeChunk("IEND", nullptr, 0);
    return out.good();
}

static bool loadA3DMToRaster(const std::string& path, RasterScene& sc) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[4] = {0};
    in.read(magic, 4);
    if (!in.good() || std::memcmp(magic, "A3DM", 4) != 0) return false;
    uint32_t ver = 0, nTris = 0, nMats = 0, nTexs = 0, flags = 0;
    in.read(reinterpret_cast<char*>(&ver), 4);
    in.read(reinterpret_cast<char*>(&nTris), 4);
    in.read(reinterpret_cast<char*>(&nMats), 4);
    in.read(reinterpret_cast<char*>(&nTexs), 4);
    in.read(reinterpret_cast<char*>(&flags), 4);
    if (!in.good() || ver != 2) return false;
    for (uint32_t i = 0; i < nTexs; ++i) {
        uint32_t w = 0, h = 0, ch = 0, isSrgb = 1;
        in.read(reinterpret_cast<char*>(&w), 4);
        in.read(reinterpret_cast<char*>(&h), 4);
        in.read(reinterpret_cast<char*>(&ch), 4);
        in.read(reinterpret_cast<char*>(&isSrgb), 4);
        in.seekg(static_cast<std::streamoff>(static_cast<size_t>(w) * h * 4u), std::ios::cur);
    }
    sc.mats.resize(nMats);
    for (uint32_t i = 0; i < nMats; ++i) {
        uint32_t raw[16];
        in.read(reinterpret_cast<char*>(raw), sizeof(raw));
        if (!in.good()) return false;
        auto f = [&](int k) { float v; std::memcpy(&v, &raw[k], 4); return v; };
        Material& m = sc.mats[i];
        m.baseColor = {f(0), f(1), f(2)};
        m.alpha = f(3);
        m.emissive = {f(4), f(5), f(6)};
        m.metallic = f(7);
        m.roughness = f(8);
        m.transmission = f(9);
        m.ior = f(10);
        m.clearcoat = f(11);
        m.flags = raw[14];
    }
    if (sc.mats.empty()) sc.mats.push_back(Material{});

    sc.tris.reserve(nTris);
    sc.worldMin = Vec3(1e30f, 1e30f, 1e30f);
    sc.worldMax = Vec3(-1e30f, -1e30f, -1e30f);
    for (uint32_t i = 0; i < nTris; ++i) {
        uint32_t raw[29];
        in.read(reinterpret_cast<char*>(raw), sizeof(raw));
        if (!in.good()) return false;
        auto f = [&](int k) { float v; std::memcpy(&v, &raw[k], 4); return v; };
        RasterTri rt;
        rt.v0 = {f(0), f(1), f(2)};
        rt.v1 = {f(3), f(4), f(5)};
        rt.v2 = {f(6), f(7), f(8)};
        Vec3 gn = cross(rt.v1 - rt.v0, rt.v2 - rt.v0);
        if (lengthSq(gn) < 1e-24f) continue;
        rt.geoN = normalize(gn);
        rt.n0 = normalize({f(9), f(10), f(11)});
        rt.n1 = normalize({f(12), f(13), f(14)});
        rt.n2 = normalize({f(15), f(16), f(17)});
        rt.matId = raw[27];
        rt.partId = raw[28];
        sc.worldMin = vmin(sc.worldMin, vmin(rt.v0, vmin(rt.v1, rt.v2)));
        sc.worldMax = vmax(sc.worldMax, vmax(rt.v0, vmax(rt.v1, rt.v2)));
        sc.tris.push_back(rt);
    }
    if (sc.tris.empty()) return true;
    Vec3 sz = sc.worldMax - sc.worldMin;
    sc.worldScale = std::max({sz.x, sz.y, sz.z, 1e-6f});
    Vec3 origin((sc.worldMin.x + sc.worldMax.x) * 0.5f, sc.worldMin.y, (sc.worldMin.z + sc.worldMax.z) * 0.5f);
    float invS = 1.0f / sc.worldScale;
    for (auto& t : sc.tris) {
        t.v0 = (t.v0 - origin) * invS;
        t.v1 = (t.v1 - origin) * invS;
        t.v2 = (t.v2 - origin) * invS;
    }
    sc.normMin = (sc.worldMin - origin) * invS;
    sc.normMax = (sc.worldMax - origin) * invS;
    return true;
}

static bool hasPngExt(const std::string& p) {
    return p.size() >= 4 && (p.substr(p.size() - 4) == ".png" || p.substr(p.size() - 4) == ".PNG");
}

// Ultra-Fast Instant Preview Renderer (--preset instant): 1-spp PBR + BVH4 key shadow + contact silhouette
// Designed for millisecond 4-view previews while keeping true ray-traced shadows
static void renderInstantTile(const BVH& bvh, const StudioRig& rig, const Camera& cam, const ClipPlane& clip,
                              std::vector<uint8_t>& outRgb, TileStats* stats = nullptr) {
    outRgb.resize(static_cast<size_t>(cam.width) * cam.height * 3u);
    Vec3 keyDir = !rig.lights.empty() ? normalize(rig.lights[0].center - Vec3(0.0f, 0.32f, 0.0f))
                                      : normalize(Vec3(0.55f, 0.85f, 0.42f));
    Vec3 fillDir = normalize(Vec3(-0.6f, 0.45f, 0.35f));

    unsigned int nThreads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<TileStats> threadStats(nThreads);
    constexpr int TILE = 16;
    int tilesX = (cam.width + TILE - 1) / TILE;
    int tilesY = (cam.height + TILE - 1) / TILE;
    int totalTiles = tilesX * tilesY;
    std::atomic<int> nextTile{0};

    std::vector<std::thread> threads;
    threads.reserve(nThreads);
    for (unsigned int tid = 0; tid < nThreads; ++tid) {
        threads.emplace_back([&, tid]() {
            TileStats ls;
            ls.tileW = cam.width; ls.tileH = cam.height;
            while (true) {
                int tIdx = nextTile.fetch_add(1, std::memory_order_relaxed);
                if (tIdx >= totalTiles) break;
                int tx = (tIdx % tilesX) * TILE;
                int ty = (tIdx / tilesX) * TILE;
                int xEnd = std::min(cam.width, tx + TILE);
                int yEnd = std::min(cam.height, ty + TILE);

                for (int y = ty; y < yEnd; ++y) {
                    for (int x = tx; x < xEnd; ++x) {
                        Vec3 ro, rd;
                        cam.generateRay(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f, 0.5f, 0.5f, ro, rd);
                        float tMesh = 1e30f, bu = 0, bv = 0;
                        int triId = -1;
                        bool hitMesh = bvh.intersect(ro, rd, tMesh, triId, bu, bv, clip);
                        CycloramaHit cyc = intersectCyclorama(ro, rd, hitMesh ? tMesh : 1e30f);

                        Vec3 col;
                        bool isMesh = hitMesh && (!cyc.hit || tMesh <= cyc.t);
                        if (isMesh) {
                            const HotTri& ht = bvh.hotTris[triId];
                            const TriAttrib& tr = bvh.attribs[ht.attribIdx];
                            float bw = 1.0f - bu - bv;
                            Vec3 p = ro + rd * tMesh;
                            Vec3 n = normalize(tr.n0 * bw + tr.n1 * bu + tr.n2 * bv);
                            Vec3 gn = tr.geoN;
                            bool backFace = dot(gn, rd) > 0.0f;
                            bool dbl = (tr.matId < bvh.mats.size()) && bvh.mats[tr.matId].doubleSided();
                            if (backFace && !dbl && !clip.enabled) ls.backfacePixels++;
                            if (backFace) { n = -n; gn = -gn; }
                            ShadingPoint sp = evalMaterialAtHit(bvh, tr, bw, bu, bv, p, n);
                            Vec3 sh = bvh.traceShadow(offsetRay(p, gn), keyDir, 10.0f, clip);
                            float ndl = std::max(0.0f, dot(n, keyDir));
                            float fill = std::max(0.0f, dot(n, fillDir)) * 0.25f;
                            Vec3 h = normalize(keyDir - rd);
                            float specPow = lerpf(8.0f, 96.0f, 1.0f - sp.roughness);
                            float spec = std::pow(std::max(0.0f, dot(n, h)), specPow) * lerpf(0.25f, 1.4f, sp.metallic);
                            Vec3 env = rig.evalEnv(reflect(rd, n)) * lerpf(0.25f, 0.85f, sp.metallic);
                            col = sp.albedo * (sh * (ndl * 1.35f) + Vec3(fill + 0.16f, fill + 0.17f, fill + 0.19f))
                                + lerpv(Vec3(1, 1, 1), sp.albedo, sp.metallic) * (sh * spec) + env * sp.albedo;
                            ls.meshPixels++;
                            ls.minX = std::min(ls.minX, x); ls.maxX = std::max(ls.maxX, x);
                            ls.minY = std::min(ls.minY, y); ls.maxY = std::max(ls.maxY, y);
                        } else if (cyc.hit) {
                            Vec3 sh = bvh.traceShadow(offsetRay(cyc.p, cyc.n), keyDir, 10.0f, clip);
                            float ndl = std::max(0.0f, dot(cyc.n, keyDir));
                            col = rig.floorAlbedo * (sh * (ndl * 1.15f) + Vec3(0.32f, 0.33f, 0.35f));
                        } else {
                            col = rig.evalEnv(rd);
                        }

                        Vec3 c = agxToneMap(col * 1.05f);
                        ls.lumaSum += luma(c);
                        ls.totalPixels++;
                        ls.totalSamples++;
                        size_t off = (static_cast<size_t>(y) * cam.width + x) * 3u;
                        outRgb[off + 0] = static_cast<uint8_t>(clampf(linearToSrgb(c.x) * 255.0f + 0.5f, 0.0f, 255.0f));
                        outRgb[off + 1] = static_cast<uint8_t>(clampf(linearToSrgb(c.y) * 255.0f + 0.5f, 0.0f, 255.0f));
                        outRgb[off + 2] = static_cast<uint8_t>(clampf(linearToSrgb(c.z) * 255.0f + 0.5f, 0.0f, 255.0f));
                    }
                }
            }
            threadStats[tid] = ls;
        });
    }
    for (auto& th : threads) th.join();

    if (stats) {
        TileStats agg;
        agg.tileW = cam.width; agg.tileH = cam.height;
        for (const auto& ts : threadStats) {
            agg.totalPixels += ts.totalPixels; agg.meshPixels += ts.meshPixels;
            agg.backfacePixels += ts.backfacePixels; agg.totalSamples += ts.totalSamples;
            agg.lumaSum += ts.lumaSum;
            if (ts.maxX >= 0) {
                agg.minX = std::min(agg.minX, ts.minX); agg.maxX = std::max(agg.maxX, ts.maxX);
                agg.minY = std::min(agg.minY, ts.minY); agg.maxY = std::max(agg.maxY, ts.maxY);
            }
        }
        *stats = agg;
    }
}

static void renderBeautyTile(const BVH& bvh, const StudioRig& rig, const Camera& cam, const ClipPlane& clip,
                             int spp, int maxBounces, bool denoise, bool clayOverride,
                             bool adaptive, bool shadowCatcher, float bevelRadius, float metalAniso,
                             std::vector<uint8_t>& outBuf, TileStats* stats = nullptr,
                             TemporalHistory* tempHist = nullptr) {
    TileBuffers tb;
    tb.resize(cam.width, cam.height);

    unsigned int nThreads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<TileStats> threadStats(nThreads);

    constexpr int TILE = 16;
    int tilesX = (cam.width + TILE - 1) / TILE;
    int tilesY = (cam.height + TILE - 1) / TILE;
    int totalTiles = tilesX * tilesY;
    std::atomic<int> nextTile{0};

    bool useAdaptive = adaptive && (spp >= 8);
    int minAdaptiveSppBg = std::min(spp, 4);
    int minAdaptiveSppMesh = std::min(spp, 8);

    std::vector<std::thread> threads;
    threads.reserve(nThreads);
    for (unsigned int tid = 0; tid < nThreads; ++tid) {
        threads.emplace_back([&, tid]() {
            TileStats localStats;
            while (true) {
                int tIdx = nextTile.fetch_add(1, std::memory_order_relaxed);
                if (tIdx >= totalTiles) break;
                int tx = (tIdx % tilesX) * TILE;
                int ty = (tIdx / tilesX) * TILE;
                int xEnd = std::min(cam.width, tx + TILE);
                int yEnd = std::min(cam.height, ty + TILE);

                for (int y = ty; y < yEnd; ++y) {
                    for (int x = tx; x < xEnd; ++x) {
                        uint32_t pixSeed = hash32(static_cast<uint32_t>(y * 4099 + x * 131 + 17));
                        RNG rng(pixSeed);
                        float shiftX = rng.next();
                        float shiftY = rng.next();

                        Vec3 radSum(0, 0, 0), albSum(0, 0, 0), nrmSum(0, 0, 0);
                        float depSum = 0.0f;
                        float shVisSum = 0.0f;
                        float scAlphaSum = 0.0f;
                        int meshHits = 0;
                        int backHits = 0;
                        uint8_t domMask = 0;

                        // Welford variance tracker for adaptive early stopping
                        float meanL = 0.0f, m2L = 0.0f;
                        int sUsed = 0;

                        for (int s = 0; s < spp; ++s) {
                            float jx, jy;
                            r2Sample(s, shiftX, shiftY, jx, jy);
                            Vec3 ro, rd;
                            cam.generateRay(static_cast<float>(x) + jx, static_cast<float>(y) + jy,
                                            rng.next(), rng.next(), ro, rd);

                            Vec3 a, n;
                            float d = 10.0f, shVis = 1.0f, scA = 0.0f;
                            uint8_t hm = 0;
                            bool pmHit = false, pmBack = false;
                            Vec3 r = tracePath(bvh, rig, clip, ro, rd, maxBounces, rng, clayOverride,
                                               shadowCatcher, bevelRadius, metalAniso, a, n, d, shVis, scA, hm, pmHit, pmBack);
                            if (isFiniteVec(r)) {
                                radSum += r;
                                float lum = luma(r);
                                float delta = lum - meanL;
                                meanL += delta / static_cast<float>(s + 1);
                                m2L += delta * (lum - meanL);
                            }
                            albSum += a;
                            nrmSum += n;
                            depSum += d;
                            shVisSum += shVis;
                            scAlphaSum += scA;
                            if (pmHit) {
                                meshHits++;
                                domMask = 1;
                            } else if (domMask == 0 && hm == 2) {
                                domMask = 2;
                            }
                            if (pmBack) backHits++;
                            sUsed = s + 1;

                            if (useAdaptive && (sUsed & 3) == 0 && sUsed < spp) {
                                float avgSh = shVisSum / static_cast<float>(sUsed);
                                bool isPlainBg = (domMask != 1) && (avgSh > 0.97f);
                                int minS = isPlainBg ? minAdaptiveSppBg : minAdaptiveSppMesh;
                                if (sUsed >= minS) {
                                    float var = m2L / static_cast<float>(sUsed - 1);
                                    float sem = std::sqrt(var / static_cast<float>(sUsed));
                                    float tol = isPlainBg ? 0.045f : ((domMask == 1) ? 0.020f : 0.025f);
                                    if (sem <= tol * std::max(meanL, 0.08f)) {
                                        if (isPlainBg || avgSh < 0.05f || avgSh > 0.95f || sUsed >= spp / 2) {
                                            break;
                                        }
                                    }
                                }
                            }
                        }

                        float invSpp = 1.0f / static_cast<float>(sUsed);
                        size_t idx = static_cast<size_t>(y) * cam.width + x;
                        tb.beauty[idx] = radSum * invSpp;
                        tb.albedo[idx] = albSum * invSpp;
                        tb.normal[idx] = normalize(nrmSum * invSpp);
                        tb.depth[idx] = depSum * invSpp;
                        tb.shadowAov[idx] = shVisSum * invSpp;
                        tb.shadowCatcherA[idx] = scAlphaSum * invSpp;
                        tb.hitMask[idx] = domMask;

                        localStats.totalPixels++;
                        localStats.totalSamples += static_cast<uint64_t>(sUsed);
                        if (meshHits * 2 >= sUsed) {
                            localStats.meshPixels++;
                            localStats.minX = std::min(localStats.minX, x);
                            localStats.maxX = std::max(localStats.maxX, x);
                            localStats.minY = std::min(localStats.minY, y);
                            localStats.maxY = std::max(localStats.maxY, y);
                        }
                        if (backHits * 2 >= sUsed) localStats.backfacePixels++;
                    }
                }
            }
            threadStats[tid] = localStats;
        });
    }
    for (auto& th : threads) th.join();

    if (denoise && spp >= 4) {
        denoiseATrous(tb, spp >= 16 ? 3 : 2, shadowCatcher);
    }

    // Temporal Reprojection Accumulation across animation frames (~3.5x effective SPP stability)
    if (tempHist && !shadowCatcher) {
        if (tempHist->valid && tempHist->w == cam.width && tempHist->h == cam.height) {
            std::vector<Vec3> blended = tb.beauty;
            for (int y = 0; y < cam.height; ++y) {
                for (int x = 0; x < cam.width; ++x) {
                    size_t idx = static_cast<size_t>(y) * cam.width + x;
                    if (tb.hitMask[idx] == 0) continue;
                    Vec3 ro, rd;
                    cam.generateRay(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f, 0.5f, 0.5f, ro, rd);
                    Vec3 wp = ro + rd * tb.depth[idx];
                    float px = 0.0f, py = 0.0f;
                    if (tempHist->prevCam.projectToPixel(wp, px, py)) {
                        int ix = static_cast<int>(px);
                        int iy = static_cast<int>(py);
                        if (ix >= 0 && ix < cam.width && iy >= 0 && iy < cam.height) {
                            size_t pidx = static_cast<size_t>(iy) * cam.width + ix;
                            float prevDist = length(wp - tempHist->prevCam.pos);
                            if (tempHist->hitMask[pidx] == tb.hitMask[idx] &&
                                std::abs(tempHist->depth[pidx] - prevDist) < 0.04f) {
                                blended[idx] = lerpv(tb.beauty[idx], tempHist->beauty[pidx], 0.30f);
                            }
                        }
                    }
                }
            }
            tb.beauty.swap(blended);
        }
        tempHist->valid = true;
        tempHist->prevCam = cam;
        tempHist->w = cam.width;
        tempHist->h = cam.height;
        tempHist->beauty = tb.beauty;
        tempHist->depth = tb.depth;
        tempHist->hitMask = tb.hitMask;
    }

    size_t ch = shadowCatcher ? 4u : 3u;
    outBuf.resize(static_cast<size_t>(cam.width) * cam.height * ch);
    TileStats agg;
    agg.tileW = cam.width;
    agg.tileH = cam.height;
    for (const auto& ts : threadStats) {
        agg.totalPixels += ts.totalPixels;
        agg.meshPixels += ts.meshPixels;
        agg.backfacePixels += ts.backfacePixels;
        agg.totalSamples += ts.totalSamples;
        if (ts.maxX >= 0) {
            agg.minX = std::min(agg.minX, ts.minX);
            agg.maxX = std::max(agg.maxX, ts.maxX);
            agg.minY = std::min(agg.minY, ts.minY);
            agg.maxY = std::max(agg.maxY, ts.maxY);
        }
    }

    for (size_t i = 0; i < tb.beauty.size(); ++i) {
        if (shadowCatcher) {
            if (tb.hitMask[i] == 1) {
                Vec3 c = agxToneMap(tb.beauty[i] * 1.05f);
                agg.lumaSum += luma(c);
                if (maxComp(c) > 0.985f) agg.specClipPixels++;
                outBuf[i * 4 + 0] = static_cast<uint8_t>(clampf(linearToSrgb(c.x) * 255.0f + 0.5f, 0.0f, 255.0f));
                outBuf[i * 4 + 1] = static_cast<uint8_t>(clampf(linearToSrgb(c.y) * 255.0f + 0.5f, 0.0f, 255.0f));
                outBuf[i * 4 + 2] = static_cast<uint8_t>(clampf(linearToSrgb(c.z) * 255.0f + 0.5f, 0.0f, 255.0f));
                outBuf[i * 4 + 3] = 255;
            } else if (tb.hitMask[i] == 2) {
                uint8_t a = static_cast<uint8_t>(clampf(tb.shadowCatcherA[i] * 255.0f + 0.5f, 0.0f, 255.0f));
                outBuf[i * 4 + 0] = 0;
                outBuf[i * 4 + 1] = 0;
                outBuf[i * 4 + 2] = 0;
                outBuf[i * 4 + 3] = a;
            } else {
                outBuf[i * 4 + 0] = 0;
                outBuf[i * 4 + 1] = 0;
                outBuf[i * 4 + 2] = 0;
                outBuf[i * 4 + 3] = 0;
            }
        } else {
            Vec3 c = agxToneMap(tb.beauty[i] * 1.05f);
            float lum = luma(c);
            agg.lumaSum += lum;
            if (tb.hitMask[i] == 1 && maxComp(c) > 0.985f) agg.specClipPixels++;
            outBuf[i * 3 + 0] = static_cast<uint8_t>(clampf(linearToSrgb(c.x) * 255.0f + 0.5f, 0.0f, 255.0f));
            outBuf[i * 3 + 1] = static_cast<uint8_t>(clampf(linearToSrgb(c.y) * 255.0f + 0.5f, 0.0f, 255.0f));
            outBuf[i * 3 + 2] = static_cast<uint8_t>(clampf(linearToSrgb(c.z) * 255.0f + 0.5f, 0.0f, 255.0f));
        }
    }

    if (stats) *stats = agg;
}

static void renderDiagnosticTile(const BVH& bvh, const Camera& cam, const ClipPlane& clip,
                                 const std::string& diagMode, std::vector<uint8_t>& outRgb,
                                 TileStats* stats = nullptr) {
    outRgb.resize(static_cast<size_t>(cam.width) * cam.height * 3u);
    Vec3 keyDir = normalize(Vec3(0.55f, 0.85f, 0.42f));
    Vec3 darkBg(0.055f, 0.062f, 0.080f);
    bool encodeSrgb = (diagMode != "normals");

    unsigned int nThreads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<TileStats> threadStats(nThreads);
    constexpr int TILE = 16;
    int tilesX = (cam.width + TILE - 1) / TILE;
    int tilesY = (cam.height + TILE - 1) / TILE;
    int totalTiles = tilesX * tilesY;
    std::atomic<int> nextTile{0};

    std::vector<std::thread> threads;
    threads.reserve(nThreads);
    for (unsigned int tid = 0; tid < nThreads; ++tid) {
        threads.emplace_back([&, tid]() {
            TileStats ls;
            while (true) {
                int tIdx = nextTile.fetch_add(1, std::memory_order_relaxed);
                if (tIdx >= totalTiles) break;
                int tx = (tIdx % tilesX) * TILE;
                int ty = (tIdx / tilesX) * TILE;
                int xEnd = std::min(cam.width, tx + TILE);
                int yEnd = std::min(cam.height, ty + TILE);

                for (int y = ty; y < yEnd; ++y) {
                    for (int x = tx; x < xEnd; ++x) {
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
                                const HotTri& ht = bvh.hotTris[triId];
                                const TriAttrib& tr = bvh.attribs[ht.attribIdx];
                                float bw = 1.0f - bu - bv;
                                Vec3 nRaw = normalize(tr.n0 * bw + tr.n1 * bu + tr.n2 * bv);
                                bool isDoubleSided = (tr.matId < bvh.mats.size()) && bvh.mats[tr.matId].doubleSided();
                                bool backFace = dot(tr.geoN, rd) > 0.0f;
                                if (backFace && !isDoubleSided && !clip.enabled) backHits++;

                                Vec3 nShade = backFace ? -nRaw : nRaw;
                                float ndl = clampf(dot(nShade, keyDir), 0.0f, 1.0f);

                                float wire = 0.0f;
                                if (diagMode == "wire" || diagMode == "hybrid") {
                                    float x0, y0, x1, y1, x2, y2;
                                    if (cam.projectToPixel(ht.v0, x0, y0) &&
                                        cam.projectToPixel(ht.v0 + ht.e1, x1, y1) &&
                                        cam.projectToPixel(ht.v0 + ht.e2, x2, y2)) {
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
    std::vector<BuildTri> rawTris;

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
            BuildTri& t = rawTris[i];
            Vec3 v0{f(0), f(1), f(2)};
            Vec3 v1{f(3), f(4), f(5)};
            Vec3 v2{f(6), f(7), f(8)};
            t.v0 = v0;
            t.e1 = v1 - v0;
            t.e2 = v2 - v0;
            t.attr.n0 = normalize({f(9), f(10), f(11)});
            t.attr.n1 = normalize({f(12), f(13), f(14)});
            t.attr.n2 = normalize({f(15), f(16), f(17)});
            t.attr.uv0[0] = f(18); t.attr.uv0[1] = f(19);
            t.attr.uv1[0] = f(20); t.attr.uv1[1] = f(21);
            t.attr.uv2[0] = f(22); t.attr.uv2[1] = f(23);
            t.attr.vcol = {f(24), f(25), f(26)};
            t.attr.matId = raw[27];
            t.attr.partId = raw[28];
        }
    } else {
        std::memcpy(&nTris, magic, 4);
        rawTris.resize(nTris);
        bvh.mats.resize(nTris);
        for (uint32_t i = 0; i < nTris; ++i) {
            float buf[23];
            in.read(reinterpret_cast<char*>(buf), sizeof(buf));
            if (!in.good()) return false;
            BuildTri& t = rawTris[i];
            Vec3 v0{buf[0], buf[1], buf[2]};
            Vec3 v1{buf[3], buf[4], buf[5]};
            Vec3 v2{buf[6], buf[7], buf[8]};
            t.v0 = v0;
            t.e1 = v1 - v0;
            t.e2 = v2 - v0;
            t.attr.n0 = normalize({buf[9], buf[10], buf[11]});
            t.attr.n1 = normalize({buf[12], buf[13], buf[14]});
            t.attr.n2 = normalize({buf[15], buf[16], buf[17]});
            t.attr.matId = i;
            t.attr.partId = 0;
            bvh.mats[i].baseColor = {buf[18], buf[19], buf[20]};
            bvh.mats[i].metallic = buf[21];
            bvh.mats[i].roughness = buf[22];
        }
    }

    if (bvh.mats.empty()) bvh.mats.push_back(Material{});

    outMin = Vec3(1e30f, 1e30f, 1e30f);
    outMax = Vec3(-1e30f, -1e30f, -1e30f);
    std::vector<BuildTri> validTris;
    validTris.reserve(rawTris.size());

    for (auto& t : rawTris) {
        Vec3 v1 = t.v0 + t.e1;
        Vec3 v2 = t.v0 + t.e2;
        if (!isFiniteVec(t.v0) || !isFiniteVec(v1) || !isFiniteVec(v2)) continue;
        Vec3 gn = cross(t.e1, t.e2);
        if (lengthSq(gn) < 1e-24f) continue;
        t.attr.geoN = normalize(gn);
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

    for (auto& t : validTris) {
        t.v0 = (t.v0 - origin) * invScale;
        t.e1 = t.e1 * invScale;
        t.e2 = t.e2 * invScale;
        Vec3 v1 = t.v0 + t.e1;
        Vec3 v2 = t.v0 + t.e2;
        t.c = (t.v0 + v1 + v2) * (1.0f / 3.0f);
        t.bmin = vmin(t.v0, vmin(v1, v2));
        t.bmax = vmax(t.v0, vmax(v1, v2));
    }

    bvh.buildFromTriangles(validTris);
    return true;
}

static bool writePPM(const std::string& path, int W, int H, const std::vector<uint8_t>& rgb) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "P6\n" << W << " " << H << "\n255\n";
    out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return out.good();
}

// Netpbm PAM (P7 RGBA) for transparent shadow-catcher output (natively readable by Pillow)
static bool writePAM_RGBA(const std::string& path, int W, int H, const std::vector<uint8_t>& rgba) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out << "P7\nWIDTH " << W << "\nHEIGHT " << H
        << "\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n";
    out.write(reinterpret_cast<const char*>(rgba.data()), static_cast<std::streamsize>(rgba.size()));
    return out.good();
}

static void blitTile(std::vector<uint8_t>& canvas, int cw, int dstX, int dstY,
                     const std::vector<uint8_t>& tile, int tw, int th, size_t ch = 3u) {
    for (int y = 0; y < th; ++y) {
        const uint8_t* srcRow = tile.data() + static_cast<size_t>(y) * tw * ch;
        uint8_t* dstRow = canvas.data() + (static_cast<size_t>(dstY + y) * cw + static_cast<size_t>(dstX)) * ch;
        std::memcpy(dstRow, srcRow, static_cast<size_t>(tw) * ch);
    }
}

static ClipPlane parseClipSpec(const std::string& clipSpec, const Vec3& normMin, const Vec3& normMax,
                               const Vec3& worldOrigin, float worldScale) {
    ClipPlane clip;
    if (clipSpec.empty() || clipSpec == "-") return clip;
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
    return clip;
}

static int aether3d_main_impl(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: aether3d_rt <mesh.bin> <out.ppm|-> [--mode sheet|hero|turnaround|classic] "
                  << "[--preset draft|studio|hero] [--spp N] [--size PX] [--width W] [--height H] "
                  << "[--lighting NAME] [--hdr PATH] [--keep-studio-lights] [--shadow-catcher] [--no-adaptive] "
                  << "[--camera AZ,EL] [--focal MM] [--dof FSTOP] [--clip-plane x|y|z=VAL|mid] "
                  << "[--diag-mode hybrid|normals|partid|wire] [--metrics-out FILE.json] "
                  << "[--batch-frames FILE.txt] [--raw-stdout]\n";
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
    std::string batchFramesPath;
    bool shadowCatcher = false;
    bool keepStudioLights = false;
    bool adaptive = true;
    bool rawStdout = false;
    int sppOverride = -1;
    int sizeOverride = -1, widthOverride = -1, heightOverride = -1;
    float camAz = 38.0f, camEl = 26.0f;
    float focalMm = 50.0f;
    float dofFstop = 0.0f;
    float bevelRadius = 0.0f;
    float metalAniso = 0.25f;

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
        else if (a == "--batch-frames") batchFramesPath = nextVal();
        else if (a == "--shadow-catcher") shadowCatcher = true;
        else if (a == "--keep-studio-lights") keepStudioLights = true;
        else if (a == "--no-adaptive") adaptive = false;
        else if (a == "--raw-stdout") rawStdout = true;
        else if (a == "--spp") sppOverride = std::atoi(nextVal().c_str());
        else if (a == "--size") sizeOverride = std::atoi(nextVal().c_str());
        else if (a == "--width") widthOverride = std::atoi(nextVal().c_str());
        else if (a == "--height") heightOverride = std::atoi(nextVal().c_str());
        else if (a == "--focal") focalMm = std::strtof(nextVal().c_str(), nullptr);
        else if (a == "--dof") dofFstop = std::strtof(nextVal().c_str(), nullptr);
        else if (a == "--bevel-radius") bevelRadius = std::strtof(nextVal().c_str(), nullptr);
        else if (a == "--aniso") metalAniso = clampf(std::strtof(nextVal().c_str(), nullptr), 0.0f, 0.95f);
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
    bool rasterMode = (preset == "raster");
    bool instantMode = (preset == "instant");
    if (rasterMode) {
        tileSz = 320; spp = 1; maxBounces = 1; denoise = false;
    } else if (instantMode) {
        tileSz = 320; spp = 1; maxBounces = 1; denoise = false;
    } else if (preset == "draft") {
        tileSz = 320; spp = 4; maxBounces = 2; denoise = true;
    } else if (preset == "hero") {
        tileSz = (mode == "hero") ? 960 : 600; spp = 48; maxBounces = 4; denoise = true;
    } else {
        tileSz = (mode == "hero") ? 640 : 480; spp = 16; maxBounces = 3; denoise = true;
    }
    if (sppOverride > 0) spp = std::max(1, sppOverride);
    if (sizeOverride > 0) tileSz = std::max(64, std::min(2048, sizeOverride));

    auto t0 = std::chrono::steady_clock::now();

    if (rasterMode) {
        RasterScene rsc;
        if (!loadA3DMToRaster(meshPath, rsc)) return 2;
        StudioRig rig = StudioRig::build(lighting);
        Vec3 keyDir = !rig.lights.empty() ? normalize(rig.lights[0].center - Vec3(0.0f, 0.32f, 0.0f))
                                          : normalize(Vec3(0.55f, 0.85f, 0.42f));
        ShadowMap smap;
        smap.build(rsc, keyDir, 512);

        int outW = (widthOverride > 0) ? std::max(64, std::min(3840, widthOverride)) : tileSz;
        int outH = (heightOverride > 0) ? std::max(64, std::min(2160, heightOverride)) : tileSz;
        std::vector<uint8_t> finalBuf;
        TileStats mainStats;

        if (mode == "hero") {
            Camera cam = Camera::autoFrame(rsc.normMin, rsc.normMax, camAz, camEl, focalMm, 0.0f, outW, outH);
            renderRasterTile(rsc, smap, rig, cam, false, finalBuf, &mainStats);
        } else if (mode == "turnaround") {
            outW = tileSz * 4; outH = tileSz;
            finalBuf.assign(static_cast<size_t>(outW) * outH * 3u, 0);
            const float azs[4] = {camAz, camAz + 90.0f, camAz + 180.0f, camAz + 270.0f};
            const float els[4] = {camEl, camEl, camEl, 55.0f};
            for (int i = 0; i < 4; ++i) {
                Camera cam = Camera::autoFrame(rsc.normMin, rsc.normMax, azs[i], els[i], focalMm, 0.0f, tileSz, tileSz);
                std::vector<uint8_t> tile;
                TileStats ts;
                renderRasterTile(rsc, smap, rig, cam, false, tile, &ts);
                blitTile(finalBuf, outW, i * tileSz, 0, tile, tileSz, tileSz);
                if (i == 0) mainStats = ts;
            }
        } else {
            outW = tileSz * 4; outH = tileSz;
            finalBuf.assign(static_cast<size_t>(outW) * outH * 3u, 0);
            Camera cFront = Camera::autoFrame(rsc.normMin, rsc.normMax, camAz, camEl, focalMm, 0.0f, tileSz, tileSz);
            Camera cRear  = Camera::autoFrame(rsc.normMin, rsc.normMax, camAz + 180.0f, camEl, focalMm, 0.0f, tileSz, tileSz);
            Camera cTop   = Camera::autoFrame(rsc.normMin, rsc.normMax, camAz, 72.0f, focalMm, 0.0f, tileSz, tileSz);
            std::vector<uint8_t> tFront, tRear, tTop, tDiag;
            TileStats sFront, sRear, sDiag;
            renderRasterTile(rsc, smap, rig, cFront, false, tFront, &sFront);
            renderRasterTile(rsc, smap, rig, cRear,  false, tRear,  &sRear);
            renderRasterTile(rsc, smap, rig, cTop,   false, tTop,   nullptr);
            renderRasterTile(rsc, smap, rig, cFront, true,  tDiag,  &sDiag);
            blitTile(finalBuf, outW, 0 * tileSz, 0, tFront, tileSz, tileSz);
            blitTile(finalBuf, outW, 1 * tileSz, 0, tRear,  tileSz, tileSz);
            blitTile(finalBuf, outW, 2 * tileSz, 0, tTop,   tileSz, tileSz);
            blitTile(finalBuf, outW, 3 * tileSz, 0, tDiag,  tileSz, tileSz);
            mainStats = sFront;
            mainStats.backfacePixels = std::max({sFront.backfacePixels, sRear.backfacePixels, sDiag.backfacePixels});
        }

        bool wrote = hasPngExt(outPath) ? writeFastPNG(outPath, outW, outH, finalBuf)
                                        : writePPM(outPath, outW, outH, finalBuf);
        if (!wrote) return 3;
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (!metricsPath.empty()) {
            double frameCov = mainStats.totalPixels > 0 ? (100.0 * mainStats.meshPixels / mainStats.totalPixels) : 0.0;
            double backPct  = mainStats.meshPixels > 0 ? (100.0 * mainStats.backfacePixels / mainStats.meshPixels) : 0.0;
            double meanLum  = mainStats.totalPixels > 0 ? (mainStats.lumaSum / mainStats.totalPixels) : 0.0;
            double bboxSpanPct = 0.0;
            if (mainStats.maxX >= 0 && mainStats.tileW > 0 && mainStats.tileH > 0) {
                bboxSpanPct = std::max(100.0 * (mainStats.maxX - mainStats.minX + 1) / mainStats.tileW,
                                       100.0 * (mainStats.maxY - mainStats.minY + 1) / mainStats.tileH);
            }
            Vec3 sz = rsc.worldMax - rsc.worldMin;
            std::ofstream mf(metricsPath);
            mf << std::fixed << std::setprecision(4);
            mf << "{\n"
               << "  \"empty_scene\": " << (rsc.tris.empty() ? "true" : "false") << ",\n"
               << "  \"tris_rendered\": " << rsc.tris.size() << ",\n"
               << "  \"bvh_nodes\": 0,\n"
               << "  \"bvh_type\": \"RASTER_SHADOWMAP_SIMD\",\n"
               << "  \"mode\": \"" << mode << "\",\n"
               << "  \"preset\": \"raster\",\n"
               << "  \"lighting\": \"" << lighting << "\",\n"
               << "  \"shadow_catcher\": false,\n"
               << "  \"spp\": 1,\n"
               << "  \"avg_spp\": 1.0,\n"
               << "  \"width\": " << outW << ",\n"
               << "  \"height\": " << outH << ",\n"
               << "  \"render_ms\": " << ms << ",\n"
               << "  \"frame_coverage_pct\": " << frameCov << ",\n"
               << "  \"bbox_span_pct\": " << bboxSpanPct << ",\n"
               << "  \"backface_pixel_pct\": " << backPct << ",\n"
               << "  \"specular_clip_pct\": 0.0,\n"
               << "  \"mean_luminance\": " << meanLum << ",\n"
               << "  \"bbox_min\": [" << rsc.worldMin.x << ", " << rsc.worldMin.y << ", " << rsc.worldMin.z << "],\n"
               << "  \"bbox_max\": [" << rsc.worldMax.x << ", " << rsc.worldMax.y << ", " << rsc.worldMax.z << "],\n"
               << "  \"size_world\": [" << sz.x << ", " << sz.y << ", " << sz.z << "]\n"
               << "}\n";
        }
        return 0;
    }

    BVH bvh;
    Vec3 worldMin, worldMax;
    float worldScale = 1.0f;
    if (!loadA3DM(meshPath, bvh, worldMin, worldMax, worldScale)) return 2;

    Vec3 worldOrigin((worldMin.x + worldMax.x) * 0.5f, worldMin.y, (worldMin.z + worldMax.z) * 0.5f);
    Vec3 normMin = (worldMin - worldOrigin) / worldScale;
    Vec3 normMax = (worldMax - worldOrigin) / worldScale;

    StudioRig rig = StudioRig::build(lighting);
    if (!hdrPath.empty()) {
        if (rig.hdr.loadHDR(hdrPath)) {
            if (!keepStudioLights) {
                rig.lights.clear();
                rig.rebuildLightCDF();
            }
        } else {
            std::cerr << "WARNING: Failed to load HDRI '" << hdrPath << "', falling back to studio rig.\n";
        }
    }

    int outW = (widthOverride > 0) ? std::max(64, std::min(3840, widthOverride)) : tileSz;
    int outH = (heightOverride > 0) ? std::max(64, std::min(2160, heightOverride)) : tileSz;

    // Persistent Batch Frame Mode: builds BVH once, renders all frames, streams RGB24 to stdout or files
    if (!batchFramesPath.empty()) {
        std::ifstream bf(batchFramesPath);
        if (!bf) {
            std::cerr << "ERROR: Cannot open batch frames file: " << batchFramesPath << "\n";
            return 4;
        }
        std::string line;
        std::vector<uint8_t> frameBuf;
        TemporalHistory tempHist;
        while (std::getline(bf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            float fAz = camAz, fEl = camEl, fFocal = focalMm, fDof = dofFstop;
            std::string fClip = "-", fOut = "-";
            if (!(iss >> fAz >> fEl >> fFocal >> fDof >> fClip)) continue;
            iss >> fOut;
            ClipPlane clip = parseClipSpec(fClip, normMin, normMax, worldOrigin, worldScale);
            Camera cam = Camera::autoFrame(normMin, normMax, fAz, fEl, fFocal, fDof, outW, outH);
            if (instantMode) renderInstantTile(bvh, rig, cam, clip, frameBuf, nullptr);
            else renderBeautyTile(bvh, rig, cam, clip, spp, maxBounces, denoise, false, adaptive, shadowCatcher, bevelRadius, metalAniso, frameBuf, nullptr, &tempHist);
            if (rawStdout) {
                std::cout.write(reinterpret_cast<const char*>(frameBuf.data()),
                                static_cast<std::streamsize>(frameBuf.size()));
                if (!std::cout.good()) return 5;
            } else if (!fOut.empty() && fOut != "-") {
                bool ok = shadowCatcher ? writePAM_RGBA(fOut, outW, outH, frameBuf)
                                        : writePPM(fOut, outW, outH, frameBuf);
                if (!ok) return 3;
            }
        }
        if (rawStdout) std::cout.flush();
        return 0;
    }

    ClipPlane clip = parseClipSpec(clipSpec, normMin, normMax, worldOrigin, worldScale);
    std::vector<uint8_t> finalBuf;
    TileStats mainStats;

    if (mode == "hero") {
        Camera cam = Camera::autoFrame(normMin, normMax, camAz, camEl, focalMm, dofFstop, outW, outH);
        if (instantMode) renderInstantTile(bvh, rig, cam, clip, finalBuf, &mainStats);
        else renderBeautyTile(bvh, rig, cam, clip, spp, maxBounces, denoise, false, adaptive, shadowCatcher, bevelRadius, metalAniso, finalBuf, &mainStats);
    } else if (mode == "turnaround") {
        shadowCatcher = false;
        outW = tileSz * 4;
        outH = tileSz;
        finalBuf.assign(static_cast<size_t>(outW) * outH * 3u, 0);
        const float azs[4] = {camAz, camAz + 90.0f, camAz + 180.0f, camAz + 270.0f};
        const float els[4] = {camEl, camEl, camEl, 55.0f};
        for (int i = 0; i < 4; ++i) {
            Camera cam = Camera::autoFrame(normMin, normMax, azs[i], els[i], focalMm, 0.0f, tileSz, tileSz);
            std::vector<uint8_t> tile;
            TileStats ts;
            if (instantMode) renderInstantTile(bvh, rig, cam, clip, tile, &ts);
            else renderBeautyTile(bvh, rig, cam, clip, spp, maxBounces, denoise, false, adaptive, false, bevelRadius, metalAniso, tile, &ts);
            blitTile(finalBuf, outW, i * tileSz, 0, tile, tileSz, tileSz);
            if (i == 0) mainStats = ts;
        }
    } else if (mode == "classic") {
        shadowCatcher = false;
        outW = tileSz * 4;
        outH = tileSz;
        finalBuf.assign(static_cast<size_t>(outW) * outH * 3u, 0);
        Camera cam = Camera::autoFrame(normMin, normMax, camAz, camEl, focalMm, 0.0f, tileSz, tileSz);
        std::vector<uint8_t> t0rgb, t1rgb, t2rgb, t3rgb;
        TileStats s0, s1;
        renderBeautyTile(bvh, rig, cam, clip, spp, maxBounces, denoise, false, adaptive, false, bevelRadius, metalAniso, t0rgb, &s0);
        renderDiagnosticTile(bvh, cam, clip, "normals", t1rgb, &s1);
        renderDiagnosticTile(bvh, cam, clip, "wire", t2rgb, nullptr);
        renderBeautyTile(bvh, rig, cam, clip, std::max(4, spp / 2), 2, denoise, true, adaptive, false, 0.0f, 0.0f, t3rgb, nullptr);
        blitTile(finalBuf, outW, 0 * tileSz, 0, t0rgb, tileSz, tileSz);
        blitTile(finalBuf, outW, 1 * tileSz, 0, t1rgb, tileSz, tileSz);
        blitTile(finalBuf, outW, 2 * tileSz, 0, t2rgb, tileSz, tileSz);
        blitTile(finalBuf, outW, 3 * tileSz, 0, t3rgb, tileSz, tileSz);
        mainStats = s0;
        mainStats.backfacePixels = s1.backfacePixels;
    } else {
        shadowCatcher = false;
        outW = tileSz * 4;
        outH = tileSz;
        finalBuf.assign(static_cast<size_t>(outW) * outH * 3u, 0);
        Camera cFront = Camera::autoFrame(normMin, normMax, camAz, camEl, focalMm, 0.0f, tileSz, tileSz);
        Camera cRear = Camera::autoFrame(normMin, normMax, camAz + 180.0f, camEl, focalMm, 0.0f, tileSz, tileSz);
        Camera cTop = Camera::autoFrame(normMin, normMax, clip.enabled ? (camAz + 90.0f) : camAz,
                                        clip.enabled ? 18.0f : 72.0f, focalMm, 0.0f, tileSz, tileSz);

        std::vector<uint8_t> tFront, tRear, tTop, tDiag;
        TileStats sFront, sRear, sDiag;
        ClipPlane noClip;
        if (instantMode) renderInstantTile(bvh, rig, cFront, noClip, tFront, &sFront);
        else renderBeautyTile(bvh, rig, cFront, noClip, spp, maxBounces, denoise, false, adaptive, false, bevelRadius, metalAniso, tFront, &sFront);
        if (instantMode) renderInstantTile(bvh, rig, cRear, noClip, tRear, &sRear);
        else renderBeautyTile(bvh, rig, cRear, noClip, std::max(4, spp / 2), maxBounces, denoise, false, adaptive, false, bevelRadius, metalAniso, tRear, &sRear);
        if (instantMode) renderInstantTile(bvh, rig, cTop, clip, tTop, nullptr);
        else renderBeautyTile(bvh, rig, cTop, clip, std::max(4, spp / 2), maxBounces, denoise, false, adaptive, false, bevelRadius, metalAniso, tTop, nullptr);
        renderDiagnosticTile(bvh, cFront, noClip, diagMode, tDiag, &sDiag);

        blitTile(finalBuf, outW, 0 * tileSz, 0, tFront, tileSz, tileSz);
        blitTile(finalBuf, outW, 1 * tileSz, 0, tRear, tileSz, tileSz);
        blitTile(finalBuf, outW, 2 * tileSz, 0, tTop, tileSz, tileSz);
        blitTile(finalBuf, outW, 3 * tileSz, 0, tDiag, tileSz, tileSz);

        mainStats = sFront;
        mainStats.backfacePixels = std::max(sFront.backfacePixels, sRear.backfacePixels);
        mainStats.backfacePixels = std::max(mainStats.backfacePixels, sDiag.backfacePixels);
    }

    bool wrote = shadowCatcher ? writePAM_RGBA(outPath, outW, outH, finalBuf)
                               : writePPM(outPath, outW, outH, finalBuf);
    if (!wrote) {
        std::cerr << "ERROR: Failed to write output image: " << outPath << "\n";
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
        double avgSpp = mainStats.totalPixels > 0
            ? (static_cast<double>(mainStats.totalSamples) / static_cast<double>(mainStats.totalPixels))
            : static_cast<double>(spp);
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
           << "  \"empty_scene\": " << (bvh.hotTris.empty() ? "true" : "false") << ",\n"
           << "  \"tris_rendered\": " << bvh.hotTris.size() << ",\n"
           << "  \"bvh_nodes\": " << bvh.nodes4.size() << ",\n"
           << "  \"bvh_type\": \"BVH4_SIMD\",\n"
           << "  \"mode\": \"" << mode << "\",\n"
           << "  \"preset\": \"" << preset << "\",\n"
           << "  \"lighting\": \"" << lighting << "\",\n"
           << "  \"shadow_catcher\": " << (shadowCatcher ? "true" : "false") << ",\n"
           << "  \"spp\": " << spp << ",\n"
           << "  \"avg_spp\": " << avgSpp << ",\n"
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

#ifdef A3D_SHARED_LIB
extern "C" int aether3d_run_cli(int argc, char** argv) {
    return aether3d_main_impl(argc, argv);
}

extern "C" int aether3d_render_memory_raster(
    int nTris,
    const float* verts9,
    const float* norms9,
    const uint32_t* matIds,
    const uint32_t* partIds,
    int nMats,
    const float* matData8,
    int tileSz,
    int modeId,
    float camAz,
    float camEl,
    float focalMm,
    const char* lightingName,
    const char* outPath,
    double* outRenderMs)
{
    auto t0 = std::chrono::steady_clock::now();
    RasterScene rsc;
    rsc.mats.resize(std::max(1, nMats));
    for (int i = 0; i < nMats; ++i) {
        Material& m = rsc.mats[i];
        m.baseColor = {matData8[i * 8 + 0], matData8[i * 8 + 1], matData8[i * 8 + 2]};
        m.metallic  = matData8[i * 8 + 3];
        m.roughness = matData8[i * 8 + 4];
        m.emissive  = {matData8[i * 8 + 5], matData8[i * 8 + 6], matData8[i * 8 + 7]};
    }
    rsc.tris.reserve(static_cast<size_t>(std::max(0, nTris)));
    rsc.worldMin = Vec3(1e30f, 1e30f, 1e30f);
    rsc.worldMax = Vec3(-1e30f, -1e30f, -1e30f);
    for (int i = 0; i < nTris; ++i) {
        const float* v = verts9 + static_cast<size_t>(i) * 9u;
        const float* n = norms9 + static_cast<size_t>(i) * 9u;
        RasterTri rt;
        rt.v0 = {v[0], v[1], v[2]};
        rt.v1 = {v[3], v[4], v[5]};
        rt.v2 = {v[6], v[7], v[8]};
        Vec3 gn = cross(rt.v1 - rt.v0, rt.v2 - rt.v0);
        if (lengthSq(gn) < 1e-24f) continue;
        rt.geoN = normalize(gn);
        rt.n0 = normalize({n[0], n[1], n[2]});
        rt.n1 = normalize({n[3], n[4], n[5]});
        rt.n2 = normalize({n[6], n[7], n[8]});
        rt.matId = matIds ? matIds[i] : 0u;
        rt.partId = partIds ? partIds[i] : 0u;
        rsc.worldMin = vmin(rsc.worldMin, vmin(rt.v0, vmin(rt.v1, rt.v2)));
        rsc.worldMax = vmax(rsc.worldMax, vmax(rt.v0, vmax(rt.v1, rt.v2)));
        rsc.tris.push_back(rt);
    }
    if (!rsc.tris.empty()) {
        Vec3 sz = rsc.worldMax - rsc.worldMin;
        rsc.worldScale = std::max({sz.x, sz.y, sz.z, 1e-6f});
        Vec3 origin((rsc.worldMin.x + rsc.worldMax.x) * 0.5f, rsc.worldMin.y, (rsc.worldMin.z + rsc.worldMax.z) * 0.5f);
        float invS = 1.0f / rsc.worldScale;
        for (auto& t : rsc.tris) {
            t.v0 = (t.v0 - origin) * invS;
            t.v1 = (t.v1 - origin) * invS;
            t.v2 = (t.v2 - origin) * invS;
        }
        rsc.normMin = (rsc.worldMin - origin) * invS;
        rsc.normMax = (rsc.worldMax - origin) * invS;
    }

    StudioRig rig = StudioRig::build(lightingName ? std::string(lightingName) : std::string("studio_soft"));
    Vec3 keyDir = !rig.lights.empty() ? normalize(rig.lights[0].center - Vec3(0.0f, 0.32f, 0.0f))
                                      : normalize(Vec3(0.55f, 0.85f, 0.42f));
    ShadowMap smap;
    smap.build(rsc, keyDir, 512);

    int outW = tileSz, outH = tileSz;
    std::vector<uint8_t> finalBuf;
    if (modeId == 1) {
        Camera cam = Camera::autoFrame(rsc.normMin, rsc.normMax, camAz, camEl, focalMm, 0.0f, outW, outH);
        renderRasterTile(rsc, smap, rig, cam, false, finalBuf, nullptr);
    } else {
        outW = tileSz * 4; outH = tileSz;
        finalBuf.assign(static_cast<size_t>(outW) * outH * 3u, 0);
        Camera cFront = Camera::autoFrame(rsc.normMin, rsc.normMax, camAz, camEl, focalMm, 0.0f, tileSz, tileSz);
        Camera cRear  = Camera::autoFrame(rsc.normMin, rsc.normMax, camAz + 180.0f, camEl, focalMm, 0.0f, tileSz, tileSz);
        Camera cTop   = Camera::autoFrame(rsc.normMin, rsc.normMax, camAz, 72.0f, focalMm, 0.0f, tileSz, tileSz);
        std::vector<uint8_t> tFront, tRear, tTop, tDiag;
        renderRasterTile(rsc, smap, rig, cFront, false, tFront, nullptr);
        renderRasterTile(rsc, smap, rig, cRear,  false, tRear,  nullptr);
        renderRasterTile(rsc, smap, rig, cTop,   false, tTop,   nullptr);
        renderRasterTile(rsc, smap, rig, cFront, true,  tDiag,  nullptr);
        blitTile(finalBuf, outW, 0 * tileSz, 0, tFront, tileSz, tileSz);
        blitTile(finalBuf, outW, 1 * tileSz, 0, tRear,  tileSz, tileSz);
        blitTile(finalBuf, outW, 2 * tileSz, 0, tTop,   tileSz, tileSz);
        blitTile(finalBuf, outW, 3 * tileSz, 0, tDiag,  tileSz, tileSz);
    }

    std::string op = outPath ? std::string(outPath) : std::string();
    bool wrote = hasPngExt(op) ? writeFastPNG(op, outW, outH, finalBuf)
                               : writePPM(op, outW, outH, finalBuf);
    auto t1 = std::chrono::steady_clock::now();
    if (outRenderMs) *outRenderMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return wrote ? 0 : 3;
}
#else
int main(int argc, char** argv) {
    return aether3d_main_impl(argc, argv);
}
#endif
