// Aether3D Studio v2.1 - Optimized Zero-GPU C++17 BVH PBR Raytracer
// Single-pass 4-panel primary ray sharing, near-first BVH, stratified Fibonacci AO,
// analytic studio softbox IBL, trilinear 3D value-noise micro-bump, ACES Filmic, 2x2 SSAA.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

struct Vec3 {
    float x, y, z;
    Vec3(float x=0, float y=0, float z=0) : x(x), y(y), z(z) {}
    Vec3 operator+(const Vec3& o) const { return {x+o.x, y+o.y, z+o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x-o.x, y-o.y, z-o.z}; }
    Vec3 operator*(float s) const { return {x*s, y*s, z*s}; }
    Vec3 operator*(const Vec3& o) const { return {x*o.x, y*o.y, z*o.z}; }
    Vec3 operator/(float s) const { return {x/s, y/s, z/s}; }
    float operator[](int i) const { return i==0 ? x : (i==1 ? y : z); }
};

inline float dot(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
inline float length(const Vec3& a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(const Vec3& a) { float l = length(a); return l > 1e-8f ? a / l : Vec3(0,1,0); }
inline Vec3 vmin(const Vec3& a, const Vec3& b) { return {std::min(a.x,b.x), std::min(a.y,b.y), std::min(a.z,b.z)}; }
inline Vec3 vmax(const Vec3& a, const Vec3& b) { return {std::max(a.x,b.x), std::max(a.y,b.y), std::max(a.z,b.z)}; }
inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline Vec3 reflect(const Vec3& v, const Vec3& n) { return v - n * (2.0f * dot(v, n)); }

struct Tri {
    Vec3 v0, e1, e2;
    Vec3 n0, n1, n2;
    Vec3 color;
    float metallic, roughness;
    Vec3 c, bmin, bmax;
};

struct BVHNode {
    Vec3 bmin, bmax;
    int left = -1, right = -1, start = 0, count = 0;
};

struct BVH {
    std::vector<Tri> tris;
    std::vector<int> idx;
    std::vector<BVHNode> nodes;

    int build(int start, int count) {
        int nid = (int)nodes.size();
        nodes.push_back({});
        Vec3 bmin(1e30f, 1e30f, 1e30f), bmax(-1e30f, -1e30f, -1e30f);
        Vec3 cmin(1e30f, 1e30f, 1e30f), cmax(-1e30f, -1e30f, -1e30f);
        for (int i = 0; i < count; ++i) {
            const Tri& t = tris[idx[start + i]];
            bmin = vmin(bmin, t.bmin); bmax = vmax(bmax, t.bmax);
            cmin = vmin(cmin, t.c);    cmax = vmax(cmax, t.c);
        }
        nodes[nid].bmin = bmin; nodes[nid].bmax = bmax;
        if (count <= 4) {
            nodes[nid].start = start; nodes[nid].count = count;
            return nid;
        }
        Vec3 ext = cmax - cmin;
        int axis = (ext.y > ext.x) ? 1 : 0;
        if (ext.z > ext[axis]) axis = 2;
        int mid = start + count / 2;
        std::nth_element(idx.begin() + start, idx.begin() + mid, idx.begin() + start + count,
            [&](int a, int b) { return tris[a].c[axis] < tris[b].c[axis]; });
        int l = build(start, mid - start);
        int r = build(mid, start + count - mid);
        nodes[nid].left = l; nodes[nid].right = r;
        return nid;
    }

    static inline float hitAABB(const Vec3& ro, const Vec3& invD, const Vec3& bmin, const Vec3& bmax, float tmax) {
        float t1 = (bmin.x - ro.x) * invD.x, t2 = (bmax.x - ro.x) * invD.x;
        float tmin = std::min(t1, t2); tmax = std::min(tmax, std::max(t1, t2));
        t1 = (bmin.y - ro.y) * invD.y; t2 = (bmax.y - ro.y) * invD.y;
        tmin = std::max(tmin, std::min(t1, t2)); tmax = std::min(tmax, std::max(t1, t2));
        t1 = (bmin.z - ro.z) * invD.z; t2 = (bmax.z - ro.z) * invD.z;
        tmin = std::max(tmin, std::min(t1, t2)); tmax = std::min(tmax, std::max(t1, t2));
        return (tmax >= std::max(0.0f, tmin)) ? tmin : 1e30f;
    }

    bool intersect(const Vec3& ro, const Vec3& rd, float& outT, int& outTri, float& outU, float& outV, bool anyHit=false, float maxT=1e30f) const {
        if (nodes.empty()) return false;
        Vec3 invD(1.0f / (std::abs(rd.x) < 1e-8f ? 1e-8f : rd.x),
                  1.0f / (std::abs(rd.y) < 1e-8f ? 1e-8f : rd.y),
                  1.0f / (std::abs(rd.z) < 1e-8f ? 1e-8f : rd.z));
        int stack[64], sp = 0;
        if (hitAABB(ro, invD, nodes[0].bmin, nodes[0].bmax, maxT) >= maxT) return false;
        stack[sp++] = 0;
        bool hit = false;
        outT = maxT;
        while (sp > 0) {
            const BVHNode& n = nodes[stack[--sp]];
            if (n.count > 0) {
                for (int i = 0; i < n.count; ++i) {
                    int ti = idx[n.start + i];
                    const Tri& t = tris[ti];
                    Vec3 p = cross(rd, t.e2);
                    float det = dot(t.e1, p);
                    if (std::abs(det) < 1e-9f) continue;
                    float invDet = 1.0f / det;
                    Vec3 tv = ro - t.v0;
                    float u = dot(tv, p) * invDet;
                    if (u < 0.0f || u > 1.0f) continue;
                    Vec3 q = cross(tv, t.e1);
                    float v = dot(rd, q) * invDet;
                    if (v < 0.0f || u + v > 1.0f) continue;
                    float dist = dot(t.e2, q) * invDet;
                    if (dist > 1e-4f && dist < outT) {
                        outT = dist; outTri = ti; outU = u; outV = v; hit = true;
                        if (anyHit) return true;
                    }
                }
            } else {
                float dl = hitAABB(ro, invD, nodes[n.left].bmin, nodes[n.left].bmax, outT);
                float dr = hitAABB(ro, invD, nodes[n.right].bmin, nodes[n.right].bmax, outT);
                if (dl < dr) {
                    if (dr < outT) stack[sp++] = n.right;
                    if (dl < outT) stack[sp++] = n.left;
                } else {
                    if (dl < outT) stack[sp++] = n.left;
                    if (dr < outT) stack[sp++] = n.right;
                }
            }
        }
        return hit;
    }
};

inline uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
inline float rand01(uint32_t& state) {
    state = hash32(state + 0x9e3779b9u);
    return (state & 0x00FFFFFFu) / 16777216.0f;
}

// Smooth trilinear 3D value noise (replaces blocky hash speckles)
inline float vhash(int x, int y, int z) {
    return (hash32((uint32_t)(x * 73856093 ^ y * 19349663 ^ z * 83492791)) & 0xFFFFu) / 65535.0f;
}
inline float smoothNoise3(float x, float y, float z) {
    int ix = (int)std::floor(x), iy = (int)std::floor(y), iz = (int)std::floor(z);
    float fx = x - ix, fy = y - iy, fz = z - iz;
    fx = fx * fx * (3.0f - 2.0f * fx);
    fy = fy * fy * (3.0f - 2.0f * fy);
    fz = fz * fz * (3.0f - 2.0f * fz);
    float c00 = lerpf(vhash(ix,iy,iz),     vhash(ix+1,iy,iz),     fx);
    float c10 = lerpf(vhash(ix,iy+1,iz),   vhash(ix+1,iy+1,iz),   fx);
    float c01 = lerpf(vhash(ix,iy,iz+1),   vhash(ix+1,iy,iz+1),   fx);
    float c11 = lerpf(vhash(ix,iy+1,iz+1), vhash(ix+1,iy+1,iz+1), fx);
    return lerpf(lerpf(c00, c10, fy), lerpf(c01, c11, fy), fz);
}
inline float fbm2(float x, float y, float z) {
    return 0.65f * smoothNoise3(x, y, z) + 0.35f * smoothNoise3(x * 2.3f, y * 2.3f, z * 2.3f);
}

// Stratified golden-angle hemisphere direction
inline Vec3 fibHemi(const Vec3& n, int k, int N, float rotOffset) {
    float r2 = (k + 0.5f) / (float)N;
    float phi = 2.39996323f * k + rotOffset;
    float cosT = std::sqrt(1.0f - r2);
    float sinT = std::sqrt(r2);
    Vec3 up = std::abs(n.y) < 0.9f ? Vec3(0,1,0) : Vec3(1,0,0);
    Vec3 t = normalize(cross(up, n));
    Vec3 b = cross(n, t);
    return normalize(t * (std::cos(phi) * sinT) + b * (std::sin(phi) * sinT) + n * cosT);
}

// Analytic Studio Softbox HDRI environment
inline Vec3 studioEnv(const Vec3& d) {
    float up = clampf(d.y * 0.5f + 0.5f, 0.0f, 1.0f);
    Vec3 env = Vec3(0.10f, 0.11f, 0.14f) * (1.0f - up) + Vec3(0.32f, 0.36f, 0.44f) * up;
    // Overhead softbox
    if (d.y > 0.72f) env = env + Vec3(1.1f, 1.05f, 0.98f) * ((d.y - 0.72f) / 0.28f);
    // Warm key panel
    float k = std::max(0.0f, dot(d, normalize(Vec3(0.65f, 0.55f, 0.52f))));
    env = env + Vec3(1.4f, 1.25f, 1.05f) * std::pow(k, 10.0f);
    // Cool rim strip
    float r = std::max(0.0f, dot(d, normalize(Vec3(-0.75f, 0.42f, -0.50f))));
    env = env + Vec3(0.65f, 0.85f, 1.20f) * std::pow(r, 8.0f);
    return env;
}

inline Vec3 aces(const Vec3& x) {
    auto f = [](float v) {
        return clampf((v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f), 0.0f, 1.0f);
    };
    return {f(x.x), f(x.y), f(x.z)};
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: aether3d_rt <mesh.bin> <out.ppm>\n";
        return 1;
    }
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) { std::cerr << "Cannot open mesh\n"; return 1; }
    uint32_t nTris = 0;
    in.read((char*)&nTris, 4);

    BVH bvh;
    bvh.tris.resize(nTris);
    bvh.idx.resize(nTris);
    Vec3 sceneMin(1e30f, 1e30f, 1e30f), sceneMax(-1e30f, -1e30f, -1e30f);

    for (uint32_t i = 0; i < nTris; ++i) {
        Tri& t = bvh.tris[i];
        float buf[23];
        in.read((char*)buf, sizeof(buf));
        Vec3 v0{buf[0], buf[1], buf[2]};
        Vec3 v1{buf[3], buf[4], buf[5]};
        Vec3 v2{buf[6], buf[7], buf[8]};
        t.v0 = v0; t.e1 = v1 - v0; t.e2 = v2 - v0;
        t.n0 = {buf[9], buf[10], buf[11]};
        t.n1 = {buf[12], buf[13], buf[14]};
        t.n2 = {buf[15], buf[16], buf[17]};
        t.color = {buf[18], buf[19], buf[20]};
        t.metallic = buf[21];
        t.roughness = buf[22];
        t.c = (v0 + v1 + v2) / 3.0f;
        t.bmin = vmin(v0, vmin(v1, v2));
        t.bmax = vmax(v0, vmax(v1, v2));
        sceneMin = vmin(sceneMin, t.bmin);
        sceneMax = vmax(sceneMax, t.bmax);
        bvh.idx[i] = (int)i;
    }
    bvh.build(0, (int)nTris);

    Vec3 center = (sceneMin + sceneMax) * 0.5f;
    Vec3 size = sceneMax - sceneMin;
    float maxDim = std::max({size.x, size.y, size.z, 1e-4f});
    float floorY = sceneMin.y - maxDim * 0.0005f;

    const int PW = 480, PH = 480;
    const int W = PW * 4, H = PH;
    std::vector<uint8_t> pixels(W * H * 3, 0);

    Vec3 camPos = center + Vec3(maxDim * 1.15f, maxDim * 1.00f, maxDim * 1.24f);
    Vec3 target = center + Vec3(0.0f, -size.y * 0.04f, 0.0f);
    Vec3 fwd = normalize(target - camPos);
    Vec3 right = normalize(cross(fwd, Vec3(0, 1, 0)));
    Vec3 up = cross(right, fwd);
    float fovScale = std::tan(32.0f * 0.5f * 3.14159265f / 180.0f);

    Vec3 keyDir = normalize(Vec3(0.55f, 0.85f, 0.42f));
    Vec3 fillDir = normalize(Vec3(-0.76f, 0.38f, 0.34f));
    Vec3 rimDir = normalize(Vec3(-0.28f, 0.52f, -0.84f));
    float aoDist = maxDim * 0.42f;
    float eps = maxDim * 0.001f;

    // Single-pass per pixel: cast primary ray ONCE, evaluate all 4 panels from the same hit!
    auto renderRow = [&](int y) {
        float grad = clampf(1.0f - (float)y / PH, 0.0f, 1.0f);
        Vec3 studioBg = Vec3(0.055f, 0.062f, 0.080f) + Vec3(0.055f, 0.062f, 0.078f) * grad;
        Vec3 darkBg = Vec3(0.050f, 0.058f, 0.075f);

        for (int px = 0; px < PW; ++px) {
            Vec3 acc[4] = {{0,0,0}, {0,0,0}, {0,0,0}, {0,0,0}};

            for (int sy = 0; sy < 2; ++sy) {
                for (int sx = 0; sx < 2; ++sx) {
                    float u = ((px + (sx + 0.5f) * 0.5f) / PW * 2.0f - 1.0f) * fovScale;
                    float v = (1.0f - (y + (sy + 0.5f) * 0.5f) / PH * 2.0f) * fovScale;
                    Vec3 rd = normalize(fwd + right * u + up * v);

                    float tHit = 1e30f, bu = 0, bv = 0;
                    int triId = -1;
                    bool hitMesh = bvh.intersect(camPos, rd, tHit, triId, bu, bv);

                    bool hitFloor = false;
                    float tFloor = 1e30f;
                    if (rd.y < -1e-5f) {
                        float tf = (floorY - camPos.y) / rd.y;
                        if (tf > 0.0f && tf < tHit && tf < maxDim * 12.0f) {
                            hitFloor = true;
                            tFloor = tf;
                        }
                    }

                    uint32_t rng = (uint32_t)(y * 960 + px) * 29u + (uint32_t)(sy * 2 + sx);
                    float rotOff = rand01(rng) * 6.2831853f;

                    if (!hitMesh) {
                        acc[1] = acc[1] + darkBg;
                        acc[2] = acc[2] + darkBg;
                        if (!hitFloor) {
                            acc[0] = acc[0] + studioBg;
                            acc[3] = acc[3] + studioBg;
                        } else {
                            Vec3 p = camPos + rd * tFloor;
                            Vec3 n(0, 1, 0);
                            float sh = 0.0f;
                            for (int k = 0; k < 4; ++k) {
                                Vec3 j = fibHemi(keyDir, k, 4, rotOff);
                                Vec3 ld = normalize(keyDir + (j - keyDir) * 0.09f);
                                float tt, uu, vv; int id;
                                if (!bvh.intersect(p + n * eps, ld, tt, id, uu, vv, true)) sh += 0.25f;
                            }
                            float ao = 0.0f;
                            for (int k = 0; k < 8; ++k) {
                                Vec3 d = fibHemi(n, k, 8, rotOff);
                                float tt, uu, vv; int id;
                                if (!bvh.intersect(p + n * eps, d, tt, id, uu, vv, true, aoDist * 0.85f)) ao += 0.125f;
                            }
                            float distFade = std::exp(-length(p - Vec3(center.x, floorY, center.z)) / (maxDim * 1.45f));
                            float shadowFactor = (0.18f + 0.82f * sh) * (0.15f + 0.85f * ao);
                            Vec3 fPbr = Vec3(0.11f, 0.12f, 0.145f) * shadowFactor;
                            Vec3 fClay = Vec3(0.16f, 0.17f, 0.20f) * shadowFactor;
                            acc[0] = acc[0] + (fPbr * distFade + studioBg * (1.0f - distFade));
                            acc[3] = acc[3] + (fClay * distFade + studioBg * (1.0f - distFade));
                        }
                        continue;
                    }

                    // Mesh hit -> compute shared shading terms ONCE for panels 0 & 3!
                    const Tri& tr = bvh.tris[triId];
                    Vec3 p = camPos + rd * tHit;
                    float bw = 1.0f - bu - bv;
                    Vec3 n = normalize(tr.n0 * bw + tr.n1 * bu + tr.n2 * bv);
                    if (dot(n, rd) > 0.0f) n = n * -1.0f;

                    // Panel 1: World Normals
                    acc[1] = acc[1] + (n * 0.5f + Vec3(0.5f, 0.5f, 0.5f));

                    // Panel 2: Crisp Topology & Wireframe
                    {
                        float minB = std::min({bu, bv, bw});
                        float ndl = clampf(dot(n, keyDir), 0.0f, 1.0f);
                        Vec3 base = Vec3(0.10f, 0.16f, 0.24f) * (0.48f + 0.52f * ndl);
                        float wire = minB < 0.028f ? 0.72f : 0.0f;
                        acc[2] = acc[2] + (base * (1.0f - wire) + Vec3(0.30f, 0.86f, 1.0f) * wire);
                    }

                    // Shared 8-sample stratified AO + 4-sample soft key shadow (reused by PBR & Clay!)
                    float ao = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        Vec3 d = fibHemi(n, k, 8, rotOff);
                        float tt, uu, vv; int id;
                        if (!bvh.intersect(p + n * eps, d, tt, id, uu, vv, true, aoDist)) ao += 0.125f;
                    }
                    float sh = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        Vec3 j = fibHemi(keyDir, k, 4, rotOff);
                        Vec3 ld = normalize(keyDir + (j - keyDir) * 0.08f);
                        float tt, uu, vv; int id;
                        if (!bvh.intersect(p + n * eps, ld, tt, id, uu, vv, true)) sh += 0.25f;
                    }

                    Vec3 V = rd * -1.0f;
                    float ndlKey = clampf(dot(n, keyDir), 0.0f, 1.0f);
                    float ndlFill = clampf(dot(n, fillDir), 0.0f, 1.0f);
                    float ndlRim = clampf(dot(n, rimDir), 0.0f, 1.0f);
                    Vec3 R = reflect(rd, n);
                    Vec3 envRefl = studioEnv(R);
                    Vec3 skyAmb = Vec3(0.30f, 0.34f, 0.42f) * (0.45f + 0.55f * n.y);

                    // Panel 0: Studio PBR
                    {
                        Vec3 albedo = tr.color;
                        float rough = clampf(tr.roughness, 0.10f, 0.96f);
                        float met = tr.metallic;
                        if (rough > 0.50f && met < 0.25f) {
                            float sc = 1.0f / (maxDim * 0.035f);
                            float g = fbm2(p.x * sc, p.y * sc, p.z * sc);
                            albedo = albedo * (0.88f + 0.22f * g);
                        }
                        Vec3 H = normalize(keyDir + V);
                        float ndh = clampf(dot(n, H), 0.0f, 1.0f);
                        float a2 = rough * rough * rough * rough;
                        float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
                        float D = a2 / (3.14159265f * denom * denom + 1e-6f);
                        float fres = std::pow(1.0f - clampf(dot(n, V), 0.0f, 1.0f), 5.0f);
                        Vec3 F0 = Vec3(0.04f, 0.04f, 0.04f) * (1.0f - met) + albedo * met;
                        Vec3 F = F0 + (Vec3(1,1,1) - F0) * fres;
                        Vec3 specDirect = F * (D * 0.24f * ndlKey * sh);
                        Vec3 specIbl = envRefl * F * ((1.0f - rough * 0.85f) * ao * 0.55f);

                        Vec3 diff = albedo * (1.0f - met);
                        Vec3 col = diff * (Vec3(1.65f, 1.54f, 1.40f) * (ndlKey * sh)
                                         + Vec3(0.42f, 0.52f, 0.68f) * (ndlFill * ao)
                                         + Vec3(0.58f, 0.52f, 0.46f) * (ndlRim * ao)
                                         + skyAmb * (0.72f * ao))
                                 + specDirect + specIbl;
                        acc[0] = acc[0] + col;
                    }

                    // Panel 3: Studio Clay + Contact Shadow
                    {
                        Vec3 clay(0.76f, 0.78f, 0.82f);
                        Vec3 col = clay * (Vec3(1.45f, 1.40f, 1.34f) * (ndlKey * sh)
                                         + Vec3(0.38f, 0.44f, 0.54f) * (ndlFill * ao)
                                         + Vec3(0.45f, 0.42f, 0.40f) * (ndlRim * ao)
                                         + skyAmb * (0.68f * ao));
                        acc[3] = acc[3] + col;
                    }
                }
            }

            for (int panel = 0; panel < 4; ++panel) {
                Vec3 c = acc[panel] * 0.25f;
                int off = (y * W + panel * PW + px) * 3;
                if (panel == 0 || panel == 3) {
                    c = aces(c * 1.15f);
                    pixels[off + 0] = (uint8_t)clampf(std::pow(c.x, 1.0f/2.2f) * 255.0f, 0.0f, 255.0f);
                    pixels[off + 1] = (uint8_t)clampf(std::pow(c.y, 1.0f/2.2f) * 255.0f, 0.0f, 255.0f);
                    pixels[off + 2] = (uint8_t)clampf(std::pow(c.z, 1.0f/2.2f) * 255.0f, 0.0f, 255.0f);
                } else {
                    pixels[off + 0] = (uint8_t)clampf(c.x * 255.0f, 0.0f, 255.0f);
                    pixels[off + 1] = (uint8_t)clampf(c.y * 255.0f, 0.0f, 255.0f);
                    pixels[off + 2] = (uint8_t)clampf(c.z * 255.0f, 0.0f, 255.0f);
                }
            }
        }
    };

    unsigned int nThreads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> threads;
    for (unsigned int t = 0; t < nThreads; ++t) {
        threads.emplace_back([&, t]() {
            for (int y = (int)t; y < H; y += (int)nThreads) renderRow(y);
        });
    }
    for (auto& th : threads) th.join();

    std::ofstream out(argv[2], std::ios::binary);
    out << "P6\n" << W << " " << H << "\n255\n";
    out.write((const char*)pixels.data(), pixels.size());
    return 0;
}
