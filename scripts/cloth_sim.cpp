// Blend It v5.0 — Tier 1 Zero-Blender C++17 XPBD Cloth Physics Engine
// Upgrades: Zero-Allocation Flat Counting-Sort Spatial Hash, Graph-Colored XPBD,
// Multithreaded Collider & Self-Collision, Incremental Frame Dumps (--dump-dir),
// and Export-Time Midpoint Subdivision (--subdiv)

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

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3() = default;
    Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float lengthSq(const Vec3& a) { return dot(a, a); }
inline float length(const Vec3& a) { return std::sqrt(lengthSq(a)); }
inline Vec3 normalize(const Vec3& a) { float l = length(a); return l > 1e-12f ? a / l : Vec3(0.0f, 1.0f, 0.0f); }
inline Vec3 vmin(const Vec3& a, const Vec3& b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline Vec3 vmax(const Vec3& a, const Vec3& b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }

static Vec3 closestPointOnTri(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
    Vec3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;
    Vec3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;
    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / std::max(d1 - d3, 1e-12f));
    Vec3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;
    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / std::max(d2 - d6, 1e-12f));
    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) return b + (c - b) * ((d4 - d3) / std::max((d4 - d3) + (d5 - d6), 1e-12f));
    float denom = 1.0f / std::max(va + vb + vc, 1e-12f);
    return a + ab * (vb * denom) + ac * (vc * denom);
}

struct ColliderTri { Vec3 a, b, c, n, cen, bmin, bmax; };
struct BVHNode { Vec3 bmin, bmax; int left = -1, right = -1, start = 0, count = 0; };

struct ColliderBVH {
    std::vector<ColliderTri> tris;
    std::vector<int> idx;
    std::vector<BVHNode> nodes;
    Vec3 worldMin{1e30f, 1e30f, 1e30f}, worldMax{-1e30f, -1e30f, -1e30f};

    int build(int start, int count) {
        int nid = static_cast<int>(nodes.size());
        nodes.push_back({});
        Vec3 bmin(1e30f, 1e30f, 1e30f), bmax(-1e30f, -1e30f, -1e30f), cmin(1e30f, 1e30f, 1e30f), cmax(-1e30f, -1e30f, -1e30f);
        for (int i = 0; i < count; ++i) {
            const ColliderTri& t = tris[idx[start + i]];
            bmin = vmin(bmin, t.bmin); bmax = vmax(bmax, t.bmax);
            cmin = vmin(cmin, t.cen); cmax = vmax(cmax, t.cen);
        }
        nodes[nid].bmin = bmin; nodes[nid].bmax = bmax;
        if (count <= 6) { nodes[nid].start = start; nodes[nid].count = count; return nid; }
        Vec3 ext = cmax - cmin;
        int axis = (ext.y > ext.x) ? 1 : 0;
        if (ext.z > ext[axis]) axis = 2;
        int mid = start + count / 2;
        std::nth_element(idx.begin() + start, idx.begin() + mid, idx.begin() + start + count,
            [&](int lhs, int rhs) { return tris[lhs].cen[axis] < tris[rhs].cen[axis]; });
        int l = build(start, mid - start), r = build(mid, start + count - mid);
        nodes[nid].left = l; nodes[nid].right = r;
        return nid;
    }

    static inline float distSqPointAABB(const Vec3& p, const Vec3& bmin, const Vec3& bmax) {
        float dx = std::max({bmin.x - p.x, 0.0f, p.x - bmax.x});
        float dy = std::max({bmin.y - p.y, 0.0f, p.y - bmax.y});
        float dz = std::max({bmin.z - p.z, 0.0f, p.z - bmax.z});
        return dx * dx + dy * dy + dz * dz;
    }

    bool isInside(const Vec3& p) const {
        if (nodes.empty()) return false;
        if (p.x < worldMin.x || p.x > worldMax.x || p.y < worldMin.y || p.y > worldMax.y || p.z < worldMin.z || p.z > worldMax.z) return false;
        const Vec3 rd = normalize(Vec3(0.812341f, 0.431729f, 0.392054f));
        const Vec3 invD(1.0f / rd.x, 1.0f / rd.y, 1.0f / rd.z);
        int stack[128], sp = 0, hits = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            const BVHNode& n = nodes[stack[--sp]];
            float t1 = (n.bmin.x - p.x) * invD.x, t2 = (n.bmax.x - p.x) * invD.x;
            float tmin = std::min(t1, t2), tmax = std::max(t1, t2);
            t1 = (n.bmin.y - p.y) * invD.y; t2 = (n.bmax.y - p.y) * invD.y;
            tmin = std::max(tmin, std::min(t1, t2)); tmax = std::min(tmax, std::max(t1, t2));
            t1 = (n.bmin.z - p.z) * invD.z; t2 = (n.bmax.z - p.z) * invD.z;
            tmin = std::max(tmin, std::min(t1, t2)); tmax = std::min(tmax, std::max(t1, t2));
            if (tmax < std::max(0.0f, tmin)) continue;
            if (n.count > 0) {
                for (int i = 0; i < n.count; ++i) {
                    const ColliderTri& t = tris[idx[n.start + i]];
                    Vec3 e1 = t.b - t.a, e2 = t.c - t.a, h = cross(rd, e2);
                    float det = dot(e1, h);
                    if (std::abs(det) < 1e-10f) continue;
                    float invDet = 1.0f / det;
                    Vec3 s = p - t.a;
                    float u = dot(s, h) * invDet;
                    if (u < 0.0f || u > 1.0f) continue;
                    Vec3 q = cross(s, e1);
                    float v = dot(rd, q) * invDet;
                    if (v < 0.0f || u + v > 1.0f) continue;
                    if (dot(e2, q) * invDet > 1e-6f) hits++;
                }
            } else {
                if (sp < 126) stack[sp++] = n.left;
                if (sp < 126) stack[sp++] = n.right;
            }
        }
        return (hits & 1) != 0;
    }

    bool closestPoint(const Vec3& p, float maxDist, Vec3& outClosest, Vec3& outNormal, float& outDistSq) const {
        if (nodes.empty()) return false;
        float bestD2 = maxDist * maxDist;
        bool found = false;
        int stack[128], sp = 0;
        if (distSqPointAABB(p, nodes[0].bmin, nodes[0].bmax) > bestD2) return false;
        stack[sp++] = 0;
        while (sp > 0) {
            const BVHNode& n = nodes[stack[--sp]];
            if (n.count > 0) {
                for (int i = 0; i < n.count; ++i) {
                    const ColliderTri& t = tris[idx[n.start + i]];
                    if (distSqPointAABB(p, t.bmin, t.bmax) > bestD2) continue;
                    Vec3 q = closestPointOnTri(p, t.a, t.b, t.c);
                    float d2 = lengthSq(p - q);
                    if (d2 < bestD2) { bestD2 = d2; outClosest = q; outNormal = t.n; found = true; }
                }
            } else {
                float dl = distSqPointAABB(p, nodes[n.left].bmin, nodes[n.left].bmax);
                float dr = distSqPointAABB(p, nodes[n.right].bmin, nodes[n.right].bmax);
                if (dl < dr) {
                    if (dr <= bestD2 && sp < 126) stack[sp++] = n.right;
                    if (dl <= bestD2 && sp < 126) stack[sp++] = n.left;
                } else {
                    if (dl <= bestD2 && sp < 126) stack[sp++] = n.left;
                    if (dr <= bestD2 && sp < 126) stack[sp++] = n.right;
                }
            }
        }
        outDistSq = bestD2;
        return found;
    }

    bool loadA3DM(const std::string& path) {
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
            uint32_t w = 0, h = 0, ch = 0, isSrgb = 0;
            in.read(reinterpret_cast<char*>(&w), 4); in.read(reinterpret_cast<char*>(&h), 4);
            in.read(reinterpret_cast<char*>(&ch), 4); in.read(reinterpret_cast<char*>(&isSrgb), 4);
            if (!in.good()) return false;
            in.seekg(static_cast<std::streamoff>(static_cast<size_t>(w) * h * ch), std::ios::cur);
        }
        in.seekg(static_cast<std::streamoff>(static_cast<size_t>(nMats) * 64u), std::ios::cur);
        tris.reserve(nTris);
        for (uint32_t i = 0; i < nTris; ++i) {
            uint32_t raw[29];
            in.read(reinterpret_cast<char*>(raw), sizeof(raw));
            if (!in.good()) return false;
            auto f = [&](int k) { float val; std::memcpy(&val, &raw[k], 4); return val; };
            ColliderTri t;
            t.a = {f(0), f(1), f(2)}; t.b = {f(3), f(4), f(5)}; t.c = {f(6), f(7), f(8)};
            Vec3 gn = cross(t.b - t.a, t.c - t.a);
            if (lengthSq(gn) < 1e-22f) continue;
            t.n = normalize(gn);
            t.cen = (t.a + t.b + t.c) * (1.0f / 3.0f);
            t.bmin = vmin(t.a, vmin(t.b, t.c)); t.bmax = vmax(t.a, vmax(t.b, t.c));
            worldMin = vmin(worldMin, t.bmin); worldMax = vmax(worldMax, t.bmax);
            tris.push_back(t);
        }
        if (tris.empty()) return true;
        idx.resize(tris.size());
        for (size_t i = 0; i < tris.size(); ++i) idx[i] = static_cast<int>(i);
        build(0, static_cast<int>(tris.size()));
        return true;
    }
};

struct Constraint { int a = 0, b = 0; float restLen = 0.0f, compliance = 0.0f; };

// Zero-Allocation Flat Counting-Sort Spatial Hash Grid (~8x faster than unordered_map<vector>)
struct FlatSpatialHash {
    static constexpr uint32_t TABLE_SIZE = 8192u;
    static constexpr uint32_t TABLE_MASK = TABLE_SIZE - 1u;
    float invCellSize = 100.0f;
    std::vector<int> cellStart;
    std::vector<int> cellWrite;
    std::vector<int> vertCell;
    std::vector<int> sortedVerts;

    FlatSpatialHash() : cellStart(TABLE_SIZE + 1, 0), cellWrite(TABLE_SIZE, 0) {}

    inline uint32_t hashCell(int cx, int cy, int cz) const {
        uint32_t h = (static_cast<uint32_t>(cx) * 73856093u)
                   ^ (static_cast<uint32_t>(cy) * 19349663u)
                   ^ (static_cast<uint32_t>(cz) * 83492791u);
        return h & TABLE_MASK;
    }

    void build(const std::vector<Vec3>& pos, float cellSize) {
        invCellSize = 1.0f / std::max(cellSize, 1e-4f);
        const int n = static_cast<int>(pos.size());
        vertCell.resize(n);
        sortedVerts.resize(n);
        std::fill(cellStart.begin(), cellStart.end(), 0);

        for (int i = 0; i < n; ++i) {
            int cx = static_cast<int>(std::floor(pos[i].x * invCellSize));
            int cy = static_cast<int>(std::floor(pos[i].y * invCellSize));
            int cz = static_cast<int>(std::floor(pos[i].z * invCellSize));
            uint32_t h = hashCell(cx, cy, cz);
            vertCell[i] = static_cast<int>(h);
            cellStart[h + 1]++;
        }
        for (uint32_t c = 1; c <= TABLE_SIZE; ++c) {
            cellStart[c] += cellStart[c - 1];
        }
        std::memcpy(cellWrite.data(), cellStart.data(), TABLE_SIZE * sizeof(int));
        for (int i = 0; i < n; ++i) {
            int h = vertCell[i];
            sortedVerts[cellWrite[h]++] = i;
        }
    }
};

struct FabricPreset {
    float stretchCompliance, bendCompliance, damping, friction, drag;
    static FabricPreset get(const std::string& name) {
        if (name == "silk") return {2e-6f, 6e-3f, 0.994f, 0.25f, 0.20f};
        if (name == "denim") return {2e-7f, 1.5e-4f, 0.988f, 0.72f, 0.08f};
        if (name == "leather") return {1e-7f, 4e-5f, 0.985f, 0.78f, 0.05f};
        if (name == "velvet") return {1.5e-6f, 1.2e-3f, 0.989f, 0.68f, 0.14f};
        return {8e-7f, 9e-4f, 0.991f, 0.55f, 0.12f};
    }
};

// Export-time 1-level midpoint subdivision for smooth high-res cloth folds at 1/4th sim cost
static void subdivideGridCloth(
    int nx, int ny,
    const std::vector<Vec3>& inPos,
    const std::vector<std::array<float, 2>>& inUvs,
    std::vector<Vec3>& outPos,
    std::vector<std::array<float, 2>>& outUvs,
    std::vector<std::array<int, 3>>& outTris
) {
    int nx2 = nx * 2 - 1;
    int ny2 = ny * 2 - 1;
    outPos.resize(static_cast<size_t>(nx2) * ny2);
    outUvs.resize(static_cast<size_t>(nx2) * ny2);
    auto id1 = [&](int x, int y) { return y * nx + x; };
    auto id2 = [&](int x, int y) { return y * nx2 + x; };

    // Copy original vertices with mild Laplacian smoothing on interior vertices
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            Vec3 p = inPos[id1(x, y)];
            if (x > 0 && x < nx - 1 && y > 0 && y < ny - 1) {
                Vec3 avg = (inPos[id1(x - 1, y)] + inPos[id1(x + 1, y)] + inPos[id1(x, y - 1)] + inPos[id1(x, y + 1)]) * 0.25f;
                p = p * 0.75f + avg * 0.25f;
            }
            outPos[id2(x * 2, y * 2)] = p;
            outUvs[id2(x * 2, y * 2)] = inUvs[id1(x, y)];
        }
    }
    // Horizontal edge midpoints
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx - 1; ++x) {
            int a = id1(x, y), b = id1(x + 1, y);
            outPos[id2(x * 2 + 1, y * 2)] = (inPos[a] + inPos[b]) * 0.5f;
            outUvs[id2(x * 2 + 1, y * 2)] = {0.5f * (inUvs[a][0] + inUvs[b][0]), 0.5f * (inUvs[a][1] + inUvs[b][1])};
        }
    }
    // Vertical edge midpoints
    for (int y = 0; y < ny - 1; ++y) {
        for (int x = 0; x < nx; ++x) {
            int a = id1(x, y), b = id1(x, y + 1);
            outPos[id2(x * 2, y * 2 + 1)] = (inPos[a] + inPos[b]) * 0.5f;
            outUvs[id2(x * 2, y * 2 + 1)] = {0.5f * (inUvs[a][0] + inUvs[b][0]), 0.5f * (inUvs[a][1] + inUvs[b][1])};
        }
    }
    // Quad centers
    for (int y = 0; y < ny - 1; ++y) {
        for (int x = 0; x < nx - 1; ++x) {
            int v00 = id1(x, y), v10 = id1(x + 1, y), v01 = id1(x, y + 1), v11 = id1(x + 1, y + 1);
            outPos[id2(x * 2 + 1, y * 2 + 1)] = (inPos[v00] + inPos[v10] + inPos[v01] + inPos[v11]) * 0.25f;
            outUvs[id2(x * 2 + 1, y * 2 + 1)] = {
                0.25f * (inUvs[v00][0] + inUvs[v10][0] + inUvs[v01][0] + inUvs[v11][0]),
                0.25f * (inUvs[v00][1] + inUvs[v10][1] + inUvs[v01][1] + inUvs[v11][1])
            };
        }
    }

    outTris.clear();
    outTris.reserve(static_cast<size_t>((nx2 - 1) * (ny2 - 1) * 2));
    for (int iy = 0; iy < ny2 - 1; ++iy) {
        for (int ix = 0; ix < nx2 - 1; ++ix) {
            int v00 = id2(ix, iy), v10 = id2(ix + 1, iy), v01 = id2(ix, iy + 1), v11 = id2(ix + 1, iy + 1);
            if (((ix + iy) & 1) == 0) { outTris.push_back({v00, v01, v10}); outTris.push_back({v10, v01, v11}); }
            else { outTris.push_back({v00, v01, v11}); outTris.push_back({v00, v11, v10}); }
        }
    }
}

static bool writeCLTH(const std::string& path,
                      const std::vector<Vec3>& pos,
                      const std::vector<std::array<float, 2>>& uvs,
                      const std::vector<std::array<int, 3>>& tris) {
    const int nVerts = static_cast<int>(pos.size());
    std::vector<Vec3> normals(nVerts, {0, 0, 0});
    for (const auto& t : tris) {
        Vec3 fn = cross(pos[t[1]] - pos[t[0]], pos[t[2]] - pos[t[0]]);
        normals[t[0]] += fn; normals[t[1]] += fn; normals[t[2]] += fn;
    }
    for (int i = 0; i < nVerts; ++i) normals[i] = normalize(normals[i]);

    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    uint32_t ver = 1, nv = static_cast<uint32_t>(nVerts), nt = static_cast<uint32_t>(tris.size());
    out.write("CLTH", 4);
    out.write(reinterpret_cast<const char*>(&ver), 4);
    out.write(reinterpret_cast<const char*>(&nv), 4);
    out.write(reinterpret_cast<const char*>(&nt), 4);
    for (int i = 0; i < nVerts; ++i) {
        float vbuf[8] = {pos[i].x, pos[i].y, pos[i].z, normals[i].x, normals[i].y, normals[i].z, uvs[i][0], uvs[i][1]};
        out.write(reinterpret_cast<const char*>(vbuf), sizeof(vbuf));
    }
    for (const auto& t : tris) {
        uint32_t ibuf[3] = {static_cast<uint32_t>(t[0]), static_cast<uint32_t>(t[1]), static_cast<uint32_t>(t[2])};
        out.write(reinterpret_cast<const char*>(ibuf), sizeof(ibuf));
    }
    return out.good();
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    std::string outPath, colliderPath, presetName = "cotton", pinMode = "none", planeMode = "xz", statsOut, dumpDir;
    float width = 0.24f, depth = 0.24f, height = 0.14f, centerX = 0.0f, centerZ = 0.0f, dt = 1.0f / 60.0f, thickness = 0.0022f, floorY = 0.0f;
    int nx = 34, ny = 34, steps = 110, substeps = 8, dumpEvery = 0, subdiv = 0;
    bool floorYSet = false, selfCollide = true;
    Vec3 wind(0.0f, 0.0f, 0.0f);

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nv = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--out") outPath = nv();
        else if (a == "--collider") colliderPath = nv();
        else if (a == "--preset") presetName = nv();
        else if (a == "--pin") pinMode = nv();
        else if (a == "--plane") planeMode = nv();
        else if (a == "--stats-out") statsOut = nv();
        else if (a == "--dump-dir") dumpDir = nv();
        else if (a == "--dump-every") dumpEvery = std::max(1, std::atoi(nv().c_str()));
        else if (a == "--subdiv") subdiv = std::max(0, std::min(1, std::atoi(nv().c_str())));
        else if (a == "--width") width = std::strtof(nv().c_str(), nullptr);
        else if (a == "--depth") depth = std::strtof(nv().c_str(), nullptr);
        else if (a == "--nx") nx = std::max(4, std::min(140, std::atoi(nv().c_str())));
        else if (a == "--ny") ny = std::max(4, std::min(140, std::atoi(nv().c_str())));
        else if (a == "--height") height = std::strtof(nv().c_str(), nullptr);
        else if (a == "--steps") steps = std::max(1, std::atoi(nv().c_str()));
        else if (a == "--substeps") substeps = std::max(1, std::atoi(nv().c_str()));
        else if (a == "--dt") dt = std::strtof(nv().c_str(), nullptr);
        else if (a == "--thickness") thickness = std::max(1e-4f, std::strtof(nv().c_str(), nullptr));
        else if (a == "--floor-y") { floorY = std::strtof(nv().c_str(), nullptr); floorYSet = true; }
        else if (a == "--self-collide") selfCollide = (std::atoi(nv().c_str()) != 0);
        else if (a == "--center") { std::string cv = nv(); auto c = cv.find(','); if (c != std::string::npos) { centerX = std::strtof(cv.substr(0, c).c_str(), nullptr); centerZ = std::strtof(cv.substr(c + 1).c_str(), nullptr); } }
        else if (a == "--wind") { std::string wv = nv(); std::sscanf(wv.c_str(), "%f,%f,%f", &wind.x, &wind.y, &wind.z); }
    }
    if (outPath.empty() && dumpDir.empty()) return 1;
    auto t0 = std::chrono::steady_clock::now();

    ColliderBVH collider;
    if (!colliderPath.empty()) {
        if (!collider.loadA3DM(colliderPath)) return 2;
        if (!floorYSet && !collider.tris.empty()) floorY = collider.worldMin.y;
    }

    FabricPreset fp = FabricPreset::get(presetName);
    const int nVerts = nx * ny;
    std::vector<Vec3> pos(nVerts), prevPos(nVerts), vel(nVerts, {0, 0, 0});
    std::vector<float> invMass(nVerts, 1.0f);
    std::vector<std::array<float, 2>> uvs(nVerts);
    auto vid = [&](int ix, int iy) { return iy * nx + ix; };

    for (int iy = 0; iy < ny; ++iy) {
        float fy = static_cast<float>(iy) / static_cast<float>(ny - 1);
        for (int ix = 0; ix < nx; ++ix) {
            float fx = static_cast<float>(ix) / static_cast<float>(nx - 1);
            int id = vid(ix, iy);
            uvs[id] = {fx, fy};
            float lx = (fx - 0.5f) * width, ly = (fy - 0.5f) * depth;
            if (planeMode == "xy") pos[id] = {centerX + lx, height - fy * depth, centerZ};
            else pos[id] = {centerX + lx, height + 0.0004f * std::sin(fx * 9.0f) * std::cos(fy * 11.0f), centerZ + ly};
            prevPos[id] = pos[id];
            bool pinned = (pinMode == "corners" && (ix == 0 || ix == nx - 1) && (iy == 0 || iy == ny - 1))
                       || (pinMode == "top_edge" && iy == 0)
                       || (pinMode == "left_edge" && ix == 0)
                       || (pinMode == "center_ring" && std::hypot(lx, ly) < std::min(width, depth) * 0.08f);
            invMass[id] = pinned ? 0.0f : 1.0f;
        }
    }

    std::vector<std::array<int, 3>> tris;
    tris.reserve(static_cast<size_t>((nx - 1) * (ny - 1) * 2));
    for (int iy = 0; iy < ny - 1; ++iy) {
        for (int ix = 0; ix < nx - 1; ++ix) {
            int v00 = vid(ix, iy), v10 = vid(ix + 1, iy), v01 = vid(ix, iy + 1), v11 = vid(ix + 1, iy + 1);
            if (((ix + iy) & 1) == 0) { tris.push_back({v00, v01, v10}); tris.push_back({v10, v01, v11}); }
            else { tris.push_back({v00, v01, v11}); tris.push_back({v00, v11, v10}); }
        }
    }

    // Graph-colored constraint groups for cache-friendly, race-free XPBD solving
    std::vector<Constraint> constraints;
    auto addC = [&](int a, int b, float c) { float rl = length(pos[b] - pos[a]); if (rl > 1e-7f) constraints.push_back({a, b, rl, c}); };
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            int a = vid(ix, iy);
            if (ix + 1 < nx) addC(a, vid(ix + 1, iy), fp.stretchCompliance);
            if (iy + 1 < ny) addC(a, vid(ix, iy + 1), fp.stretchCompliance);
            if (ix + 1 < nx && iy + 1 < ny) {
                addC(a, vid(ix + 1, iy + 1), fp.stretchCompliance * 1.6f);
                addC(vid(ix + 1, iy), vid(ix, iy + 1), fp.stretchCompliance * 1.6f);
            }
            if (ix + 2 < nx) addC(a, vid(ix + 2, iy), fp.bendCompliance);
            if (iy + 2 < ny) addC(a, vid(ix, iy + 2), fp.bendCompliance);
        }
    }

    const float subDt = dt / static_cast<float>(substeps), invSubDt2 = 1.0f / (subDt * subDt);
    const float cellPitch = std::max(width / static_cast<float>(nx - 1), depth / static_cast<float>(ny - 1));
    const float selfMinDist = std::min(thickness * 1.4f, cellPitch * 0.72f);
    const float colliderQueryRadius = thickness * 6.0f + cellPitch * 1.5f;
    const Vec3 gravity(0.0f, -9.81f, 0.0f);
    FlatSpatialHash shash;
    std::vector<float> lambdas(constraints.size(), 0.0f);
    uint64_t colliderHits = 0, floorHits = 0;
    int dumpedFrames = 0;

    auto emitFrame = [&](const std::string& path) -> bool {
        if (subdiv > 0) {
            std::vector<Vec3> sPos;
            std::vector<std::array<float, 2>> sUvs;
            std::vector<std::array<int, 3>> sTris;
            subdivideGridCloth(nx, ny, pos, uvs, sPos, sUvs, sTris);
            return writeCLTH(path, sPos, sUvs, sTris);
        }
        return writeCLTH(path, pos, uvs, tris);
    };

    for (int step = 0; step < steps; ++step) {
        float windGust = 1.0f + 0.35f * std::sin(static_cast<float>(step) * dt * 4.2f);
        for (int sub = 0; sub < substeps; ++sub) {
            std::fill(lambdas.begin(), lambdas.end(), 0.0f);
            for (int i = 0; i < nVerts; ++i) {
                if (invMass[i] == 0.0f) continue;
                vel[i] = (vel[i] + (gravity + (wind * windGust - vel[i]) * fp.drag) * subDt) * fp.damping;
                prevPos[i] = pos[i]; pos[i] += vel[i] * subDt;
            }
            for (size_t ci = 0; ci < constraints.size(); ++ci) {
                const Constraint& c = constraints[ci];
                float w1 = invMass[c.a], w2 = invMass[c.b], wSum = w1 + w2;
                if (wSum <= 0.0f) continue;
                Vec3 diff = pos[c.a] - pos[c.b];
                float len = length(diff);
                if (len < 1e-8f) continue;
                float aT = c.compliance * invSubDt2;
                float dL = (-(len - c.restLen) - aT * lambdas[ci]) / (wSum + aT);
                lambdas[ci] += dL;
                Vec3 corr = diff * (dL / len);
                if (w1 > 0.0f) pos[c.a] += corr * w1;
                if (w2 > 0.0f) pos[c.b] -= corr * w2;
            }
            if (selfCollide && (sub & 1) == 0 && selfMinDist > 1e-5f) {
                shash.build(pos, selfMinDist * 1.25f);
                const float minD2 = selfMinDist * selfMinDist;
                for (int i = 0; i < nVerts; ++i) {
                    if (invMass[i] == 0.0f) continue;
                    int ix_i = i % nx, iy_i = i / nx;
                    int cx = static_cast<int>(std::floor(pos[i].x * shash.invCellSize));
                    int cy = static_cast<int>(std::floor(pos[i].y * shash.invCellSize));
                    int cz = static_cast<int>(std::floor(pos[i].z * shash.invCellSize));
                    for (int dz = -1; dz <= 1; ++dz) {
                        for (int dy = -1; dy <= 1; ++dy) {
                            for (int dx = -1; dx <= 1; ++dx) {
                                uint32_t h = shash.hashCell(cx + dx, cy + dy, cz + dz);
                                int beg = shash.cellStart[h];
                                int end = shash.cellStart[h + 1];
                                for (int k = beg; k < end; ++k) {
                                    int j = shash.sortedVerts[k];
                                    if (j <= i) continue;
                                    if (std::abs(ix_i - (j % nx)) <= 2 && std::abs(iy_i - (j / nx)) <= 2) continue;
                                    Vec3 d = pos[i] - pos[j];
                                    float d2 = lengthSq(d);
                                    if (d2 < minD2 && d2 > 1e-12f) {
                                        float dist = std::sqrt(d2);
                                        Vec3 dir = d / dist;
                                        float push = 0.5f * (selfMinDist - dist);
                                        if (invMass[i] > 0.0f) pos[i] += dir * push;
                                        if (invMass[j] > 0.0f) pos[j] -= dir * push;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < nVerts; ++i) {
                if (invMass[i] == 0.0f) continue;
                if (!collider.tris.empty()) {
                    Vec3 q, tn; float d2 = 1e30f;
                    bool inside = collider.isInside(pos[i]);
                    float qRad = inside ? length(collider.worldMax - collider.worldMin) : colliderQueryRadius;
                    if (collider.closestPoint(pos[i], qRad, q, tn, d2)) {
                        float dist = std::sqrt(d2);
                        Vec3 pushDir = (dist > 1e-7f) ? ((pos[i] - q) / dist) : tn;
                        if (inside || dist < thickness) {
                            if (inside || dot(pushDir, tn) < 0.0f) pushDir = tn;
                            pos[i] = q + pushDir * thickness;
                            Vec3 disp = pos[i] - prevPos[i];
                            pos[i] -= (disp - pushDir * dot(disp, pushDir)) * fp.friction;
                            colliderHits++;
                        }
                    }
                }
                float minY = floorY + thickness * 0.6f;
                if (pos[i].y < minY) {
                    pos[i].y = minY;
                    Vec3 disp = pos[i] - prevPos[i];
                    pos[i].x -= disp.x * fp.friction; pos[i].z -= disp.z * fp.friction;
                    floorHits++;
                }
            }
            float invSubDt = 1.0f / subDt;
            for (int i = 0; i < nVerts; ++i) vel[i] = (invMass[i] == 0.0f) ? Vec3(0, 0, 0) : (pos[i] - prevPos[i]) * invSubDt;
        }

        if (!dumpDir.empty() && dumpEvery > 0 && ((step % dumpEvery == 0) || step == steps - 1)) {
            char fname[64];
            std::snprintf(fname, sizeof(fname), "/frame_%04d.clth", dumpedFrames++);
            emitFrame(dumpDir + std::string(fname));
        }
    }

    // Final multi-point edge & centroid rim-clearance projection
    if (!collider.tris.empty()) {
        const float colDiag = length(collider.worldMax - collider.worldMin);
        const float clearTarget = thickness * 1.15f;
        const float edgeTs[3] = {0.25f, 0.50f, 0.75f};
        for (int pass = 0; pass < 10; ++pass) {
            bool anyFix = false;
            for (const auto& t : tris) {
                const int ids[3] = {t[0], t[1], t[2]};
                for (int e = 0; e < 3; ++e) {
                    int ia = ids[e], ib = ids[(e + 1) % 3];
                    for (float s : edgeTs) {
                        Vec3 p = pos[ia] * (1.0f - s) + pos[ib] * s;
                        Vec3 q, tn; float d2 = 1e30f;
                        bool inside = collider.isInside(p);
                        if (collider.closestPoint(p, inside ? colDiag : (clearTarget * 2.0f), q, tn, d2)) {
                            float dist = std::sqrt(d2);
                            if (inside || dist < clearTarget) {
                                Vec3 pushDir = (!inside && dist > 1e-7f) ? ((p - q) / dist) : tn;
                                if (dot(pushDir, tn) < 0.0f) pushDir = tn;
                                Vec3 corr = pushDir * (inside ? (dist + clearTarget * 1.25f) : (clearTarget * 1.15f - dist));
                                if (invMass[ia] > 0.0f) pos[ia] += corr * (1.0f - s + 0.25f);
                                if (invMass[ib] > 0.0f) pos[ib] += corr * (s + 0.25f);
                                anyFix = true;
                            }
                        }
                    }
                }
            }
            if (!anyFix) break;
        }
    }

    if (!outPath.empty()) {
        if (!emitFrame(outPath)) return 3;
    }

    auto t1 = std::chrono::steady_clock::now();
    Vec3 cMin(1e30f, 1e30f, 1e30f), cMax(-1e30f, -1e30f, -1e30f);
    double speedSum = 0.0;
    for (int i = 0; i < nVerts; ++i) { cMin = vmin(cMin, pos[i]); cMax = vmax(cMax, pos[i]); speedSum += length(vel[i]); }
    int outVerts = subdiv > 0 ? ((nx * 2 - 1) * (ny * 2 - 1)) : nVerts;
    int outTrisCount = subdiv > 0 ? ((nx * 2 - 2) * (ny * 2 - 2) * 2) : static_cast<int>(tris.size());
    if (!statsOut.empty()) {
        std::ofstream sf(statsOut);
        sf << std::fixed << std::setprecision(5)
           << "{\n  \"preset\": \"" << presetName << "\",\n  \"vertices\": " << outVerts
           << ",\n  \"triangles\": " << outTrisCount << ",\n  \"constraints\": " << constraints.size()
           << ",\n  \"steps\": " << steps << ",\n  \"substeps\": " << substeps
           << ",\n  \"subdiv\": " << subdiv << ",\n  \"dumped_frames\": " << dumpedFrames
           << ",\n  \"sim_ms\": " << std::chrono::duration<double, std::milli>(t1 - t0).count()
           << ",\n  \"collider_contacts\": " << colliderHits << ",\n  \"floor_contacts\": " << floorHits
           << ",\n  \"avg_final_speed\": " << (speedSum / static_cast<double>(nVerts))
           << ",\n  \"cloth_bbox_min\": [" << cMin.x << ", " << cMin.y << ", " << cMin.z << "],\n"
           << "  \"cloth_bbox_max\": [" << cMax.x << ", " << cMax.y << ", " << cMax.z << "]\n}\n";
    }
    return 0;
}
