// oracle.cpp: emits deterministic test vectors for the compression primitives
// and the trans3d math, to be compared against the Python port.
//
// Build (see tools/cpp_oracle.py):
//   g++ -std=c++11 -O2 -include compat.h -I$IMM/code oracle.cpp \
//     $IMM/code/libImmCore/src/libCompression/basic/{piPredictors,piBitInterlacer,piTransforms,piQuantize}.cpp
//
// Deterministic LCG; no rand().

#include <cstdint>
#include <cstdio>

#include "libImmCore/src/libBasics/piVecTypes.h"
#include "libImmCore/src/libCompression/basic/piBitInterlacer.h"
#include "libImmCore/src/libCompression/basic/piPredictors.h"
#include "libImmCore/src/libCompression/basic/piQuantize.h"
#include "libImmCore/src/libCompression/basic/piTransforms.h"

using namespace ImmCore;

static uint32_t s_state = 123456789;
static double frand() {
    s_state = s_state * 1664525u + 1013904223u;
    return (double)(s_state & 0xFFFFFF) / (double)0xFFFFFF;
}

static int ival(double lo, double hi) {
    return (int)(lo + frand() * (hi - lo));
}

static quatd randQuat() {
    quatd q(frand() * 2 - 1, frand() * 2 - 1, frand() * 2 - 1, frand() * 2 - 1);
    double l = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (l < 0.1) return quatd::identity();
    return quatd(q.x / l, q.y / l, q.z / l, q.w / l);
}

int main() {
    // ---------------- quantize scalar + vec -----------------
    printf("Q %d\n", (int)(sizeof(void*)));
    for (int i = 0; i < 40; i++) {
        double v = frand() * 1.4 - 0.2;
        float fv = (float)v;
        printf("Qs %d %d %d %d %d\n", i, piQuantize::bits8(fv),
               int(0.5f + 1023.0f*fv), piQuantize::bits12(fv),
               piQuantize::bits15(fv));
    }
    for (int i = 0; i < 20; i++) {
        vec3 v(frand() * 1.2f - 0.1f, frand() * 1.2f - 0.1f, frand() * 1.2f - 0.1f);
        ivec3 a = piQuantize::bits12(v), b = piQuantize::bits15(v), c = piQuantize::bits10(v);
        printf("Qv %d %d %d %d %d %d %d %d %d %d\n", i, a.x, a.y, a.z, b.x, b.y, b.z,
               c.x, c.y, c.z);
    }
    for (int i = 0; i < 20; i++) {
        vec2 v(frand() * 1.2f - 0.1f, frand() * 1.2f - 0.1f);
        ivec2 a = piQuantize::bits10(v);
        printf("Qv2 %d %d %d\n", i, a.x, a.y);
    }

    // ---------------- polar / ipolar -----------------
    for (int i = 0; i < 30; i++) {
        double t = frand() * 6.2831853, p = frand() * 3.1415926;
        vec3 v(sinf(p) * cosf(t), cosf(p), sinf(p) * sinf(t));
        vec2 pv = piTransforms::piNormal::polar(v);
        vec3 iv = piTransforms::piNormal::ipolar(pv);
        printf("P %d %.9g %.9g %.9g %.9g\n", i, pv.x, pv.y, iv.x, iv.y);
        printf("Pz %d %.9g\n", i, iv.z);
    }

    // ---------------- predictors -----------------
    // Size_1_Order_1
    {
        piPredictors::Size_1_Order_1 e, d;
        printf("E1");
        for (int i = 0; i < 40; i++) { int q = ival(0, 60000); printf(" %d", e.encode(q)); }
        printf("\n");
        printf("D1");
        for (int i = 0; i < 40; i++) { printf(" %d", i); }
        printf("\n");
        // decode round trip: encode then decode in lockstep on fresh instances
        piPredictors::Size_1_Order_1 e2, d2;
        printf("R1");
        for (int i = 0; i < 40; i++) {
            int q = ival(0, 60000);
            int s = e2.encode(q);
            int qq = d2.decode(s);
            printf(" %d", qq);
        }
        printf("\n");
        // reset semantics: encode 5 values, reset, encode 3 more
        piPredictors::Size_1_Order_1 e3;
        int seq[8];
        for (int i = 0; i < 5; i++) seq[i] = e3.encode(ival(0, 60000));
        e3.reset(12345);
        for (int i = 5; i < 8; i++) seq[i] = e3.encode(ival(0, 60000));
        printf("S1 %d %d %d %d %d %d %d %d\n", seq[0], seq[1], seq[2], seq[3], seq[4],
               seq[5], seq[6], seq[7]);
    }
    // Size_2_Order_1
    {
        piPredictors::Size_2_Order_1 e, d;
        printf("R2");
        for (int i = 0; i < 30; i++) {
            ivec2 q(ival(0, 60000), ival(0, 60000));
            ivec2 s = e.encode(q);
            ivec2 qq = d.decode(s);
            printf(" %d %d", qq.x, qq.y);
        }
        printf("\n");
        piPredictors::Size_2_Order_1 e3;
        printf("S2");
        for (int i = 0; i < 4; i++) { ivec2 s = e3.encode(ivec2(ival(0, 60000), ival(0, 60000))); printf(" %d %d", s.x, s.y); }
        e3.reset(ivec2(777, 888));
        for (int i = 0; i < 3; i++) { ivec2 s = e3.encode(ivec2(ival(0, 60000), ival(0, 60000))); printf(" %d %d", s.x, s.y); }
        printf("\n");
    }
    // Size_3_Order_1
    {
        piPredictors::Size_3_Order_1 e, d;
        printf("R3");
        for (int i = 0; i < 30; i++) {
            ivec3 q(ival(0, 60000), ival(0, 60000), ival(0, 60000));
            ivec3 s = e.encode(q);
            ivec3 qq = d.decode(s);
            printf(" %d %d %d", qq.x, qq.y, qq.z);
        }
        printf("\n");
        piPredictors::Size_3_Order_1 e3;
        printf("S3");
        for (int i = 0; i < 4; i++) { ivec3 s = e3.encode(ivec3(ival(0, 60000), ival(0, 60000), ival(0, 60000))); printf(" %d %d %d", s.x, s.y, s.z); }
        e3.reset(ivec3(111, 222, 333));
        for (int i = 0; i < 3; i++) { ivec3 s = e3.encode(ivec3(ival(0, 60000), ival(0, 60000), ival(0, 60000))); printf(" %d %d %d", s.x, s.y, s.z); }
        printf("\n");
    }
    // Size_3_Order_2
    {
        piPredictors::Size_3_Order_2 e, d;
        printf("R4");
        for (int i = 0; i < 30; i++) {
            ivec3 q(ival(0, 60000), ival(0, 60000), ival(0, 60000));
            ivec3 s = e.encode(q);
            ivec3 qq = d.decode(s);
            printf(" %d %d %d", qq.x, qq.y, qq.z);
        }
        printf("\n");
        piPredictors::Size_3_Order_2 e3;
        printf("S4");
        for (int i = 0; i < 4; i++) { ivec3 s = e3.encode(ivec3(ival(0, 60000), ival(0, 60000), ival(0, 60000))); printf(" %d %d %d", s.x, s.y, s.z); }
        e3.reset(ivec3(444, 555, 666));
        for (int i = 0; i < 3; i++) { ivec3 s = e3.encode(ivec3(ival(0, 60000), ival(0, 60000), ival(0, 60000))); printf(" %d %d %d", s.x, s.y, s.z); }
        printf("\n");
    }

    // ---------------- interlace -----------------
    static uint8_t dst8[1 << 22];
    static uint16_t dst16[1 << 21];
    {
        struct { int pts, ch, bits; } cases[] = {
            {1, 1, 8}, {1, 3, 16}, {7, 1, 4}, {13, 2, 11}, {100, 3, 16},
            {33, 1, 9}, {64, 2, 16}, {5, 4, 8}, {2, 3, 15}, {257, 1, 16},
        };
        for (unsigned ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
            const int pts = cases[ci].pts, ch = cases[ci].ch, bits = cases[ci].bits;
            // 8-bit
            for (int i = 0; i < pts * ch; i++) dst8[i] = (uint8_t)ival(0, 256);
            uint64_t n8 = piBitInterlacer::interlace8((uint8_t*)dst16, dst8, pts, ch, bits);
            printf("I8 %d %llu", ci, (unsigned long long)n8);
            for (uint64_t i = 0; i < n8; i++)
                printf(" %d", ((uint8_t*)dst16)[i]);
            printf("\n");
            // 16-bit
            for (int i = 0; i < pts * ch; i++) dst16[i] = (uint16_t)ival(0, 65536);
            uint64_t n16 = piBitInterlacer::interlace16((uint8_t*)dst8, dst16, pts, ch, bits);
            printf("I16 %d %llu", ci, (unsigned long long)n16);
            for (uint64_t i = 0; i < n16; i++)
                printf(" %d", dst8[i]);
            printf("\n");
        }
        // all-zero case -> trailing zero stripping
        for (int i = 0; i < 100 * 3; i++) dst16[i] = 0;
        uint64_t nz = piBitInterlacer::interlace16((uint8_t*)dst8, dst16, 100, 3, 16);
        printf("I0 %llu\n", (unsigned long long)nz);
    }

    // ---------------- trans3d -----------------
    for (int i = 0; i < 40; i++) {
        quatd q = randQuat();
        double s = 0.25 + frand() * 3.0;
        int fl = ival(0, 4);
        vec3d t(frand() * 10 - 5, frand() * 10 - 5, frand() * 10 - 5);
        trans3d a(q, s, (flip3)fl, t);
        trans3d b(randQuat(), 1.0 + frand() * 2.0, (flip3)ival(0, 4),
                  vec3d(frand() * 10 - 5, frand() * 10 - 5, frand() * 10 - 5));
        trans3d ab = a * b;
        trans3d ia = invert(a);
        trans3d iaa = ia * a;
        mat4x4d ma = toMatrix(a);
        trans3d fa = fromMatrix(ma);
        vec3d v(frand() * 4 - 2, frand() * 4 - 2, frand() * 4 - 2);
        vec3d vv = vtransform(a, v);
        vec3d vb = vtransform(ab, v);
        vec3d vavb = vtransform(b, v);
        printf("T %d\n", i);
        printf("Ta %.17g %.17g %.17g %.17g %.17g %d %.17g %.17g %.17g\n",
               a.mRotation.x, a.mRotation.y, a.mRotation.z, a.mRotation.w, a.mScale,
               (int)a.mFlip, a.mTranslation.x, a.mTranslation.y, a.mTranslation.z);
        printf("Tb %.17g %.17g %.17g %.17g %.17g %d %.17g %.17g %.17g\n",
               b.mRotation.x, b.mRotation.y, b.mRotation.z, b.mRotation.w, b.mScale,
               (int)b.mFlip, b.mTranslation.x, b.mTranslation.y, b.mTranslation.z);
        printf("Tab %.17g %.17g %.17g %.17g %.17g %d %.17g %.17g %.17g\n",
               ab.mRotation.x, ab.mRotation.y, ab.mRotation.z, ab.mRotation.w, ab.mScale,
               (int)ab.mFlip, ab.mTranslation.x, ab.mTranslation.y, ab.mTranslation.z);
        printf("Tia %.17g %.17g %.17g %.17g %.17g %d %.17g %.17g %.17g\n",
               ia.mRotation.x, ia.mRotation.y, ia.mRotation.z, ia.mRotation.w, ia.mScale,
               (int)ia.mFlip, ia.mTranslation.x, ia.mTranslation.y, ia.mTranslation.z);
        printf("Tiaa %.17g %.17g %.17g %.17g %.17g %d %.17g %.17g %.17g\n",
               iaa.mRotation.x, iaa.mRotation.y, iaa.mRotation.z, iaa.mRotation.w,
               iaa.mScale, (int)iaa.mFlip, iaa.mTranslation.x, iaa.mTranslation.y,
               iaa.mTranslation.z);
        printf("Tm");
        for (int k = 0; k < 16; k++) printf(" %.17g", ma.m[k]);
        printf("\n");
        printf("Tfa %.17g %.17g %.17g %.17g %.17g %d %.17g %.17g %.17g\n",
               fa.mRotation.x, fa.mRotation.y, fa.mRotation.z, fa.mRotation.w, fa.mScale,
               (int)fa.mFlip, fa.mTranslation.x, fa.mTranslation.y, fa.mTranslation.z);
        printf("Tv %.17g %.17g %.17g\n", vv.x, vv.y, vv.z);
        printf("Tvb %.17g %.17g %.17g\n", vb.x, vb.y, vb.z);
        printf("Tvavb %.17g %.17g %.17g\n", vavb.x, vavb.y, vavb.z);
        // a * flip conjugation
        quatd qf = q * (flip3)fl;
        printf("Tqf %.17g %.17g %.17g %.17g\n", qf.x, qf.y, qf.z, qf.w);
        // quat rotation of vector
        vec3d qv = q * v;
        printf("Tqv %.17g %.17g %.17g\n", qv.x, qv.y, qv.z);
    }
    return 0;
}
