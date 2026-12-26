// One record per drawn person. The vertex shader builds the whole figure from it: the mesh is
// the merged rest pose, and each vertex carries its limb's pivot height, swing and colour slot.
#ifndef PARITY_CROWD
#define PARITY_CROWD
struct Person           // must match CrowdRenderer.Person
{
    float4 place;       // x, bob, z, height scale
    float4 pose;        // cos yaw, sin yaw, limb swing (-1..1), glow
    float4 shirt;       // w: 1 with a backpack
    float4 legs;        // w: ground ring scale
    float4 skin;
    float4 hair;
    float4 ring;        // w: ring strength
};
StructuredBuffer<Person> _People;
int _First;
float4 _AmbientMean, _AmbientUp;    // the set's ambient, set by Gfx: mean + up * normal.y

float3 Turn(Person p, float3 v)
{
    return float3(p.pose.x * v.x + p.pose.y * v.z, v.y, p.pose.x * v.z - p.pose.y * v.x);
}
// One steady random number per person: the height scale never changes.
float Seed(Person p, float k) { return frac(p.place.w * 977.3 + k * 0.618); }
// part: x pivot height, y swing in radians, z slot: 0 shirt 1 legs 2 head 3 hair 4 bag 5 whole
// body (tier 2) 6 long hair 7 sleeve and hand 8 shoe
void Figure3D(Person p, float4 part, inout float3 v, inout float3 n)
{
    float s, c;
    sincos(part.y * p.pose.z, s, c);
    v.y -= part.x;
    v = float3(v.x, v.y * c - v.z * s + part.x, v.y * s + v.z * c);
    n = float3(n.x, n.y * c - n.z * s, n.y * s + n.z * c);
    if ((abs(part.z - 4) < 0.5 && p.shirt.w < 0.5) || (abs(part.z - 6) < 0.5 && Seed(p, 1) < 0.6)) v = 0;
    v = Turn(p, v) * p.place.w + p.place.xyz;
    n = Turn(p, n);
}

sampler2D _ParityNoise;
float _PbrOn;
float Band(float x, float at, float half_, float px) { return 1 - smoothstep(half_, half_ + px, abs(x - at)); }

// What a person wears, painted from the rest pose (r, metres), so it moves with the body and
// every mesh tier wears the same clothes. Returns the colour; gloss is the smoothness and bump
// the height of cloth folds. Fine marks fade out once a pixel (px metres) covers them.
float3 Dress(Person p, float slot, float3 r, float px, out float gloss, out float bump)
{
    int s = (int)round(slot);
    float3 shirt = p.shirt.rgb, legs = p.legs.rgb, skin = p.skin.rgb;
    gloss = 0.15; bump = 0;
    bool body = s == 0 || s == 5 || s == 7;
    // the limit and tier looks paint shirt and legs one colour: keep that colour clean
    bool plain = _PbrOn < 0.5 || all(abs(shirt - legs) < 1e-4);
    float fine = plain ? 0 : saturate(1.5 - px * 90), front = r.z > 0;
    float2 uv = float2(r.x + r.z, r.y);
    // a weave of about 7 mm, read only where it can be seen (the map is 1024 texels, 64 cells)
    float weave = 0;
    [branch] if (fine > 0 && s != 2 && s != 3 && s != 6 && s != 8)
        weave = tex2Dlod(_ParityNoise, float4(uv * 2.3, 0, log2(max(px * 2355, 1)))).g - 0.5;

    if (s == 3 || s == 6)
    {
        gloss = 0.4;
        [branch] if (fine > 0)
            return p.hair.rgb * (1 + 1.1 * fine * (tex2Dlod(_ParityNoise, float4(uv.x * 2.5, uv.y * 0.12, 0, log2(max(px * 2560, 1)))).g - 0.5));
        return p.hair.rgb;
    }
    if (s == 2)
    {
        gloss = 0.35;
        float3 c = skin;
        if (fine > 0 && front)
        {
            float x = abs(r.x), y = r.y - 1.635;
            c = lerp(c, skin * float3(1.12, 0.82, 0.78), 0.5 * (1 - smoothstep(0.0, 0.03, length(float2(x - 0.05, y + 0.03)))));   // cheeks
            float eye = 1 - smoothstep(0.8, 1.2, length(float2(x - 0.036, y - 0.012) / float2(0.016, 0.009)));
            float iris = 1 - smoothstep(0.006, 0.009, length(float2(x - 0.036, y - 0.012)));
            float brow = Band(y, 0.036 - 7 * (x - 0.030) * (x - 0.030), 0.003, 0.003) * Band(x, 0.037, 0.018, 0.004);
            float mouth = Band(y, -0.055 + 2 * x * x, 0.004, 0.003) * Band(x, 0, 0.022, 0.006);
            c = lerp(c, 0.55, eye * fine);
            c = lerp(c, float3(0.03, 0.02, 0.015), iris * fine);
            c = lerp(c, p.hair.rgb * 0.7, brow * fine * 0.9);
            c = lerp(c, skin * float3(0.72, 0.38, 0.36), mouth * fine);
        }
        return c;
    }
    if (s == 8) { gloss = 0.6; return r.y < 0.022 ? 0.5 * legs + 0.02 : lerp(float3(0.05, 0.035, 0.028), float3(0.6, 0.6, 0.58), step(0.72, Seed(p, 2))); }
    if (s == 4)
    {
        gloss = 0.3;
        float3 c = (p.hair.rgb * 0.6 + legs * 0.4) * (1 + 0.5 * weave * fine);
        return c * (1 - 0.6 * fine * max(Band(r.y, 1.22, 0.004, px), Band(r.y, 1.36, 0.004, px)));
    }

    float x = abs(r.x);
    bool sleeve = s == 7 || (s == 5 && x > 0.155 && r.y > 0.8);
    float3 c = shirt;
    if (body)
    {
        float cut = Seed(p, 3);
        if (!plain)
        {
            // plain, stripes, checks, or an open jacket over a light shirt
            float wide = saturate(1.5 - px * 25);
            if (cut > 0.45 && cut < 0.62) c *= 1 - 0.4 * wide * step(0.5, frac(r.y * 14));
            else if (cut >= 0.62 && cut < 0.78) c *= 1 - 0.28 * wide * (step(0.5, frac(r.y * 11)) + step(0.5, frac(uv.x * 11)));
            else if (cut >= 0.78 && !sleeve && front && x < 0.045 + 0.10 * saturate(r.y - 1.2)) c = lerp(0.62, shirt, 0.2);
            else if (!sleeve && front) c *= 1 - 0.45 * fine * Band(r.x, 0, 0.003, px);
            if (!sleeve) c *= 1 - 0.3 * fine * Band(r.y, 1.475, 0.008, px);     // collar
        }
        // hands, and bare forearms on half the plain and striped shirts
        if (sleeve && r.y < (cut < 0.62 && Seed(p, 4) > 0.5 && !plain ? 1.19 : 0.90)) { gloss = 0.3; return skin; }
        if (r.y < 0.93 && !sleeve)
        {
            if (r.y > 0.895 && !plain) { gloss = 0.5; return 0.03; }                 // belt
            c = legs;
        }
    }
    else c = legs;
    if (s == 5 && r.y < 0.07) return 0.05;
    // the coarsest body has no limbs of its own: draw the gaps between them
    if (s == 5 && !plain) c *= 1 - 0.55 * max(Band(x, 0.150, 0.006, px) * step(0.85, r.y) * step(r.y, 1.36), Band(r.x, 0, 0.010, px) * step(r.y, 0.82));
    float near = saturate(1.5 - px * 40);
    [branch] if (!plain && near > 0)
    {
        float fold = tex2Dlod(_ParityNoise, float4(uv.x * 0.22, uv.y * 0.1, 0, log2(max(px * 225, 1)))).r - 0.5;
        c *= 1 + 0.4 * weave * fine + 0.25 * fold * near;
        bump = fold * 0.012 * near;
    }
    return c;
}

// Bends the normal by a height field known only per pixel (Mikkelsen 2010).
float3 Bend(float3 n, float3 w, float h)
{
    float3 dx = ddx(w), dy = ddy(w), a = cross(dy, n), b = cross(n, dx);
    float det = dot(dx, a);
    return normalize(abs(det) * n - sign(det) * (ddx(h) * a + ddy(h) * b));
}
float3 Ambient(float3 n) { return max(_AmbientMean.rgb + _AmbientUp.rgb * n.y, 0); }

// UnityClipSpaceShadowCasterPos for a position already in world space
float4 ShadowPos(float3 w, float3 n)
{
    if (unity_LightShadowBias.z != 0.0)
    {
        float3 l = normalize(UnityWorldSpaceLightDir(w));
        float c = dot(n, l);
        w -= n * (unity_LightShadowBias.z * sqrt(max(1 - c * c, 0)));
    }
    return UnityApplyLinearShadowBias(mul(UNITY_MATRIX_VP, float4(w, 1)));
}
#endif
