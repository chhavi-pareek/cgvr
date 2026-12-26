// Draws the tiling surface maps once at start-up. Pass 0: colour variation (rgb, 0.5 neutral) and
// smoothness (a, 0.5 neutral). Pass 1: normal (xy) and occlusion (z) of the same height field.
// Pass 2: the 64-cell value noise (g) and its three-octave sum (r) that Environment reads.
//   _Kind 0 stone   1 plaster   2 asphalt   3 timber   4 foliage   5 brushed metal
Shader "Hidden/Parity/PbrGen"
{
    CGINCLUDE
    #include "UnityCG.cginc"
    float _Kind;
    float h21(float2 p) { p = frac(p * float2(0.1031, 0.1030)); p += dot(p, p.yx + 33.33); return frac((p.x + p.y) * p.x * 17.0); }
    float2 h22(float2 p) { return float2(h21(p + 3.7), h21(p + 91.3)); }
    float vn(float2 uv, float2 cells)      // value noise that repeats every `cells`
    {
        float2 p = uv * cells, i = floor(p), f = frac(p), u = f * f * (3 - 2 * f);
        #define C(a, b) h21(fmod(i + float2(a, b) + cells, cells) + cells * 0.37)
        return lerp(lerp(C(0, 0), C(1, 0), u.x), lerp(C(0, 1), C(1, 1), u.x), u.y);
    }
    float fb(float2 uv, float2 c) { return vn(uv, c) * 0.5 + vn(uv, c * 2) * 0.27 + vn(uv, c * 4) * 0.15 + vn(uv, c * 8) * 0.08; }
    float2 cell(float2 uv, float n)         // distance to the nearest point, and its id
    {
        float2 p = uv * n, i = floor(p), f = frac(p), best = float2(9, 0);
        for (int y = -1; y <= 1; y++)
            for (int x = -1; x <= 1; x++)
            {
                float2 c = fmod(i + float2(x, y) + n, n), d = float2(x, y) + h22(c) - f;
                float q = dot(d, d);
                if (q < best.x) best = float2(q, h21(c + 7.7));
            }
        return float2(sqrt(best.x), best.y);
    }
    float Height(float2 uv, out float id)
    {
        id = 0.5;
        int k = (int)round(_Kind);
        if (k == 0) return fb(uv, 12) * 0.7 + 0.3 * smoothstep(0.25, 0.4, vn(uv, 90));
        if (k == 1) return fb(uv, 24) * 0.6 + fb(uv, 70) * 0.4;
        if (k == 2) { float2 c = cell(uv, 40); id = c.y; return saturate(1 - c.x * 1.3) * (0.5 + 0.5 * c.y); }
        if (k == 3) return vn(uv, float2(5, 90)) * 0.6 + vn(uv, float2(12, 220)) * 0.4;
        if (k == 4) { float2 c = cell(uv, 22); id = c.y; return saturate(1 - c.x * 1.1) * (0.4 + 0.6 * c.y); }
        return vn(uv, float2(4, 240)) * 0.7 + vn(uv, float2(9, 400)) * 0.3;
    }
    float4 Colour(v2f_img i) : SV_Target
    {
        float id, h = Height(i.uv, id);
        int k = (int)round(_Kind);
        float big = fb(i.uv, 4), fine = vn(i.uv, 160);
        float v = k == 0 ? 0.5 + 0.22 * (big - 0.5) + 0.2 * (h - 0.5) + 0.08 * (fine - 0.5)
                : k == 1 ? 0.5 + 0.2 * (big - 0.5) + 0.1 * (h - 0.5)
                : k == 2 ? 0.3 + 0.42 * h * (0.4 + id)
                : k == 3 ? 0.36 + 0.28 * h
                : k == 4 ? 0.32 + 0.45 * h + 0.1 * (id - 0.5)
                : 0.46 + 0.08 * h;
        float3 tone = k == 4 ? lerp(float3(0.9, 1, 0.8), float3(1.12, 1.05, 0.8), id)
                    : lerp(float3(0.97, 0.99, 1.03), float3(1.04, 1, 0.95), big);
        float gloss = k == 5 ? 0.42 + 0.16 * h : 0.5 + 0.3 * (big - 0.5) + 0.2 * (h - 0.5);
        return float4(saturate(v * tone), saturate(gloss));
    }
    float4 Normal(v2f_img i) : SV_Target
    {
        float id, e = 1.0 / 512;
        float h = Height(i.uv, id), hx = Height(i.uv + float2(e, 0), id), hy = Height(i.uv + float2(0, e), id);
        float3 n = normalize(float3((h - hx) * 6, (h - hy) * 6, 1));
        return float4(n.xy * 0.5 + 0.5, lerp(0.6, 1, saturate(h * 1.8)), 1);
    }
    float4 Noise(v2f_img i) : SV_Target
    {
        float a = vn(i.uv, 64);
        return float4(a * 0.55 + vn(i.uv, 128) * 0.3 + vn(i.uv, 256) * 0.15, a, 0, 1);
    }
    ENDCG
    SubShader
    {
        Cull Off ZWrite Off ZTest Always
        Pass { CGPROGRAM
               #pragma vertex vert_img
               #pragma fragment Colour
               #pragma target 3.5
               ENDCG }
        Pass { CGPROGRAM
               #pragma vertex vert_img
               #pragma fragment Normal
               #pragma target 3.5
               ENDCG }
        Pass { CGPROGRAM
               #pragma vertex vert_img
               #pragma fragment Noise
               #pragma target 3.5
               ENDCG }
    }
    Fallback Off
}
