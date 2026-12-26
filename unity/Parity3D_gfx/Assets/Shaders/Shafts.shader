// Sun shafts: the view ray of every quarter-resolution pixel is marched through the sun's own
// cascaded shadow map, so light shows wherever a truss, a tree or a building lets it through.
// Run from the sun's command buffer, where the cascade matrices are bound.
Shader "Hidden/Parity/Shafts"
{
    SubShader
    {
        Cull Off ZWrite Off ZTest Always
        Pass
        {
            CGPROGRAM
            #pragma vertex vert_img
            #pragma fragment frag
            #pragma target 4.5
            #include "UnityCG.cginc"
            UNITY_DECLARE_SHADOWMAP(_SunShadow);
            sampler2D_float _CameraDepthTexture;
            float4 _ShaftEye, _ShaftF, _ShaftR, _ShaftU, _ShaftSun;
            float4 _Shaft;      // density per metre, anisotropy, reach in metres, on
            #define STEPS 8      // the dither and the 4 x 4 blur after it make 128 distinct depths of these

            float Lit(float3 w)
            {
                float4 d2;
                for (int k = 0; k < 4; k++) { float3 d = w - unity_ShadowSplitSpheres[k].xyz; d2[k] = dot(d, d); }
                float4 inside = d2 < unity_ShadowSplitSqRadii;
                if (!any(inside)) return 1;
                int c = inside.x ? 0 : inside.y ? 1 : inside.z ? 2 : 3;
                return UNITY_SAMPLE_SHADOW(_SunShadow, mul(unity_WorldToShadow[c], float4(w, 1)).xyz);
            }

            float4 frag (v2f_img i) : SV_Target
            {
                if (_Shaft.w < 0.5) return 0;
                float eye = LinearEyeDepth(SAMPLE_DEPTH_TEXTURE(_CameraDepthTexture, i.uv));
                float3 dir = _ShaftF.xyz + _ShaftR.xyz * (i.uv.x * 2 - 1) + _ShaftU.xyz * (i.uv.y * 2 - 1);
                float len = length(dir);
                dir /= len;
                float reach = min(eye * len, _Shaft.z), dt = reach / STEPS;
                uint2 px = (uint2)i.pos.xy & 3;
                static const float bayer[16] = { 0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5 };
                float t = dt * (bayer[px.x + 4 * px.y] + 0.5) / 16, sum = 0;
                for (int s = 0; s < STEPS; s++, t += dt)
                    sum += Lit(_ShaftEye.xyz + dir * t) * exp(-_Shaft.x * t);
                float g = _Shaft.y, c = dot(dir, _ShaftSun.xyz);
                float phase = (1 - g * g) / pow(1 + g * g - 2 * g * c, 1.5);
                return sum * dt * _Shaft.x * phase;
            }
            ENDCG
        }
    }
    Fallback Off
}
