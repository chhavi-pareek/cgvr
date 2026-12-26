// Geometry tier 3: one camera-facing card per agent. The figure is an alpha-tested signed
// distance silhouette drawn in the card's own metres (uv = object xy), coloured shirt /
// trousers / skin, and shaded with a cylindrical fake normal so it does not read as flat.
Shader "Parity/CrowdImpostor"
{
    CGINCLUDE
    #include "UnityCG.cginc"
    #include "Crowd.cginc"
    float sdBox(float2 p, float2 c, float2 h)
    {
        float2 d = abs(p - c) - h;
        return length(max(d, 0)) + min(max(d.x, d.y), 0);
    }
    // returns distance; part: 0 shirt, 1 trousers, 2 skin, 3 hair
    float Figure(float2 p, out int part)
    {
        float head = length(p - float2(0, 1.635)) - 0.118;
        float torso = sdBox(p, float2(0, 1.19), float2(0.135, 0.27)) - 0.045;
        float arms = min(sdBox(p, float2(-0.215, 1.13), float2(0.03, 0.27)) - 0.025,
                         sdBox(p, float2( 0.215, 1.13), float2(0.03, 0.27)) - 0.025);
        float legs = min(sdBox(p, float2(-0.085, 0.46), float2(0.05, 0.42)) - 0.022,
                         sdBox(p, float2( 0.085, 0.46), float2(0.05, 0.42)) - 0.022);
        float body = min(torso, arms);
        float d = min(min(head, body), legs);
        part = legs <= d + 1e-4 ? 1 : (head <= d + 1e-4 ? (p.y > 1.67 ? 3 : 2) : 0);
        return d;
    }
    ENDCG
    SubShader
    {
        Tags { "RenderType"="TransparentCutout" "Queue"="AlphaTest" }
        Cull Off
        Pass
        {
            Tags { "LightMode"="ForwardBase" }
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdbase nolightmap nodirlightmap nodynlightmap novertexlight
            #pragma multi_compile_fog
            #pragma target 4.5
            #include "Lighting.cginc"
            #include "AutoLight.cginc"

            struct appdata
            {
                float4 vertex : POSITION;
                uint id : SV_InstanceID;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                float3 wpos : TEXCOORD1;
                float3 right : TEXCOORD2;
                float3 fwd : TEXCOORD3;
                half4 c1 : TEXCOORD4;
                half4 c2 : TEXCOORD5;
                half4 c3 : TEXCOORD6;
                SHADOW_COORDS(7)
                UNITY_FOG_COORDS(8)
            };

            v2f vert (appdata v)
            {
                v2f o;
                Person p = _People[_First + v.id];
                o.uv = v.vertex.xy;
                o.wpos = Turn(p, v.vertex.xyz) * p.place.w + p.place.xyz;
                o.pos = mul(UNITY_MATRIX_VP, float4(o.wpos, 1));
                o.right = Turn(p, float3(1, 0, 0));
                o.fwd = Turn(p, float3(0, 0, 1));
                o.c1 = half4(p.shirt.rgb, p.pose.w);
                o.c2 = p.legs;
                o.c3 = p.skin;
                TRANSFER_SHADOW_WPOS(o, o.wpos);
                UNITY_TRANSFER_FOG(o, o.pos);
                return o;
            }

            half4 frag (v2f i) : SV_Target
            {
                int part;
                float d = Figure(i.uv, part);
                clip(-d);
                float3 alb = part == 0 ? i.c1.rgb : (part == 1 ? i.c2.rgb : i.c3.rgb);
                if (part == 3) alb = i.c3.rgb * 0.18;
                float nx = clamp(i.uv.x / 0.3, -1, 1);
                float3 n = normalize(i.right * nx + i.fwd * sqrt(saturate(1 - nx * nx)));
                float3 l = _WorldSpaceLightPos0.xyz;
                UNITY_LIGHT_ATTENUATION(atten, i, i.wpos);
                float3 amb = Ambient(n);
                float3 c = alb * (amb + _LightColor0.rgb * saturate(dot(n, l)) * atten);
                c += float3(1.0, 0.16, 0.05) * i.c1.a * 1.2;
                UNITY_APPLY_FOG(i.fogCoord, c);
                return half4(c, 1);
            }
            ENDCG
        }

        Pass
        {
            Tags { "LightMode"="ShadowCaster" }
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_shadowcaster
            #pragma target 4.5

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
                uint id : SV_InstanceID;
            };
            struct v2f { float4 pos : SV_POSITION; float2 uv : TEXCOORD1; };

            v2f vert (appdata v)
            {
                v2f o;
                Person p = _People[_First + v.id];
                o.uv = v.vertex.xy;
                o.pos = ShadowPos(Turn(p, v.vertex.xyz) * p.place.w + p.place.xyz, Turn(p, v.normal));
                return o;
            }

            float4 frag (v2f i) : SV_Target
            {
                int part;
                clip(-Figure(i.uv, part));
                return 0;
            }
            ENDCG
        }
    }
    Fallback Off
}
