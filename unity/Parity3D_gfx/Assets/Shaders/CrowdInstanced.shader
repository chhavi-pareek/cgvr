// Procedurally instanced figures: a whole geometry tier is one draw, each person expanded from
// one buffer record (Crowd.cginc). Lit by the scene's sun with its shadows and the set's
// ambient, a rim term so figures read against the floor, and an emissive "heat" term that makes
// accumulated divergence glow.
Shader "Parity/CrowdInstanced"
{
    SubShader
    {
        Tags { "RenderType"="Opaque" "Queue"="Geometry" }
        Pass
        {
            Tags { "LightMode"="ForwardBase" }
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fwdbase nolightmap nodirlightmap nodynlightmap novertexlight
            #pragma multi_compile_fog
            #pragma target 4.5
            #include "UnityCG.cginc"
            #include "Lighting.cginc"
            #include "AutoLight.cginc"
            #include "Crowd.cginc"

            struct appdata
            {
                float4 vertex : POSITION;
                float3 normal : NORMAL;
                float4 part : TEXCOORD0;
                uint id : SV_InstanceID;
            };

            struct v2f
            {
                float4 pos : SV_POSITION;
                float3 nrm : TEXCOORD0;
                float3 wpos : TEXCOORD1;
                float4 rest : TEXCOORD2;       // rest-pose position, slot
                nointerpolation uint who : TEXCOORD5;
                SHADOW_COORDS(3)
                UNITY_FOG_COORDS(4)
            };

            v2f vert (appdata v)
            {
                v2f o;
                o.who = _First + v.id;
                o.rest = float4(v.vertex.xyz, v.part.z);
                Person p = _People[o.who];
                Figure3D(p, v.part, v.vertex.xyz, v.normal);
                o.wpos = v.vertex.xyz;
                o.nrm = v.normal;
                o.pos = mul(UNITY_MATRIX_VP, float4(o.wpos, 1));
                TRANSFER_SHADOW_WPOS(o, o.wpos);
                UNITY_TRANSFER_FOG(o, o.pos);
                return o;
            }

            half4 frag (v2f i) : SV_Target
            {
                Person p = _People[i.who];
                float gloss, bump, px = max(length(ddx(i.rest.xyz)), length(ddy(i.rest.xyz)));
                float3 alb = Dress(p, i.rest.w, i.rest.xyz, px, gloss, bump);
                float3 n = Bend(normalize(i.nrm), i.wpos, bump);
                float3 l = _WorldSpaceLightPos0.xyz;
                float3 v = normalize(_WorldSpaceCameraPos - i.wpos);
                UNITY_LIGHT_ATTENUATION(atten, i, i.wpos);
                float ndl = saturate(dot(n, l));
                float3 amb = Ambient(n);
                float rim = pow(1.0 - saturate(dot(n, v)), 3.0);
                float3 hv = normalize(l + v);
                float3 c = alb * (amb + _LightColor0.rgb * ndl * atten);
                // energy-normalised highlight: broad and faint on cloth, tight on shoes and hair
                float shine = exp2(1 + 8 * gloss);
                c += _LightColor0.rgb * pow(saturate(dot(n, hv)), shine) * (shine + 8) * 0.0025 * (0.3 + gloss) * ndl * atten;
                c += amb * rim * 0.12;
                c += float3(1.0, 0.16, 0.05) * p.pose.w * (0.5 + 2.0 * rim);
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
            #include "UnityCG.cginc"
            #include "Crowd.cginc"

            struct appdata { float4 vertex : POSITION; float3 normal : NORMAL; float4 part : TEXCOORD0; uint id : SV_InstanceID; };

            float4 vert (appdata v) : SV_POSITION
            {
                Figure3D(_People[_First + v.id], v.part, v.vertex.xyz, v.normal);
                return ShadowPos(v.vertex.xyz, v.normal);
            }
            float4 frag () : SV_Target { return 0; }
            ENDCG
        }
    }
    Fallback Off
}
