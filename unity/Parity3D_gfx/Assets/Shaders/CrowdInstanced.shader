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
                half4 col : COLOR;
                SHADOW_COORDS(3)
                UNITY_FOG_COORDS(4)
            };

            v2f vert (appdata v)
            {
                v2f o;
                Person p = _People[_First + v.id];
                Figure3D(p, v.part, v.vertex.xyz, v.normal);
                o.wpos = v.vertex.xyz;
                o.nrm = v.normal;
                o.pos = mul(UNITY_MATRIX_VP, float4(o.wpos, 1));
                o.col = half4(PartColour(p, v.part.z), p.pose.w);
                TRANSFER_SHADOW_WPOS(o, o.wpos);
                UNITY_TRANSFER_FOG(o, o.pos);
                return o;
            }

            half4 frag (v2f i) : SV_Target
            {
                float3 n = normalize(i.nrm);
                float3 l = _WorldSpaceLightPos0.xyz;
                float3 v = normalize(_WorldSpaceCameraPos - i.wpos);
                UNITY_LIGHT_ATTENUATION(atten, i, i.wpos);
                float ndl = saturate(dot(n, l));
                float3 amb = Ambient(n);
                float rim = pow(1.0 - saturate(dot(n, v)), 3.0);
                float3 hv = normalize(l + v);
                float3 c = i.col.rgb * (amb + _LightColor0.rgb * ndl * atten);
                c += _LightColor0.rgb * pow(saturate(dot(n, hv)), 24.0) * 0.06 * atten;
                c += amb * rim * 0.12;
                c += float3(1.0, 0.16, 0.05) * i.col.a * (0.5 + 2.0 * rim);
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
