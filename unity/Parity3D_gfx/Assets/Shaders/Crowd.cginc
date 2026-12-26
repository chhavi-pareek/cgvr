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
// part: x pivot height, y swing in radians, z colour slot (0 shirt 1 legs 2 skin 3 hair 4 bag)
void Figure3D(Person p, float4 part, inout float3 v, inout float3 n)
{
    float s, c;
    sincos(part.y * p.pose.z, s, c);
    v.y -= part.x;
    v = float3(v.x, v.y * c - v.z * s + part.x, v.y * s + v.z * c);
    n = float3(n.x, n.y * c - n.z * s, n.y * s + n.z * c);
    if (part.z > 3.5 && p.shirt.w < 0.5) v = 0;
    v = Turn(p, v) * p.place.w + p.place.xyz;
    n = Turn(p, n);
}
float3 PartColour(Person p, float slot)
{
    return slot < 0.5 ? p.shirt.rgb : slot < 1.5 ? p.legs.rgb : slot < 2.5 ? p.skin.rgb
         : slot < 3.5 ? p.hair.rgb : p.hair.rgb * 0.6 + p.legs.rgb * 0.4;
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
