// The look of the graphics copy, in one place: ambient and sky reflection, the generated surface
// maps, which floors mirror, the sun shafts and each scene's colour table. Both panels always get
// the same settings, so the finish is never a difference between the two policies.
//
// Every effect switches live (keys 5-9, 0 for all, or -gfxOff textures,mirror,bloom,shafts,grade).
using UnityEngine;
using UnityEngine.Rendering;

namespace Parity
{
    public enum Fx { Textures, Reflections, Bloom, Shafts, Grade }

    public static class Gfx
    {
        public static readonly string[] Names = { "textures", "mirror", "bloom", "shafts", "grade" };
        static readonly bool[] on = { true, true, true, true, true };
        public static bool On(Fx f) => on[(int)f];

        /// <summary>This set has a polished floor for the planar mirror.</summary>
        public static bool Mirrors => MirrorDivide > 0;
        /// <summary>The mirror's size as a fraction of the panel; the plaza's is blurred, so it can be small.</summary>
        public static int MirrorDivide { get; private set; }
        public static Texture3D Lut { get; private set; }
        public static RenderTexture ShaftTex { get; private set; }
        public static Color ShaftColor { get; private set; }

        static Light sun;
        static Vector4 shaft;          // density per metre, anisotropy, reach in metres, on
        static CommandBuffer grab, march;
        static Material marchMat;
        static RenderTexture sky, noise;
        static readonly RenderTexture[] colour = new RenderTexture[6], normal = new RenderTexture[6];

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        static void Args()
        {
            var a = System.Environment.GetCommandLineArgs();
            int i = System.Array.IndexOf(a, "-gfxOff");
            if (i < 0 || i + 1 >= a.Length) return;
            foreach (var n in a[i + 1].Split(','))
            {
                int k = System.Array.IndexOf(Names, n);
                if (k >= 0) on[k] = false;
                else if (n == "all") System.Array.Clear(on, 0, on.Length);
                else Debug.LogError($"-gfxOff: no effect called {n}");
            }
        }

        public static void Toggle(Fx f) { on[(int)f] = !on[(int)f]; Refresh(); }

        /// <summary>Everything off, or back on if everything is off already.</summary>
        public static void ToggleAll()
        {
            bool any = System.Array.IndexOf(on, true) >= 0;
            for (int k = 0; k < on.Length; k++) on[k] = !any;
            Refresh();
        }

        static void Refresh()
        {
            Shader.SetGlobalFloat("_PbrOn", On(Fx.Textures) ? 1f : 0f);
            if (sun != null)
            {
                sun.RemoveCommandBuffers(LightEvent.AfterShadowMap);
                sun.RemoveCommandBuffers(LightEvent.BeforeScreenspaceMask);
                if (On(Fx.Shafts) && shaft.x > 0f && march != null)
                {
                    sun.AddCommandBuffer(LightEvent.AfterShadowMap, grab);
                    sun.AddCommandBuffer(LightEvent.BeforeScreenspaceMask, march);
                }
            }
        }

        // -- ambient ---------------------------------------------------------------------

        /// <summary>Three-colour ambient written as a probe, so nothing depends on the player
        /// deriving one from Trilight mode: the November build's shaded sides came out black.</summary>
        public static void Ambient(Color top, Color side, Color ground)
        {
            Color s = top.linear, e = side.linear, g = ground.linear;
            Color mean = (s + g) * 0.25f + e * 0.5f, up = (s - g) * 0.5f;
            var sh = new SphericalHarmonicsL2();
            for (int c = 0; c < 3; c++) { sh[c, 0] = mean[c]; sh[c, 1] = up[c]; }
            RenderSettings.ambientMode = AmbientMode.Custom;
            RenderSettings.ambientProbe = sh;
            Shader.SetGlobalVector("_AmbientMean", mean);
            Shader.SetGlobalVector("_AmbientUp", up);
        }

        // -- per set ---------------------------------------------------------------------

        public static void Apply(SceneKind kind, Light light)
        {
            sun = light;
            MirrorDivide = kind == SceneKind.Hub ? 3 : kind == SceneKind.Plaza ? 4 : 0;
            BakeSky();
            switch (kind)
            {
                case SceneKind.Hub:
                    SetShafts(0.014f, 0.45f, 70f, 0.28f);
                    Lut = Table(new Vector3(1.03f, 1f, 0.96f), new Vector3(0.94f, 0.99f, 1.07f), 1.05f, 0.30f, Lut); break;
                case SceneKind.Corridor:
                    SetShafts(0f, 0f, 0f, 0f);   // no opening for the sun to come through, so no march to pay for
                    Lut = Table(new Vector3(1.01f, 1.01f, 0.98f), new Vector3(0.93f, 1.02f, 1.06f), 1.0f, 0.12f, Lut); break;
                case SceneKind.Palace:
                    SetShafts(0f, 0f, 0f, 0f);   // over hundreds of metres the march is only haze, and cost a tenth of the frame rate
                    Lut = Table(new Vector3(1.05f, 1f, 0.91f), new Vector3(0.97f, 0.99f, 1.06f), 1.02f, 0.12f, Lut); break;
                case SceneKind.Street:
                    SetShafts(0.004f, 0.6f, 110f, 0.35f);
                    Lut = Table(new Vector3(1.05f, 0.98f, 0.93f), new Vector3(1.0f, 0.95f, 1.08f), 1.10f, 0.12f, Lut); break;
                default:
                    SetShafts(0.004f, 0.45f, 110f, 0.25f);
                    Lut = Table(new Vector3(1.03f, 1f, 0.97f), new Vector3(0.93f, 1f, 1.09f), 1.0f, 0.22f, Lut); break;
            }
            Refresh();
        }

        /// <summary>The sky rendered once into a small mipped cube: glazing and metal reflect it.</summary>
        static void BakeSky()
        {
            if (sky == null)
                sky = new RenderTexture(128, 128, 0, RenderTextureFormat.DefaultHDR)
                    { dimension = TextureDimension.Cube, useMipMap = true, autoGenerateMips = false, name = "Sky" };
            var go = new GameObject("Sky bake");
            var c = go.AddComponent<Camera>();
            c.enabled = false;
            c.cullingMask = 0;
            c.clearFlags = CameraClearFlags.Skybox;
            c.allowHDR = true;
            c.transform.position = new Vector3(0f, 10f, 0f);
            c.RenderToCubemap(sky);
            sky.GenerateMips();
            Object.DestroyImmediate(go);
            RenderSettings.defaultReflectionMode = DefaultReflectionMode.Custom;
            RenderSettings.customReflectionTexture = sky;
        }

        // -- surface maps ----------------------------------------------------------------

        public const int Stone = 0, Plaster = 1, Asphalt = 2, Timber = 3, Foliage = 4, Metal = 5;

        public static void Surface(Material m, int kind, float perMetre, float strength, float bump)
        {
            EnsureMaps();
            m.SetTexture("_DetailTex", colour[kind]);
            m.SetTexture("_DetailNrm", normal[kind]);
            m.SetVector("_Detail", new Vector4(perMetre, strength, bump, 0f));
        }

        static void EnsureMaps()
        {
            if (noise != null) return;
            var sh = Shader.Find("Hidden/Parity/PbrGen");
            if (sh == null) { Debug.LogError("Hidden/Parity/PbrGen not found"); return; }
            var m = new Material(sh);
            noise = Draw(m, 2, 1024);
            for (int k = 0; k < colour.Length; k++)
            {
                m.SetFloat("_Kind", k);
                colour[k] = Draw(m, 0, 512);
                normal[k] = Draw(m, 1, 512);
            }
            Shader.SetGlobalTexture("_ParityNoise", noise);
            Object.DestroyImmediate(m);
        }

        static RenderTexture Draw(Material m, int pass, int size)
        {
            var rt = new RenderTexture(size, size, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear)
            {
                useMipMap = true, autoGenerateMips = false, wrapMode = TextureWrapMode.Repeat,
                filterMode = FilterMode.Trilinear, anisoLevel = 2,
            };
            Graphics.Blit(null, rt, m, pass);
            rt.GenerateMips();
            return rt;
        }

        // -- sun shafts ------------------------------------------------------------------

        static void SetShafts(float density, float anisotropy, float reach, float strength)
        {
            shaft = new Vector4(density, anisotropy, reach, 1f);
            ShaftColor = sun.color.linear * (sun.intensity * strength);
            if (marchMat == null)
            {
                var sh = Shader.Find("Hidden/Parity/Shafts");
                if (sh == null) { Debug.LogError("Hidden/Parity/Shafts not found"); return; }
                marchMat = new Material(sh);
            }
        }

        /// <summary>A quarter of one panel each way; the panels render in turn and share it.</summary>
        static void EnsureShaftTarget(Camera cam)
        {
            int div = MirrorDivide == 4 ? 6 : 4;   // the plaza's shafts are broad, so coarser does not show
            int w = Mathf.Max(cam.pixelWidth / div, 16), h = Mathf.Max(cam.pixelHeight / div, 16);
            // a pixel of rounding between the panels must not reallocate it twice a frame
            if (ShaftTex != null && Mathf.Abs(ShaftTex.width - w) < 2 && Mathf.Abs(ShaftTex.height - h) < 2) return;
            if (ShaftTex != null) ShaftTex.Release();
            ShaftTex = new RenderTexture(w, h, 0, RenderTextureFormat.RHalf) { name = "Shafts", filterMode = FilterMode.Bilinear };
            grab = new CommandBuffer { name = "Sun shadow map" };
            grab.SetGlobalTexture("_SunShadow", BuiltinRenderTextureType.CurrentActive);
            march = new CommandBuffer { name = "Sun shafts" };
            march.Blit((Texture)null, ShaftTex, marchMat, 0);
            Refresh();
        }

        /// <summary>From a panel camera before it is culled: the march needs its view rays.</summary>
        public static void ShaftView(Camera cam)
        {
            if (!On(Fx.Shafts) || shaft.x <= 0f || marchMat == null || sun == null || sun.shadows == LightShadows.None
                || QualitySettings.shadows == ShadowQuality.Disable) { ShaftsLive = false; ShaftIdle(); return; }
            EnsureShaftTarget(cam);
            ShaftsLive = true;
            var t = cam.transform;
            float up = Mathf.Tan(cam.fieldOfView * 0.5f * Mathf.Deg2Rad);
            Shader.SetGlobalVector("_ShaftEye", t.position);
            Shader.SetGlobalVector("_ShaftF", t.forward);
            Shader.SetGlobalVector("_ShaftR", t.right * (up * cam.aspect));
            Shader.SetGlobalVector("_ShaftU", t.up * up);
            Shader.SetGlobalVector("_ShaftSun", -sun.transform.forward);
            Shader.SetGlobalVector("_Shaft", shaft);
        }
        public static bool ShaftsLive { get; private set; }
        /// <summary>Other cameras (calibration, rear-view mirrors) skip the march.</summary>
        public static void ShaftIdle() => Shader.SetGlobalVector("_Shaft", Vector4.zero);

        // -- colour tables ---------------------------------------------------------------

        /// <summary>A 32-cube table: tinted highlights and shadows, saturation, and an S-curve of
        /// strength <paramref name="curve"/>, on display values. Indexed by and storing square
        /// roots (PostFx.shader squares them back).</summary>
        static Texture3D Table(Vector3 high, Vector3 low, float saturation, float curve, Texture3D old)
        {
            const int n = 32;
            if (old != null) Object.Destroy(old);
            var px = new Color[n * n * n];
            for (int b = 0, i = 0; b < n; b++)
                for (int g = 0; g < n; g++)
                    for (int r = 0; r < n; r++, i++)
                        px[i] = Graded(new Vector3(r, g, b) / (n - 1f), high, low, saturation, curve);
            var t = new Texture3D(n, n, n, TextureFormat.RGBA32, false) { wrapMode = TextureWrapMode.Clamp, name = "Grade" };
            t.SetPixels(px);
            t.Apply(false, true);
            return t;
        }

        static Color Graded(Vector3 c, Vector3 high, Vector3 low, float saturation, float curve)
        {
            float l = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
            var tint = Vector3.Lerp(low, high, Mathf.SmoothStep(0f, 1f, l));
            var o = new Color(0f, 0f, 0f, 1f);
            for (int k = 0; k < 3; k++)
            {
                float v = Mathf.Clamp01((l + (c[k] - l) * saturation) * tint[k]);
                o[k] = Mathf.Lerp(v, v * v * (3f - 2f * v), curve);
            }
            return o;
        }
    }
}
