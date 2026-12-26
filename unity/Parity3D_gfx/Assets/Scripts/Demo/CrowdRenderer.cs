// Draws one crowd. The point of this file is that the fidelity tiers are *visible*, and that
// what each one costs is real:
//
//   geometry 0  articulated figure from smooth capsules, hair, some with a backpack  ~2.4k tris
//   geometry 1  the same figure from coarse capsules, no hair or bag                  ~0.6k tris
//   geometry 2  one body and a head, no limbs                                           ~100 tris
//   geometry 3  a camera-facing card with the figure cut out in the shader                 2 tris
//
// The animation axis freezes the limbs, and the behaviour axis is what stops the agent
// steering at all. Divergence shows as a glowing ring on the ground (natural look) or as the
// body colour against the cap (limit look: slate within it, amber past half, red over it), so
// the baseline's crowd turns red and stays red. A ledger repair flashes green and sends out a
// green ring in both looks, so PARITY's fixes can be watched as they happen.
//
// Director.CalibrateGeometry times Draw + render + GPU sync per geometry tier, so the
// allocator pays for mesh detail in measured milliseconds rather than getting it for free.
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace Parity
{
    public enum Look { Natural, Divergence, Tiers }

    public sealed class CrowdRenderer
    {
        // One record per drawn person, sorted by geometry tier; Shaders/Crowd.cginc builds the
        // figure from it, so a tier is one draw call whatever the crowd size.
        struct Person { public Vector4 Place, Pose, Shirt, Legs, Skin, Hair, Ring; }
        const int Stride = 7 * 16;

        // figure layout, metres, agent space (y up, facing +z)
        const float HipY = 0.90f, HipX = 0.095f, LegLen = 0.88f;
        const float ShoulderY = 1.45f, ShoulderX = 0.198f, ArmLen = 0.64f;
        static readonly Vector3 HeadC = new Vector3(0f, 1.635f, 0.01f);
        static readonly Vector3 BagC = new Vector3(0f, 1.22f, -0.17f), BagS = new Vector3(0.30f, 0.40f, 0.15f);
        const float CardW = 0.64f, CardH = 1.78f;

        readonly Mesh[] figure;      // by geometry tier
        readonly Mesh decal;
        readonly Material mLit, mImp, mDec;
        // Draw may run several times in a frame (panels, rear-view mirrors), and the GPU reads
        // each upload later, so each call takes the next buffer
        readonly GraphicsBuffer[] ring = new GraphicsBuffer[4];
        readonly MaterialPropertyBlock mpb = new MaterialPropertyBlock();
        int next;
        Person[] people = new Person[0];
        int[] seen = new int[0];
        public bool Shadows = true;
        public Look Look = Look.Natural;
        public float Cap = 4f;

        // appearance, cached per agent index so agent i is the same person in both crowds
        Vector4[] shirt, trousers, skin, hair;
        float[] height;
        bool[] bag;

        public CrowdRenderer(Shader lit, Shader impostor, Shader decal)
        {
            mLit = new Material(lit);
            mImp = new Material(impostor);
            mDec = new Material(decal);
            figure = new[] { Figure(true), Figure(false), Meshes.Merge("Figure 2", new[]
            {
                Rest(Meshes.Lathe("Body", 6, 0.02f, 0.10f, 0.45f, 0.13f, 0.88f, 0.17f, 1.05f, 0.165f, 1.36f, 0.215f, 1.46f, 0.15f, 1.53f, 0.05f),
                     Vector3.zero, new Vector3(1f, 1f, 0.68f), 5),
                Rest(Meshes.Capsule("HeadMin", 0.12f, 0.24f, 6, 2), HeadC, Vector3.one, 2),
            }), Meshes.Card(CardW, CardH) };
            this.decal = Meshes.Decal();
        }

        static Meshes.Piece Rest(Mesh m, Vector3 centre, Vector3 scale, int slot) =>
            new Meshes.Piece { Mesh = m, Centre = centre, Scale = scale, Part = new Vector4(0f, 0f, slot, 0f) };

        /// <summary>A limb hanging from its hip or shoulder; <paramref name="deg"/> is its swing at full stride.</summary>
        static Meshes.Piece Limb(Mesh m, float x, float pivot, float len, float deg, int slot) =>
            new Meshes.Piece { Mesh = m, Centre = new Vector3(x, pivot - 0.5f * len, 0f), Scale = Vector3.one,
                               Part = new Vector4(pivot, deg * Mathf.Deg2Rad, slot, 0f) };

        /// <summary>Slots are Shaders/Crowd.cginc's: it dresses each part from its rest pose.</summary>
        static Mesh Figure(bool hi)
        {
            int n = hi ? 14 : 7, m = hi ? 9 : 5;
            // turned profiles, bottom to top, as (height, radius) pairs; limbs about their middles
            var torso = Meshes.Lathe("Torso", n, 0.86f, 0.10f, 0.90f, 0.155f, 1.05f, 0.145f, 1.22f, 0.165f, 1.38f, 0.186f, 1.44f, 0.172f, 1.48f, 0.11f, 1.505f, 0.06f, 1.52f, 0f);
            var leg = Meshes.Lathe("Leg", m, -0.42f, 0.044f, -0.16f, 0.062f, -0.02f, 0.060f, 0.24f, 0.084f, 0.40f, 0.088f, 0.46f, 0f);
            var arm = Meshes.Lathe("Arm", m, -0.33f, 0f, -0.29f, 0.034f, -0.22f, 0.030f, -0.02f, 0.041f, 0.20f, 0.049f, 0.27f, 0.043f, 0.31f, 0.024f, 0.32f, 0f);
            var head = hi ? Meshes.Lathe("Head", 14, -0.13f, 0f, -0.118f, 0.036f, -0.08f, 0.068f, -0.02f, 0.088f, 0.04f, 0.094f, 0.09f, 0.072f, 0.115f, 0.036f, 0.122f, 0f)
                          : Meshes.Lathe("Head", 7, -0.13f, 0f, -0.08f, 0.068f, 0.02f, 0.094f, 0.09f, 0.072f, 0.122f, 0f);
            var ball = hi ? Meshes.Capsule("Ball", 0.5f, 1f, 8, 3) : Meshes.Capsule("Ball", 0.5f, 1f, 5, 1);
            var headS = new Vector3(1f, 1f, 1.12f);
            var p = new List<Meshes.Piece>
            {
                Rest(torso, Vector3.zero, new Vector3(1f, 1f, 0.66f), 0), Rest(head, HeadC, headS, 2),
                Rest(Meshes.Lathe("Neck", hi ? 8 : 5, 1.46f, 0.058f, 1.56f, 0.050f), Vector3.zero, Vector3.one, 2),
                // the hair mass, up and back so the face stays clear of it
                Rest(head, HeadC + new Vector3(0f, 0.022f, -0.024f), new Vector3(1.10f, 0.95f, 1.12f), 3),
            };
            foreach (float s in new[] { -1f, 1f })
            {
                p.Add(Limb(leg, s * HipX, HipY, LegLen, -30f * s, 1));
                p.Add(Limb(arm, s * ShoulderX, ShoulderY, ArmLen, 22f * s, 7));
                var shoe = Limb(ball, s * HipX, HipY, 0f, -30f * s, 8);
                shoe.Centre = new Vector3(s * HipX, 0.045f, 0.045f); shoe.Scale = new Vector3(0.095f, 0.085f, 0.25f);
                p.Add(shoe);
            }
            if (hi)
            {
                p.Add(Rest(ball, new Vector3(0f, 1.625f, 0.112f), new Vector3(0.024f, 0.045f, 0.034f), 2));   // nose
                p.Add(Rest(ball, new Vector3(-0.094f, 1.635f, 0f), new Vector3(0.022f, 0.056f, 0.036f), 2));
                p.Add(Rest(ball, new Vector3(0.094f, 1.635f, 0f), new Vector3(0.022f, 0.056f, 0.036f), 2));
                p.Add(Rest(Meshes.Box(), BagC, BagS, 4));
                p.Add(Rest(ball, BagC + new Vector3(0f, -0.06f, -0.075f), new Vector3(0.22f, 0.20f, 0.09f), 4));
            }
            p.Add(Rest(ball, new Vector3(0f, 1.55f, -0.075f), new Vector3(0.19f, 0.30f, 0.10f), 6));   // long hair
            return Meshes.Merge(hi ? "Figure 0" : "Figure 1", p.ToArray());
        }

        // -- appearance ----------------------------------------------------------------

        static readonly Color[] Shirts =
        {
            new Color(0.13f, 0.18f, 0.33f), new Color(0.46f, 0.12f, 0.14f), new Color(0.36f, 0.38f, 0.20f),
            new Color(0.80f, 0.60f, 0.20f), new Color(0.86f, 0.86f, 0.83f), new Color(0.55f, 0.68f, 0.82f),
            new Color(0.45f, 0.45f, 0.47f), new Color(0.10f, 0.10f, 0.11f), new Color(0.12f, 0.42f, 0.45f),
            new Color(0.74f, 0.16f, 0.14f), new Color(0.20f, 0.45f, 0.28f), new Color(0.84f, 0.52f, 0.56f),
            new Color(0.87f, 0.43f, 0.15f), new Color(0.73f, 0.63f, 0.49f), new Color(0.36f, 0.25f, 0.50f),
            new Color(0.30f, 0.55f, 0.80f),
        };
        static readonly Color[] Trousers =
        {
            new Color(0.20f, 0.27f, 0.40f), new Color(0.12f, 0.15f, 0.24f), new Color(0.08f, 0.08f, 0.09f),
            new Color(0.60f, 0.53f, 0.38f), new Color(0.35f, 0.35f, 0.37f), new Color(0.35f, 0.25f, 0.18f),
            new Color(0.10f, 0.12f, 0.22f), new Color(0.30f, 0.32f, 0.20f),
        };
        static readonly Color[] Skins =
        {
            new Color(0.34f, 0.21f, 0.14f), new Color(0.52f, 0.34f, 0.23f),
            new Color(0.70f, 0.50f, 0.37f), new Color(0.88f, 0.70f, 0.56f),
        };
        static readonly Color[] Hairs =
        {
            new Color(0.05f, 0.04f, 0.035f), new Color(0.05f, 0.04f, 0.035f), new Color(0.16f, 0.10f, 0.06f),
            new Color(0.30f, 0.20f, 0.12f), new Color(0.55f, 0.55f, 0.55f), new Color(0.70f, 0.58f, 0.36f),
        };

        static uint Mix(uint x)
        {
            x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
            return x;
        }

        void EnsureAppearance(int n)
        {
            if (shirt != null && shirt.Length >= n) return;
            shirt = new Vector4[n]; trousers = new Vector4[n]; skin = new Vector4[n]; hair = new Vector4[n];
            height = new float[n]; bag = new bool[n];
            for (int i = 0; i < n; i++)
            {
                uint h = Mix((uint)i * 2654435761u + 17u);
                float jitter = 0.9f + 0.2f * ((Mix(h) & 0xffff) / 65535f);
                shirt[i] = (Vector4)(Shirts[h % (uint)Shirts.Length] * jitter).linear;
                trousers[i] = (Vector4)Trousers[(h >> 5) % (uint)Trousers.Length].linear;
                float t = ((h >> 9) & 0xff) / 255f * (Skins.Length - 1);
                int k = Mathf.Min((int)t, Skins.Length - 2);
                skin[i] = (Vector4)Color.Lerp(Skins[k], Skins[k + 1], t - k).linear;
                hair[i] = (Vector4)Hairs[(h >> 17) % (uint)Hairs.Length].linear;
                height[i] = 0.92f + 0.16f * (((h >> 21) & 0xff) / 255f);
                bag[i] = ((h >> 29) & 3u) == 0u;
            }
        }

        static readonly Color[] TierTint =
        {
            new Color(0.42f, 0.74f, 1.00f),   // tier 0
            new Color(0.38f, 0.85f, 0.62f),   // tier 1
            new Color(0.95f, 0.82f, 0.35f),   // tier 2
            new Color(0.70f, 0.70f, 0.78f),   // tier 3 surrogate
        };
        static readonly Color Hot = new Color(1f, 0.16f, 0.08f);
        public static readonly Color Calm = new Color(0.64f, 0.72f, 0.84f);
        public static readonly Color Near = new Color(1f, 0.68f, 0.12f);
        public static readonly Color Over = Hot;
        public static readonly Color Fixed = new Color(0.15f, 1f, 0.45f);
        public const int FlashFrames = 90;

        /// <summary>Against the cap: slate up to half of it, amber towards it, red past it; a
        /// fresh repair (fresh 1 -> 0 over 1.5 s) shows green fading back.</summary>
        public static Color LimitColour(float ratio, float fresh)
        {
            Color c = ratio > 1f ? Over : ratio > 0.5f ? Color.Lerp(Calm, Near, (ratio - 0.5f) * 2f) : Calm;
            return fresh > 0f ? Color.Lerp(c, Fixed, fresh) : c;
        }

        /// <summary>1 on the frame the ledger repaired agent i, falling to 0 over FlashFrames.</summary>
        public static float Fresh(CrowdWorld w, int i)
        {
            if (w.RepairedAt == null) return 0f;
            int age = w.Frame - w.RepairedAt[i];
            return age >= 0 && age < FlashFrames ? 1f - age / (float)FlashFrames : 0f;
        }

        /// <summary>0..1 on a log scale against the cap: the whole story is how far up this goes
        /// and whether it ever comes back down.</summary>
        float Heat(CrowdWorld w, int i)
        {
            float d = Mathf.Max(w.Dmeas[i], 1e-3f);
            float t = Mathf.Clamp01(Mathf.Log10(d / (Cap * 0.05f)) / Mathf.Log10(40f));
            return t * t;
        }

        // -- drawing -------------------------------------------------------------------

        /// <summary>Draws the crowd as viewer `viewer` of the world sees it: its own mesh and gait
        /// tiers (several viewers share one behaviour but not one LOD).</summary>
        /// <summary>Agents submitted by the last Draw: those whose bounding sphere touches the
        /// camera frustum. The rest are culled, whatever their tier, as any engine would.</summary>
        public int Drawn;
        readonly Plane[] frustum = new Plane[6];

        public void Draw(CrowdWorld w, Camera cam, int viewer = 0)
        {
            EnsureAppearance(w.N);
            var geoT = w.GeoV[viewer];
            var animT = w.AnimV[viewer];
            Vector3 eye = cam.transform.position;
            GeometryUtility.CalculateFrustumPlanes(cam, frustum);
            if (seen.Length < w.N) { seen = new int[w.N]; people = new Person[w.N]; }
            Drawn = 0;
            System.Array.Clear(count, 0, count.Length);
            for (int i = 0; i < w.N; i++)
            {
                Vector3 mid = new Vector3(w.Pos[i].x, 0.9f, w.Pos[i].y);
                bool outside = false;
                for (int f = 0; f < 6 && !outside; f++) outside = frustum[f].GetDistanceToPoint(mid) < -1.2f;
                if (outside) continue;
                seen[Drawn++] = i;
                count[geoT[i]]++;
            }
            if (Drawn == 0) return;
            for (int g = 0, at = 0; g < count.Length; g++) { first[g] = slot[g] = at; at += count[g]; }

            for (int q = 0; q < Drawn; q++)
            {
                int i = seen[q], g = geoT[i];
                ref var o = ref people[slot[g]++];
                float heat = Heat(w, i);
                float ratio = w.Dmeas[i] / (Cap + 1e-4f), fresh = Fresh(w, i);   // the scoreboard's "over"
                Vector4 cShirt = shirt[i], cLegs = trousers[i];
                float glow = 0f;
                if (Look == Look.Natural) glow = 0.12f * heat;
                else if (Look == Look.Divergence)
                {
                    cShirt = cLegs = (Vector4)LimitColour(ratio, fresh).linear;
                    glow = Mathf.Max(ratio > 1f ? 0.2f : 0f, 0.5f * fresh);
                }
                else cShirt = cLegs = (Vector4)TierTint[w.Beh[i]].linear;

                // the decoded gait, not a raw sine: a lower animation tier blends fewer joints, so
                // the swing coarsens before it freezes at tier 3
                bool animated = g < 3 && animT[i] < 3;
                float walk = Mathf.Clamp01(w.Walk[i]);
                float bob = animated ? Mathf.Abs(Mathf.Cos(w.Phase[i])) * 0.035f * walk : 0f;
                Vector2 at = w.Pos[i];
                float yaw = g == 3 ? Mathf.Atan2(eye.x - at.x, eye.z - at.y) : w.Heading[i];   // a card faces the camera
                o.Place = new Vector4(at.x, bob, at.y, height[i]);
                o.Pose = new Vector4(Mathf.Cos(yaw), Mathf.Sin(yaw), animated ? w.JointBlend[i] * walk : 0f, glow);

                // ground decal: contact shadow always; in the natural look a divergence ring that
                // turns solid red past the cap; in both, a green ring that spreads from a repair
                Color ringC; float ringH, ringK = 1.3f;
                if (fresh > 0f) { ringC = Fixed; ringH = fresh; ringK = 1.3f + 1.7f * (1f - fresh); }
                else if (Look != Look.Natural) { ringC = Hot; ringH = 0f; }
                else if (ratio > 1f) { ringC = Hot; ringH = 1f; }
                else { ringC = Color.Lerp(new Color(1f, 0.62f, 0.12f), Hot, heat); ringH = Mathf.Min(heat * 1.3f, 0.55f); }
                o.Ring = (Vector4)ringC.linear; o.Ring.w = ringH;
                o.Shirt = cShirt; o.Shirt.w = bag[i] ? 1f : 0f;
                o.Legs = cLegs; o.Legs.w = ringK;
                o.Skin = skin[i];
                o.Hair = hair[i];
            }

            next = (next + 1) % ring.Length;
            var buf = ring[next];
            if (buf == null || buf.count < Drawn)
            {
                buf?.Release();
                buf = ring[next] = new GraphicsBuffer(GraphicsBuffer.Target.Structured, w.N, Stride);
            }
            buf.SetData(people, 0, 0, Drawn);
            mpb.SetBuffer("_People", buf);

            for (int g = 0; g < figure.Length; g++) Submit(figure[g], g == 3 ? mImp : mLit, cam, first[g], count[g], Shadows);
            Submit(decal, mDec, cam, 0, Drawn, false);
            // in the floor's mirror nobody needs more than the coarse figure, or a shadow
            if (cam.TryGetComponent(out CameraGfx fx) && fx.Mirror is Camera mirror)
            {
                Submit(figure[1], mLit, mirror, 0, first[2], false);
                Submit(figure[2], mLit, mirror, first[2], Drawn - first[2], false);
            }
        }
        readonly int[] count = new int[4], first = new int[4], slot = new int[4];

        void Submit(Mesh mesh, Material mat, Camera cam, int from, int n, bool casts)
        {
            if (n == 0) return;
            mpb.SetInteger("_First", from);
            var rp = new RenderParams(mat)
            {
                camera = cam,
                matProps = mpb,
                receiveShadows = true,
                shadowCastingMode = casts ? ShadowCastingMode.On : ShadowCastingMode.Off,
                worldBounds = new Bounds(Vector3.zero, Vector3.one * 5000f),
            };
            Graphics.RenderMeshPrimitives(rp, mesh, 0, n);
        }

        // -- measuring what geometry costs -------------------------------------------------

        /// <summary>Wall time per agent to pack, submit, render and wait for the GPU, with every
        /// agent pinned at one geometry tier. Everything that is not geometry -- the set, the
        /// decals, the post pass -- is identical across tiers and cancels in the difference the
        /// caller takes against tier 3. Measured, never authored: invariant 1.</summary>
        public double[] MeasureGeometry(CrowdWorld w, Camera cam, int rounds = 16)
        {
            var best = new double[ParityTable.NTiers];
            var bestCpu = new double[ParityTable.NTiers];
            for (int g = 0; g < best.Length; g++) best[g] = double.MaxValue;
            var probe = new Texture2D(1, 1, TextureFormat.RGBA32, false);
            var keepGeo = (sbyte[])w.Geo.Clone();
            var keepAnim = (sbyte[])w.AnimV[0].Clone();
            for (int i = 0; i < w.N; i++) w.AnimV[0][i] = 0;
            // Round-robin over the tiers rather than one tier at a time: the GPU clocks up
            // while this runs, and measuring tier by tier hands whichever tier went first the
            // slow clock. Interleaved, any drift lands on every tier alike, and the minimum per
            // tier rejects the scheduler. The first rounds compile shader variants and warm up.
            const int warm = 3;
            for (int r = 0; r < warm + rounds; r++)
                for (int g = 0; g < best.Length; g++)
                {
                    for (int i = 0; i < w.N; i++) w.Geo[i] = (sbyte)g;
                    float t0 = Time.realtimeSinceStartup;
                    RenderOnce(w, cam, probe);
                    double dt = (Time.realtimeSinceStartup - t0) * 1000.0;
                    if (r >= warm && dt < best[g]) { best[g] = dt; bestCpu[g] = submitMs; }
                }
            // per agent drawn: a culled agent costs nothing at any tier
            for (int g = 0; g < best.Length; g++) { best[g] /= Mathf.Max(Drawn, 1); bestCpu[g] /= Mathf.Max(Drawn, 1); }
            GeometryCpu = bestCpu;
            System.Array.Copy(keepGeo, w.Geo, w.N);
            System.Array.Copy(keepAnim, w.AnimV[0], w.N);
            Object.DestroyImmediate(probe);
            return best;
        }

        /// <summary>The pixel judge: what each geometry tier costs in image quality, measured
        /// rather than authored. A row of figures stands `dist` metres in front of `cam`, at
        /// varied headings and mid-stride; each tier is rendered and compared pixel by pixel with
        /// the full-detail render, and the difference is normalised by the difference that
        /// removing the figures altogether makes. So quality 1 is indistinguishable from tier 0
        /// and 0 is as wrong as drawing nobody. The set, the sky and the contact shadows are the
        /// same in every render and cancel.</summary>
        public double[] MeasureGeometryQuality(CrowdWorld w, Camera cam) =>
            MeasureGeometryQuality(w, cam, null, 0.0, out _, out _);

        /// <summary>As above, judged against another reference (a full-setting tier-0 image and its
        /// crowd mass) when one is given; returns this setting's own tier-0 image and mass.</summary>
        public double[] MeasureGeometryQuality(CrowdWorld w, Camera cam, Color32[] reference, double referenceAbsent,
                                               out Color32[] ownReference, out double ownAbsent)
        {
            var rt = cam.targetTexture;
            var tex = new Texture2D(rt.width, rt.height, TextureFormat.RGBA32, false);
            var keepLook = Look;
            Look = Look.Natural;
            for (int i = 0; i < w.N; i++)
            {
                w.AnimV[0][i] = 0; w.Walk[i] = 1f; w.Dmeas[i] = 0f;
                w.JointBlend[i] = Mathf.Sin(1.7f * i);
                w.Phase[i] = 0.9f * i;
            }
            Color32[] Grab(bool draw)
            {
                if (draw) Draw(w, cam);
                cam.Render();
                var prev = RenderTexture.active;
                RenderTexture.active = rt;
                tex.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0, false);
                tex.Apply(false);
                RenderTexture.active = prev;
                return tex.GetPixels32();
            }
            Grab(true);                                   // warm: shaders, shadow maps
            var empty = Grab(false);
            var img = new Color32[ParityTable.NTiers][];
            for (int g = 0; g < img.Length; g++)
            {
                for (int i = 0; i < w.N; i++) w.Geo[i] = (sbyte)g;
                img[g] = Grab(true);
            }
            ownReference = img[0];
            ownAbsent = Diff(empty, img[0]);
            var against = reference ?? img[0];
            double absent = reference != null ? referenceAbsent : ownAbsent;
            var q = new double[img.Length];
            for (int g = 0; g < img.Length; g++)
                q[g] = absent > 0.0 ? System.Math.Max(0.0, 1.0 - Diff(img[g], against) / absent) : 1.0;
            Look = keepLook;
            Object.DestroyImmediate(tex);
            return q;
        }

        /// <summary>The pixel judge over every (animation, geometry) pair, against animation 0 and
        /// geometry 0, averaged over a few gait phases: [a, g], NaN where the table forbids the
        /// pair. A diagnostic for the animation column, which stays in the latent's unit
        /// (invariant 2).</summary>
        public double[,] MeasureViewQuality(CrowdWorld w, Camera cam, int phases = 3)
        {
            var rt = cam.targetTexture;
            var tex = new Texture2D(rt.width, rt.height, TextureFormat.RGBA32, false);
            var keepLook = Look;
            Look = Look.Natural;
            for (int i = 0; i < w.N; i++) { w.Walk[i] = 1f; w.Dmeas[i] = 0f; }
            Color32[] Grab(bool draw)
            {
                if (draw) Draw(w, cam);
                cam.Render();
                var prev = RenderTexture.active;
                RenderTexture.active = rt;
                tex.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0, false);
                tex.Apply(false);
                RenderTexture.active = prev;
                return tex.GetPixels32();
            }
            void Set(int a, int g)
            {
                for (int i = 0; i < w.N; i++) { w.AnimV[0][i] = (sbyte)a; w.Geo[i] = (sbyte)g; }
                w.Pose(a);
            }
            var q = new double[ParityTable.NTiers, ParityTable.NTiers];
            Grab(true);
            var empty = Grab(false);
            for (int p = 0; p < phases; p++)
            {
                for (int i = 0; i < w.N; i++) w.Phase[i] = 0.9f * i + 2.1f * p;
                Set(0, 0);
                var reference = Grab(true);
                double absent = Diff(empty, reference);
                for (int a = 0; a < ParityTable.NTiers; a++)
                    for (int g = 0; g < ParityTable.NTiers; g++)
                    {
                        Set(a, g);
                        q[a, g] += (absent > 0.0 ? System.Math.Max(0.0, 1.0 - Diff(Grab(true), reference) / absent) : 1.0) / phases;
                    }
            }
            Look = keepLook;
            Object.DestroyImmediate(tex);
            return q;
        }

        static double Diff(Color32[] a, Color32[] b)
        {
            long s = 0;
            for (int i = 0; i < a.Length; i++)
                s += System.Math.Abs(a[i].r - b[i].r) + System.Math.Abs(a[i].g - b[i].g) + System.Math.Abs(a[i].b - b[i].b);
            return s;
        }

        /// <summary>Lays a calibration world out as the judge's row of figures.</summary>
        public static void JudgeLayout(CrowdWorld w, Vector2 at, Vector2 dir)
        {
            var side = new Vector2(dir.y, -dir.x);
            for (int i = 0; i < w.N; i++)
            {
                int row = i / 6, col = i % 6;
                w.Pos[i] = at + dir * (2.2f * row) + side * (1.3f * (col - 2.5f) + 0.6f * row);
                w.Heading[i] = i * 0.9f;
            }
        }

        /// <summary>From the last MeasureGeometry: the CPU part of each tier's cost (building and
        /// submitting its draws, ms per drawn agent); the rest of the measured time is the GPU's.</summary>
        public double[] GeometryCpu = new double[ParityTable.NTiers];
        double submitMs;

        void RenderOnce(CrowdWorld w, Camera cam, Texture2D probe)
        {
            float t0 = Time.realtimeSinceStartup;
            Draw(w, cam);
            cam.Render();
            submitMs = (Time.realtimeSinceStartup - t0) * 1000.0;
            var prev = RenderTexture.active;
            RenderTexture.active = cam.targetTexture;
            probe.ReadPixels(new Rect(0, 0, 1, 1), 0, 0, false);   // blocks until the GPU is done
            RenderTexture.active = prev;
        }
    }

    static class Meshes
    {
        public struct Piece { public Mesh Mesh; public Vector3 Centre, Scale; public Vector4 Part; }

        /// <summary>The pieces in their rest places as one mesh; uv0 carries each one's Part.</summary>
        public static Mesh Merge(string name, Piece[] pieces)
        {
            var v = new List<Vector3>();
            var n = new List<Vector3>();
            var u = new List<Vector4>();
            var t = new List<int>();
            foreach (var p in pieces)
            {
                int o = v.Count;
                foreach (var x in p.Mesh.vertices) { v.Add(p.Centre + Vector3.Scale(p.Scale, x)); u.Add(p.Part); }
                foreach (var x in p.Mesh.normals)
                    n.Add(new Vector3(x.x / p.Scale.x, x.y / p.Scale.y, x.z / p.Scale.z).normalized);
                foreach (int k in p.Mesh.triangles) t.Add(o + k);
            }
            var m = new Mesh { name = name };
            m.SetVertices(v); m.SetNormals(n); m.SetUVs(0, u); m.SetTriangles(t, 0);
            m.RecalculateBounds();
            return m;
        }

        /// <summary>Capsule along y, centred, radius r, total height h (h = 2r is a sphere).</summary>
        public static Mesh Capsule(string name, float r, float h, int seg, int ring)
        {
            var v = new List<Vector3>();
            var n = new List<Vector3>();
            var t = new List<int>();
            float c = Mathf.Max(h * 0.5f - r, 0f);
            int rows = 0;
            for (int half = 0; half < 2; half++)
                for (int j = 0; j <= ring; j++)
                {
                    float phi = half == 0 ? -Mathf.PI * 0.5f * (1f - j / (float)ring) : Mathf.PI * 0.5f * j / ring;
                    float y = (half == 0 ? -c : c) + r * Mathf.Sin(phi);
                    float rr = r * Mathf.Cos(phi);
                    for (int k = 0; k <= seg; k++)
                    {
                        float th = 2f * Mathf.PI * k / seg;
                        float cx = Mathf.Cos(th), cz = Mathf.Sin(th);
                        v.Add(new Vector3(cx * rr, y, cz * rr));
                        n.Add(new Vector3(cx * Mathf.Cos(phi), Mathf.Sin(phi), cz * Mathf.Cos(phi)));
                    }
                    rows++;
                }
            int cols = seg + 1;
            for (int j = 0; j < rows - 1; j++)
                for (int k = 0; k < seg; k++)
                {
                    int a = j * cols + k, b = a + 1, d = a + cols, e = d + 1;
                    t.Add(a); t.Add(d); t.Add(b);
                    t.Add(b); t.Add(d); t.Add(e);
                }
            var m = new Mesh { name = name };
            m.SetVertices(v); m.SetNormals(n); m.SetTriangles(t, 0);
            m.RecalculateBounds();
            return m;
        }

        /// <summary>A profile of (height, radius) pairs, bottom to top, turned about y.</summary>
        public static Mesh Lathe(string name, int seg, params float[] profile)
        {
            var v = new List<Vector3>();
            var n = new List<Vector3>();
            var t = new List<int>();
            int rows = profile.Length / 2, cols = seg + 1;
            for (int j = 0; j < rows; j++)
            {
                int a = Mathf.Max(j - 1, 0), b = Mathf.Min(j + 1, rows - 1);
                var slope = new Vector2(profile[2 * b] - profile[2 * a], profile[2 * a + 1] - profile[2 * b + 1]).normalized;
                for (int k = 0; k <= seg; k++)
                {
                    float th = 2f * Mathf.PI * k / seg, c = Mathf.Cos(th), s = Mathf.Sin(th);
                    v.Add(new Vector3(c * profile[2 * j + 1], profile[2 * j], s * profile[2 * j + 1]));
                    n.Add(new Vector3(c * slope.x, slope.y, s * slope.x));
                }
            }
            for (int j = 0; j < rows - 1; j++)
                for (int k = 0; k < seg; k++)
                {
                    int a = j * cols + k, d = a + cols;
                    t.Add(a); t.Add(d); t.Add(a + 1);
                    t.Add(a + 1); t.Add(d); t.Add(d + 1);
                }
            var m = new Mesh { name = name };
            m.SetVertices(v); m.SetNormals(n); m.SetTriangles(t, 0);
            m.RecalculateBounds();
            return m;
        }

        public static Mesh Box()
        {
            var m = new Mesh { name = "ParityBox" };
            Vector3[] v =
            {
                new Vector3(-.5f,-.5f,-.5f), new Vector3(.5f,-.5f,-.5f), new Vector3(.5f,.5f,-.5f), new Vector3(-.5f,.5f,-.5f),
                new Vector3(-.5f,-.5f, .5f), new Vector3(.5f,-.5f, .5f), new Vector3(.5f,.5f, .5f), new Vector3(-.5f,.5f, .5f),
            };
            int[][] faces =
            {
                new[]{0,3,2,1}, new[]{4,5,6,7}, new[]{0,1,5,4},
                new[]{2,3,7,6}, new[]{1,2,6,5}, new[]{0,4,7,3},
            };
            Vector3[] fn = { Vector3.back, Vector3.forward, Vector3.down, Vector3.up, Vector3.right, Vector3.left };
            var verts = new List<Vector3>(24);
            var norms = new List<Vector3>(24);
            var tris = new List<int>(36);
            for (int f = 0; f < 6; f++)
            {
                int b = verts.Count;
                for (int k = 0; k < 4; k++) { verts.Add(v[faces[f][k]]); norms.Add(fn[f]); }
                tris.Add(b); tris.Add(b + 1); tris.Add(b + 2);
                tris.Add(b); tris.Add(b + 2); tris.Add(b + 3);
            }
            m.SetVertices(verts); m.SetNormals(norms); m.SetTriangles(tris, 0);
            m.RecalculateBounds();
            return m;
        }

        /// <summary>Upright card, object xy in metres (the impostor shader reads them as uv).</summary>
        public static Mesh Card(float w, float h)
        {
            var m = new Mesh { name = "ImpostorCard" };
            m.SetVertices(new List<Vector3>
            {
                new Vector3(-w * 0.5f, 0f, 0f), new Vector3(w * 0.5f, 0f, 0f),
                new Vector3(w * 0.5f, h, 0f), new Vector3(-w * 0.5f, h, 0f),
            });
            m.SetNormals(new List<Vector3> { Vector3.forward, Vector3.forward, Vector3.forward, Vector3.forward });
            m.SetTriangles(new[] { 0, 2, 1, 0, 3, 2 }, 0);
            m.RecalculateBounds();
            return m;
        }

        /// <summary>Unit ground quad in xz with 0..1 uv.</summary>
        public static Mesh Decal()
        {
            var m = new Mesh { name = "Decal" };
            m.SetVertices(new List<Vector3>
            {
                new Vector3(-0.5f, 0f, -0.5f), new Vector3(0.5f, 0f, -0.5f),
                new Vector3(0.5f, 0f, 0.5f), new Vector3(-0.5f, 0f, 0.5f),
            });
            m.SetUVs(0, new List<Vector2> { new Vector2(0, 0), new Vector2(1, 0), new Vector2(1, 1), new Vector2(0, 1) });
            m.SetNormals(new List<Vector3> { Vector3.up, Vector3.up, Vector3.up, Vector3.up });
            m.SetTriangles(new[] { 0, 2, 1, 0, 3, 2 }, 0);
            m.RecalculateBounds();
            return m;
        }
    }
}
