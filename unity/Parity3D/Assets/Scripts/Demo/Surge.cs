// Outrun the Surge: a lane runner on StreetScene. One runner, two worlds: the same crowd chases
// it down the same street, simulated by MassLOD on the left and PARITY on the right, and both
// worlds take the same key presses. Every wall's gates let a crowd through only so fast; a
// crowd whose cheap people skip that queue catches the runner sooner. The runner is not part
// of either simulation: nobody steers round it, so the two crowds stay exactly the demo's.
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem;

namespace Parity
{
    public sealed class SurgeGame
    {
        public bool On, Running, Over, Bot;
        /// <summary>-surgeMiss n: the bot ignores every n-th wall and crashes into it.</summary>
        public int BotMiss;
        public bool WantRestart, WantExit;
        public const float StartX = 110f, BaseSpeed = 1.7f, SprintSpeed = 2.7f, StumbleSecs = 1.3f;
        /// <summary>The surge line is the Front-th person furthest down the street: the body of
        /// the crowd, not its quickest walker.</summary>
        public const int Front = 40;
        public const int SimSpeed = 3;

        public float X = StartX, LaneY = 6f, Stamina = 1f, StumbleT, FrontBase, FrontPar, Time;
        public int Lane = 1, Garlands, Crashes;
        public bool Sprinting, CaughtBase, CaughtPar, Escaped;
        public float CaughtAtBase = -1f, CaughtAtPar = -1f;
        public float Run => X - StartX;
        /// <summary>Caught: the crowd closes in, CatchAt people within PressBack metres behind the
        /// runner (smoothed over about a second). -surgeCatch n sets it.</summary>
        public const float PressBack = 5f;
        public float CatchAt = 15f;
        public float PressBase, PressPar, BodyBase, BodyPar, PeakBase, PeakPar;
        /// <summary>The main body: the 600th person down the street, a fifth of the crowd.</summary>
        public const int BodyK = 600;
        int judged;
        public float Gap(bool parity) => X - (parity ? FrontPar : FrontBase);

        /// <summary>Rear-view mirrors, one per world: the crowd nobody is watching.</summary>
        public Camera MirL, MirR;
        GameObject runner, lineL, lineR;
        Transform[] limbs;
        readonly List<GameObject> garlands = new List<GameObject>();
        readonly List<Vector2> garlandAt = new List<Vector2>();
        readonly float[] top = new float[Front];
        float phase, logT;

        public const int LayerBase = 8, LayerPar = 9;

        /// <summary>Runner, surge lines and garlands, on the street set (they go with it).</summary>
        public void Attach(Camera camL, Camera camR)
        {
            camL.cullingMask = ~(1 << LayerPar);
            camR.cullingMask = ~(1 << LayerBase);
            if (MirL == null)
            {
                MirL = Director.MakeCamera("Mirror MassLOD", new Rect(0.135f, 0.70f, 0.23f, 0.27f));
                MirR = Director.MakeCamera("Mirror PARITY", new Rect(0.635f, 0.70f, 0.23f, 0.27f));
                foreach (var m in new[] { MirL, MirR }) { m.depth = 1; m.fieldOfView = 62f; }
                MirL.cullingMask = ~(1 << LayerPar);
                MirR.cullingMask = ~(1 << LayerBase);
            }
            if (runner != null) return;
            runner = Stage.Runner(out limbs);
            lineL = Stage.SurgeLine(LayerBase);
            lineR = Stage.SurgeLine(LayerPar);
            garlands.Clear(); garlandAt.Clear();
            var r = new Rng(31u);
            for (float x = StartX + 12f; x < StreetScene.Finish - 4f; x += r.Range(5f, 9f))
            {
                int k = StreetScene.WallNear(x);
                if (Mathf.Abs(x - StreetScene.WallX(k)) < 3f) continue;
                var at = new Vector2(x, StreetScene.LaneY[(int)(r.NextFloat() * 2.999f)]);
                garlandAt.Add(at);
                garlands.Add(Stage.Garland(at));
            }
            Reset();
        }

        public void Detach()
        {
            if (MirL != null) Object.Destroy(MirL.gameObject);
            if (MirR != null) Object.Destroy(MirR.gameObject);
            MirL = MirR = null;
            runner = null; lineL = lineR = null;
            garlands.Clear(); garlandAt.Clear();
        }

        public void Reset()
        {
            X = StartX; Lane = 1; LaneY = StreetScene.LaneY[1]; Stamina = 1f; StumbleT = 0f; Time = 0f;
            Garlands = 0; Crashes = 0; Sprinting = false;
            Running = false; Over = false; Escaped = false;
            CaughtBase = CaughtPar = false; CaughtAtBase = CaughtAtPar = -1f;
            FrontBase = FrontPar = 0f; logT = 0f;
            PressBase = PressPar = PeakBase = PeakPar = 0f; BodyBase = BodyPar = 0f; judged = 0;
            foreach (var g in garlands) if (g != null) g.SetActive(true);
        }

        public void Keys(Keyboard kb)
        {
            bool go = kb.spaceKey.wasPressedThisFrame || kb.upArrowKey.wasPressedThisFrame || kb.wKey.wasPressedThisFrame;
            if (!Running && !Over && go) Running = true;
            if (kb.leftArrowKey.wasPressedThisFrame || kb.aKey.wasPressedThisFrame) Lane = Mathf.Max(0, Lane - 1);
            if (kb.rightArrowKey.wasPressedThisFrame || kb.dKey.wasPressedThisFrame) Lane = Mathf.Min(2, Lane + 1);
            Sprinting = Running && (kb.upArrowKey.isPressed || kb.wKey.isPressed || kb.leftShiftKey.isPressed);
            if (kb.rKey.wasPressedThisFrame) WantRestart = true;
            if (kb.escapeKey.wasPressedThisFrame) WantExit = true;
        }

        /// <summary>One simulation step of the runner, in step with both crowds.</summary>
        public void Step(float dt)
        {
            if (!Running || Over) return;
            Time += dt;
            if (Bot) Drive();
            int k = StreetScene.WallNear(X);
            float x0 = StreetScene.WallX(k) - StreetScene.Half - 0.25f, x1 = StreetScene.WallX(k) + StreetScene.Half + 0.25f;
            bool inSlab = X >= x0 && X <= x1;
            if (!inSlab) LaneY = Mathf.MoveTowards(LaneY, StreetScene.LaneY[Lane], 7f * dt);

            bool sprint = Sprinting && Stamina > 0.02f && StumbleT <= 0f;
            float v = StumbleT > 0f ? 0.25f : sprint ? SprintSpeed : BaseSpeed;
            Stamina = Mathf.Clamp01(Stamina + (sprint ? -0.45f : 0.16f) * dt);
            StumbleT = Mathf.Max(0f, StumbleT - dt);

            float nx = X + v * dt;
            int kn = StreetScene.WallNear(nx);
            float face = StreetScene.WallX(kn) - StreetScene.Half - 0.25f;
            if (X < face && nx >= face && !StreetScene.InGap(kn, LaneY))
            {
                // into a closed gate: knocked back, and pointed at the nearest open one
                nx = face - 0.05f;
                StumbleT = StumbleSecs;
                Crashes++;
                Lane = StreetScene.NearestOpen(kn, LaneY);
            }
            X = nx;
            phase += v * dt * 4.2f;

            for (int i = 0; i < garlands.Count; i++)
            {
                var g = garlands[i];
                if (g == null || !g.activeSelf) continue;
                if (Mathf.Abs(garlandAt[i].x - X) < 0.7f && Mathf.Abs(garlandAt[i].y - LaneY) < 0.9f) { g.SetActive(false); Garlands++; }
            }
            if (X >= StreetScene.Finish) { Escaped = true; Running = false; Over = true; Log("finish"); }
        }

        /// <summary>-surgeBot: a player that never misses a gate and sprints only to escape.</summary>
        void Drive()
        {
            for (int k = 0; k < StreetScene.Walls; k++)
            {
                float wx = StreetScene.WallX(k);
                if (wx + StreetScene.Half < X) continue;
                if (wx - X < 14f && !(BotMiss > 0 && k % BotMiss == BotMiss - 1)) Lane = StreetScene.NearestOpen(k, LaneY);
                break;
            }
            Sprinting = Mathf.Min(CaughtBase ? 99f : Gap(false), CaughtPar ? 99f : Gap(true)) < 4f && Stamina > 0.3f;
        }

        /// <summary>After the frame's steps: where each surge line is, and who has been caught.</summary>
        readonly int[,] pmax = new int[2, 3];
        static readonly float[] Win = { 3f, 5f, 8f };

        /// <summary>People within `back` metres behind the runner (or just level with it) who are
        /// through to its side of the last wall: a queue a wall is still holding has not reached it.</summary>
        public int Pressure(CrowdWorld w, float back)
        {
            int n = 0;
            float lo = X - back, hi = X + 0.5f;
            for (int k = StreetScene.Walls - 1; k >= 0; k--)
            {
                float face = StreetScene.WallX(k) + StreetScene.Half;
                if (face <= X) { lo = Mathf.Max(lo, face); break; }
            }
            for (int i = 0; i < w.N; i++) { float x = w.Pos[i].x; if (x >= lo && x <= hi) n++; }
            return n;
        }

        public void Judge(CrowdWorld b, CrowdWorld p)
        {
            FrontBase = FrontX(b);
            FrontPar = FrontX(p);
            float a = 1f - Mathf.Exp(-SimSpeed * CrowdWorld.Dt / 0.75f);
            PressBase += a * (Pressure(b, PressBack) - PressBase);
            PressPar += a * (Pressure(p, PressBack) - PressPar);
            PeakBase = Mathf.Max(PeakBase, PressBase); PeakPar = Mathf.Max(PeakPar, PressPar);
            if (judged++ % 10 == 0) { BodyBase = Behind(b, BodyK); BodyPar = Behind(p, BodyK); }
            if (Bot)
                for (int j = 0; j < 3; j++)
                {
                    pmax[0, j] = Mathf.Max(pmax[0, j], Pressure(b, Win[j]));
                    pmax[1, j] = Mathf.Max(pmax[1, j], Pressure(p, Win[j]));
                }
            if (!Running) return;
            if (!CaughtBase && PressBase >= CatchAt) { CaughtBase = true; CaughtAtBase = Run; Log("MassLOD caught"); }
            if (!CaughtPar && PressPar >= CatchAt) { CaughtPar = true; CaughtAtPar = Run; Log("PARITY caught"); }
            if (CaughtBase && CaughtPar) { Running = false; Over = true; }
            if (Bot && Time >= logT)
            {
                logT += 5f;
                Log("tick");
                Debug.Log($"[Surge] body behind runner (m), K = 40/150/300/600/1000: MassLOD " +
                          $"{Behind(b, 40):F0}/{Behind(b, 150):F0}/{Behind(b, 300):F0}/{Behind(b, 600):F0}/{Behind(b, 1000):F0}" +
                          $"  PARITY {Behind(p, 40):F0}/{Behind(p, 150):F0}/{Behind(p, 300):F0}/{Behind(p, 600):F0}/{Behind(p, 1000):F0}" +
                          $"  fps {1f / UnityEngine.Time.smoothDeltaTime:F0}");
                Debug.Log($"[Surge] pressure max over 5 s, within 3/5/8 m: MassLOD {pmax[0, 0]}/{pmax[0, 1]}/{pmax[0, 2]}  PARITY {pmax[1, 0]}/{pmax[1, 1]}/{pmax[1, 2]}");
                System.Array.Clear(pmax, 0, pmax.Length);
            }
        }

        float[] xs;
        float Behind(CrowdWorld w, int k)
        {
            if (xs == null || xs.Length != w.N) xs = new float[w.N];
            for (int i = 0; i < w.N; i++) xs[i] = w.Pos[i].x;
            System.Array.Sort(xs);
            return X - xs[Mathf.Max(0, w.N - k)];
        }

        void Log(string what) =>
            Debug.Log($"[Surge] {what} t={Time:F1}s run={Run:F1}m gapMassLOD={Gap(false):F1} gapPARITY={Gap(true):F1} " +
                      $"caught={CaughtAtBase:F0}/{CaughtAtPar:F0} crashes={Crashes} garlands={Garlands} press={PressBase:F1}/{PressPar:F1} peak={PeakBase:F1}/{PeakPar:F1} body={BodyBase:F0}/{BodyPar:F0}");

        float FrontX(CrowdWorld w)
        {
            for (int j = 0; j < Front; j++) top[j] = float.NegativeInfinity;
            int lo = 0;
            for (int i = 0; i < w.N; i++)
            {
                float x = w.Pos[i].x;
                if (x <= top[lo]) continue;
                top[lo] = x;
                for (int j = 0; j < Front; j++) if (top[j] < top[lo]) lo = j;
            }
            return top[lo];
        }

        /// <summary>Both cameras behind the runner, and the runner, lines and garlands posed.</summary>
        public void Pose(Camera camL, Camera camR, out Vector2 camXZ, out float yaw)
        {
            float cz = Mathf.Lerp(6f, LaneY, 0.55f);
            var eye = new Vector3(X - 6.5f, 3.3f, cz);
            var look = new Vector3(X + 9f, 1.1f, Mathf.Lerp(6f, LaneY, 0.8f));
            if (StumbleT > 0f) eye += new Vector3(0f, 0.08f * Mathf.Sin(UnityEngine.Time.time * 40f), 0f);
            float fov = Sprinting && Stamina > 0.02f ? 63f : 55f;
            foreach (var c in new[] { camL, camR })
            {
                c.transform.position = eye;
                c.transform.LookAt(look);
                c.fieldOfView = Mathf.Lerp(c.fieldOfView, fov, 0.1f);
            }
            camXZ = new Vector2(eye.x, eye.z);
            yaw = Mathf.Atan2(look.z - eye.z, look.x - eye.x);
            if (MirL != null)
            {
                var me = new Vector3(X + 0.2f, 2.7f, LaneY);
                var ml = new Vector3(X - 14f, 0.5f, 6f);
                foreach (var m in new[] { MirL, MirR }) { m.transform.position = me; m.transform.LookAt(ml); }
            }

            if (runner != null)
            {
                float bob = Running ? Mathf.Abs(Mathf.Sin(phase)) * 0.08f : 0f;
                runner.transform.position = new Vector3(X, bob, LaneY);
                float lean = StumbleT > 0f ? -25f : Running ? 10f : 0f;
                runner.transform.rotation = Quaternion.Euler(0f, 90f, 0f) * Quaternion.Euler(lean, 0f, 0f);
                float s = Running && StumbleT <= 0f ? Mathf.Sin(phase) * 50f : 0f;
                limbs[0].localRotation = Quaternion.Euler(s, 0f, 0f);
                limbs[1].localRotation = Quaternion.Euler(-s, 0f, 0f);
                limbs[2].localRotation = Quaternion.Euler(-s * 0.9f, 0f, 0f);
                limbs[3].localRotation = Quaternion.Euler(s * 0.9f, 0f, 0f);
            }
            if (lineL != null) lineL.transform.position = new Vector3(FrontBase, 0f, 0f);
            if (lineR != null) lineR.transform.position = new Vector3(FrontPar, 0f, 0f);
            float spin = UnityEngine.Time.time * 120f;
            for (int i = 0; i < garlands.Count; i++)
                if (garlands[i] != null && garlands[i].activeSelf)
                    garlands[i].transform.rotation = Quaternion.Euler(0f, spin + i * 37f, 90f);
        }
    }

    public static partial class Stage
    {
        // -- street: the Surge game's festival street, 420 x 12 m, ten gated walls ----------

        static void Street(Light sun)
        {
            // running into the sunset: the sun low and ahead, shadows towards the camera
            sun.transform.rotation = Quaternion.Euler(16f, 255f, 0f);
            sun.color = new Color(1.0f, 0.74f, 0.50f);
            sun.intensity = 1.5f;
            Sky(new Color(0.66f, 0.50f, 0.44f), 1.1f, 1.7f, new Color(0.30f, 0.26f, 0.24f));
            Ambient(new Color(0.56f, 0.50f, 0.54f), new Color(0.46f, 0.39f, 0.35f), new Color(0.20f, 0.17f, 0.15f));
            Fog(new Color(0.74f, 0.58f, 0.48f), 0.0052f);

            var paving = Mat("stPaving", P.Paving, new Color(0.72f, 0.64f, 0.54f), new Color(0.62f, 0.56f, 0.48f),
                             new Color(0.30f, 0.28f, 0.26f), new Vector4(0.9f, 0.45f, 0.035f, 0f), 0.28f,
                             centre: new Vector4(0f, 6f, 0f, 0f));
            var asphalt = Mat("stAsphalt", P.Asphalt, new Color(0.17f, 0.16f, 0.16f), gloss: 0.15f);
            var paint = Mat("stPaint", P.Plain, new Color(0.92f, 0.88f, 0.80f), gloss: 0.3f);
            var wall = Mat("stWall", P.Plain, new Color(0.88f, 0.76f, 0.60f), gloss: 0.22f);
            var trim = Mat("stTrim", P.Plain, new Color(0.42f, 0.24f, 0.16f), gloss: 0.3f);
            var hazard = Mat("stHazard", P.Hazard, new Color(0.92f, 0.16f, 0.10f), c: new Color(0.96f, 0.95f, 0.92f),
                             scale: new Vector4(0.7f, 1f, 0f, 0f), gloss: 0.4f);
            var marigold = Glow("stMarigold", new Color(1.0f, 0.60f, 0.10f), 2.6f);
            var goLamp = Glow("stGo", new Color(0.20f, 1.0f, 0.45f), 3.2f);
            var stopLamp = Glow("stStop", new Color(1.0f, 0.15f, 0.08f), 3.6f);
            var bulb = Glow("stBulb", new Color(1.0f, 0.82f, 0.45f), 4f);
            var safe = Glow("stSafe", new Color(0.25f, 1.0f, 0.55f), 2.4f);
            var glass = new Color(0.10f, 0.13f, 0.17f);
            var warm = new Color(1.0f, 0.78f, 0.50f);
            Color[] facade =
            {
                new Color(0.86f, 0.72f, 0.56f), new Color(0.80f, 0.56f, 0.44f), new Color(0.90f, 0.82f, 0.66f),
                new Color(0.70f, 0.62f, 0.72f), new Color(0.82f, 0.66f, 0.40f), new Color(0.62f, 0.70f, 0.66f),
            };
            const float L = StreetScene.Length, W = StreetScene.Width, H = 3.4f;

            Box(-20f, -0.2f, -0.4f, L + 30f, 0f, W + 0.4f, paving, false);
            Box(-600f, -0.6f, -600f, 900f, -0.4f, 600f, asphalt, false);
            for (float x = 0f; x < L; x += 6f)
                foreach (float z in new[] { 4f, 8f })
                    Box(x, 0f, z - 0.06f, x + 2.6f, 0.004f, z + 0.06f, paint, false);

            // the houses on both sides, outside the walkable rectangle
            var rng = new Rng(53u);
            int bi = 0;
            foreach (int side in new[] { 0, 1 })
            {
                float a = -20f;
                while (a < L + 30f)
                {
                    float w = rng.Range(8f, 18f), h = rng.Range(6f, 16f), d = rng.Range(8f, 14f);
                    var col = facade[bi % facade.Length];
                    var m = Mat("stFacade" + bi, P.Facade, col, col * 0.78f, glass, new Vector4(2.8f, 3.4f, 4.6f, 0f),
                                0.2f, glow: warm, glowK: 1.7f, seed: bi * 7.3f);
                    if (side == 0) Box(a, 0f, -0.4f - d, a + w - 0.3f, h, -0.4f, m);
                    else Box(a, 0f, W + 0.4f, a + w - 0.3f, h, W + 0.4f + d, m);
                    a += w; bi++;
                }
            }

            // the walls: a real wall in the sim as well as on screen; open gates are framed in
            // marigold under a green lamp, closed ones barricaded under a red one
            for (int k = 0; k < StreetScene.Walls; k++)
            {
                float wx = StreetScene.WallX(k), x0 = wx - StreetScene.Half, x1 = wx + StreetScene.Half;
                float z = -0.4f;
                for (int g = 0; g < 3; g++)
                {
                    float gy = StreetScene.LaneY[g], g0 = gy - StreetScene.Gap, g1 = gy + StreetScene.Gap;
                    Box(x0, 0f, z, x1, H, g0, wall);
                    Box(x0, 2.4f, g0, x1, H, g1, wall);
                    if (StreetScene.Open(k, g))
                    {
                        Box(x0 - 0.05f, 0f, g0, x1 + 0.05f, 2.45f, g0 + 0.08f, marigold, false);
                        Box(x0 - 0.05f, 0f, g1 - 0.08f, x1 + 0.05f, 2.45f, g1, marigold, false);
                        Box(x0 - 0.05f, 2.37f, g0, x1 + 0.05f, 2.45f, g1, marigold, false);
                        Ball(new Vector3(x0 - 0.12f, 2.75f, gy), new Vector3(0.3f, 0.3f, 0.3f), goLamp, false);
                    }
                    else
                    {
                        Box(x0 - 0.04f, 0f, g0, x1 + 0.04f, 2.4f, g1, hazard);
                        Ball(new Vector3(x0 - 0.12f, 2.75f, gy), new Vector3(0.3f, 0.3f, 0.3f), stopLamp, false);
                    }
                    z = g1;
                }
                Box(x0, 0f, z, x1, H, W + 0.4f, wall);
                Box(x0 - 0.08f, H, -0.4f, x1 + 0.08f, H + 0.18f, W + 0.4f, trim);
                for (float bz = 0.5f; bz < W; bz += 1.5f)
                    Ball(new Vector3(wx, H + 0.32f, bz), new Vector3(0.36f, 0.36f, 0.36f), trim);
                Text((k + 1).ToString(), new Vector3(x0 - 0.06f, H - 0.45f, W * 0.5f), 90f, 0.55f, Color.white, 1.4f);

                // festival lights strung across the street halfway to the next wall
                float lx = wx + StreetScene.WallStep * 0.5f;
                for (int b = 0; b <= 16; b++)
                {
                    float bz = -0.4f + (W + 0.8f) * b / 16f;
                    float sag = 0.7f * Mathf.Sin(Mathf.PI * b / 16f);
                    Ball(new Vector3(lx, 5.6f - sag, bz), new Vector3(0.16f, 0.2f, 0.16f), bulb, false);
                }
            }

            // the way out
            float fx = StreetScene.Finish;
            Box(fx - 0.6f, 0f, -0.4f, fx + 0.6f, 6.2f, 0.4f, trim);
            Box(fx - 0.6f, 0f, W - 0.4f, fx + 0.6f, 6.2f, W + 0.4f, trim);
            Box(fx - 0.7f, 5.4f, -0.4f, fx + 0.7f, 6.4f, W + 0.4f, trim);
            Box(fx - 0.72f, 5.5f, 1.0f, fx - 0.68f, 6.3f, W - 1.0f, safe, false);
            Text("SAFE", new Vector3(fx - 0.75f, 5.9f, W * 0.5f), 90f, 0.7f, Color.white, 1.8f);
            Box(fx - 0.5f, 0f, 0f, fx + 0.5f, 0.006f, W, safe, false);
        }

        /// <summary>The runner: a figure from primitives in a bright kit, limbs on hip and
        /// shoulder pivots (legs 0-1, arms 2-3), facing +z so a yaw of 90 points it down the street.</summary>
        public static GameObject Runner(out Transform[] limbs)
        {
            var kit = Mat("runKit", P.Plain, new Color(0.05f, 0.78f, 0.88f), gloss: 0.5f,
                          emit: new Color(0.05f, 0.62f, 0.72f), emitK: 0.7f);
            var skin = Mat("runSkin", P.Plain, new Color(0.62f, 0.42f, 0.30f), gloss: 0.3f);
            var shorts = Mat("runShorts", P.Plain, new Color(0.12f, 0.12f, 0.16f), gloss: 0.3f);
            var halo = Glow("runHalo", new Color(0.55f, 0.95f, 1.0f), 2.2f);
            var go = new GameObject("Runner");
            go.transform.SetParent(root, false);
            GameObject Part(PrimitiveType t, Vector3 at, Vector3 size, Material m, Transform parent)
            {
                var p = Prim(t, at, size, m, true, Quaternion.identity);
                p.transform.SetParent(parent, false);
                return p;
            }
            Part(PrimitiveType.Capsule, new Vector3(0f, 1.2f, 0f), new Vector3(0.44f, 0.34f, 0.3f), kit, go.transform);
            Part(PrimitiveType.Sphere, new Vector3(0f, 1.72f, 0f), new Vector3(0.26f, 0.28f, 0.26f), skin, go.transform);
            var ring = Part(PrimitiveType.Cylinder, new Vector3(0f, 0.01f, 0f), new Vector3(1.0f, 0.004f, 1.0f), halo, go.transform);
            ring.GetComponent<MeshRenderer>().shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            limbs = new Transform[4];
            for (int j = 0; j < 4; j++)
            {
                bool leg = j < 2;
                float side = j % 2 == 0 ? -1f : 1f;
                var pivot = new GameObject(leg ? "Hip" : "Shoulder").transform;
                pivot.SetParent(go.transform, false);
                pivot.localPosition = leg ? new Vector3(0.11f * side, 0.9f, 0f) : new Vector3(0.27f * side, 1.42f, 0f);
                if (leg) Part(PrimitiveType.Capsule, new Vector3(0f, -0.44f, 0f), new Vector3(0.15f, 0.44f, 0.15f), shorts, pivot);
                else Part(PrimitiveType.Capsule, new Vector3(0f, -0.3f, 0f), new Vector3(0.11f, 0.3f, 0.11f), skin, pivot);
                limbs[j] = pivot;
            }
            return go;
        }

        /// <summary>A marigold to collect: a spinning disc at chest height. Not solid.</summary>
        public static GameObject Garland(Vector2 at)
        {
            var m = Glow("stGarland", new Color(1.0f, 0.62f, 0.08f), 3f);
            return Prim(PrimitiveType.Cylinder, new Vector3(at.x, 1.25f, at.y), new Vector3(0.55f, 0.04f, 0.55f), m, false,
                        Quaternion.Euler(0f, 0f, 90f));
        }

        /// <summary>One world's surge line, a red band across the street on that world's layer
        /// so only its own camera sees it. Positioned by its x.</summary>
        public static GameObject SurgeLine(int layer)
        {
            var m = Glow("stSurge", new Color(1.0f, 0.12f, 0.06f), 3.2f);
            var go = new GameObject("Surge line");
            go.transform.SetParent(root, false);
            go.layer = layer;
            for (int b = 0; b < 2; b++)
            {
                var p = Prim(PrimitiveType.Cube, new Vector3(-0.3f - 0.9f * b, 0.01f, StreetScene.Width * 0.5f),
                             new Vector3(b == 0 ? 0.5f : 0.2f, 0.012f, StreetScene.Width), m, false, Quaternion.identity);
                p.transform.SetParent(go.transform, false);
                p.layer = layer;
            }
            return go;
        }
    }

    public sealed partial class Hud
    {
        GUIStyle huge, mid, centre;
        Texture2D stripL, stripR;
        Color32[] stripBuf;
        const int StripW = 560, StripH = 48;
        const float StripBack = 100f, StripAhead = 40f;

        void SurgeStyles()
        {
            if (huge != null && huge.fontSize == 3 * big.fontSize / 2) return;
            huge = new GUIStyle(big) { fontSize = 3 * big.fontSize / 2, alignment = TextAnchor.MiddleCenter };
            mid = new GUIStyle(head) { alignment = TextAnchor.UpperLeft };
            centre = new GUIStyle(body) { alignment = TextAnchor.UpperCenter };
        }

        void SurgeHud(Director d, float w, float h, float half)
        {
            SurgeStyles();
            var g = d.Surge;
            SurgeSide(d, g, false, new Rect(0f, 0f, half, h));
            SurgeSide(d, g, true, new Rect(half, 0f, half, h));

            // the runner's own numbers, top centre
            foreach (var mc in new[] { g.MirL, g.MirR })
            {
                if (mc == null) continue;
                var pr = mc.rect;
                var mr = new Rect(pr.x * w, (1f - pr.yMax) * h, pr.width * w, pr.height * h);
                var fc = mc == g.MirL ? ColBase : ColPar;
                Box(new Rect(mr.x - 3f, mr.y - 3f, mr.width + 6f, 3f), fc);
                Box(new Rect(mr.x - 3f, mr.yMax, mr.width + 6f, 3f), fc);
                Box(new Rect(mr.x - 3f, mr.y, 3f, mr.height), fc);
                Box(new Rect(mr.xMax, mr.y, 3f, mr.height), fc);
                Box(new Rect(mr.x, mr.yMax + 3f, mr.width, line + 4f), new Color(0f, 0f, 0f, 0.55f));
                GUI.Label(new Rect(mr.x, mr.yMax + 4f, mr.width, line), "behind you: the crowd nobody is watching", new GUIStyle(small) { alignment = TextAnchor.UpperCenter });
            }
            var c = new Rect(half - 150f, 10f, 300f, 3 * line + 34f);
            Box(c, new Color(0f, 0f, 0f, 0.55f));
            GUI.Label(new Rect(c.x, c.y + 4f, c.width, line + 14f), $"{Mathf.Max(0f, g.Run):F0} m", new GUIStyle(big) { alignment = TextAnchor.UpperCenter });
            GUI.Label(new Rect(c.x, c.y + line + 18f, c.width, line), $"marigolds {g.Garlands}      crashes {g.Crashes}", centre);
            GUI.Label(new Rect(c.x, c.y + 2 * line + 20f, c.width, line), "← → lane    ↑ sprint    R restart    Esc leave", new GUIStyle(small) { alignment = TextAnchor.UpperCenter });
            Box(new Rect(c.x + 20f, c.yMax - 10f, c.width - 40f, 5f), new Color(1f, 1f, 1f, 0.15f));
            Box(new Rect(c.x + 20f, c.yMax - 10f, (c.width - 40f) * g.Stamina, 5f), new Color(0.45f, 0.95f, 0.62f));

            if (!g.Running && !g.Over)
            {
                var r = new Rect(half - 330f, h * 0.33f, 660f, 7 * line + 40f);
                Box(r, new Color(0f, 0f, 0f, 0.7f));
                GUI.Label(new Rect(r.x, r.y + 10f, r.width, 2 * line), "OUTRUN THE SURGE", huge);
                GUI.Label(new Rect(r.x + 20f, r.y + 2 * line + 18f, r.width - 40f, 3 * line),
                          "One runner, two worlds. The same crowd chases you down the same street: simulated by MassLOD on the left, by PARITY on the right. If the crowd closes in around you, you are caught. Crashing into a closed gate slows you down.", centre);
                GUI.Label(new Rect(r.x, r.y + 5 * line + 26f, r.width, line + 4f),
                          "SPACE: run      ← →: change lane      ↑: sprint      R: restart      Esc: leave", new GUIStyle(tryS) { alignment = TextAnchor.UpperCenter });
            }
            else if (g.Over)
            {
                var r = new Rect(half - 360f, h * 0.34f, 720f, 9 * line + 40f);
                Box(r, new Color(0f, 0f, 0f, 0.78f));
                GUI.Label(new Rect(r.x, r.y + 8f, r.width, 2 * line), "SAME RUNNER, SAME MOVES", huge);
                string Res(bool caught, float at, float body) =>
                    (caught ? $"caught at {at:F0} m" : g.Escaped ? "escaped" : "still running") + $"    (main body {body:F0} m back)";
                GUI.Label(new Rect(r.x + 40f, r.y + 2 * line + 22f, r.width - 80f, line + 6f), "MassLOD world:  " + Res(g.CaughtBase, g.CaughtAtBase, g.BodyBase),
                          new GUIStyle(head) { normal = { textColor = ColBase } });
                GUI.Label(new Rect(r.x + 40f, r.y + 3 * line + 28f, r.width - 80f, line + 6f), "PARITY world:   " + Res(g.CaughtPar, g.CaughtAtPar, g.BodyPar),
                          new GUIStyle(head) { normal = { textColor = ColPar } });
                GUI.Label(new Rect(r.x + 40f, r.y + 5 * line + 20f, r.width - 80f, 3 * line),
                          "Every gate lets a crowd through only so fast. MassLOD's simplified people get through faster than the gates allow, so its crowd keeps up with you and closes in when you slip. PARITY keeps everyone's place in the queue at every gate.", body);
                GUI.Label(new Rect(r.x, r.yMax - line - 10f, r.width, line + 4f), "R: run again      Esc: back to the demo",
                          new GUIStyle(tryS) { alignment = TextAnchor.UpperCenter });
            }
        }

        void SurgeSide(Director d, SurgeGame g, bool parity, Rect area)
        {
            var col = parity ? ColPar : ColBase;
            bool caught = parity ? g.CaughtPar : g.CaughtBase;
            float gap = g.Gap(parity);
            var r = new Rect(area.x + 12f, 10f, Mathf.Min(StripW + 20f, area.width - 24f), 4 * line + StripH + 40f);
            if (!parity) r.x = area.x + 12f; else r.x = area.xMax - r.width - 12f;
            r.y = area.height - r.height - 10f;
            Box(r, new Color(0f, 0f, 0f, 0.55f));
            GUI.Label(new Rect(r.x + 10f, r.y + 6f, r.width, line + 8f), parity ? "PARITY world" : "MassLOD world",
                      new GUIStyle(head) { normal = { textColor = col } });
            float press = parity ? g.PressPar : g.PressBase, fill = Mathf.Clamp01(press / g.CatchAt);
            string state = caught ? "CAUGHT" : g.Over && g.Escaped ? "ESCAPED" : "crowd around you";
            var sc = caught || fill > 0.8f ? new Color(1f, 0.3f, 0.25f) : fill > 0.5f ? new Color(1f, 0.62f, 0.2f) : new Color(0.55f, 0.95f, 0.65f);
            GUI.Label(new Rect(r.x + 10f, r.y + line + 14f, 190f, line + 4f), state, new GUIStyle(mid) { normal = { textColor = sc } });
            var bar = new Rect(r.x + 200f, r.y + line + 18f, r.width - 290f, line - 2f);
            Box(bar, new Color(1f, 1f, 1f, 0.12f));
            Box(new Rect(bar.x, bar.y, bar.width * fill, bar.height), sc);
            GUI.Label(new Rect(bar.xMax + 8f, r.y + line + 16f, 80f, line), $"{press:F0} / {g.CatchAt:F0}", mono);
            GUI.Label(new Rect(r.x + 10f, r.y + 2 * line + 20f, r.width - 20f, line),
                      $"main body of the crowd: {Mathf.Max(0f, parity ? g.BodyPar : g.BodyBase):F0} m back      front: {Mathf.Max(0f, gap):F0} m back", body);

            var w = parity ? d.Par : d.Base;
            ref Texture2D tex = ref (parity ? ref stripR : ref stripL);
            DrawStrip(ref tex, w, g, parity);
            var sr = new Rect(r.x + 10f, r.y + 3 * line + 28f, r.width - 20f, StripH);
            GUI.DrawTexture(sr, tex);
            GUI.Label(new Rect(sr.x, sr.yMax + 2f, sr.width, line), "the street from above: crowd, walls, you (white), surge line (red)", small);

            if (caught && !g.Over)
                GUI.Label(new Rect(area.x, area.height * 0.42f, area.width, 3 * line),
                          $"CAUGHT at {(parity ? g.CaughtAtPar : g.CaughtAtBase):F0} m", new GUIStyle(huge) { normal = { textColor = new Color(1f, 0.32f, 0.25f) } });
        }

        void DrawStrip(ref Texture2D tex, CrowdWorld w, SurgeGame g, bool parity)
        {
            if (tex == null) tex = new Texture2D(StripW, StripH, TextureFormat.RGBA32, false) { filterMode = FilterMode.Point };
            if (stripBuf == null) stripBuf = new Color32[StripW * StripH];
            var bg = new Color32(28, 26, 30, 235);
            for (int i = 0; i < stripBuf.Length; i++) stripBuf[i] = bg;
            float x0 = g.X - StripBack, span = StripBack + StripAhead;
            int Px(float x) => Mathf.RoundToInt((x - x0) / span * (StripW - 1));
            int Py(float y) => Mathf.Clamp(Mathf.RoundToInt((1f - y / StreetScene.Width) * (StripH - 1)), 0, StripH - 1);
            void Put(int x, int y, Color32 c) { if (x >= 0 && x < StripW && y >= 0 && y < StripH) stripBuf[y * StripW + x] = c; }
            var wallC = new Color32(150, 130, 110, 255); var openC = new Color32(255, 160, 30, 255); var shutC = new Color32(220, 40, 30, 255);
            for (int k = 0; k < StreetScene.Walls; k++)
            {
                int px = Px(StreetScene.WallX(k));
                if (px < 0 || px >= StripW) continue;
                for (int y = 0; y < StripH; y++)
                {
                    float wy = (1f - y / (float)(StripH - 1)) * StreetScene.Width;
                    int gt = StreetScene.GateAt(wy);
                    bool inGate = Mathf.Abs(wy - StreetScene.LaneY[gt]) <= StreetScene.Gap;
                    Put(px, y, !inGate ? wallC : StreetScene.Open(k, gt) ? openC : shutC);
                }
            }
            var dot = parity ? new Color32(90, 170, 255, 255) : new Color32(255, 130, 60, 255);
            for (int i = 0; i < w.N; i++) Put(Px(w.Pos[i].x), Py(w.Pos[i].y), dot);
            int fx = Px(parity ? g.FrontPar : g.FrontBase);
            for (int y = 0; y < StripH; y++) { Put(fx, y, new Color32(255, 40, 30, 255)); Put(fx - 1, y, new Color32(255, 40, 30, 255)); }
            int rx = Px(g.X), ry = Py(g.LaneY);
            for (int dx = -2; dx <= 2; dx++) for (int dy = -2; dy <= 2; dy++) Put(rx + dx, ry + dy, new Color32(255, 255, 255, 255));
            tex.SetPixels32(stripBuf);
            tex.Apply(false);
        }
    }
}
