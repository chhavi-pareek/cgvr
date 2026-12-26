// Builds the whole demo at runtime, so there is no scene to author and nothing to wire in
// the Inspector: open the project, press Play. Two crowds from one seed under one camera,
// left MassLOD baseline, right PARITY, both rendered by the same code in the same set, so the
// only difference on screen is the fidelity policy.
//
// Three sets, one per scene of sim/scenes.py: the open plaza, the station concourse with its
// ticket queue, and the evacuation corridor with its one door. Each has its own measured
// rates, its own cap and its own calibrated costs, so switching set re-derives all of them.
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.Rendering;

namespace Parity
{
    /// <summary>Matched: PARITY is held to exactly what MassLOD spends this frame, each priced
    /// by its own measured costs -- the like-for-like comparison, and the default. Fraction and
    /// absolute are sim/tiered.py's two budget forms, kept for exploring.</summary>
    public enum BudgetMode { Matched, Fraction, Absolute, Original }

    public sealed class Director : MonoBehaviour
    {
        public static Director Instance;

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        static void Boot()
        {
            if (Instance != null) return;
            // a standalone bench run (ParityFrameBench, -parityBench) builds its own set: a demo set
            // and sun here too would be rendered by every bench frame
            if (System.Array.IndexOf(System.Environment.GetCommandLineArgs(), "-parityBench") >= 0) return;
            var go = new GameObject("PARITY Director");
            DontDestroyOnLoad(go);
            Instance = go.AddComponent<Director>();
            go.AddComponent<Hud>();
            go.AddComponent<BenchmarkRunner>();
        }

        public SceneKind Kind = SceneKind.Plaza;
        public SceneSpec Spec => SceneSpec.Get(Kind);

        public int Agents = 1200;
        const int CalibAgents = 2000;
        public BudgetMode Budget = BudgetMode.Original;
        // What each mesh costs to draw over the card in the original demo (ms, M4, plaza, 2026-12-26).
        // Meshes are cheaper here, which shrinks MassLOD's spend and a budget matched to it; the
        // Original budget is MassLOD's spend at these prices, plus Headroom: the top two behaviour
        // tiers cost within timing noise of each other, and at the bare figure that noise picks the crowd's.
        // The tier costs themselves stay measured.
        // shortcut: one machine's prices, re-measure if the demo moves to another GPU
        static readonly double[] OriginalGeoMs = { 0.0065, 0.0033, 0.0007 };
        const float Headroom = 1.25f;
        public float BudgetFrac = 0.25f;   // sim/tiered.py's budget_frac
        public float TargetMs = 16.7f;
        public float Cap = (float)(300.0 * ParityTable.PlazaESur);   // 3.969, as sim/tiered.py builds it
        public bool Orbit = true;
        public float OrbitSeconds = 40f;
        /// <summary>Flown from the keyboard (F): WASD, Q/E down and up, right-drag or the arrow keys
        /// to look, Shift for speed, the wheel for the base speed. In compare both panels share the
        /// view, so the two policies still see the same thing; MassLOD's bands and frustum and
        /// PARITY's view salience both follow it.</summary>
        public bool FreeCam;
        public float FlySpeed = 12f;
        public bool ShowHud = true;
        Vector3 freePos;
        float freeYaw, freePitch, nextWheel;
        int fpsFrames; float fpsSince;
        public Look Look = Look.Natural;
        public bool Shadows = true;
        /// <summary>Two saliences (alloc/factored.py): behaviour by significance, meshes and
        /// gait by projected size. Off falls back to the single-salience allocator.</summary>
        public bool ViewAware = true;
        /// <summary>Both panels show the ONE PARITY crowd, from two cameras: one behaviour per
        /// agent, each viewer's own mesh detail, one budget (alloc/factored.py, V = 2).</summary>
        public bool CoOp;
        public bool PopLedger = true;
        public bool SwitchCost = false;
        public double[] NavQ;
        public bool Occlusion = true;
        public bool Post = true;
        public bool Paused;

        // OnGUI runs more than once per frame, so the HUD only ever *requests* a change and
        // the rebuild happens once, here, between frames.
        public int PendingAgents = -1;
        public int PendingScene = -1;
        public bool PendingRestage, PendingCoOp;

        public ParityTable Table;
        public CrowdWorld Base, Par;
        public Camera CamL, CamR;
        public GameObject SetRoot;
        public Light Sun;
        CrowdRenderer rendL, rendR;
        float orbitT;
        float lastBaseMs, lastParMs;
        public float RenderBaseMs, RenderParMs;

        // the scoreboard: frame cost smoothed over about a second, agents over the cap now, and
        // the share of agent-frames over it since the crowd was built or the cap moved
        public float BaseFrameMs, ParFrameMs;
        public int BaseOverNow, ParOverNow;
        long baseOverSum, parOverSum, overSeen;
        float overCap = -1f;
        public float BaseOverShare => overSeen > 0 ? baseOverSum / (float)overSeen : 0f;
        public float ParOverShare => overSeen > 0 ? parOverSum / (float)overSeen : 0f;

        public float[] TraceBase = new float[600];
        public float[] TracePar = new float[600];
        public float[] TraceOne = new float[600];   // one followed PARITY agent
        public float[] TraceOneBase = new float[600];   // the same person in MassLOD's crowd

        /// <summary>A tagged person, the same index in both crowds (T: the one nearest the centre of
        /// PARITY's view). 1 flies the camera to them, 2 to the far side looking out, so their drift
        /// can be watched while nobody looks at them: MassLOD's grows and is never repaired,
        /// PARITY's ledger holds it under the cap. -1: nobody tagged.</summary>
        public int Follow = -1;
        /// <summary>Drift added to the tagged person in each crowd while the camera was away (from
        /// 2 until 1), the sum of every frame's increase, so PARITY's repairs do not hide what it
        /// accrued; simulated seconds away; repairs in that time.</summary>
        public float AwayBase, AwayPar, AwaySecs, AwayPeakBase, AwayPeakPar;
        public int AwayRepairs;
        public bool AwayLive, AwayDone;
        float prevDB, prevDP;
        int repairsAtAway;
        public int TraceHead;
        /// <summary>Simulation steps per rendered frame (G cycles 1 / 4 / 8): the palace egress
        /// takes minutes, so the demo can run it fast enough to watch the curves part company.</summary>
        public int SimSpeed = 1;
        /// <summary>Palace: people still inside every 600 frames (10 s) from the start, per crowd,
        /// sampled as ParityDoorFlow -doorCurve samples the full-detail crowd.</summary>
        public const int EgressSamples = 91;
        public int[] InsideBase = new int[EgressSamples], InsidePar = new int[EgressSamples];
        public int EgressCount;
        CrowdWorld egressWorld;
        /// <summary>Palace: each gate's exits so far, sampled with the egress curve, per crowd.</summary>
        public const int MaxGates = 8;
        public int[,] GateBase = new int[EgressSamples, MaxGates], GatePar = new int[EgressSamples, MaxGates];
        int gateCursor = -1;

        /// <summary>The guided walkthrough (N / B / Esc).</summary>
        public readonly Tour Tour = new Tour();
        /// <summary>Outrun the Surge (J, or -surge; -surgeBot plays itself).</summary>
        public readonly SurgeGame Surge = new SurgeGame();
        /// <summary>Frames until the axes are measured again (K, heavier skeletons): one frame
        /// for the card to say so before the measurement holds the main thread.</summary>
        public int RemeasureIn = -1;
        /// <summary>PARITY's measured axis costs with the normal skeleton, for the cost chapter's
        /// before-and-after.</summary>
        public double[,] ThetaFirst;

        public ParityTable AllocTable;
        public double CalibFloor, BaseFloor;
        /// <summary>MassLOD's own measured per-axis costs: its tiers are frame strides, not
        /// latent widths, so the same tier number costs it something different.</summary>
        public double[,] BaseTheta;
        /// <summary>The baseline's predicted spend this frame, which is PARITY's budget when matched.</summary>
        public float BaseSpendMs;
        public int PrunedRows;
        /// <summary>Measured ms per agent to draw each geometry tier, for the HUD.</summary>
        public double[] GeoMs;
        /// <summary>Measured image quality of each geometry tier (the pixel judge), replacing the
        /// table's placeholder column.</summary>
        public double[] GeoQ;

        // Recompiling while in Play mode triggers a domain reload. UnityEngine.Object refs (the
        // cameras, the set, the sun) are re-serialised and survive; plain C# objects -- the
        // table, both crowds, the renderers -- and every static field do not. Everything below
        // is therefore written to be re-entrant, and Update calls it, so a hot reload heals
        // instead of throwing a NullReferenceException every frame.
        void OnEnable() { Instance = this; }

        void Awake()
        {
            Instance = this;
            // -scene plaza|concourse|corridor|palace, -agents N, -look people|limit|tier: the
            // starting state, for scripted stills (-shot) and for opening a demo where it is wanted
            if (Arg("-scene") is string sc)
            {
                int k = System.Array.IndexOf(new[] { "plaza", "concourse", "corridor", "palace", "street" }, sc);
                if (k < 0 && sc == "hub") k = 1;
                if (k >= 0) Kind = (SceneKind)k;
            }
            var cl = System.Environment.GetCommandLineArgs();
            if (System.Array.IndexOf(cl, "-surge") >= 0 || System.Array.IndexOf(cl, "-surgeBot") >= 0)
            {
                Kind = SceneKind.Street;
                Surge.On = true;
                Surge.Bot = System.Array.IndexOf(cl, "-surgeBot") >= 0;
                if (Arg("-surgeMiss") is string sm) Surge.BotMiss = int.Parse(sm);
                if (Arg("-surgeCatch") is string sc2) Surge.CatchAt = float.Parse(sc2, System.Globalization.CultureInfo.InvariantCulture);
            }
            Agents = Arg("-agents") is string a ? int.Parse(a) : Spec.DefaultAgents;
            if (Arg("-look") is string lk) Look = lk == "limit" ? Look.Divergence : lk == "tier" ? Look.Tiers : Look.Natural;
            // -budgetFrac f / -budgetMs t: PARITY's budget as a share of its own tier span, or in
            // milliseconds, instead of matched to MassLOD's predicted spend (which follows the
            // start-up calibration and moves 2.7-8.7 ms between launches at 6000 agents)
            if (Arg("-budgetFrac") is string bf) { Budget = BudgetMode.Fraction; BudgetFrac = float.Parse(bf, System.Globalization.CultureInfo.InvariantCulture); }
            if (Arg("-budgetMs") is string bt) { Budget = BudgetMode.Absolute; TargetMs = float.Parse(bt, System.Globalization.CultureInfo.InvariantCulture); }
            if (Arg("-simSpeed") is string ss) SimSpeed = Mathf.Clamp(int.Parse(ss), 1, 16);
            // -tour [k]: open the walkthrough at chapter k (1-based), on that chapter's set
            int ti = System.Array.IndexOf(System.Environment.GetCommandLineArgs(), "-tour");
            if (ti >= 0)
            {
                Tour.Go(Arg("-tour") is string tk && int.TryParse(tk, out int k1) ? k1 - 1 : 0);
                Kind = Tour.Now.Scene;
                Agents = Tour.Now.Agents > 0 ? Tour.Now.Agents : Spec.DefaultAgents;
            }
            if (System.Array.IndexOf(cl, "-noHud") >= 0) ShowHud = false;   // clean stills
            Cap = Spec.Cap;
            EnsureBuilt();
        }

        void EnsureBuilt()
        {
            ApplyQuality(Shadows);
            if (SetRoot == null) SetRoot = Stage.Build(Spec, out Sun);
            if (CamL == null || CamR == null)
            {
                CamL = MakeCamera("Cam Baseline", new Rect(0f, 0f, 0.5f, 1f));
                CamR = MakeCamera("Cam PARITY", new Rect(0.5f, 0f, 0.5f, 1f));
            }
            if (rendL == null || rendR == null) MakeRenderers();
            if (Table == null || AllocTable == null || CrowdWorld.CalibratedTheta == null || BaseTheta == null)
                Calibrate();
            if (Base == null || Par == null) Rebuild(Agents);
            if (Surge.On && Kind == SceneKind.Street) Surge.Attach(CamL, CamR);
        }

        void StartSurge()
        {
            Tour.On = false;
            SetFreeCam(false);
            Surge.On = true;
            PendingScene = (int)SceneKind.Street;
        }

        void ExitSurge()
        {
            Surge.On = false; Surge.Bot = false;
            Surge.Detach();
            foreach (var c in new[] { CamL, CamR }) { c.cullingMask = ~0; c.fieldOfView = 55f; }
            PendingScene = (int)SceneKind.Plaza;
        }

        /// <summary>Measured once per set, not authored (invariant 1): the sim axes by timing the
        /// crowd step, geometry by timing the renderer. Then the rows nothing would ever pick
        /// are dropped so the allocator's inner loop is 5-6x shorter.</summary>
        void Calibrate()
        {
            Table = ParityTable.Build(Spec.EMax);
            // 2000 agents, not 400: on a few hundred the per-tier timings come out out of order
            // and the matched budget moved 2.7-8.7 ms between launches (STATE, 2026-11-19)
            CrowdWorld.CalibrateAxes(Spec, Table, CalibAgents, out CalibFloor);
            BaseTheta = CrowdWorld.MeasureAxes(Spec, Table, CalibAgents, Policy.Baseline, out BaseFloor);
            GeoMs = null; GeoQ = null;
            if (SystemInfo.graphicsDeviceType != GraphicsDeviceType.Null && rendL != null) CalibrateGeometry();
            NavQ = CrowdWorld.MeasureNavQuality(Spec, Table, 400);
            // the table the allocator scores with carries the measured geometry and navigation
            // columns; the timings above do not depend on quality, so they stay valid
            Table = ParityTable.Build(Spec.EMax, GeoQ, navigationQuality: NavQ);
            // the two-salience allocator needs the full product table; pruning on the combined
            // quality would drop rows it uses, and its hulls prune each half themselves
            var pruned = CrowdWorld.PricedAndPruned(Table, CalibFloor, CrowdWorld.CalibratedTheta, out PrunedRows);
            AllocTable = ViewAware ? Table : pruned;
            if (CrowdWorld.RigWeight == 1) ThetaFirst = (double[,])CrowdWorld.CalibratedTheta.Clone();
        }

        /// <summary>The cost chapter: the simulation axes timed again with whatever skeleton is now
        /// set, both policies, and handed to the running crowds. Geometry keeps its rendered
        /// timing, which the skeleton does not touch. Nothing is authored (invariant 1).</summary>
        void Remeasure()
        {
            Base.Join(); Par.Join();
            CrowdWorld.CalibrateAxes(Spec, Table, CalibAgents, out CalibFloor);
            BaseTheta = CrowdWorld.MeasureAxes(Spec, Table, CalibAgents, Policy.Baseline, out BaseFloor);
            if (GeoMs != null)
                for (int t = 0; t < ParityTable.NTiers - 1; t++)
                {
                    double g = System.Math.Max(GeoMs[t] - GeoMs[ParityTable.NTiers - 1], 0.0);
                    CrowdWorld.CalibratedTheta[ParityTable.NAxes - 1, t] = g;
                    BaseTheta[ParityTable.NAxes - 1, t] = g;
                }
            if (CrowdWorld.RigWeight == 1) ThetaFirst = (double[,])CrowdWorld.CalibratedTheta.Clone();
            Base.ApplyCalibration(BaseFloor, BaseTheta);
            Par.ApplyCalibration(CalibFloor, CrowdWorld.CalibratedTheta);
        }

        /// <summary>K: a skeleton 10x heavier, or back to normal, then measured again.</summary>
        public void ToggleRig()
        {
            CrowdWorld.RigWeight = CrowdWorld.RigWeight == 1 ? 10 : 1;
            RemeasureIn = 2;
        }

        /// <summary>Set the demo up for the tour's current chapter. Runs between frames.</summary>
        void ApplyChapter()
        {
            Tour.Pending = false;
            var c = Tour.Now;
            bool rig = c.Knob != Knob.Rig && CrowdWorld.RigWeight != 1;
            if (rig) CrowdWorld.RigWeight = 1;
            if (Kind != c.Scene) { SwitchScene(c.Scene); rig = false; }   // a new set measures afresh
            int n = c.Agents > 0 ? c.Agents : Spec.DefaultAgents;
            if (CoOp != c.CoOp) { CoOp = c.CoOp; Rebuild(n); }
            else if (n != Agents) Rebuild(n);
            if (c.BudgetMs > 0f) { Budget = BudgetMode.Absolute; TargetMs = c.BudgetMs; }
            else Budget = c.BudgetMs < 0f ? BudgetMode.Fraction : BudgetMode.Original;
            Look = c.Look;
            SimSpeed = c.Speed;
            if (Par.Uncapped) SetLedger(true);
            PopLedger = true; SwitchCost = false; Occlusion = true;
            if (rig) RemeasureIn = 2;
            c.Enter?.Invoke(this);
        }

        void CalibrateGeometry()
        {
            // Without this, the sim-only calibration prices geometry at zero -- the step never
            // reads it -- every coarser mesh is dominated, and PARITY is handed full-detail
            // figures for free while the baseline pays for its LOD by distance. That is not a
            // comparison. So the renderer is timed, GPU included, at each tier.
            var cam = MakeCamera("Calibration", new Rect(0f, 0f, 1f, 1f));
            cam.enabled = false;
            DestroyImmediate(cam.GetComponent<PostFx>());
            var rt = new RenderTexture(Mathf.Max(Screen.width / 2, 480), Mathf.Max(Screen.height, 360), 24,
                                       RenderTextureFormat.DefaultHDR);
            rt.antiAliasing = Mathf.Max(QualitySettings.antiAliasing, 1);
            cam.targetTexture = rt;
            Place(cam, 0f, out _, out _);
            // 1600 people, where the original draws 400: one draw per tier leaves a few microseconds
            // an agent between tiers, and on 400 the clock's drift could put the card above the
            // meshes, which starves the matched budget and freezes PARITY's crowd
            var w = new CrowdWorld(Policy.Parity, 1600, Spec, 99u, Table);
            rendL.Shadows = Shadows;
            GeoMs = rendL.MeasureGeometry(w, cam);
            Debug.Log($"[Geometry] us per agent by tier: {GeoMs[0] * 1000:F2} {GeoMs[1] * 1000:F2} {GeoMs[2] * 1000:F2} {GeoMs[3] * 1000:F2}");
            // one renderer draws both crowds, so geometry costs both policies the same
            for (int t = 0; t < ParityTable.NTiers - 1; t++)
            {
                double g = System.Math.Max(GeoMs[t] - GeoMs[ParityTable.NTiers - 1], 0.0);
                CrowdWorld.CalibratedTheta[ParityTable.NAxes - 1, t] = g;
                BaseTheta[ParityTable.NAxes - 1, t] = g;
            }
            w.Dispose();

            // and what each tier costs in image quality, judged at the view-salience distance
            var jw = new CrowdWorld(Policy.Parity, 12, Spec, 5u, Table);
            GeoQ = MeasureQuality(rendL, jw, cam, Spec);
            jw.Dispose();

            cam.targetTexture = null;
            Destroy(rt);
            Destroy(cam.gameObject);
        }

        /// <summary>The pixel judge, from a standing eye height at the view-salience distance.</summary>
        public static double[] MeasureQuality(CrowdRenderer r, CrowdWorld jw, Camera cam, SceneSpec s) =>
            MeasureQuality(r, jw, cam, s, null, 0.0, out _, out _);

        public static double[] MeasureQuality(CrowdRenderer r, CrowdWorld jw, Camera cam, SceneSpec s, Color32[] reference,
                                              double referenceAbsent, out Color32[] ownReference, out double ownAbsent)
        {
            CrowdRenderer.JudgeLayout(jw, s.JudgeAt, s.JudgeDir);
            var eye = s.JudgeAt - s.JudgeDir * jw.ViewD0;
            cam.transform.position = new Vector3(eye.x, 1.6f, eye.y);
            cam.transform.LookAt(new Vector3(s.JudgeAt.x, 0.9f, s.JudgeAt.y) + new Vector3(s.JudgeDir.x, 0f, s.JudgeDir.y));
            return r.MeasureGeometryQuality(jw, cam, reference, referenceAbsent, out ownReference, out ownAbsent);
        }

        public static double[,] MeasureViewGrid(CrowdRenderer r, CrowdWorld jw, Camera cam, SceneSpec s)
        {
            CrowdRenderer.JudgeLayout(jw, s.JudgeAt, s.JudgeDir);
            var eye = s.JudgeAt - s.JudgeDir * jw.ViewD0;
            cam.transform.position = new Vector3(eye.x, 1.6f, eye.y);
            cam.transform.LookAt(new Vector3(s.JudgeAt.x, 0.9f, s.JudgeAt.y) + new Vector3(s.JudgeDir.x, 0f, s.JudgeDir.y));
            return r.MeasureViewQuality(jw, cam);
        }

        public void Rebuild(int n)
        {
            Agents = Mathf.Clamp(n, 50, 30000);
            Base?.Dispose(); Par?.Dispose();
            Base = new CrowdWorld(Policy.Baseline, Agents, Spec, 1u, AllocTable, TargetMs, Cap);
            Par = new CrowdWorld(Policy.Parity, Agents, Spec, 1u, AllocTable, TargetMs, Cap);
            Base.Pipelined = Par.Pipelined = true;
            Base.ApplyCalibration(BaseFloor, BaseTheta);
            Par.ApplyCalibration(CalibFloor, CrowdWorld.CalibratedTheta);
            Par.ViewAware = ViewAware;
            Par.Viewers = CoOp ? 2 : 1;
            System.Array.Clear(TraceBase, 0, TraceBase.Length);
            System.Array.Clear(TracePar, 0, TracePar.Length);
            System.Array.Clear(TraceOne, 0, TraceOne.Length);
            Par.Tracked = Agents / 2;
            Follow = -1;
            System.Array.Clear(TraceOneBase, 0, TraceOneBase.Length);
            TraceHead = 0;
            overCap = -1f;
        }

        void SwitchScene(SceneKind k)
        {
            Kind = k;
            if (SetRoot != null) Destroy(SetRoot);
            SetRoot = null;
            Table = null; AllocTable = null;
            Base?.Dispose(); Par?.Dispose();
            Base = null; Par = null;
            Agents = Spec.DefaultAgents;
            Cap = Spec.Cap;
            orbitT = 0f;
            FreeCam = false;   // a new set: back on its orbit, from where F flies again
            EnsureBuilt();
        }

        void MakeRenderers()
        {
            var lit = Shader.Find("Parity/CrowdInstanced");
            var imp = Shader.Find("Parity/CrowdImpostor");
            var dec = Shader.Find("Parity/CrowdDecal");
            if (lit == null || imp == null || dec == null)
            {
                Debug.LogError("Parity crowd shaders not found -- is Assets/Shaders in the project?");
                return;
            }
            rendL = new CrowdRenderer(lit, imp, dec);
            rendR = new CrowdRenderer(lit, imp, dec);
        }

        public static void ApplyQuality(bool shadows)
        {
            QualitySettings.shadows = shadows ? ShadowQuality.All : ShadowQuality.Disable;
            QualitySettings.shadowResolution = ShadowResolution.VeryHigh;
            QualitySettings.shadowCascades = 4;
            QualitySettings.shadowDistance = 110f;
            QualitySettings.shadowProjection = ShadowProjection.StableFit;
            QualitySettings.antiAliasing = 4;
            QualitySettings.pixelLightCount = 4;
            QualitySettings.anisotropicFiltering = AnisotropicFiltering.Enable;   // each map its own level: forced on, all of them ran at 16
            // -noVsync: uncapped frame rate, for timing one build against another
            if (System.Array.IndexOf(System.Environment.GetCommandLineArgs(), "-noVsync") >= 0) QualitySettings.vSyncCount = 0;
        }

        public static Camera MakeCamera(string name, Rect rect)
        {
            var go = new GameObject(name);
            var c = go.AddComponent<Camera>();
            c.rect = rect;
            c.fieldOfView = 55f;
            c.nearClipPlane = 0.3f;
            c.farClipPlane = 900f;
            c.clearFlags = CameraClearFlags.Skybox;
            c.allowHDR = true;
            c.allowMSAA = true;
            c.depth = 0;
            go.AddComponent<PostFx>();
            go.AddComponent<CameraGfx>();
            return c;
        }

        /// <summary>bench/camerapaths.py "orbit": radius 0.45 * min(w, h) about the focus point
        /// (the palace's own SceneSpec.Orbit, which is a few hundred metres smaller).
        /// Height is presentation only; the LOD camera is (x, y, yaw), exactly as in Python.</summary>
        void Place(Camera c, float t, out Vector2 camXZ, out float yaw)
        {
            var s = Spec;
            float r = s.OrbitRadius;
            float ang = t * Mathf.PI * 2f;
            camXZ = new Vector2(s.Focus.x + r * Mathf.Cos(ang), s.Focus.y + r * Mathf.Sin(ang));
            var look = new Vector3(s.Focus.x, 1.2f, s.Focus.y);
            c.transform.position = new Vector3(camXZ.x, s.CamHeight, camXZ.y);
            c.transform.LookAt(look);
            yaw = Mathf.Atan2(look.z - camXZ.y, look.x - camXZ.x);
        }

        public void SetFreeCam(bool on)
        {
            FreeCam = on;
            if (!on || CamL == null) return;
            FlySpeed = 12f;   // every flight starts at walking-the-set speed, whatever the wheel did last time
            freePos = CamL.transform.position;
            var e = CamL.transform.eulerAngles;
            freeYaw = e.y;
            freePitch = e.x > 180f ? e.x - 360f : e.x;
        }

        void Keys()
        {
            var kb = Keyboard.current;
            if (kb == null) return;
            if (Surge.On)
            {
                Surge.Keys(kb);
                if (kb.hKey.wasPressedThisFrame) ShowHud = !ShowHud;
                if (kb.cKey.wasPressedThisFrame) Look = (Look)(((int)Look + 1) % 3);
                return;
            }
            if (kb.jKey.wasPressedThisFrame) { StartSurge(); return; }
            if (kb.fKey.wasPressedThisFrame) SetFreeCam(!FreeCam);
            if (kb.pKey.wasPressedThisFrame) Paused = !Paused;
            if (kb.hKey.wasPressedThisFrame) ShowHud = !ShowHud;
            if (kb.cKey.wasPressedThisFrame) Look = (Look)(((int)Look + 1) % 3);
            if (kb.lKey.wasPressedThisFrame && Par != null) SetLedger(Par.Uncapped);
            if (kb.tKey.wasPressedThisFrame) Tag();
            if (kb.xKey.wasPressedThisFrame) Follow = -1;
            if (kb.gKey.wasPressedThisFrame) SimSpeed = SimSpeed == 1 ? 4 : SimSpeed == 4 ? 8 : 1;
            if (kb.digit1Key.wasPressedThisFrame) GoTo();
            if (kb.digit2Key.wasPressedThisFrame) GoAway();
            if (kb.digit3Key.wasPressedThisFrame) GoToGate();
            if (kb.kKey.wasPressedThisFrame) ToggleRig();
            for (int f = 0; f < Gfx.Names.Length; f++)
                if (kb[Key.Digit5 + f].wasPressedThisFrame) Gfx.Toggle((Fx)f);
            if (kb.digit0Key.wasPressedThisFrame) Gfx.ToggleAll();
            if (kb.nKey.wasPressedThisFrame) Tour.Next();
            if (kb.bKey.wasPressedThisFrame) Tour.Back();
            if (kb.escapeKey.wasPressedThisFrame) Tour.On = false;
        }

        /// <summary>PARITY's error ledger off (its allocator runs uncapped and drifts like MassLOD)
        /// or back on, which restores every agent past the cap at once. Back on, the invariant-3
        /// counter and both scoreboard shares restart once the repair has gone through (the
        /// pipelined decision lands a frame or two later), so they count from the repair.</summary>
        void RecordEgress()
        {
            if (egressWorld != Par) { egressWorld = Par; EgressCount = 0; }
            if (Spec.Kind != SceneKind.Palace || CoOp) return;
            int f = Par.Frame - 1;
            if (f % 600 != 0 || f / 600 >= EgressSamples) return;
            InsideBase[f / 600] = Inside(Base);
            InsidePar[f / 600] = Inside(Par);
            var gb = ((PalaceScene)Base.Scene).ExitsByGate;
            var gp = ((PalaceScene)Par.Scene).ExitsByGate;
            for (int g = 0; g < gb.Length && g < MaxGates; g++) { GateBase[f / 600, g] = gb[g]; GatePar[f / 600, g] = gp[g]; }
            EgressCount = f / 600 + 1;
        }

        /// <summary>People per minute through gate g over the last simulated minute (or since
        /// the start, before a minute has passed), from the 10 s samples; -1 before any.</summary>
        public float GateRate(bool parity, int g)
        {
            int s = EgressCount - 1;
            if (s < 1 || g >= MaxGates) return -1f;
            int s0 = Mathf.Max(0, s - 6);
            var e = parity ? GatePar : GateBase;
            return (e[s, g] - e[s0, g]) * 6f / (s - s0);
        }

        /// <summary>3 in the palace: fly to the next open gate, looking at it from inside.</summary>
        public void GoToGate()
        {
            if (!(Par?.Scene is PalaceScene ps)) return;
            var gates = ps.Site.Gates;
            for (int step = 0; step < gates.Length; step++)
            {
                gateCursor = (gateCursor + 1) % gates.Length;
                var gt = gates[gateCursor];
                if (!gt.Open || gt.Out.sqrMagnitude < 1e-4f) continue;
                Vector2 inward = -gt.Out.normalized;
                // from above and inside, steep enough to see the queue over the forecourt's walls
                Aim(new Vector3(gt.At.x + 40f * inward.x, 40f, gt.At.y + 40f * inward.y), new Vector3(gt.At.x, 1f, gt.At.y));
                return;
            }
        }

        /// <summary>A click on the crowd (screen pixels, origin bottom-left): tag the person
        /// nearest it in whichever half was clicked, within a finger's width.</summary>
        public void TagAt(Vector2 screen)
        {
            if (Par == null || CamL == null || CamR == null) return;
            bool left = CamL.pixelRect.Contains(screen);
            var cam = left ? CamL : CamR;
            var w = left && !CoOp ? Base : Par;
            int best = -1;
            float bd = Mathf.Pow(0.045f * Screen.height, 2f);
            for (int i = 0; i < w.N; i++)
            {
                var sp = cam.WorldToScreenPoint(new Vector3(w.Pos[i].x, 1f, w.Pos[i].y));
                if (sp.z <= 0f) continue;
                float dd = ((Vector2)sp - screen).sqrMagnitude;
                if (dd < bd) { bd = dd; best = i; }
            }
            if (best >= 0) TagIndex(best);
        }

        public static int Inside(CrowdWorld w)
        {
            var ps = (PalaceScene)w.Scene;
            return ps.Cycles > 0 ? 0 : w.N - ps.Out;
        }

        public void SetLedger(bool on)
        {
            if (Par == null) return;
            Par.Uncapped = !on;
            ledgerSettle = on ? 5 : -1;
        }
        int ledgerSettle = -1;

        public void Tag()
        {
            if (Par == null || CamR == null) return;
            var rect = CamR.pixelRect;
            var c = rect.center;
            int best = -1;
            float bd = float.MaxValue;
            for (int i = 0; i < Par.N; i++)
            {
                var sp = CamR.WorldToScreenPoint(new Vector3(Par.Pos[i].x, 1f, Par.Pos[i].y));
                if (sp.z <= 0f || !rect.Contains(sp)) continue;
                float d = ((Vector2)sp - c).sqrMagnitude;
                if (d < bd) { bd = d; best = i; }
            }
            if (best >= 0) TagIndex(best);
        }

        public void TagIndex(int best)
        {
            Follow = best;
            Par.Tracked = best;
            Par.TrackedRestores = 0;
            AwayLive = AwayDone = false;
            prevDB = Base.Dmeas[best]; prevDP = Par.Dmeas[best];
            System.Array.Clear(TraceOne, 0, TraceOne.Length);
            System.Array.Clear(TraceOneBase, 0, TraceOneBase.Length);
        }

        void Aim(Vector3 from, Vector3 to)
        {
            FreeCam = true;
            freePos = from;
            var d = to - from;
            freeYaw = Mathf.Atan2(d.x, d.z) * Mathf.Rad2Deg;
            freePitch = Mathf.Atan2(-d.y, new Vector2(d.x, d.z).magnitude) * Mathf.Rad2Deg;
        }

        /// <summary>The tagged person's side of the set, out from the centre.</summary>
        Vector2 Outward()
        {
            var o = Par.Pos[Follow] - Spec.Focus;
            return o.sqrMagnitude < 1f ? Vector2.right : o.normalized;
        }

        /// <summary>Close behind them, looking in across the crowd (PARITY's position: the two
        /// crowds' copies of a person need not stand in the same place).</summary>
        void GoTo()
        {
            if (Follow < 0 || Par == null) return;
            var p = Par.Pos[Follow];
            var o = Outward();
            Aim(new Vector3(p.x + 9f * o.x, 4.5f, p.y + 9f * o.y), new Vector3(p.x, 1f, p.y));
            if (AwayLive) { AwayLive = false; AwayDone = true; }
        }

        /// <summary>The far side of the set, looking further out: the person is behind the camera.</summary>
        void GoAway()
        {
            if (Follow < 0 || Par == null) return;
            var o = Outward();
            float r = 0.45f * Mathf.Min(Spec.Size.x, Spec.Size.y);
            var from = new Vector3(Spec.Focus.x - r * o.x, 8f, Spec.Focus.y - r * o.y);
            Aim(from, from + new Vector3(-o.x, -0.18f, -o.y));
            AwayLive = true; AwayDone = false;
            AwayBase = AwayPar = AwaySecs = 0f;
            AwayPeakBase = Base.Dmeas[Follow]; AwayPeakPar = Par.Dmeas[Follow];
            repairsAtAway = Par.TrackedRestores;
            AwayRepairs = 0;
        }

        void Fly(float dt)
        {
            var kb = Keyboard.current;
            var mouse = Mouse.current;
            if (kb == null) return;
            float turn = 70f * dt;
            if (kb.leftArrowKey.isPressed) freeYaw -= turn;
            if (kb.rightArrowKey.isPressed) freeYaw += turn;
            if (kb.upArrowKey.isPressed) freePitch -= turn;
            if (kb.downArrowKey.isPressed) freePitch += turn;
            if (mouse != null)
            {
                if (mouse.rightButton.isPressed)
                {
                    var md = mouse.delta.ReadValue();
                    freeYaw += 0.15f * md.x;
                    freePitch -= 0.15f * md.y;
                }
                // a trackpad sends a burst of scroll events per swipe: one step per 0.12 s, or a
                // single swipe drops the speed to the floor
                float wheel = mouse.scroll.ReadValue().y;
                if (wheel != 0f && Time.unscaledTime >= nextWheel)
                {
                    FlySpeed = Mathf.Clamp(FlySpeed * (wheel > 0f ? 1.25f : 1f / 1.25f), 2f, 200f);
                    nextWheel = Time.unscaledTime + 0.12f;
                }
            }
            freePitch = Mathf.Clamp(freePitch, -85f, 85f);
            var rot = Quaternion.Euler(freePitch, freeYaw, 0f);
            var flat = Quaternion.Euler(0f, freeYaw, 0f);
            var move = Vector3.zero;
            if (kb.wKey.isPressed) move += flat * Vector3.forward;
            if (kb.sKey.isPressed) move -= flat * Vector3.forward;
            if (kb.dKey.isPressed) move += rot * Vector3.right;
            if (kb.aKey.isPressed) move -= rot * Vector3.right;
            if (kb.eKey.isPressed) move += Vector3.up;
            if (kb.qKey.isPressed) move -= Vector3.up;
            float speed = FlySpeed * (kb.leftShiftKey.isPressed || kb.rightShiftKey.isPressed ? 4f : 1f);
            freePos += move * (speed * dt);
            freePos.y = Mathf.Clamp(freePos.y, 1f, 600f);
        }

        /// <summary>The flown view; the LOD camera is its ground position and the heading of its
        /// view, as Place gives for the orbit.</summary>
        void PlaceFree(Camera c, out Vector2 camXZ, out float yaw)
        {
            c.transform.SetPositionAndRotation(freePos, Quaternion.Euler(freePitch, freeYaw, 0f));
            camXZ = new Vector2(freePos.x, freePos.z);
            float a = freeYaw * Mathf.Deg2Rad;
            yaw = Mathf.Atan2(Mathf.Cos(a), Mathf.Sin(a));
        }

        // -shot <file.png> [-shotFrame n] [-shotFly | -shotFollow]: a still of the running demo, to
        // check the layout and for slides, then quit; -shotFly takes the free camera in toward the
        // crowd halfway there, as F and W would. -shotAlso a,b,..: more stills at those frames, as
        // <file>_<frame>.png. -ledgerOff f / -ledgerOn f: PARITY's ledger off or back on at frame f.
        int shotFrames;

        static string Arg(string key)
        {
            var a = System.Environment.GetCommandLineArgs();
            int i = System.Array.IndexOf(a, key);
            return i >= 0 && i + 1 < a.Length ? a[i + 1] : null;
        }

        void Shot()
        {
            var path = Arg("-shot");
            if (path == null) return;
            int at = Arg("-shotFrame") is string f ? int.Parse(f) : 300;
            shotFrames++;
            if (shotFrames == at / 2 && System.Array.IndexOf(System.Environment.GetCommandLineArgs(), "-shotFly") >= 0)
            {
                SetFreeCam(true);
                var focus = new Vector3(Spec.Focus.x, 4f, Spec.Focus.y);
                freePos = Vector3.Lerp(freePos, focus, 0.6f);
                freePos.y = Mathf.Max(freePos.y, 6f);
                freePitch = 15f;
            }
            // -shotFollow: tag the person mid-view, go to them, away for two fifths of the run, back
            if (System.Array.IndexOf(System.Environment.GetCommandLineArgs(), "-shotFollow") >= 0)
            {
                if (shotFrames == at / 5) { Tag(); GoTo(); }
                if (shotFrames == 2 * at / 5) GoAway();
                if (shotFrames == 4 * at / 5) GoTo();
            }
            if (Arg("-ledgerOff") is string lo && shotFrames == int.Parse(lo)) SetLedger(false);
            if (Arg("-ledgerOn") is string ln && shotFrames == int.Parse(ln)) SetLedger(true);
            // -do "f:key,...": press a key at frame f, to script the tour's stills: N B K 3 T 1 2
            // L, pops, occ, or click:x:y (fractions of the screen from the bottom left)
            if (Arg("-do") is string script)
                foreach (var step in script.Split(','))
                {
                    var p = step.Split(':');
                    if (p.Length < 2 || !int.TryParse(p[0], out int at0) || at0 != shotFrames) continue;
                    var inv = System.Globalization.CultureInfo.InvariantCulture;
                    switch (p[1])
                    {
                        case "N": Tour.Next(); break;
                        case "B": Tour.Back(); break;
                        case "K": ToggleRig(); break;
                        case "3": GoToGate(); break;
                        case "T": Tag(); break;
                        case "1": GoTo(); break;
                        case "2": GoAway(); break;
                        case "L": SetLedger(Par.Uncapped); break;
                        case "pops":
                            if (!PopLedger) { PopLedger = true; SwitchCost = false; }
                            else if (!SwitchCost) SwitchCost = true;
                            else { PopLedger = false; SwitchCost = false; }
                            break;
                        case "occ": Occlusion = !Occlusion; break;
                        case "click":
                            if (p.Length >= 4)
                                TagAt(new Vector2(float.Parse(p[2], inv) * Screen.width, float.Parse(p[3], inv) * Screen.height));
                            break;
                    }
                }
            if (Arg("-shotAlso") is string also &&
                System.Array.IndexOf(also.Split(','), shotFrames.ToString()) >= 0)
                ScreenCapture.CaptureScreenshot(System.IO.Path.ChangeExtension(path, null) + $"_{shotFrames}.png");
            if (shotFrames == at) ScreenCapture.CaptureScreenshot(path);
            if (shotFrames == at + 10) Application.Quit();
        }

        static int Over(CrowdWorld w, float cap)
        {
            int n = 0;
            for (int i = 0; i < w.N; i++) if (w.Dmeas[i] > cap + 1e-4f) n++;
            return n;
        }

        void Update()
        {
            if (PendingScene >= 0) { var k = (SceneKind)PendingScene; PendingScene = -1; SwitchScene(k); }
            if (PendingCoOp)
            {
                PendingCoOp = false;
                CoOp = !CoOp;
                Rebuild(Agents);
            }
            if (PendingRestage)
            {
                // shadows change what geometry costs, so it is measured again
                PendingRestage = false;
                Table = null; AllocTable = null;
                Base?.Dispose(); Par?.Dispose(); Base = null; Par = null;
                if (Sun != null) Sun.shadows = Shadows ? LightShadows.Soft : LightShadows.None;
            }
            EnsureBuilt();
            if (PendingAgents > 0 && PendingAgents != Agents) { Rebuild(PendingAgents); PendingAgents = -1; }
            if (Tour.Pending) ApplyChapter();
            if (RemeasureIn > 0 && --RemeasureIn == 0) Remeasure();
            PostFx.On = Post;
            Shot();
            Keys();
            if (Surge.WantExit) { Surge.WantExit = false; ExitSurge(); }
            if (Surge.WantRestart) { Surge.WantRestart = false; if (Surge.On && Kind == SceneKind.Street) { Rebuild(Agents); Surge.Reset(); } }
            // up to a quarter second: at a few frames a second (the palace at 8x) a 0.1 s cap made
            // the flight crawl, because each frame moved the camera less than the time it took
            float flyDt = Mathf.Min(Time.unscaledDeltaTime, 0.25f);
            if (Arg("-fpsLog") != null && ++fpsFrames >= 120)
            {
                float now = Time.realtimeSinceStartup;
                if (fpsSince > 0f)
                    Debug.Log($"[Fps] {Spec.Name} agents {Agents} sim {(Surge.On ? SurgeGame.SimSpeed : SimSpeed)}x tour {(Tour.On ? Tour.At + 1 : 0)}: {fpsFrames / (now - fpsSince):F1} fps");
                fpsSince = now; fpsFrames = 0;
            }
            if (FreeCam) Fly(flyDt);
            if (Surge.Bot && Surge.On && !Surge.Running && !Surge.Over && Kind == SceneKind.Street && Time.frameCount > 90) Surge.Running = true;
            if (Surge.On && (!Surge.Running || Kind != SceneKind.Street))
            {
                // waiting at the start line, or the run is over: the crowds hold still
                if (Kind == SceneKind.Street) Surge.Pose(CamL, CamR, out _, out _);
                Render();
                return;
            }
            if (Paused)
            {
                // still flyable: look round a frozen crowd
                if (FreeCam) { PlaceFree(CamL, out _, out _); if (!CoOp) PlaceFree(CamR, out _, out _); }
                Render();
                return;
            }
            float dt = Mathf.Min(Time.deltaTime, 0.05f);
            if (Orbit && !FreeCam) orbitT += dt / Mathf.Max(OrbitSeconds, 1f);

            Vector2 camXZ, camXZ2;
            float yaw, yaw2;
            if (Surge.On) { Surge.Pose(CamL, CamR, out camXZ, out yaw); camXZ2 = camXZ; yaw2 = yaw; }
            else
            {
                if (FreeCam) PlaceFree(CamL, out camXZ, out yaw);
                else Place(CamL, orbitT, out camXZ, out yaw);
                // co-op: the second viewer walks the orbit half a turn behind; compare: the same view
                if (CoOp) Place(CamR, orbitT + 0.5f, out camXZ2, out yaw2);
                else if (FreeCam) PlaceFree(CamR, out camXZ2, out yaw2);
                else Place(CamR, orbitT, out camXZ2, out yaw2);
            }

            Base.Join(); Par.Join();
            foreach (var w in new[] { Base, Par })
            {
                w.BudgetFrac = BudgetFrac; w.AbsoluteBudget = Budget == BudgetMode.Absolute;
                w.TargetMs = TargetMs; w.Cap = Cap;
            }
            Par.PopLedger = PopLedger;
            Par.SwitchCost = SwitchCost ? 0.12f : 0f;
            Par.Occlusion = Occlusion;
            Par.Viewers = CoOp ? 2 : 1;
            Par.Cam2 = camXZ2; Par.Yaw2 = yaw2;
            SetView(Par, 0, CoOp ? CamL : CamR);
            if (CoOp) SetView(Par, 1, CamR);

            int steps = Surge.On ? SurgeGame.SimSpeed : SimSpeed;
            for (int s = 0; s < steps; s++)
            {
            if (s > 0) { Base.Join(); Par.Join(); }
            // the LOD camera is the render camera: what drives the tiers is what you see
            if (!CoOp)
            {
                Base.Step(camXZ, yaw, lastBaseMs);
                BaseSpendMs = Base.PredictedSpendMs();
            }
            // two viewers have no MassLOD counterpart on screen to match, so co-op runs on the
            // fraction budget sized for two views
            Par.MatchBudgetMs = CoOp ? -1f : Budget == BudgetMode.Matched ? BaseSpendMs
                              : Budget == BudgetMode.Original ? OriginalSpendMs() : -1f;
            Par.Step(camXZ, yaw, lastParMs);
            RecordEgress();
            if (Surge.On) Surge.Step(CrowdWorld.Dt);
            }
            if (Surge.On) Surge.Judge(Base, Par);
            lastBaseMs = Base.StepMs + RenderBaseMs;
            lastParMs = Par.StepMs + RenderParMs;

            TraceBase[TraceHead] = Base.MaxDivergence();
            TracePar[TraceHead] = Par.MaxDivergence();
            TraceOne[TraceHead] = Par.TrackedD;
            TraceOneBase[TraceHead] = Par.Tracked < Base.N ? Base.Dmeas[Par.Tracked] : 0f;
            if (Follow >= 0 && Follow < Par.N)
            {
                float db = Base.Dmeas[Follow], dp = Par.Dmeas[Follow];
                if (AwayLive)
                {
                    AwayBase += Mathf.Max(0f, db - prevDB);
                    AwayPar += Mathf.Max(0f, dp - prevDP);
                    AwaySecs += dt;
                    AwayPeakBase = Mathf.Max(AwayPeakBase, db);
                    AwayPeakPar = Mathf.Max(AwayPeakPar, dp);
                    AwayRepairs = Par.TrackedRestores - repairsAtAway;
                }
                prevDB = db; prevDP = dp;
            }
            TraceHead = (TraceHead + 1) % TraceBase.Length;

            if (ledgerSettle > 0 && --ledgerSettle == 0) { Par.CapBreaches = 0; overCap = -1f; }
            if (overCap != Cap) { overCap = Cap; baseOverSum = parOverSum = overSeen = 0; }
            BaseOverNow = Over(Base, Cap);
            ParOverNow = Over(Par, Cap);
            baseOverSum += BaseOverNow; parOverSum += ParOverNow; overSeen += Agents;
            float ease = 1f - Mathf.Exp(-dt);
            BaseFrameMs += ease * (lastBaseMs - BaseFrameMs);
            ParFrameMs += ease * (lastParMs - ParFrameMs);

            Render();
        }

        /// <summary>MassLOD's spend this frame with its meshes at the original demo's prices, plus the headroom.</summary>
        float OriginalSpendMs()
        {
            double ms = BaseSpendMs;
            var n = Base.Counts;
            int g = ParityTable.NAxes - 1;
            for (int t = 0; t < OriginalGeoMs.Length; t++)
                ms += n[g, t] * System.Math.Max(OriginalGeoMs[t] - BaseTheta[g, t], 0.0);
            return Headroom * (float)ms;
        }

        static void SetView(CrowdWorld w, int k, Camera c)
        {
            var p = c.projectionMatrix;
            w.SetView(k, p * c.worldToCameraMatrix, p.m00, p.m11);
        }

        void Render()
        {
            if (rendL == null || rendR == null || Base == null || Par == null) return;
            foreach (var r in new[] { rendL, rendR }) { r.Look = Look; r.Cap = Cap; r.Shadows = Shadows; }
            float t = Time.realtimeSinceStartup;
            if (CoOp) rendL.Draw(Par, CamL, 0); else rendL.Draw(Base, CamL);
            RenderBaseMs = (Time.realtimeSinceStartup - t) * 1000f;
            t = Time.realtimeSinceStartup;
            rendR.Draw(Par, CamR, CoOp ? 1 : 0);
            RenderParMs = (Time.realtimeSinceStartup - t) * 1000f;
            // the mirrors are not either policy's work: drawn after the timed passes
            if (Surge.On && Surge.MirL != null) { rendL.Draw(Base, Surge.MirL); rendR.Draw(Par, Surge.MirR); }
        }

        public float TraceCap() { return Cap; }

        void OnDestroy() { Base?.Dispose(); Par?.Dispose(); }
    }
}
