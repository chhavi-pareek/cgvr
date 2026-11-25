// The scenes of sim/scenes.py, ported so the demo can show each one (the palace lives in
// PalaceScene.cs and PalaceSite.cs). The geometry and
// the goal logic follow the Python classes; the rates come from each scene's own phase 7
// calibration (bench/logs/phase7_<scene>_calib.npz), so every scene gets its own cap and its
// own admission rate exactly as sim/tiered.py builds them:
//
//   cap   = 300 * e_sur,  e_sur = e_rate . ctx_freq          (occupancy-weighted mean)
//   admit at e_max = max e_rate over contexts above 1% occupancy
//
// Nothing in the environment art is walkable geometry the sim does not know about: every
// wall below is one the Python constrain() enforces, and every prop sits outside the
// walkable rectangle or overhead.
using UnityEngine;

namespace Parity
{
    public enum SceneKind { Plaza, Hub, Corridor, Palace, Street }

    public sealed class SceneSpec
    {
        public SceneKind Kind;
        public string Name, Title;
        public Vector2 Size, Focus;     // bench/camerapaths.py FOCUS
        public double ESur, EMax;
        public double[] ERate;
        public int DefaultAgents;
        public float CamHeight;
        /// <summary>Demo orbit radius; 0 is bench/camerapaths.py's 0.45 * min(w, h).</summary>
        public float Orbit;
        public float OrbitRadius => Orbit > 0f ? Orbit : 0.45f * Mathf.Min(Size.x, Size.y);
        /// <summary>Where the pixel judge stands and looks: open floor in every set, so the row
        /// of figures it measures is never behind a wall.</summary>
        public Vector2 JudgeAt, JudgeDir;

        public float Cap => (float)(300.0 * ESur);

        /// <summary>The core's calibration (CrowdWorld.CoreBound), measured on a full-detail
        /// crowd by ParityDoorFlow -doorCalibrate, seed 0: CorePace is uncongested progress per
        /// unit of nominal speed, CoreKappa each chokepoint's agents per frame (the 10th-90th
        /// percentile passage rate). 0 / null: not calibrated, the core is the free one.</summary>
        public float CorePace;
        public float[] CoreKappa;

        static readonly SceneSpec[] All =
        {
            new SceneSpec
            {
                Kind = SceneKind.Plaza, Name = "plaza", Title = "City plaza",
                Size = new Vector2(120f, 120f), Focus = new Vector2(60f, 60f),
                // e_rate [0.00393 0.01033 0.05716 0.00393], ctx_freq [0 .938 .062 0]
                ESur = ParityTable.PlazaESur, EMax = ParityTable.PlazaEMax, ERate = ParityTable.PlazaERate,
                DefaultAgents = 1200, CamHeight = 14f,
                CorePace = 0.9935f,   // bench/logs/doorflow/calib_plaza.log
                JudgeAt = new Vector2(60f, 60f), JudgeDir = new Vector2(0f, 1f),
            },
            new SceneSpec
            {
                Kind = SceneKind.Hub, Name = "hub", Title = "Station concourse",
                Size = new Vector2(100f, 40f), Focus = new Vector2(60f, 20f),
                // ctx_freq [.028 .928 .045 0]
                ESur = 0.01315, EMax = 0.06179, ERate = new[] { 0.0201, 0.0106, 0.06179, 0.00399 },
                DefaultAgents = 800, CamHeight = 8.5f,
                CorePace = 0.9982f,   // calib_hub.log
                JudgeAt = new Vector2(32f, 26f), JudgeDir = new Vector2(1f, 0f),
            },
            new SceneSpec
            {
                Kind = SceneKind.Corridor, Name = "corridor", Title = "Evacuation corridor",
                Size = new Vector2(60f, 10f), Focus = new Vector2(30f, 5f),
                // ctx_freq [0 .828 .093 .079]
                ESur = 0.01828, EMax = 0.05098, ERate = new[] { 0.00431, 0.01202, 0.04615, 0.05098 },
                DefaultAgents = 260, CamHeight = 11f,
                CorePace = 0.9960f, CoreKappa = new[] { 0.05060f },   // calib_corridor.log: 182 per minute
                JudgeAt = new Vector2(48f, 5f), JudgeDir = new Vector2(1f, 0f),
            },
            new SceneSpec
            {
                // sim/site.py frame: compound corner at (20, 20); size checked against the site
                // file when PalaceScene loads it. Focus is the seat blocks in front of the palace.
                Kind = SceneKind.Palace, Name = "palace", Title = "Mysore Palace, Jamboo Savari",
                Size = new Vector2(755.10f, 561.50f), Focus = new Vector2(320f, 290f),
                // PROVISIONAL: the concourse's measured rates (closest context mix: queueing and
                // walking) until the palace has its own phase 7 calibration
                // (docs/site/mysore_palace.md, build plan step 4)
                ESur = 0.01315, EMax = 0.06179, ERate = new[] { 0.0201, 0.0106, 0.06179, 0.00399 },
                DefaultAgents = 8000, CamHeight = 38f, Orbit = 150f,
                // calib_palace.log, by gate (ExitsByGate order); the closed gates passed nobody
                CorePace = 0.9930f, CoreKappa = new[] { 0f, 0.08306f, 0f, 0f, 0.06315f, 0.03883f, 0.03020f },
                // on the procession lane, which no seat block covers, looking up it to the north gate
                JudgeAt = new Vector2(302.6f, 397.1f), JudgeDir = new Vector2(0.281f, 0.960f),
            },
            new SceneSpec
            {
                // the Surge game's street (StreetScene). PROVISIONAL: the corridor's rates and core,
                // since every gate is the corridor's door (1.6 m in a 0.6 m wall); the street has
                // no calibration of its own yet
                Kind = SceneKind.Street, Name = "street", Title = "Festival street",
                Size = new Vector2(StreetScene.Length, StreetScene.Width), Focus = new Vector2(60f, 6f),
                ESur = 0.01828, EMax = 0.05098, ERate = new[] { 0.00431, 0.01202, 0.04615, 0.05098 },
                DefaultAgents = 3000, CamHeight = 6f, Orbit = 20f,
                CorePace = 0.9960f, CoreKappa = StreetScene.Kappa(0.05060f),
                JudgeAt = new Vector2(60f, 6f), JudgeDir = new Vector2(1f, 0f),
            },
        };

        public static SceneSpec Get(SceneKind k) => All[(int)k];
    }

    /// <summary>Spawn, goal and wall logic for one scene, acting on a CrowdWorld's arrays.</summary>
    public abstract class CrowdScene
    {
        public const float Arrive = 1.0f;   // sim/scenes.py ARRIVE
        public readonly SceneSpec Spec;
        protected CrowdScene(SceneSpec s) { Spec = s; }

        public static CrowdScene Make(SceneSpec s)
        {
            switch (s.Kind)
            {
                case SceneKind.Hub: return new HubScene(s);
                case SceneKind.Corridor: return new CorridorScene(s);
                case SceneKind.Palace: return new PalaceScene(s);
                case SceneKind.Street: return new StreetScene(s);
                default: return new PlazaScene(s);
            }
        }

        public virtual void Begin(CrowdWorld w) { }
        /// <summary>Position, goal and walking speed of one agent at construction.</summary>
        public abstract void SpawnOne(CrowdWorld w, int i, ref Rng r);
        /// <summary>After the fine step: walls, with the pre-step positions for crossing tests.</summary>
        public virtual void Constrain(CrowdWorld w)
        {
            var sz = Spec.Size;
            for (int i = 0; i < w.N; i++)
                w.Pos[i] = new Vector2(Mathf.Clamp(w.Pos[i].x, 0f, sz.x), Mathf.Clamp(w.Pos[i].y, 0f, sz.y));
        }
        /// <summary>Arrivals, respawns and scheduled goal changes.</summary>
        public abstract void AfterStep(CrowdWorld w, int frame, ref Rng r);

        /// <summary>Which chokepoint, if any, a move from -> to passes (index into
        /// SceneSpec.CoreKappa); -1 for none.</summary>
        public virtual int ChokeCrossed(CrowdWorld w, int i, Vector2 from, Vector2 to) => -1;

        /// <summary>Where the scene reads an agent's progress: its core when the core is bound
        /// (invariant 4), else its own position.</summary>
        protected static Vector2 At(CrowdWorld w, int i) => w.CoreBound ? w.CoreP[i] : w.Pos[i];
        protected static bool Reached(CrowdWorld w, int i) => (w.Goal[i] - At(w, i)).sqrMagnitude < Arrive * Arrive;
        protected static bool CoreDone(CrowdWorld w, int i) => w.CoreS[i] >= w.CoreLen[i];
    }

    sealed class PlazaScene : CrowdScene
    {
        public PlazaScene(SceneSpec s) : base(s) { }

        public override void SpawnOne(CrowdWorld w, int i, ref Rng r)
        {
            w.Pos[i] = new Vector2(r.Range(0f, Spec.Size.x), r.Range(0f, Spec.Size.y));
            w.SetGoal(i, RandomGoal(ref r));
            w.Speed[i] = r.Range(1.0f, 1.6f);
        }

        Vector2 RandomGoal(ref Rng r) => new Vector2(r.Range(2f, Spec.Size.x - 2f), r.Range(2f, Spec.Size.y - 2f));

        public override void AfterStep(CrowdWorld w, int frame, ref Rng r)
        {
            for (int i = 0; i < w.N; i++)
                if (Reached(w, i) || CoreDone(w, i)) w.SetGoal(i, RandomGoal(ref r));
        }
    }

    /// <summary>sim/scenes.py Hub: a 100 x 40 m concourse with one service window at (60, 20).
    /// A fifth of the crowd (at most 60) queues for it; everyone else crosses to the exits on
    /// the far wall and re-enters through the arcade at x = 0.</summary>
    sealed class HubScene : CrowdScene
    {
        static readonly Vector2 Window = new Vector2(60f, 20f);
        public const float Spacing = 0.8f;
        public const int Service = 45;
        int qmax;

        public HubScene(SceneSpec s) : base(s) { }

        public static Vector2 SlotPos(int slot) => new Vector2(Window.x - 1f - slot * Spacing, Window.y);
        Vector2 Exit(ref Rng r) => new Vector2(Spec.Size.x, r.Range(0f, Spec.Size.y));

        public override void Begin(CrowdWorld w) { qmax = Mathf.Max(1, Mathf.Min(w.N / 5, 60)); }

        public override void SpawnOne(CrowdWorld w, int i, ref Rng r)
        {
            w.Speed[i] = r.Range(1.0f, 1.6f);
            w.Pos[i] = new Vector2(r.Range(0f, Spec.Size.x * 0.6f), r.Range(0f, Spec.Size.y));
            if (i < qmax)
            {
                w.Queuer[i] = true;
                w.Slot[i] = i;
                w.Pos[i] = SlotPos(i) + new Vector2(r.Range(-0.3f, 0.3f), r.Range(-0.3f, 0.3f));
                w.SetGoal(i, SlotPos(i));
            }
            else w.SetGoal(i, Exit(ref r));
        }

        public override void AfterStep(CrowdWorld w, int frame, ref Rng r)
        {
            if (frame % Service == 0)
            {
                int front = -1, best = int.MaxValue;
                for (int i = 0; i < w.N; i++)
                    if (w.Slot[i] >= 0 && w.Slot[i] < best) { best = w.Slot[i]; front = i; }
                if (front >= 0)
                {
                    for (int i = 0; i < w.N; i++)
                    {
                        if (w.Slot[i] < 0) continue;
                        if (i == front) { w.Slot[i] = -1; w.SetGoal(i, Exit(ref r)); }
                        else { w.Slot[i]--; w.SetGoal(i, SlotPos(w.Slot[i])); }
                    }
                }
            }

            int nq = 0;
            for (int i = 0; i < w.N; i++) if (w.Slot[i] >= 0) nq++;
            for (int i = 0; i < w.N; i++)
            {
                if (w.Slot[i] < 0 && Reached(w, i))
                {
                    // out through the far wall, back in through the arcade
                    w.Place(i, new Vector2(r.Range(0f, 5f), r.Range(0f, Spec.Size.y)));
                    if (w.Queuer[i] && nq < qmax) { w.Slot[i] = nq; nq++; w.SetGoal(i, SlotPos(w.Slot[i])); }
                    else w.SetGoal(i, Exit(ref r));
                }
                else if (CoreDone(w, i)) w.SetGoal(i, w.Goal[i]);   // re-seat the core, same goal
            }
        }

        public int QueueLength(CrowdWorld w)
        {
            int n = 0;
            for (int i = 0; i < w.N; i++) if (w.Slot[i] >= 0) n++;
            return n;
        }
    }

    /// <summary>sim/scenes.py Corridor: 60 x 10 m with a partition at x = 30 and one 1.6 m
    /// door in it. Everyone spawns on the left and leaves at x = 58.
    ///
    /// The Python aims straight at a via point past the door and lets constrain() slide agents
    /// along the wall. The core here is a straight segment, and a segment from the spawn to
    /// that via point can cut the partition, so the route is split at the door mouth: spawn
    /// -> mouth -> via -> exit. Every segment then lies on one side of the wall or inside the
    /// doorway, and a surrogate riding the core never passes through the wall.</summary>
    public sealed class CorridorScene : CrowdScene
    {
        public const float DoorX0 = 29.7f, DoorX1 = 30.3f, Gap0 = 4.2f, Gap1 = 5.8f, ExitX = 58f;
        static readonly Vector2 Via = new Vector2(31f, 5f);
        const float MouthX = 28.8f;

        public CorridorScene(SceneSpec s) : base(s) { }

        static Vector2 Mouth(float y) => new Vector2(MouthX, Mathf.Clamp(y, 4.7f, 5.3f));

        public override void SpawnOne(CrowdWorld w, int i, ref Rng r)
        {
            w.Pos[i] = new Vector2(r.Range(0f, 28f), r.Range(0f, 10f));
            w.Final[i] = new Vector2(ExitX, r.Range(3f, 7f));
            w.Speed[i] = r.Range(1.0f, 1.6f);
            w.Stage[i] = 0;
            w.SetGoal(i, Mouth(w.Pos[i].y));
        }

        public override void Constrain(CrowdWorld w)
        {
            base.Constrain(w);
            for (int i = 0; i < w.N; i++)
            {
                Vector2 p = w.Pos[i], q = w.PrevPos[i];
                bool outside = p.y < Gap0 || p.y > Gap1;
                // sim/scenes.py only stops the forward crossing; separation can also push an
                // agent back through the wall from the right, so that side is closed too
                if (outside && p.x >= DoorX0 && q.x < DoorX0) p.x = DoorX0 - 0.01f;
                else if (outside && p.x <= DoorX1 && q.x > DoorX1) p.x = DoorX1 + 0.01f;
                if (p.x >= DoorX0 && p.x <= DoorX1) p.y = Mathf.Clamp(p.y, Gap0, Gap1);
                w.Pos[i] = p;
            }
        }

        public override int ChokeCrossed(CrowdWorld w, int i, Vector2 from, Vector2 to) =>
            from.x < DoorX1 && to.x >= DoorX1 ? 0 : -1;

        public override void AfterStep(CrowdWorld w, int frame, ref Rng r)
        {
            for (int i = 0; i < w.N; i++)
            {
                Vector2 p = At(w, i);
                switch (w.Stage[i])
                {
                    case 0:
                        // a bound core turns at the mouth itself, never short of it
                        if (w.CoreBound ? CoreDone(w, i) : Reached(w, i) || p.x >= 29.2f)
                        {
                            // the core restarts from the mouth, not from wherever the crowd
                            // pressed this agent, so the doorway segment never touches the wall
                            var m = w.Goal[i];
                            w.Stage[i] = 1;
                            w.SetGoal(i, Via);
                            w.CoreFrom[i] = m; w.CoreP[i] = m;
                            w.CoreLen[i] = Mathf.Max((Via - m).magnitude, 0.001f);
                        }
                        else if (CoreDone(w, i)) w.SetGoal(i, w.Goal[i]);
                        break;
                    case 1:
                        if (p.x > DoorX1) { w.Stage[i] = 2; w.SetGoal(i, w.Final[i]); }
                        break;   // the doorway segment is never re-seated: see the class note
                    default:
                        if (w.CoreBound ? CoreDone(w, i) : p.x > ExitX)   // a bound core stops at x = ExitX
                        {
                            w.Place(i, new Vector2(r.Range(0f, 10f), r.Range(0f, 10f)));
                            w.Final[i] = new Vector2(ExitX, r.Range(3f, 7f));
                            w.Stage[i] = 0;
                            w.SetGoal(i, Mouth(w.Pos[i].y));
                        }
                        else if (CoreDone(w, i)) w.SetGoal(i, w.Goal[i]);
                        break;
                }
            }
        }

        /// <summary>Agents standing inside the partition outside the doorway: must stay 0.</summary>
        public static int WallViolations(CrowdWorld w)
        {
            int n = 0;
            for (int i = 0; i < w.N; i++)
            {
                var p = w.Pos[i];
                if (p.x > DoorX0 + 1e-3f && p.x < DoorX1 - 1e-3f && (p.y < Gap0 - 1e-3f || p.y > Gap1 + 1e-3f)) n++;
            }
            return n;
        }
    }

    /// <summary>The Surge game's street: three lanes and a run of walls, each with up to three
    /// gates, every gate the corridor's door (1.6 m in a 0.6 m wall). The crowd spawns behind the
    /// runner and heads for the far end through the open gate nearest its lane in every wall.
    /// Routes follow CorridorScene: a gate's mouth, the doorway, then the next wall, so no core
    /// segment cuts a wall; each gate is a chokepoint at the corridor door's measured rate.</summary>
    public sealed class StreetScene : CrowdScene
    {
        public const float Length = 420f, Width = 12f, FirstWall = 125f, WallStep = 28f, Half = 0.3f, Gap = 0.8f;
        public const float SpawnX0 = 2f, SpawnX1 = 100f, Finish = 395f, ExitX = 410f;
        public static readonly float[] LaneY = { 2f, 6f, 10f };
        // X open, . closed: every wall leaves at least one gate and the open ones move about;
        // wide open first, single gates later, like any runner's difficulty curve
        static readonly string[] Pattern = { "XXX", "XXX", "X.X", "XX.", ".X.", "..X", "X..", ".X.", "X..", "..X" };
        public static int Walls => Pattern.Length;
        public static float WallX(int k) => FirstWall + k * WallStep;
        public static bool Open(int k, int g) => Pattern[k][g] == 'X';
        public static int GateAt(float y) => y < 4f ? 0 : y < 8f ? 1 : 2;
        public static int WallNear(float x) => Mathf.Clamp(Mathf.RoundToInt((x - FirstWall) / WallStep), 0, Walls - 1);
        public static bool InGap(int k, float y) { int g = GateAt(y); return Open(k, g) && Mathf.Abs(y - LaneY[g]) <= Gap; }

        /// <summary>One rate per gate (wall-major); a closed gate is never crossed.</summary>
        public static float[] Kappa(float perGate)
        {
            var a = new float[Pattern.Length * 3];
            for (int k = 0; k < Pattern.Length; k++)
                for (int g = 0; g < 3; g++) a[k * 3 + g] = Open(k, g) ? perGate : 0f;
            return a;
        }

        public static int NearestOpen(int k, float y)
        {
            int best = 1; float bd = float.MaxValue;
            for (int g = 0; g < 3; g++)
            {
                float d = Mathf.Abs(LaneY[g] - y);
                if (Open(k, g) && d < bd) { bd = d; best = g; }
            }
            return best;
        }

        static Vector2 Mouth(int k, int g, float y) =>
            new Vector2(WallX(k) - Half - 0.9f, Mathf.Clamp(y, LaneY[g] - 0.3f, LaneY[g] + 0.3f));
        static Vector2 Via(int k, int g) => new Vector2(WallX(k) + Half + 0.7f, LaneY[g]);

        public StreetScene(SceneSpec s) : base(s) { }

        public override void SpawnOne(CrowdWorld w, int i, ref Rng r)
        {
            w.Pos[i] = new Vector2(r.Range(SpawnX0, SpawnX1), r.Range(0.3f, Width - 0.3f));
            w.Speed[i] = r.Range(1.2f, 2.0f);
            w.Stage[i] = 0;
            w.SetGoal(i, Mouth(0, NearestOpen(0, w.Pos[i].y), w.Pos[i].y));
        }

        public override void Constrain(CrowdWorld w)
        {
            base.Constrain(w);
            for (int i = 0; i < w.N; i++)
            {
                Vector2 p = w.Pos[i], q = w.PrevPos[i];
                int k = WallNear(p.x);
                float x0 = WallX(k) - Half, x1 = WallX(k) + Half;
                bool outside = !InGap(k, p.y);
                if (outside && p.x >= x0 && q.x < x0) p.x = x0 - 0.01f;
                else if (outside && p.x <= x1 && q.x > x1) p.x = x1 + 0.01f;
                if (p.x >= x0 && p.x <= x1)
                {
                    int g = NearestOpen(k, p.y);
                    p.y = Mathf.Clamp(p.y, LaneY[g] - Gap, LaneY[g] + Gap);
                }
                w.Pos[i] = p;
            }
        }

        public override int ChokeCrossed(CrowdWorld w, int i, Vector2 from, Vector2 to)
        {
            int k = WallNear(to.x);
            float x1 = WallX(k) + Half;
            return from.x < x1 && to.x >= x1 ? k * 3 + GateAt(to.y) : -1;
        }

        public override void AfterStep(CrowdWorld w, int frame, ref Rng r)
        {
            int last = 2 * Walls;
            for (int i = 0; i < w.N; i++)
            {
                Vector2 p = At(w, i);
                int s = w.Stage[i], k = s / 2;
                if (s >= last)
                {
                    if (CoreDone(w, i) && !Reached(w, i)) w.SetGoal(i, w.Goal[i]);
                }
                else if ((s & 1) == 0)
                {
                    // as CorridorScene: a bound core turns at the mouth itself, and the doorway
                    // segment starts from the mouth, never from wherever the crowd pressed the agent
                    if (w.CoreBound ? CoreDone(w, i) : Reached(w, i) || p.x >= WallX(k) - Half - 0.5f)
                    {
                        var m = w.Goal[i];
                        var v = Via(k, GateAt(m.y));
                        w.Stage[i] = (sbyte)(s + 1);
                        w.SetGoal(i, v);
                        w.CoreFrom[i] = m; w.CoreP[i] = m;
                        w.CoreLen[i] = Mathf.Max((v - m).magnitude, 0.001f);
                    }
                    else if (CoreDone(w, i)) w.SetGoal(i, w.Goal[i]);
                }
                else if (p.x > WallX(k) + Half)
                {
                    w.Stage[i] = (sbyte)(s + 1);
                    if (k + 1 < Walls) w.SetGoal(i, Mouth(k + 1, NearestOpen(k + 1, p.y), p.y));
                    else w.SetGoal(i, new Vector2(ExitX, Mathf.Clamp(p.y, 1f, Width - 1f)));
                }
            }
        }
    }
}
