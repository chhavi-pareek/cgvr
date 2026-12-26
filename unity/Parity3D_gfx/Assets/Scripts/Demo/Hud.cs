// On-screen instrumentation. Laid out with explicit rects rather than GUILayout: inside a
// narrow area GUILayout word-wraps every label, which silently ate the invariant-3 counter and
// both tier histograms the first time this ran.
//
// The numbers that matter: the allocator's own cost (it has to be worth paying), the
// invariant-3 counter (which must read 0), and the followed agent's divergence, which saws.
using UnityEngine;

namespace Parity
{
    public sealed partial class Hud : MonoBehaviour
    {
        const int TraceW = 340, TraceH = 84;
        Texture2D trace, px;
        Color32[] buf;
        GUIStyle head, small, mono, big, body, tryS, fxButton;
        Texture2D egTex;
        Color32[] egBuf;
        const int EgH = 150;
        static readonly Color ColRef = new Color(0.74f, 0.77f, 0.81f);
        // ParityDoorFlow -doorCurve: the demo's own palace crowd (world seed 1, spawn 12345,
        // 8000 agents) at full detail, people still inside every 10 s from the start
        // (bench/logs/doorflow/palace_curve.csv). Empty: not recorded.
        const int PalaceRefAgents = 8000;
        static readonly int[] PalaceRefInside =
        {
            8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 7993, 7983,
            7949, 7910, 7865, 7807, 7747, 7710, 7663, 7619, 7588, 7515, 7459, 7394, 7267, 7158, 7055,
            6937, 6845, 6724, 6597, 6492, 6356, 6237, 6097, 5961, 5834, 5719, 5597, 5472, 5337, 5216,
            5096, 4970, 4843, 4717, 4588, 4473, 4352, 4216, 4089, 3970, 3870, 3752, 3619, 3519, 3430,
            3338, 3234, 3177, 3093, 3001, 2910, 2812, 2724, 2627, 2545, 2456, 2364, 2266, 2182, 2095,
            2003, 1915, 1829, 1737, 1632, 1549, 1462, 1365, 1300, 1222, 1149, 1065, 975, 894, 812
        };
        bool styled;
        int line = 15, pad = 9;
        // panels are laid out for a 1080-line screen and scaled up on a denser one (a Retina
        // laptop is ~1850 lines), where the type would otherwise be half size
        float ui = 1f;

        static readonly Color ColBase = new Color(0.84f, 0.35f, 0.10f);
        static readonly Color ColPar = new Color(0.20f, 0.60f, 0.95f);
        static readonly Color ColOne = new Color(0.55f, 0.85f, 1.00f);
        static readonly Color ColOneBase = new Color(1.00f, 0.72f, 0.45f);
        static readonly Color ColCap = new Color(0.10f, 0.82f, 0.48f);
        static readonly Color Panel = new Color(0.04f, 0.05f, 0.07f, 0.88f);

        /// <summary>One crowd from above (a world-in-miniature view): every agent coloured against
        /// the cap, and the ground this panel's camera draws lit, so what happens behind the
        /// viewer is on screen too. Repainted ten times a second.</summary>
        sealed class Map
        {
            public Texture2D Tex;
            public Color32[] Buf;
            public int W, H, Over, Fixed;
            public float Next;
        }
        readonly Map mapL = new Map(), mapR = new Map();
        readonly Plane[] mapPlanes = new Plane[6];

        static readonly Color[] TierCol =
        {
            new Color(0.42f, 0.74f, 1.00f), new Color(0.38f, 0.85f, 0.62f),
            new Color(0.95f, 0.82f, 0.35f), new Color(0.70f, 0.70f, 0.78f),
        };

        void Awake()
        {
            trace = new Texture2D(TraceW, TraceH, TextureFormat.RGBA32, false) { filterMode = FilterMode.Point };
            buf = new Color32[TraceW * TraceH];
            px = new Texture2D(1, 1); px.SetPixel(0, 0, Color.white); px.Apply();
        }

        void Style()
        {
            if (styled) return;
            styled = true;
            int fs = Mathf.Clamp(Mathf.RoundToInt(Screen.height / ui / 78f), 10, 15);
            line = fs + 4;
            var mf = Font.CreateDynamicFontFromOSFont("Menlo", fs);
            head = new GUIStyle { fontSize = fs + 5, fontStyle = FontStyle.Bold, wordWrap = false,
                                  normal = { textColor = Color.white } };
            small = new GUIStyle { fontSize = fs - 1, wordWrap = false,
                                   normal = { textColor = new Color(0.72f, 0.74f, 0.80f) } };
            mono = new GUIStyle { fontSize = fs, wordWrap = false, font = mf,
                                  normal = { textColor = new Color(0.90f, 0.92f, 0.96f) } };
            big = new GUIStyle { fontSize = 2 * fs + 4, fontStyle = FontStyle.Bold, wordWrap = false,
                                 normal = { textColor = Color.white } };
            fxButton = new GUIStyle(GUI.skin.button) { fontSize = fs - 2, padding = new RectOffset(0, 0, 0, 0) };
            body = new GUIStyle { fontSize = fs, wordWrap = true, normal = { textColor = new Color(0.86f, 0.88f, 0.92f) } };
            tryS = new GUIStyle { fontSize = fs, fontStyle = FontStyle.Bold, wordWrap = true, normal = { textColor = TryCol } };
        }

        int PanelH => pad + line + 6 * line + 4 * (line - 3) + pad;

        void OnGUI()
        {
            var d = Director.Instance;
            if (d == null || d.Par == null || d.Base == null) return;   // mid domain reload
            if (trace == null) Awake();                                 // textures die with the reload
            float scale = Mathf.Clamp(Screen.height / 1080f, 1f, 2f);
            if (scale != ui) { ui = scale; styled = false; }
            Style();
            GUI.matrix = Matrix4x4.Scale(new Vector3(ui, ui, 1f));
            float w = Screen.width / ui, h = Screen.height / ui, half = w * 0.5f;

            hits.Clear();
            Box(new Rect(half - 1, 0, 2, h), new Color(0, 0, 0, 0.55f));
            if (d.Surge.On && d.Kind == SceneKind.Street) { SurgeHud(d, w, h, half); return; }
            if (!d.ShowHud)
            {
                GUI.Label(new Rect(12, h - line - 8, 400, line), "H: show the panels", small);
                Click(d);
                return;
            }
            var tour = d.Tour;
            float top = 10f;
            if (tour.On) { top = Card(d, w) + 8f; SideTags(d, w); }
            if (tour.Shows(Widget.Panels)) { Panels(d, half, top); top += PanelH + 8f; }
            // in the tour without the big panels the maps sit beside the card, under the side tags
            float mapY = tour.On && !tour.Shows(Widget.Panels) ? 10f + line + 20f : top;
            float mw = Mathf.Min(260f, half - 310f);
            if (mw > 150f && tour.Shows(Widget.Maps))
            {
                MiniMap(new Rect(12, mapY, mw, 200), mapL, d, d.CoOp ? d.Par : d.Base, d.CamL,
                        d.CoOp ? "PARITY, viewer 1: whole crowd" : "MassLOD: the whole crowd", d.CoOp ? ColPar : ColBase);
                MiniMap(new Rect(w - mw - 12, mapY, mw, 200), mapR, d, d.Par, d.CamR,
                        d.CoOp ? "PARITY, viewer 2: whole crowd" : "PARITY: the whole crowd", ColPar);
            }
            float ch = 9 * line + 6 * 26 + 2 * pad + 52;
            float cw = Mathf.Min(420, half - 24);
            bool controls = tour.Shows(Widget.Controls);
            if (controls) Controls(new Rect(12, h - ch - 10, cw, ch), d);
            bool egress = d.Spec.Kind == SceneKind.Palace && !d.CoOp;
            // the bottom-right corner holds one instrument at a time
            if (tour.Has(Widget.XRay)) XRay(d, w, h);
            else if (tour.Has(Widget.Costs)) Costs(d, w, h);
            else if (egress && tour.Has(Widget.Gates)) Gates(d, w, h);
            else if (egress && tour.Shows(Widget.Egress))
            {
                float eh = 2 * pad + line + EgH + 1 + line + 2 + 4 * line;
                Egress(new Rect(w - TraceW - 34, h - eh - 10, TraceW + 22, eh), d);
            }
            else if (!egress && tour.Shows(Widget.Trace)) Trace(new Rect(w - TraceW - 34, h - 196 - line, TraceW + 22, 186 + line), d);
            if (egress && tour.Has(Widget.Gates)) GateLabels(d);
            if (egress && tour.Shows(Widget.Counts) && d.EgressCount > 0)
            {
                bool maps = mw > 150f && tour.Shows(Widget.Maps);
                float by = maps ? top : Mathf.Max(top, mapY);
                float bx = maps ? 24 + mw : 12, bw = Mathf.Min(430f, half - bx - 12), bh = 3 * line + 14;
                Banner(new Rect(bx, by, bw, bh), d, Director.Inside(d.Base), ColBase, "MassLOD");
                Banner(new Rect(w - bx - bw, by, bw, bh), d, Director.Inside(d.Par), ColPar, "PARITY");
            }
            if (d.Follow >= 0 && !d.CoOp && d.Follow < d.Par.N && tour.Shows(Widget.Inspect))
            {
                Marker(d.CamL, d.Base, d.Follow, d.Cap);
                Marker(d.CamR, d.Par, d.Follow, d.Cap);
                Leash(d);
                Follow(new Rect(half - 290, top, 580, FollowH), d);
            }
            float x0 = Mathf.Max(half - 270, controls ? 12 + cw + 10 : 12), x1 = Mathf.Min(half + 270, w - TraceW - 44);
            if (x1 - x0 > 220)
            {
                var t = new Rect(x0, h - 48, x1 - x0, 42);
                Box(t, Panel);
                GUI.Label(new Rect(t.x + pad, t.y + 3, t.width - 2 * pad, line + 2), tour.On
                              ? $"{d.Spec.Title}   |   {d.Agents} agents per side   |   N next   B back   Esc all panels"
                              : $"{d.Spec.Title}   |   {d.Agents} agents per side   |   same seed, camera and set   |   N: guided tour", small);
                GUI.Label(new Rect(t.x + pad, t.y + 3 + line, t.width - 2 * pad, line + 2), d.FreeCam
                              ? $"flying at {d.FlySpeed:F0} m/s: WASD move, Q/E down/up, right-drag or arrows look, Shift x4, wheel speed, F orbit"
                              : "F fly   click: inspect   1 go to them   2 go away   P pause   C colour   L ledger   G faster   H hide", small);
                if (!d.CoOp && tour.Shows(Widget.Score))
                    Scoreboard(new Rect(x0, h - 54 - (7 * line + 2 * pad), x1 - x0, 7 * line + 2 * pad), d);
            }
            var bm = BenchmarkRunner.Instance;
            if (bm != null && bm.ShowResults && bm.Rows.Count > 0) Results(bm, w, h);
            Click(d);
        }

        /// <summary>The two policies side by side on the numbers the comparison is about.</summary>
        void Scoreboard(Rect r, Director d)
        {
            Box(r, Panel);
            float x = r.x + pad, y = r.y + pad, cw = (r.width - 2 * pad) * 0.25f;
            void Cells(string a, string b, string c, Color cb, Color cp)
            {
                GUI.Label(new Rect(x, y, 2 * cw, line), a, small);
                var prev = mono.normal.textColor;
                mono.normal.textColor = cb;
                GUI.Label(new Rect(x + 2 * cw, y, cw, line), b, mono);
                mono.normal.textColor = cp;
                GUI.Label(new Rect(x + 3 * cw, y, cw, line), c, mono);
                mono.normal.textColor = prev;
                y += line;
            }
            var white = mono.normal.textColor;
            Cells("head to head, live", "MassLOD", "PARITY", ColBase, ColPar);
            Cells("crowd step + draw, 1 s mean", $"{d.BaseFrameMs,6:F2} ms", $"{d.ParFrameMs,6:F2} ms", white, white);
            Cells($"worst drift now (cap {d.Cap:F1})", $"{d.Base.MaxDivergence(),6:F1}", $"{d.Par.MaxDivergence(),6:F2}", white, white);
            Cells("agents over the cap now", $"{d.BaseOverNow,6}", $"{d.ParOverNow,6}",
                  d.BaseOverNow > 0 ? ColBase : ColCap, d.ParOverNow > 0 ? Color.red : ColCap);
            Cells("agent-time over the cap", $"{100 * d.BaseOverShare,5:F1}%", $"{100 * d.ParOverShare,5:F1}%", white, white);
            Cells("visible pops per agent-minute", $"{d.Base.Pops[0].PerAgentMinute,6:F1}", $"{d.Par.Pops[0].PerAgentMinute,6:F1}",
                  white, white);
            GUI.Label(new Rect(x, y, r.width - 2 * pad, line),
                      d.Budget == BudgetMode.Matched ? "PARITY spends what MassLOD spends, every frame"
                                                     : $"PARITY's budget {d.Par.BudgetMs:F1} ms; MassLOD spends {d.BaseSpendMs:F1} ms", small);
        }

        static readonly string[] BaseBeh = { "every frame", "every 3rd frame", "every 10th frame", "off: rides the core" };
        static readonly string[] ParBeh = { "full (16-d)", "8-d", "4-d", "surrogate" };

        /// <summary>The tagged person in both crowds: drift so far, what each policy is doing to
        /// them now, and how often the ledger has repaired them.</summary>
        void Follow(Rect r, Director d)
        {
            Box(r, Panel);
            int k = d.Follow;
            var b = d.Base; var p = d.Par;
            float x = r.x + pad, y = r.y + pad, cw = (r.width - 2 * pad) / 7f;
            void Cells(string a, string bs, string ps, Color cb, Color cp)
            {
                GUI.Label(new Rect(x, y, 3 * cw, line), a, small);
                var prev = mono.normal.textColor;
                mono.normal.textColor = cb;
                GUI.Label(new Rect(x + 3 * cw, y, 2 * cw, line), bs, mono);
                mono.normal.textColor = cp;
                GUI.Label(new Rect(x + 5 * cw, y, 2 * cw, line), ps, mono);
                mono.normal.textColor = prev;
                y += line;
            }
            var white = mono.normal.textColor;
            float db = b.Dmeas[k], dp = p.Dmeas[k];
            GUI.Label(new Rect(x, y, r.width - 2 * pad, line), $"tagged person #{k}: the same person in both crowds", small);
            y += line;
            Cells("", "MassLOD", "PARITY", ColBase, ColPar);
            Cells($"drift so far, nats (cap {d.Cap:F1})", $"{db,6:F2}  {db / d.Cap,4:F1}x", $"{dp,6:F2}  {dp / d.Cap,4:F1}x",
                  db > d.Cap ? ColBase : ColCap, dp > d.Cap + 1e-4f ? Color.red : ColCap);
            Cells("their behaviour now", BaseBeh[b.Beh[k]], ParBeh[p.Beh[k]], white, white);
            Cells("their animation now", BaseAnim[b.AnimV[0][k]], ParAnim[p.AnimV[0][k]], white, white);
            Cells("their body now", GeoName[b.GeoV[0][k]], GeoName[p.GeoV[0][k]], white, white);
            Cells("repaired by an error ledger", "never: no ledger", $"{p.TrackedRestores} times", white, white);
            if (p.CoreBound)
                Cells("distance from their plan (the core)", "not kept", $"{p.CoreOffset(k),4:F1} m  (max 2)", white, ColCap);
            if (d.AwayLive || d.AwayDone)
            {
                string when = d.AwayLive ? $"since you looked away ({d.AwaySecs:F0} s)" : $"while you were away ({d.AwaySecs:F0} s)";
                Cells($"drift added {when}", $"+{d.AwayBase:F2}", $"+{d.AwayPar:F2}", white, white);
                Cells("  highest it reached, and repairs", $"{d.AwayPeakBase:F2}, none", $"{d.AwayPeakPar:F2}, {d.AwayRepairs}x",
                      d.AwayPeakBase > d.Cap ? ColOneBase : ColCap, d.AwayPeakPar > d.Cap + 1e-4f ? Color.red : ColCap);
            }
            else
            {
                Cells("press 2 to look away, then 1 to come back", "", "", white, white);
                y += line;
            }
            Cells("distance from the camera", $"{Dist(d.CamL, b, k),5:F0} m", $"{Dist(d.CamR, p, k),5:F0} m", white, white);
            GUI.Label(new Rect(x, y, r.width - 2 * pad, line), "1 go to them    2 go far away, looking out    T tag another    X untag", small);
        }

        static float Dist(Camera c, CrowdWorld w, int k) =>
            Vector3.Distance(c.transform.position, new Vector3(w.Pos[k].x, 1f, w.Pos[k].y));

        /// <summary>A pin over the tagged person in one panel, labelled with their drift.</summary>
        void Marker(Camera cam, CrowdWorld w, int k, float cap)
        {
            var sp = cam.WorldToScreenPoint(new Vector3(w.Pos[k].x, 2.1f, w.Pos[k].y));
            if (sp.z <= 0f || !cam.pixelRect.Contains(sp)) return;
            float gx = sp.x / ui, gy = (Screen.height - sp.y) / ui;
            float dk = w.Dmeas[k];
            var c = dk > cap + 1e-4f ? ColOneBase : ColCap;
            Box(new Rect(gx - 1.5f, gy - 34, 3, 30), c);
            Box(new Rect(gx - 5, gy - 6, 10, 10), c);
            var r = new Rect(gx - 44, gy - 34 - line - 4, 88, line + 2);
            Box(r, new Color(0.02f, 0.02f, 0.03f, 0.95f));
            var prev = mono.normal.textColor;
            mono.normal.textColor = c;
            mono.alignment = TextAnchor.MiddleCenter;
            GUI.Label(r, $"{dk:F1} nats", mono);
            mono.alignment = TextAnchor.UpperLeft;
            mono.normal.textColor = prev;
        }

        /// <summary>The benchmark sweep's table, as the CSV holds it.</summary>
        void Results(BenchmarkRunner bm, float w, float h)
        {
            float rw = Mathf.Min(760, w - 40), rh = (bm.Rows.Count + 5) * line + 2 * pad + 26;
            var r = new Rect((w - rw) * 0.5f, (h - rh) * 0.45f, rw, rh);
            Box(r, new Color(0.03f, 0.04f, 0.06f, 0.96f));
            float x = r.x + pad, y = r.y + pad;
            Title(r, "benchmark sweep: MassLOD against PARITY", Color.white);
            y += line + 6;
            GUI.Label(new Rect(x, y, rw - 2 * pad, line), bm.Note, small); y += line + 4;
            string hdr = "agents   step ms MassLOD  PARITY   alloc ms   budget met   worst drift MassLOD  PARITY";
            GUI.Label(new Rect(x, y, rw - 2 * pad, line), hdr, mono); y += line;
            foreach (var row in bm.Rows) { GUI.Label(new Rect(x, y, rw - 2 * pad, line), row, mono); y += line; }
            y += 4;
            GUI.Label(new Rect(x, y, rw - 2 * pad - 90, line), "written to " + bm.LastPath, small);
            if (GUI.Button(new Rect(r.xMax - pad - 80, r.yMax - pad - 22, 80, 22), "close")) bm.ShowResults = false;
        }

        void Panels(Director d, float half, float top)
        {
            float pw = half - 24;
            var p = d.Par; var b = d.Base;
            var popP = p.Pops[0];
            string bound = d.PopLedger ? $"bound {popP.Capacity + popP.Refill * popP.Window:F0}" : "no bound";

            var r = new Rect(12, top, pw, PanelH);
            Box(r, Panel);
            int i = 0;
            if (!d.CoOp)
            {
                Title(r, "MassLOD baseline", ColBase);
                Row(r, i++, $"crowd step {b.StepMs,7:F2} ms      tier work {d.BaseSpendMs,6:F2} ms (predicted)");
                Row(r, i++, "distance bands, frustum, per-level caps");
                Row(r, i++, "one LOD level per agent, every axis at once");
                Row(r, i++, "ticks at 1 / 3 / 10 frames: skipped frames ARE the divergence");
                RowCol(r, i++, "no error ledger: nothing ever forces a restoration", ColBase);
                Row(r, i++, $"visible pops {b.Pops[0].PerAgentMinute,5:F1}/agent-min   worst agent " +
                            $"{b.Pops[0].WorstWindow,2} in 2 s  (hysteresis, no bound)");
                Histogram(r, i, b, 0);
            }
            else
            {
                Title(r, "PARITY  -  viewer 1 of 2", ColPar);
                ParityRows(r, ref i, d, p);
                Row(r, i++, $"visible pops {popP.PerAgentMinute,5:F1}/agent-min   worst agent " +
                            $"{popP.WorstWindow,2} in 2 s  ({bound})");
                Histogram(r, i, p, 0);
            }

            r = new Rect(half + 12, top, pw, PanelH);
            Box(r, Panel);
            i = 0;
            if (!d.CoOp)
            {
                Title(r, p.Uncapped ? "PARITY  -  error ledger OFF" : "PARITY", ColPar);
                ParityRows(r, ref i, d, p);
                Row(r, i++, $"visible pops {popP.PerAgentMinute,5:F1}/agent-min   worst agent " +
                            $"{popP.WorstWindow,2} in 2 s  ({bound})" +
                            (d.Occlusion ? $"   hidden {p.Occluded[0]}" : ""));
                Histogram(r, i, p, 0);
            }
            else
            {
                var pop2 = p.Pops[1];
                Title(r, "PARITY  -  viewer 2 of 2, the same crowd", ColPar);
                Row(r, i++, "one simulation: every agent has ONE behaviour, seen by both");
                Row(r, i++, "mesh and gait detail chosen per viewer, from one budget");
                Row(r, i++, $"budget for both views {p.BudgetMs,6:F2} ms   spent {p.AllocatableMs,6:F2} ms");
                Row(r, i++, d.Occlusion ? $"hidden behind nearer agents: {p.Occluded[0]} / {p.Occluded[1]}"
                                        : "occlusion off: view salience from distance");
                Row(r, i++, $"holds released for the budget {p.HoldsReleased}");
                Row(r, i++, $"visible pops {pop2.PerAgentMinute,5:F1}/agent-min   worst agent " +
                            $"{pop2.WorstWindow,2} in 2 s  ({bound})");
                Histogram(r, i, p, 1);
            }
        }

        void ParityRows(Rect r, ref int i, Director d, CrowdWorld p)
        {
            Row(r, i++, $"crowd step {p.StepMs,7:F2} ms      allocator {p.AllocMs,6:F2} ms");
            Row(r, i++, $"tier work  {p.AllocatableMs,7:F2} ms  of budget {p.BudgetMs,6:F2} ms" +
                        $"   slack {p.Last.Slack,5:F2}");
            Row(r, i++, $"lambda {p.Last.Lambda,9:G4}   evals {p.Last.Evals,2}   fill {p.Last.FillSteps,2}" +
                        (p.Last.Infeasible ? "   INFEASIBLE" : "") + (p.Last.Forced ? "   forced" : ""));
            Row(r, i++, $"restorations {p.Ledger.Restorations,7}   this frame +{p.Promotes,3} / -{p.Demotes,3}");
            RowCol(r, i++, $"invariant 3: agents over the cap  {p.CapBreaches}" +
                           (p.Last.Starved > 0 ? $"   STARVED {p.Last.Starved}" : ""),
                   p.CapBreaches == 0 && p.Last.Starved == 0 ? ColCap : Color.red);
        }

        void Title(Rect r, string s, Color c)
        {
            head.normal.textColor = c;
            GUI.Label(new Rect(r.x + pad, r.y + pad - 3, r.width - 2 * pad, line + 6), s, head);
            head.normal.textColor = Color.white;
        }

        void Row(Rect r, int i, string s)
        {
            GUI.Label(new Rect(r.x + pad, r.y + pad + line + i * line, r.width - 2 * pad, line), s, mono);
        }

        void RowCol(Rect r, int i, string s, Color c)
        {
            var prev = mono.normal.textColor;
            mono.normal.textColor = c;
            Row(r, i, s);
            mono.normal.textColor = prev;
        }

        /// <summary>Tier mix per axis; the two view axes are the given viewer's own.</summary>
        void Histogram(Rect r, int startRow, CrowdWorld world, int viewer)
        {
            var counts = (int[,])world.Counts.Clone();
            for (int t = 0; t < ParityTable.NTiers; t++) { counts[2, t] = 0; counts[3, t] = 0; }
            for (int i = 0; i < world.N; i++) { counts[2, world.AnimV[viewer][i]]++; counts[3, world.GeoV[viewer][i]]++; }
            int bh = line - 3;
            float x0 = r.x + pad + 76, avail = r.width - 2 * pad - 80;
            for (int ax = 0; ax < ParityTable.NAxes; ax++)
            {
                float y = r.y + pad + line + (startRow + ax) * line - (line - bh) * 0.5f;
                GUI.Label(new Rect(r.x + pad, y - 1, 74, bh + 2), ParityTable.AxisNames[ax], small);
                float x = x0;
                for (int t = 0; t < ParityTable.NTiers; t++)
                {
                    float bw = counts[ax, t] / (float)Mathf.Max(world.N, 1) * avail;
                    if (bw > 0.4f) Box(new Rect(x, y, bw, bh - 2), TierCol[t]);
                    x += bw;
                }
            }
        }

        void Controls(Rect r, Director d)
        {
            Box(r, Panel);
            float x = r.x + pad, w = r.width - 2 * pad, y = r.y + pad;
            GUI.Label(new Rect(x, y, w, line), $"agents  {d.Agents}", mono); y += line;
            int n = Mathf.RoundToInt(GUI.HorizontalSlider(new Rect(x, y + 3, w, 14), d.Agents, 200, 12000) / 100) * 100;
            if (n != d.Agents) d.PendingAgents = n;
            y += line + 6;

            if (d.Budget == BudgetMode.Matched)
            {
                GUI.Label(new Rect(x, y, w, line), $"budget  = MassLOD's spend  {d.Par.BudgetMs:F2} ms", mono); y += line;
                GUI.Label(new Rect(x, y, w, line), "same milliseconds, each priced by its own measured costs", small);
            }
            else if (d.Budget == BudgetMode.Original)
            {
                GUI.Label(new Rect(x, y, w, line), $"budget  original demo + 25%  {d.Par.BudgetMs:F2} ms", mono); y += line;
                GUI.Label(new Rect(x, y, w, line), $"not matched: MassLOD spends {d.BaseSpendMs:F2} ms here", small);
            }
            else if (d.Budget == BudgetMode.Absolute)
            {
                GUI.Label(new Rect(x, y, w, line), $"budget  {d.TargetMs:F1} ms absolute", mono); y += line;
                d.TargetMs = GUI.HorizontalSlider(new Rect(x, y + 3, w, 14), d.TargetMs, 0.5f, 40f);
            }
            else
            {
                GUI.Label(new Rect(x, y, w, line), $"budget  {100 * d.BudgetFrac:F0}% of tier span" +
                                                   $"  = {d.Par.BudgetMs:F2} ms", mono); y += line;
                d.BudgetFrac = GUI.HorizontalSlider(new Rect(x, y + 3, w, 14), d.BudgetFrac, 0.02f, 1f);
            }
            y += line + 6;

            GUI.Label(new Rect(x, y, w, line), $"divergence cap  {d.Cap:F2} nats", mono); y += line;
            d.Cap = GUI.HorizontalSlider(new Rect(x, y + 3, w, 14), d.Cap, 0.5f, 20f);
            y += line + 8;

            float bw2 = (w - 18) / 4f;
            if (GUI.Button(new Rect(x, y, bw2, 22), d.Paused ? "resume" : "pause")) d.Paused = !d.Paused;
            if (GUI.Button(new Rect(x + bw2 + 6, y, bw2, 22), d.FreeCam ? "orbit (F)" : d.Orbit ? "hold cam" : "orbit"))
            {
                if (d.FreeCam) { d.SetFreeCam(false); d.Orbit = true; }
                else d.Orbit = !d.Orbit;
            }
            if (GUI.Button(new Rect(x + 2 * (bw2 + 6), y, bw2, 22), LookName(d.Look)))
                d.Look = (Look)(((int)d.Look + 1) % 3);
            string[] bud = { "bud: match", "bud: %", "bud: ms", "bud: original" };
            if (GUI.Button(new Rect(x + 3 * (bw2 + 6), y, bw2, 22), bud[(int)d.Budget]))
                d.Budget = (BudgetMode)(((int)d.Budget + 1) % 4);
            y += 26;
            float bw3 = (w - 12) / 3f;
            string[] sets = { "plaza", "concourse", "corridor", "palace" };
            float bw4 = (w - 18) / 4f;
            for (int k = 0; k < sets.Length; k++)
            {
                bool cur = (int)d.Kind == k;
                if (GUI.Button(new Rect(x + k * (bw4 + 6), y, bw4, 22), cur ? $"[ {sets[k]} ]" : sets[k]) && !cur)
                    d.PendingScene = k;
            }
            y += 26;
            if (GUI.Button(new Rect(x, y, bw3, 22), d.Shadows ? "shadows on" : "shadows off"))
            {
                d.Shadows = !d.Shadows;
                d.PendingRestage = true;
            }
            if (GUI.Button(new Rect(x + bw3 + 6, y, bw3, 22), d.Post ? "bloom + tone on" : "bloom + tone off"))
                d.Post = !d.Post;
            if (GUI.Button(new Rect(x + 2 * (bw3 + 6), y, bw3, 22), d.ViewAware ? "LOD: by view" : "LOD: uniform"))
            {
                d.ViewAware = !d.ViewAware;
                d.PendingRestage = true;   // a different table: full product vs pruned
            }
            y += 26;
            float bw5 = (w - 5 * 4) / 5f;
            for (int k = 0; k < Gfx.Names.Length; k++)
                if (GUI.Button(new Rect(x + k * (bw5 + 5), y, bw5, 22), Gfx.On((Fx)k) ? $"[{k + 5} {Gfx.Names[k]}]" : $"{k + 5} {Gfx.Names[k]}", fxButton))
                    Gfx.Toggle((Fx)k);
            y += 26;
            if (GUI.Button(new Rect(x, y, bw3, 22), d.CoOp ? "co-op: 2 views" : "compare"))
                d.PendingCoOp = true;
            string pops = d.PopLedger ? (d.SwitchCost ? "pops: bound + cost" : "pops: bounded") : "pops: free";
            if (GUI.Button(new Rect(x + bw3 + 6, y, bw3, 22), pops))
            {
                // free -> bounded -> bounded + switching cost -> free
                if (!d.PopLedger) { d.PopLedger = true; d.SwitchCost = false; }
                else if (!d.SwitchCost) d.SwitchCost = true;
                else { d.PopLedger = false; d.SwitchCost = false; }
            }
            if (GUI.Button(new Rect(x + 2 * (bw3 + 6), y, bw3, 22), d.Occlusion ? "occlusion on" : "occlusion off"))
                d.Occlusion = !d.Occlusion;
            y += 26;
            // off: PARITY's allocator runs without the cap and drifts like MassLOD; back on, every
            // agent past the cap has no headroom and is restored at once, whatever the budget
            if (GUI.Button(new Rect(x, y, bw3, 22), d.Par.Uncapped ? "ledger: OFF" : "ledger: on"))
                d.SetLedger(d.Par.Uncapped);
            GUI.Label(new Rect(x + bw3 + 10, y + 3, w - bw3 - 10, line),
                      d.Par.Uncapped ? "PARITY drifts like MassLOD: turn on to repair" : "turn off to let PARITY drift, on to repair",
                      small);
            y += 26;
            if (d.GeoMs != null)
            {
                var g = d.GeoMs;
                GUI.Label(new Rect(x, y, w, line),
                          $"mesh cost    {g[0] * 1000,5:F2} {g[1] * 1000,5:F2} {g[2] * 1000,5:F2} {g[3] * 1000,5:F2} us/agent", mono);
                y += line;
                if (d.GeoQ != null)
                {
                    var q = d.GeoQ;
                    GUI.Label(new Rect(x, y, w, line),
                              $"mesh quality {q[0],5:F2} {q[1],5:F2} {q[2],5:F2} {q[3],5:F2}  pixel judge", mono);
                    y += line;
                }
                y += 4;
            }
            var bm = BenchmarkRunner.Instance;
            if (bm != null && GUI.Button(new Rect(x, y, w, 22),
                    bm.Running ? $"benchmarking  {bm.Progress}" : "run benchmark sweep -> CSV"))
                bm.Begin();
        }

        static string LookName(Look l)
        {
            switch (l)
            {
                case Look.Divergence: return "col: limit";
                case Look.Tiers: return "col: tier";
                default: return "col: people";
            }
        }

        void Trace(Rect r, Director d)
        {
            Box(r, Panel);
            float x = r.x + pad, y = r.y + pad;
            GUI.Label(new Rect(x, y, r.width, line), "accumulated divergence, log scale", small);
            y += line;

            float hi = Mathf.Max(d.Cap * 1.6f, 1e-3f);
            for (int i = 0; i < d.TraceBase.Length; i++) if (d.TraceBase[i] > hi) hi = d.TraceBase[i];

            for (int i = 0; i < buf.Length; i++) buf[i] = new Color32(12, 14, 18, 255);
            Dashed(d.Cap, hi, ColCap);
            Plot(d.TraceBase, d.TraceHead, hi, ColBase);
            Plot(d.TracePar, d.TraceHead, hi, ColPar);
            Plot(d.TraceOne, d.TraceHead, hi, ColOne);
            Plot(d.TraceOneBase, d.TraceHead, hi, ColOneBase);
            if (Event.current.type == EventType.Repaint) { trace.SetPixels32(buf); trace.Apply(false); }
            GUI.DrawTexture(new Rect(x, y, TraceW, TraceH), trace);
            y += TraceH + 4;

            Key(x, y, ColBase, $"baseline max {d.Base.MaxDivergence(),7:F1}   unbounded"); y += line;
            Key(x, y, ColPar, $"PARITY max   {d.Par.MaxDivergence(),7:F2}   cap {d.Cap:F2}"); y += line;
            Key(x, y, ColOne, $"one person   {d.Par.TrackedD,7:F2}   restored {d.Par.TrackedRestores}x"); y += line;
            Key(x, y, ColOneBase, $"same, MassLOD {d.Base.Dmeas[d.Par.Tracked],6:F2}   never restored");
        }

        void MiniMap(Rect area, Map m, Director d, CrowdWorld w, Camera cam, string title, Color tc)
        {
            var size = d.Spec.Size;
            float inner = area.width - 2 * pad;
            float s = Mathf.Min(inner / size.x, area.height / size.y);
            float gw = size.x * s, gh = size.y * s;
            int tw = Mathf.Clamp(Mathf.RoundToInt(gw), 8, 512), th = Mathf.Clamp(Mathf.RoundToInt(gh), 8, 512);
            if (m.Tex == null || m.W != tw || m.H != th)
            {
                m.Tex = new Texture2D(tw, th, TextureFormat.RGBA32, false)
                        { filterMode = FilterMode.Bilinear, wrapMode = TextureWrapMode.Clamp };
                m.Buf = new Color32[tw * th];
                m.W = tw; m.H = th; m.Next = 0f;
            }
            if (Event.current.type == EventType.Repaint && Time.realtimeSinceStartup >= m.Next)
            {
                m.Next = Time.realtimeSinceStartup + 0.1f;
                PaintMap(m, w, cam, size, d.Cap);
            }

            var r = new Rect(area.x, area.y, inner + 2 * pad, pad + line + 4 + gh + 4 + 3 * line + pad);
            Box(r, Panel);
            float x = r.x + pad, y = r.y + pad - 2;
            var prev = mono.normal.textColor;
            mono.normal.textColor = tc;
            GUI.Label(new Rect(x, y, inner, line), title, mono);
            mono.normal.textColor = prev;
            y += line + 6;
            GUI.DrawTexture(new Rect(x + (inner - gw) * 0.5f, y, gw, gh), m.Tex);
            y += gh + 4;
            float kw = inner / 4f;
            Swatch(x, y, CrowdRenderer.Calm, "under");
            Swatch(x + kw, y, CrowdRenderer.Near, "near");
            Swatch(x + 2 * kw, y, CrowdRenderer.Over, "over");
            Swatch(x + 3 * kw, y, CrowdRenderer.Fixed, "fixed");
            y += line;
            GUI.Label(new Rect(x, y, inner, line), w.Mode == Policy.Parity
                          ? $"{m.Over} over the cap   {m.Fixed} fixed in 1.5 s"
                          : $"{m.Over} over the cap   never fixed", small);
            y += line;
            GUI.Label(new Rect(x, y, inner, line), "lit ground: what this camera draws", small);
        }

        void Swatch(float x, float y, Color c, string s)
        {
            Box(new Rect(x, y + 4, 9, 9), c);
            GUI.Label(new Rect(x + 13, y, 60, line), s, small);
        }

        void PaintMap(Map m, CrowdWorld w, Camera cam, Vector2 size, float cap)
        {
            int W = m.W, H = m.H;
            var b = m.Buf;
            // the renderer's own cull test (CrowdRenderer.Draw): ground drawn by this camera is lit
            GeometryUtility.CalculateFrustumPlanes(cam, mapPlanes);
            var dark = new Color32(14, 16, 22, 255);
            var lit = new Color32(48, 56, 72, 255);
            for (int y = 0; y < H; y++)
            {
                float wz = (y + 0.5f) / H * size.y;
                for (int x = 0; x < W; x++)
                {
                    var q = new Vector3((x + 0.5f) / W * size.x, 0.9f, wz);
                    bool seen = true;
                    for (int f = 0; f < 6 && seen; f++) seen = mapPlanes[f].GetDistanceToPoint(q) >= -1.2f;
                    b[y * W + x] = seen ? lit : dark;
                }
            }
            // the quiet agents first, so red and green are never hidden under slate
            m.Over = 0; m.Fixed = 0;
            for (int pass = 0; pass < 2; pass++)
                for (int i = 0; i < w.N; i++)
                {
                    bool over = w.Dmeas[i] > cap + 1e-4f;
                    float fresh = CrowdRenderer.Fresh(w, i);
                    bool loud = over || fresh > 0f;
                    if (pass == 0)
                    {
                        if (over) m.Over++;
                        if (fresh > 0f) m.Fixed++;
                        if (loud) continue;
                    }
                    else if (!loud) continue;
                    Color32 c = CrowdRenderer.LimitColour(w.Dmeas[i] / (cap + 1e-4f), fresh);
                    int px = (int)(w.Pos[i].x / size.x * W), py = (int)(w.Pos[i].y / size.y * H);
                    for (int dy = 0; dy < 2; dy++)
                        for (int dx = 0; dx < 2; dx++)
                        {
                            int xx = px + dx, yy = py + dy;
                            if (xx >= 0 && xx < W && yy >= 0 && yy < H) b[yy * W + xx] = c;
                        }
                }
            var cp = cam.transform.position;
            int cx = (int)(cp.x / size.x * W), cy = (int)(cp.z / size.y * H);
            for (int dy = -2; dy <= 2; dy++)
                for (int dx = -2; dx <= 2; dx++)
                {
                    int xx = cx + dx, yy = cy + dy;
                    if (xx >= 0 && xx < W && yy >= 0 && yy < H) b[yy * W + xx] = new Color32(255, 255, 255, 255);
                }
            m.Tex.SetPixels32(b);
            m.Tex.Apply(false);
        }

        // -- palace egress: the outcome a digital twin is for ------------------------------

        static float RefAt(Director d, float seconds)
        {
            var r = PalaceRefInside;
            if (r.Length == 0 || d.Agents != PalaceRefAgents) return -1f;
            float k = seconds / 10f;
            int i = Mathf.Clamp((int)k, 0, r.Length - 1), j = Mathf.Min(i + 1, r.Length - 1);
            return Mathf.Lerp(r[i], r[j], Mathf.Clamp01(k - i));
        }

        static string Off(int inside, float rf)
        {
            if (rf < 0f) return "";
            float e = (inside - rf) / Mathf.Max(rf, 1f);
            return Mathf.Abs(e) < 0.005f ? "matches it" : $"{Mathf.Abs(e) * 100f:F0}% too {(e < 0f ? "few" : "many")}";
        }

        /// <summary>One crowd's headline: how many people it says are still inside, and how far
        /// that is from the full-detail crowd at the same moment.</summary>
        void Banner(Rect r, Director d, int inside, Color c, string who)
        {
            Box(r, Panel);
            Box(new Rect(r.x, r.y, 4, r.height), c);
            float t = d.Par.Frame * CrowdWorld.Dt, rf = RefAt(d, t);
            GUI.Label(new Rect(r.x + pad + 4, r.y + 4, r.width, 2 * line), $"{inside:N0} still inside", big);
            string sub = rf < 0f
                ? $"{who} at {t / 60f:F1} min   (no full-detail recording for {d.Agents} agents)"
                : $"{who} at {t / 60f:F1} min   full-detail crowd: {rf:N0}   {Off(inside, rf)}";
            GUI.Label(new Rect(r.x + pad + 4, r.y + 8 + 2 * line, r.width, line), sub, small);
        }

        void Egress(Rect r, Director d)
        {
            Box(r, Panel);
            float x = r.x + pad, y = r.y + pad;
            GUI.Label(new Rect(x, y, r.width, line), d.SimSpeed > 1 ? $"people still inside the forecourt   (running {d.SimSpeed}x, G)"
                                                                     : "people still inside the forecourt   (G: run faster)", small);
            y += line;
            if (egTex == null)
            {
                egTex = new Texture2D(TraceW, EgH, TextureFormat.RGBA32, false) { filterMode = FilterMode.Point };
                egBuf = new Color32[TraceW * EgH];
            }
            int n = Mathf.Max(d.Agents, 1);
            var bg = new Color32(12, 14, 18, 255);
            for (int i = 0; i < egBuf.Length; i++) egBuf[i] = bg;
            var grid = new Color32(44, 48, 56, 255);
            for (int m = 5; m < 15; m += 5) { int gx = EX(m * 6f); for (int yy = 0; yy < EgH; yy += 3) ESet(gx, yy, grid); }
            for (int xx = 0; xx < TraceW; xx += 3) ESet(xx, EY(n * 0.5f, n), grid);
            bool hasRef = PalaceRefInside.Length > 0 && d.Agents == PalaceRefAgents;
            if (hasRef) EBand(MassWatch, MassAway, n);
            if (hasRef) ELine(PalaceRefInside, PalaceRefInside.Length, n, ColRef, true);
            ELine(d.InsideBase, d.EgressCount, n, ColBase, false);
            ELine(d.InsidePar, d.EgressCount, n, ColPar, false);
            float t = d.Par.Frame * CrowdWorld.Dt;
            int nowX = EX(t / 10f);
            for (int yy = 0; yy < EgH; yy += 2) ESet(nowX, yy, new Color32(210, 214, 220, 255));
            if (Event.current.type == EventType.Repaint) { egTex.SetPixels32(egBuf); egTex.Apply(false); }
            GUI.DrawTexture(new Rect(x, y, TraceW, EgH), egTex);
            GUI.Label(new Rect(x + 4, y + 1, 90, line), $"{n:N0}", small);
            GUI.Label(new Rect(x + 4, y + EgH - line - 1, 90, line), "0", small);
            y += EgH + 1;
            for (int m = 0; m <= 15; m += 5)
                GUI.Label(new Rect(x + EX(m * 6f) - (m == 15 ? 40 : m == 0 ? 0 : 4), y, 60, line), m == 15 ? "15 min" : m.ToString(), small);
            y += line + 2;
            float rf = RefAt(d, t);
            int ib = Director.Inside(d.Base), ip = Director.Inside(d.Par);
            EKey(x, y, ColRef, true, hasRef ? $"full-detail crowd  {rf,6:N0}   (recorded)" : "full-detail crowd: not recorded here"); y += line;
            EKey(x, y, ColBase, false, $"MassLOD            {ib,6:N0}   {Off(ib, rf)}"); y += line;
            EKey(x, y, ColPar, false, $"PARITY             {ip,6:N0}   {Off(ip, rf)}"); y += line;
            if (hasRef)
            {
                float k = Mathf.Clamp(t / 10f, 0f, MassWatch.Length - 1);
                int i0 = (int)k, i1 = Mathf.Min(i0 + 1, MassWatch.Length - 1);
                float mwv = Mathf.Lerp(MassWatch[i0], MassWatch[i1], k - i0), mav = Mathf.Lerp(MassAway[i0], MassAway[i1], k - i0);
                Box(new Rect(x, y + 3, 10, 9), BandCol);
                GUI.Label(new Rect(x + 16, y, TraceW, line), $"MassLOD, camera on / away: {Mathf.Min(mwv, mav):N0} to {Mathf.Max(mwv, mav):N0}", small);
            }
        }

        void EKey(float x, float y, Color c, bool dashed, string s)
        {
            if (dashed) { Box(new Rect(x, y + 6, 4, 3), c); Box(new Rect(x + 6, y + 6, 4, 3), c); }
            else Box(new Rect(x, y + 6, 10, 3), c);
            GUI.Label(new Rect(x + 16, y, TraceW, line), s, mono);
        }

        static int EX(float sample) => Mathf.RoundToInt(sample / (Director.EgressSamples - 1f) * (TraceW - 1));
        static int EY(float v, int n) => Mathf.Clamp(Mathf.RoundToInt(v / n * (EgH - 1)), 0, EgH - 1);

        void ESet(int x, int y, Color32 c)
        {
            if (x < 0 || x >= TraceW || y < 0 || y >= EgH) return;
            egBuf[y * TraceW + x] = c;
        }

        /// <summary>A 2 px polyline through the first count samples; dashed in 4 px steps.</summary>
        void ELine(int[] s, int count, int n, Color c, bool dashed)
        {
            Color32 cc = c;
            for (int k = 0; k + 1 < count; k++)
            {
                int x0 = EX(k), x1 = EX(k + 1);
                float y0 = EY(s[k], n), y1 = EY(s[k + 1], n);
                int prev = Mathf.RoundToInt(y0);
                for (int px = x0; px <= x1; px++)
                {
                    if (dashed && (px / 4) % 2 == 1) { prev = Mathf.RoundToInt(Mathf.Lerp(y0, y1, x1 > x0 ? (px - x0) / (float)(x1 - x0) : 1f)); continue; }
                    int py = Mathf.RoundToInt(Mathf.Lerp(y0, y1, x1 > x0 ? (px - x0) / (float)(x1 - x0) : 1f));
                    for (int yy = Mathf.Min(prev, py); yy <= Mathf.Max(prev, py); yy++) { ESet(px, yy, cc); ESet(px, yy + 1, cc); }
                    prev = py;
                }
            }
        }

        void Key(float x, float y, Color c, string s)
        {
            Box(new Rect(x, y + 5, 9, 4), c);
            var prev = mono.normal.textColor;
            mono.normal.textColor = c;
            GUI.Label(new Rect(x + 14, y, TraceW, line), s, mono);
            mono.normal.textColor = prev;
        }

        void Plot(float[] series, int headIdx, float hi, Color c)
        {
            int prevY = -1;
            for (int x = 0; x < TraceW; x++)
            {
                int k = (headIdx + 1 + Mathf.FloorToInt(x * (series.Length - 1f) / (TraceW - 1f))) % series.Length;
                int y = Y(series[k], hi);
                if (prevY >= 0) for (int yy = Mathf.Min(prevY, y); yy <= Mathf.Max(prevY, y); yy++) Set(x, yy, c);
                else Set(x, y, c);
                prevY = y;
            }
        }

        static int ClampY(int y) => Mathf.Clamp(y, 0, TraceH - 1);

        int Y(float v, float hi)
        {
            float lo = 1e-2f;
            return ClampY(Mathf.RoundToInt(Mathf.Log10(Mathf.Max(v, lo) / lo) / Mathf.Log10(hi / lo) * (TraceH - 1)));
        }

        void Dashed(float value, float hi, Color c)
        {
            int y = Y(value, hi);
            for (int x = 0; x < TraceW; x += 5) { Set(x, y, c); Set(x + 1, y, c); }
        }

        void Set(int x, int y, Color c)
        {
            if (x < 0 || x >= TraceW || y < 0 || y >= TraceH) return;
            buf[y * TraceW + x] = c;
        }

        void Box(Rect r, Color c)
        {
            var prev = GUI.color; GUI.color = c;
            GUI.DrawTexture(r, px); GUI.color = prev;
            // a solid panel: a click on it is not a click on the crowd
            if (c.a > 0.8f && r.width > 60f && r.height > 30f) hits.Add(r);
        }
    }
}
