// The guided tour's instruments: the chapter card with its one control, the side tags, the
// X-ray of who gets PARITY's time, the measured costs, the palace gates, and the leash from a
// tagged person to their core. Laid out with explicit rects, as the rest of the HUD.
using System.Collections.Generic;
using UnityEngine;

namespace Parity
{
    public sealed partial class Hud
    {
        const float TagW = 300f;
        const int XH = 160;
        static readonly Color CardBg = new Color(0.03f, 0.04f, 0.06f, 0.94f);
        static readonly Color TryCol = new Color(0.45f, 0.95f, 0.62f);
        static readonly Color BandCol = new Color(0.84f, 0.35f, 0.10f, 0.30f);
        float FollowH => 12 * line + 2 * pad;

        // ParityDoorFlow -doorCurve, the same crowd as PalaceRefInside: MassLOD with the camera
        // on the crowd and turned away from it (bench/logs/doorflow/palace_curve.csv)
        static readonly int[] MassWatch =
        {
            8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 7993, 7958, 7868,
            7731, 7550, 7326, 7121, 6935, 6786, 6641, 6549, 6383, 6165, 5908, 5583, 5184, 4771, 4313,
            3835, 3404, 2976, 2576, 2240, 1919, 1632, 1393, 1183, 999, 836, 697, 598, 506, 411,
            338, 284, 239, 202, 167, 139, 111, 87, 75, 67, 54, 46, 37, 28, 22,
            15, 13, 13, 12, 9, 7, 6, 4, 2, 1, 1, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        };
        static readonly int[] MassAway =
        {
            8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 8000, 7994, 7971, 7915,
            7818, 7707, 7576, 7512, 7474, 7436, 7385, 7308, 7173, 6941, 6648, 6309, 5867, 5418, 4912,
            4404, 3962, 3529, 3118, 2769, 2461, 2172, 1936, 1731, 1542, 1344, 1188, 1080, 955, 848,
            764, 688, 628, 575, 532, 480, 435, 396, 370, 327, 296, 271, 243, 214, 183,
            160, 144, 122, 100, 79, 56, 39, 27, 18, 16, 11, 8, 7, 7, 7,
            7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7
        };

        static readonly string[] BaseAnim = { "12 joints", "8 joints, 1/3", "3 joints, 1/10", "frozen" };
        static readonly string[] ParAnim = { "12 joints", "8 joints", "3 joints", "frozen" };
        static readonly string[] GeoName = { "full body", "simpler body", "minimal body", "flat card" };
        static readonly string[] BodyWord = { "full body", "simpler", "minimal", "flat card" };

        /// <summary>Solid panels drawn this pass: a click on one is not a click on the crowd.</summary>
        readonly List<Rect> hits = new List<Rect>();
        Texture2D xTex;
        Color32[] xBuf;
        float xTop;

        /// <summary>A left click that no panel or control took: inspect the person under it.</summary>
        void Click(Director d)
        {
            var e = Event.current;
            if (e.type != EventType.MouseDown || e.button != 0) return;
            foreach (var r in hits) if (r.Contains(e.mousePosition)) return;
            d.TagAt(new Vector2(e.mousePosition.x * ui, Screen.height - e.mousePosition.y * ui));
            e.Use();
        }

        /// <summary>The palace chart: the band between MassLOD's two recorded curves, camera on
        /// the crowd and turned away, drawn under the lines.</summary>
        void EBand(int[] a, int[] b, int n)
        {
            Color32 c = Color.Lerp(new Color32(12, 14, 18, 255), ColBase, 0.32f);
            int count = Mathf.Min(a.Length, b.Length);
            for (int k = 0; k + 1 < count; k++)
            {
                int x0 = EX(k), x1 = EX(k + 1);
                for (int px = x0; px <= x1; px++)
                {
                    float f = x1 > x0 ? (px - x0) / (float)(x1 - x0) : 1f;
                    int y0 = EY(Mathf.Lerp(a[k], a[k + 1], f), n), y1 = EY(Mathf.Lerp(b[k], b[k + 1], f), n);
                    for (int yy = Mathf.Min(y0, y1); yy <= Mathf.Max(y0, y1); yy++) ESet(px, yy, c);
                }
            }
        }

        // -- the chapter card --------------------------------------------------------------

        string Fill(string s, Director d)
        {
            var pop = d.Par.Pops[0];
            return s.Replace("{pb}", d.Par.BudgetMs.ToString("F1"))
                    .Replace("{mb}", d.BaseSpendMs.ToString("F1"))
                    .Replace("{alloc}", d.Par.AllocMs.ToString("F1"))
                    .Replace("{pop}", (pop.Capacity + pop.Refill * pop.Window).ToString("F0"))
                    .Replace("{geo}", GeoOverBehaviour().ToString("F0"));
        }

        /// <summary>Measured: what a full body costs to draw over what a full behaviour costs to run.</summary>
        static double GeoOverBehaviour()
        {
            var th = CrowdWorld.CalibratedTheta;
            return th == null ? 0.0 : th[ParityTable.NAxes - 1, 0] / System.Math.Max(th[0, 0], 1e-9);
        }

        /// <summary>Top centre: the chapter's question, what to say, what to try, and its control.
        /// Returns the card's bottom edge.</summary>
        float Card(Director d, float w)
        {
            var t = d.Tour; var c = t.Now;
            float cw = Mathf.Min(860f, w - 2 * (TagW + 24f));
            float tw = cw - 2 * pad - 4;
            var says = new string[c.Say.Length];
            float sh = 0f;
            for (int i = 0; i < says.Length; i++)
            {
                says[i] = Fill(c.Say[i], d);
                sh += body.CalcHeight(new GUIContent(says[i]), tw) + 2;
            }
            string tr = "Try:  " + c.Try;
            float trh = tryS.CalcHeight(new GUIContent(tr), tw);
            float kh = c.Knob != Knob.None ? 30f : 0f;
            var r = new Rect((w - cw) * 0.5f, 10f, cw, pad + line + 10 + sh + 4 + trh + kh + pad);
            Box(r, CardBg);
            Box(new Rect(r.x, r.y, r.width, 3), ColPar);
            float x = r.x + pad + 2, y = r.y + pad - 1;
            GUI.Label(new Rect(x, y, tw, line + 8), c.Title, head);
            small.alignment = TextAnchor.UpperRight;
            GUI.Label(new Rect(x, y + 3, tw, line), $"{t.At + 1} / {t.Count}     N next   B back", small);
            small.alignment = TextAnchor.UpperLeft;
            y += line + 10;
            foreach (var s in says)
            {
                float lh = body.CalcHeight(new GUIContent(s), tw);
                GUI.Label(new Rect(x, y, tw, lh), s, body);
                y += lh + 2;
            }
            y += 4;
            GUI.Label(new Rect(x, y, tw, trh), tr, tryS);
            y += trh;
            if (kh > 0f) KnobRow(new Rect(x, y + 5, tw, 22), d, c.Knob);
            return r.yMax;
        }

        void KnobRow(Rect r, Director d, Knob k)
        {
            const float bw = 200f;
            var b = new Rect(r.x, r.y, bw, 22);
            var lab = new Rect(r.x + bw + 12, r.y + 3, r.width - bw - 12, line);
            var p = d.Par;
            switch (k)
            {
                case Knob.Budget:
                {
                    // starts matched to MassLOD; the first drag sets PARITY's own budget
                    bool matched = d.Budget == BudgetMode.Matched;
                    float cur = matched ? d.Par.BudgetMs : d.TargetMs;
                    GUI.Label(new Rect(r.x, r.y + 2, 250, line), matched ? $"PARITY = MassLOD  {cur:F2} ms" : $"PARITY's budget  {cur:F2} ms", mono);
                    float nv = GUI.HorizontalSlider(new Rect(r.x + 260, r.y + 5, r.width - 260 - 200, 14), cur, 0.3f, 8f);
                    if (Mathf.Abs(nv - cur) > 1e-3f) { d.Budget = BudgetMode.Absolute; d.TargetMs = nv; }
                    GUI.Label(new Rect(r.xMax - 190, r.y + 2, 190, line), $"MassLOD uses {d.BaseSpendMs:F2} ms", small);
                    break;
                }
                case Knob.Ledger:
                    if (GUI.Button(b, p.Uncapped ? "error meter: OFF" : "error meter: ON")) d.SetLedger(p.Uncapped);
                    GUI.Label(lab, p.Uncapped ? "PARITY is drifting like MassLOD: switch it back on"
                                              : $"repairs so far {p.Ledger.Restorations:N0}    over the limit now {d.ParOverNow}", small);
                    break;
                case Knob.Pops:
                    string m = d.PopLedger ? (d.SwitchCost ? "pops: bounded + cost" : "pops: bounded") : "pops: free";
                    if (GUI.Button(b, m))
                    {
                        if (!d.PopLedger) { d.PopLedger = true; d.SwitchCost = false; }
                        else if (!d.SwitchCost) d.SwitchCost = true;
                        else { d.PopLedger = false; d.SwitchCost = false; }
                    }
                    GUI.Label(lab, $"worst person, pops in 2 s:   MassLOD {d.Base.Pops[0].WorstWindow}   PARITY {p.Pops[0].WorstWindow}" +
                                   $"      (per minute: {d.Base.Pops[0].PerAgentMinute:F1} / {p.Pops[0].PerAgentMinute:F1})", small);
                    break;
                case Knob.Occlusion:
                    if (GUI.Button(b, d.Occlusion ? "occlusion: ON" : "occlusion: OFF")) d.Occlusion = !d.Occlusion;
                    GUI.Label(lab, d.Occlusion ? $"{p.Occluded[0]:N0} people hidden behind nearer ones get less body detail"
                                               : "off: body detail by distance alone", small);
                    break;
                case Knob.Rig:
                    if (GUI.Button(b, CrowdWorld.RigWeight == 1 ? "heavier skeletons (10x)" : "normal skeletons")) d.ToggleRig();
                    GUI.Label(lab, d.RemeasureIn > 0 ? "measuring the costs again ..."
                                 : CrowdWorld.RigWeight == 1 ? "skeletons: normal" : "skeletons: 10x heavier, costs measured again", small);
                    break;
                case Knob.Speed:
                    if (GUI.Button(b, $"speed {d.SimSpeed}x   (G)")) d.SimSpeed = d.SimSpeed == 1 ? 4 : d.SimSpeed == 4 ? 8 : 1;
                    GUI.Label(lab, $"{d.Par.Frame * CrowdWorld.Dt / 60f:F1} simulated minutes", small);
                    break;
            }
        }

        /// <summary>Which half is which, in the tour's clean layout.</summary>
        void SideTags(Director d, float w)
        {
            if (d.Tour.Shows(Widget.Panels)) return;
            SideTag(new Rect(12, 10, TagW, line + 14), d.CoOp ? "PARITY, player 1" : "MassLOD  (Unreal Engine 5)", d.CoOp ? ColPar : ColBase);
            SideTag(new Rect(w - TagW - 12, 10, TagW, line + 14), d.CoOp ? "PARITY, player 2" : "PARITY", ColPar);
        }

        void SideTag(Rect r, string s, Color c)
        {
            Box(r, Panel);
            Box(new Rect(r.x, r.y, 4, r.height), c);
            head.normal.textColor = c;
            GUI.Label(new Rect(r.x + 12, r.y + 3, r.width - 16, line + 8), s, head);
            head.normal.textColor = Color.white;
        }

        // -- how PARITY decides: one dot per person ----------------------------------------

        /// <summary>Time given, log scale: the dearest row at the top, a hundredth of it at the foot.</summary>
        float XV(float ms) => Mathf.Clamp01(1f + Mathf.Log10(Mathf.Max(ms, 1e-9f) / xTop) / 2f);

        static float XU(float metres) => Mathf.Clamp01((Mathf.Log10(Mathf.Max(metres, 2f)) - 0.30103f) / (2.60206f - 0.30103f));

        void XRay(Director d, float w, float h)
        {
            var p = d.Par;
            float ph = 2 * pad + line + XH + 2 + 4 * line;
            var r = new Rect(w - TraceW - 34, h - ph - 10, TraceW + 22, ph);
            Box(r, Panel);
            float x = r.x + pad, y = r.y + pad;
            GUI.Label(new Rect(x, y, r.width, line), "who gets PARITY's time: one dot per person", small);
            y += line;
            if (xTex == null)
            {
                xTex = new Texture2D(TraceW, XH, TextureFormat.RGBA32, false) { filterMode = FilterMode.Point };
                xBuf = new Color32[TraceW * XH];
            }
            if (Event.current.type == EventType.Repaint)
            {
                // the dearest row anyone holds, eased down so the scale does not jump
                float now = 1e-6f;
                for (int i = 0; i < p.N; i++) now = Mathf.Max(now, p.RowCostOf(i));
                xTop = xTop <= 0f ? now : Mathf.Max(now, Mathf.Lerp(xTop, now, 0.02f));
                var bg = new Color32(12, 14, 18, 255);
                for (int i = 0; i < xBuf.Length; i++) xBuf[i] = bg;
                var grid = new Color32(44, 48, 56, 255);
                foreach (float m in new[] { 10f, 100f })
                {
                    int gx = Mathf.RoundToInt(XU(m) * (TraceW - 1));
                    for (int yy = 0; yy < XH; yy += 3) XSet(gx, yy, grid);
                }
                for (int xx = 0; xx < TraceW; xx += 3) XSet(xx, (XH - 3) / 2, grid);
                // the quiet first, so a fresh repair is never hidden under them
                for (int pass = 0; pass < 2; pass++)
                    for (int i = 0; i < p.N; i++)
                    {
                        bool fresh = CrowdRenderer.Fresh(p, i) > 0f;
                        if ((pass == 1) != fresh) continue;
                        int px0 = Mathf.RoundToInt(XU(p.Sig[i]) * (TraceW - 3));
                        int py0 = Mathf.RoundToInt(XV(p.RowCostOf(i)) * (XH - 3));
                        Color c = fresh ? Color.white : TierCol[p.GeoV[0][i]];
                        if (!fresh && !p.InView[i]) c = new Color(c.r * 0.45f, c.g * 0.45f, c.b * 0.45f, 1f);
                        py0 += i * 7919 % 5 - 2;   // a little jitter, so a crowd on one row reads as a crowd
                        int s = fresh ? 3 : 2;
                        for (int dy = 0; dy < s; dy++) for (int dx = 0; dx < s; dx++) XSet(px0 + dx, py0 + dy, c);
                    }
                xTex.SetPixels32(xBuf);
                xTex.Apply(false);
            }
            GUI.DrawTexture(new Rect(x, y, TraceW, XH), xTex);
            GUI.Label(new Rect(x + 4, y + 1, 200, line), $"{xTop * 1000f:F1} µs per person   (log)", small);
            GUI.Label(new Rect(x + 4, y + XH - line - 1, 90, line), $"{xTop * 10f:F2} µs", small);
            GUI.Label(new Rect(x + Mathf.RoundToInt(XU(10f) * (TraceW - 1)) + 3, y + XH - line - 1, 60, line), "10 m", small);
            GUI.Label(new Rect(x + Mathf.RoundToInt(XU(100f) * (TraceW - 1)) + 3, y + XH - line - 1, 60, line), "100 m", small);
            y += XH + 2;
            GUI.Label(new Rect(x, y, TraceW, line), "near you   <-   distance from the camera   ->   far away", small);
            y += line;
            float kw = TraceW / 5f;
            for (int t = 0; t < 4; t++) Swatch(x + t * kw, y, TierCol[t], BodyWord[t]);
            Swatch(x + 4 * kw, y, Color.white, "repaired");
            y += line;
            GUI.Label(new Rect(x, y, TraceW + 10, line), $"budget {p.BudgetMs:F2} ms   used {p.AllocatableMs:F2}   decided in {p.AllocMs:F2} ms", mono);
            y += line;
            GUI.Label(new Rect(x, y, TraceW, line), "dim dots: off screen", small);
        }

        void XSet(int x, int y, Color32 c)
        {
            if (x < 0 || x >= TraceW || y < 0 || y >= XH) return;
            xBuf[y * TraceW + x] = c;
        }

        // -- where the prices come from ----------------------------------------------------

        void Costs(Director d, float w, float h)
        {
            var th = CrowdWorld.CalibratedTheta;
            if (th == null) return;
            var first = d.ThetaFirst ?? th;
            float ph = 2 * pad + line + 2 + 4 * (line + 4) + 6 + 5 * line;
            var r = new Rect(w - TraceW - 34, h - ph - 10, TraceW + 22, ph);
            Box(r, Panel);
            float x = r.x + pad, y = r.y + pad;
            GUI.Label(new Rect(x, y, r.width, line), "measured cost of full detail, per person", small);
            y += line + 2;
            float hi = 1e-6f;
            for (int ax = 0; ax < ParityTable.NAxes; ax++)
                hi = Mathf.Max(hi, (float)th[ax, 0] * 1000f, (float)first[ax, 0] * 1000f);
            float bx = x + 84, bw = TraceW - 84 - 66;
            for (int ax = 0; ax < ParityTable.NAxes; ax++)
            {
                GUI.Label(new Rect(x, y, 80, line), ParityTable.AxisNames[ax], small);
                float v = (float)th[ax, 0] * 1000f, v0 = (float)first[ax, 0] * 1000f;
                Box(new Rect(bx, y + 3, Mathf.Max(1f, bw * v / hi), line - 6), ax == 2 && v > v0 * 1.05f ? ColBase : TierCol[0]);
                if (Mathf.Abs(v - v0) > 0.05f * Mathf.Max(v0, 1e-3f)) Box(new Rect(bx + bw * v0 / hi - 1, y, 2, line), Color.white);
                GUI.Label(new Rect(bx + bw + 6, y, 66, line), $"{v,5:F2} µs", small);
                y += line + 4;
            }
            y += 2;
            GUI.Label(new Rect(x, y, TraceW, line), CrowdWorld.RigWeight == 1
                          ? "skeletons: normal    (timed on 2,000 people at start-up)"
                          : "skeletons: 10x heavier    (white tick: the normal cost)", small);
            y += line;
            AnimMix(new Rect(x, y, TraceW, line), "MassLOD animation", d.Base);
            y += line;
            AnimMix(new Rect(x, y, TraceW, line), "PARITY animation", d.Par);
            y += line;
            GUI.Label(new Rect(x, y, TraceW + 10, line), $"crowd step   MassLOD {d.Base.StepMs:F2} ms   PARITY {d.Par.StepMs:F2} ms", mono);
            y += line;
            GUI.Label(new Rect(x, y, TraceW + 10, line), $"PARITY's budget {d.Par.BudgetMs:F2} ms, used {d.Par.AllocatableMs:F2} ms", mono);
        }

        /// <summary>One crowd's animation tiers as a single bar: how many people get each.</summary>
        void AnimMix(Rect r, string label, CrowdWorld w)
        {
            GUI.Label(new Rect(r.x, r.y, 130, line), label, small);
            var n = new int[ParityTable.NTiers];
            for (int i = 0; i < w.N; i++) n[w.AnimV[0][i]]++;
            float x = r.x + 134, avail = r.width - 134;
            for (int t = 0; t < ParityTable.NTiers; t++)
            {
                float bw = n[t] / (float)Mathf.Max(w.N, 1) * avail;
                if (bw > 0.4f) Box(new Rect(x, r.y + 3, bw, line - 6), TierCol[t]);
                x += bw;
            }
        }

        // -- the palace gates --------------------------------------------------------------

        static string GatePretty(string key)
        {
            switch (key)
            {
                case "east": return "East gate";
                case "south": return "South gate";
                case "north": return "North gate";
                case "west_n": return "West gate, north";
                case "west_s": return "West gate, south";
                case "east_n": return "East gate, north";
                case "east_s": return "East gate, south";
                default: return key;
            }
        }

        /// <summary>Full detail's rate through gate g, from the calibration (-1: none).</summary>
        static float FullRate(Director d, int g)
        {
            var k = d.Spec.CoreKappa;
            return k != null && g < k.Length && k[g] > 0f ? k[g] / CrowdWorld.Dt * 60f : -1f;
        }

        static string Rate(float r) => r < 0f ? "   -" : $"{r,4:F0}";

        void Gates(Director d, float w, float h)
        {
            if (!(d.Par.Scene is PalaceScene ps)) return;
            var gates = ps.Site.Gates;
            int open = 0;
            foreach (var g in gates) if (g.Open) open++;
            float ph = 2 * pad + 2 * line + open * line + 2 * line + 6;
            var r = new Rect(w - TraceW - 34, h - ph - 10, TraceW + 22, ph);
            Box(r, Panel);
            float x = r.x + pad, y = r.y + pad;
            GUI.Label(new Rect(x, y, r.width, line), "people per minute through each gate, last minute", small);
            y += line;
            float c1 = x + 150, c2 = x + 222, c3 = x + 288;
            GUI.Label(new Rect(c1, y, 80, line), "full", small);
            GUI.Label(new Rect(c2, y, 80, line), "MassLOD", small);
            GUI.Label(new Rect(c3, y, 80, line), "PARITY", small);
            y += line;
            var white = mono.normal.textColor;
            for (int g = 0; g < gates.Length && g < Director.MaxGates; g++)
            {
                if (!gates[g].Open) continue;
                GUI.Label(new Rect(x, y, 150, line), GatePretty(gates[g].Key), small);
                GUI.Label(new Rect(c1, y, 70, line), Rate(FullRate(d, g)), mono);
                mono.normal.textColor = ColBase;
                GUI.Label(new Rect(c2, y, 70, line), Rate(d.GateRate(false, g)), mono);
                mono.normal.textColor = ColPar;
                GUI.Label(new Rect(c3, y, 70, line), Rate(d.GateRate(true, g)), mono);
                mono.normal.textColor = white;
                y += line;
            }
            y += 4;
            GUI.Label(new Rect(x, y, TraceW, line), "full: a full-detail run, which PARITY's gates are calibrated to", small);
            y += line;
            GUI.Label(new Rect(x, y, TraceW, line), $"{d.Par.Frame * CrowdWorld.Dt / 60f:F1} simulated minutes    3: fly to the next gate", small);
        }

        /// <summary>Each open gate labelled in each half with that crowd's flow through it.</summary>
        void GateLabels(Director d)
        {
            if (!(d.Par.Scene is PalaceScene ps)) return;
            var gates = ps.Site.Gates;
            for (int g = 0; g < gates.Length && g < Director.MaxGates; g++)
            {
                if (!gates[g].Open) continue;
                GateLabel(d.CamL, gates[g], d.GateRate(false, g), ColBase);
                GateLabel(d.CamR, gates[g], d.GateRate(true, g), ColPar);
            }
        }

        void GateLabel(Camera cam, PalaceSite.Gate gt, float rate, Color c)
        {
            var sp = cam.WorldToScreenPoint(new Vector3(gt.At.x, 9f, gt.At.y));
            if (sp.z <= 0f || !cam.pixelRect.Contains(sp)) return;
            float gx = sp.x / ui, gy = (Screen.height - sp.y) / ui;
            var r = new Rect(gx - 72, gy - 2 * line - 8, 144, 2 * line + 6);
            Box(r, new Color(0.02f, 0.02f, 0.03f, 0.9f));
            Box(new Rect(r.x, r.y, 3, r.height), c);
            Box(new Rect(gx - 1, r.yMax, 2, 14), c);
            GUI.Label(new Rect(r.x + 8, r.y + 2, r.width - 10, line), GatePretty(gt.Key), small);
            var prev = mono.normal.textColor;
            mono.normal.textColor = c;
            GUI.Label(new Rect(r.x + 8, r.y + 2 + line, r.width - 10, line), rate < 0f ? "no one yet" : $"{rate:F0} per minute", mono);
            mono.normal.textColor = prev;
        }

        // -- the leash: a tagged person and their core --------------------------------------

        Vector2? OnScreen(Camera cam, Vector2 p, float y)
        {
            var sp = cam.WorldToScreenPoint(new Vector3(p.x, y, p.y));
            if (sp.z <= 0f || !cam.pixelRect.Contains(sp)) return null;
            return new Vector2(sp.x / ui, (Screen.height - sp.y) / ui);
        }

        /// <summary>PARITY's half: a dotted line from the tagged person to where their core says
        /// they are (invariant 4), and a ring at the core.</summary>
        void Leash(Director d)
        {
            var p = d.Par;
            int k = d.Follow;
            if (!p.CoreBound || k >= p.N) return;
            var a = OnScreen(d.CamR, p.Pos[k], 0.15f);
            var b = OnScreen(d.CamR, p.CoreP[k], 0.15f);
            if (a == null || b == null) return;
            Vector2 va = a.Value, vb = b.Value;
            float len = (vb - va).magnitude;
            int steps = Mathf.Clamp(Mathf.RoundToInt(len / 6f), 1, 200);
            for (int s = 0; s <= steps; s += 1) Box(new Rect(Vector2.Lerp(va, vb, s / (float)steps) - Vector2.one, Vector2.one * 2.5f), Color.white);
            const float R = 7f;
            Box(new Rect(vb.x - R, vb.y - R, 2 * R, 2), ColCap);
            Box(new Rect(vb.x - R, vb.y + R - 2, 2 * R, 2), ColCap);
            Box(new Rect(vb.x - R, vb.y - R, 2, 2 * R), ColCap);
            Box(new Rect(vb.x + R - 2, vb.y - R, 2, 2 * R), ColCap);
            GUI.Label(new Rect(vb.x + R + 3, vb.y - line * 0.5f, 120, line), "plan (core)", small);
        }
    }
}
