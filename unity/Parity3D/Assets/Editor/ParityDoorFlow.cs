// Does where the viewer looks change the crowd's outcome? Headless, no rendering.
//
//   Unity -batchmode -nographics -projectPath <p> -executeMethod ParityDoorFlow.Run
//         -doorScene corridor|palace -doorSeeds 1,2,3 -doorFrames N -doorOut <file.csv> [-doorPilot]
//
// One camera position, two headings ("turn around"): watch = facing the crowd's way out, away =
// facing the opposite way. Per seed, stepped in lockstep from the same seed:
//   reference   MassLOD with every band and cap removed: all agents full behaviour and full
//               navigation every frame, so it cannot depend on the camera (one per seed)
//   masslod     the baseline as the demo runs it
//   parity      PARITY, budget matched each frame to its MassLOD twin's predicted spend
//   parity_off  the same with the ledger off (CrowdWorld.Uncapped)
// Outcome: corridor, people through the door (x = DoorX1, left to right) per minute after a
// 30 s warm-up; palace, people out at 5 and 10 min and by gate. -doorPilot prints step times
// only, never an outcome, so frames can be chosen before the predictions are recorded.
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;
using Parity;

public static class ParityDoorFlow
{
    sealed class Cell
    {
        public string Policy, Heading;
        public CrowdWorld W, Twin;
        public float Yaw;
        public long Passed, SurrogateFrames, NavOffFrames, Infeasible;
        public double StepMsSum, BudgetSum;
        public int Out5 = -1, Out10 = -1;
    }

    public static void Run()
    {
        var args = System.Environment.GetCommandLineArgs();
        string Arg(string k) { int i = System.Array.IndexOf(args, k); return i >= 0 && i + 1 < args.Length ? args[i + 1] : null; }
        var kind = Arg("-doorScene") == "palace" ? SceneKind.Palace : SceneKind.Corridor;
        var seeds = new List<uint>();
        foreach (var s in (Arg("-doorSeeds") ?? "1").Split(',')) seeds.Add(uint.Parse(s));
        int frames = int.Parse(Arg("-doorFrames") ?? "7200");
        string outPath = Arg("-doorOut");
        bool pilot = System.Array.IndexOf(args, "-doorPilot") >= 0;

        var spec = SceneSpec.Get(kind);
        int n = spec.DefaultAgents;
        Vector2 cam; float watch;
        if (kind == SceneKind.Corridor) { cam = new Vector2(12f, 5f); watch = 0f; }                // door at x = 30 ahead
        else { cam = spec.Focus + new Vector2(0f, -60f); watch = Mathf.PI * 0.5f; }                 // facing the seat blocks
        var table = ParityTable.Build(spec.EMax);
        int nCal = int.Parse(Arg("-doorCal") ?? "200");
        CrowdWorld.CalibrateAxes(spec, table, nCal, out double floor);
        var theta = CrowdWorld.CalibratedTheta;
        var baseTheta = CrowdWorld.MeasureAxes(spec, table, nCal, Policy.Baseline, out double baseFloor);
        string Th(double[,] t) { var sb = new StringBuilder(); for (int a = 0; a < t.GetLength(0); a++) { sb.Append(" |"); for (int j = 0; j < t.GetLength(1); j++) sb.Append($" {t[a, j] * 1000:F2}"); } return sb.ToString(); }
        Log($"calibration us/agent (axis | tiers): PARITY floor {floor * 1000:F2}{Th(theta)};  MassLOD floor {baseFloor * 1000:F2}{Th(baseTheta)}");
        Log($"{spec.Name}: N = {n}, frames {frames}, seeds {string.Join(",", seeds)}, camera ({cam.x:F0}, {cam.y:F0}), cap {spec.Cap:F2}");

        var csv = new StringBuilder("scene,seed,policy,heading,n,frames,metric,value,budget_ms,step_ms,surrogate_share,nav_off_share,infeasible_frames,restorations,gates\n");
        foreach (uint seed in seeds)
        {
            var runs = new List<Cell>();
            var refW = new CrowdWorld(Policy.Baseline, n, spec, seed, table) { Instrumented = false };
            refW.ApplyCalibration(baseFloor, baseTheta);
            var m = refW.MassLod;
            m.SimBands = new[] { 1e9f, 1e9f, 1e9f }; m.VisBands = new[] { 1e9f, 1e9f, 1e9f };
            m.SimCaps = new[] { 1 << 28, 1 << 28, 1 << 28 }; m.VisCaps = new[] { 1 << 28, 1 << 28, 1 << 28 };
            runs.Add(new Cell { Policy = "reference", Heading = "any", W = refW, Yaw = watch });
            foreach (var (heading, yaw) in new[] { ("watch", watch), ("away", watch + Mathf.PI) })
            {
                var b = new CrowdWorld(Policy.Baseline, n, spec, seed, table);
                b.ApplyCalibration(baseFloor, baseTheta);
                runs.Add(new Cell { Policy = "masslod", Heading = heading, W = b, Yaw = yaw });
                foreach (bool off in new[] { false, true })
                {
                    var p = new CrowdWorld(Policy.Parity, n, spec, seed, table) { Uncapped = off };
                    p.ApplyCalibration(floor, theta);
                    runs.Add(new Cell { Policy = off ? "parity_off" : "parity", Heading = heading, W = p, Twin = b, Yaw = yaw });
                }
            }

            const float DoorX1 = CorridorScene.DoorX1;
            int warm = kind == SceneKind.Corridor ? 1800 : 0;
            var clock = new System.Diagnostics.Stopwatch();
            for (int f = 0; f < frames; f++)
            {
                foreach (var r in runs)
                {
                    var w = r.W;
                    if (r.Twin != null) { w.MatchBudgetMs = r.Twin.PredictedSpendMs(); r.BudgetSum += w.MatchBudgetMs; }
                    clock.Restart();
                    w.Step(cam, r.Yaw, w.StepMs);
                    r.StepMsSum += clock.Elapsed.TotalMilliseconds;
                    if (w.Mode == Policy.Parity && w.Last.Infeasible) r.Infeasible++;
                    for (int i = 0; i < w.N; i++)
                    {
                        if (w.Beh[i] == 3) r.SurrogateFrames++;
                        else if (w.Nav[i] == 3) r.NavOffFrames++;
                        if (kind == SceneKind.Corridor && f >= warm && w.PrevPos[i].x < DoorX1 && w.Pos[i].x >= DoorX1) r.Passed++;
                    }
                    if (kind == SceneKind.Palace)
                    {
                        var ps = (PalaceScene)w.Scene;
                        if (f == 5 * 3600 - 1) r.Out5 = ps.Out;
                        if (f == 10 * 3600 - 1) r.Out10 = ps.Out;
                    }
                }
                if (f % 3600 == 3599) Log($"  seed {seed}: {(f + 1) / 3600} min simulated");
            }

            foreach (var r in runs)
            {
                var w = r.W;
                double stepMs = r.StepMsSum / frames, budget = r.Twin != null ? r.BudgetSum / frames : double.NaN;
                double sur = r.SurrogateFrames / (double)((long)frames * w.N), navOff = r.NavOffFrames / (double)((long)frames * w.N);
                int rest = w.Mode == Policy.Parity ? w.Ledger.Restorations : 0;
                string gates = "";
                if (kind == SceneKind.Palace) gates = string.Join(";", ((PalaceScene)w.Scene).ExitsByGate);
                Log($"  seed {seed} {r.Policy,-10} {r.Heading,-5} step {stepMs,6:F2} ms  budget {budget,6:F2} ms  " +
                    $"surrogates {100 * sur,5:F1}%  live without navigation {100 * navOff,5:F1}%  infeasible {r.Infeasible}  restorations {rest}");
                if (pilot) continue;
                void Row(string metric, double v) =>
                    csv.Append(string.Join(",", spec.Name, seed, r.Policy, r.Heading, n, frames, metric,
                        v.ToString("G6", CultureInfo.InvariantCulture), budget.ToString("F3", CultureInfo.InvariantCulture),
                        stepMs.ToString("F3", CultureInfo.InvariantCulture), sur.ToString("F4", CultureInfo.InvariantCulture), navOff.ToString("F4", CultureInfo.InvariantCulture),
                        r.Infeasible, rest, gates) + "\n");
                if (kind == SceneKind.Corridor) Row("door_per_min", r.Passed / ((frames - warm) / 3600.0));
                else { Row("out_5min", r.Out5); Row("out_10min", r.Out10); }
            }
            foreach (var r in runs) r.W.Dispose();
            if (!pilot && outPath != null) File.WriteAllText(outPath, csv.ToString());
        }
        Log(pilot ? "pilot done (step times only)" : $"done -> {outPath}");
    }

    static void Log(string s) { Debug.Log("[DoorFlow] " + s); }
}
