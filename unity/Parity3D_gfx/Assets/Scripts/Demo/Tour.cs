// The guided walkthrough: N and B step through chapters, each one question an audience would
// ask, in plain words. A chapter sets the demo up for itself (set, crowd, budget, colours) and
// shows only the instruments it needs, and its card carries the one control to try, so the
// thing to touch is where everyone is already looking. Esc leaves the tour for every panel.
using UnityEngine;

namespace Parity
{
    /// <summary>What the HUD may show. Outside the tour the original instruments all show, and
    /// the tour-only ones (inspector card extras, X-ray, costs, gates) do not.</summary>
    public enum Widget { Panels, Maps, Score, Controls, Trace, Inspect, XRay, Costs, Gates, Egress, Counts }

    /// <summary>The one control a chapter's card carries.</summary>
    public enum Knob { None, Budget, Ledger, Pops, Occlusion, Rig, Speed }

    public sealed class Chapter
    {
        public string Title;
        /// <summary>Two lines to read out; {pb} PARITY's budget, {mb} MassLOD's spend, {alloc}
        /// the allocator's time, {pop} the pop bound, all live.</summary>
        public string[] Say;
        public string Try;
        public SceneKind Scene;
        public int Agents;           // 0: the set's default
        public float BudgetMs;       // > 0 absolute ms; 0 matched to MassLOD; < 0 the fraction budget
        public Look Look;
        public bool CoOp;
        public int Speed = 1;
        public Knob Knob;
        public Widget[] Show = new Widget[0];
        public System.Action<Director> Enter;
    }

    public sealed class Tour
    {
        public bool On;
        public int At;
        /// <summary>Set by N / B; Director applies the chapter between frames.</summary>
        public bool Pending;
        public Chapter Now => Chapters[At];
        public int Count => Chapters.Length;

        /// <summary>The original instruments: all of them outside the tour.</summary>
        public bool Shows(Widget w) => !On || System.Array.IndexOf(Now.Show, w) >= 0;
        /// <summary>The tour's own instruments: only in a chapter that asks for them.</summary>
        public bool Has(Widget w) => On && System.Array.IndexOf(Now.Show, w) >= 0;

        public void Go(int k) { At = Mathf.Clamp(k, 0, Count - 1); On = true; Pending = true; }
        public void Next() { if (!On) Go(0); else if (At < Count - 1) Go(At + 1); }
        public void Back() { if (On && At > 0) Go(At - 1); }

        const SceneKind Plaza = SceneKind.Plaza, Palace = SceneKind.Palace;

        public static readonly Chapter[] Chapters =
        {
            new Chapter
            {
                Title = "Two copies of one crowd",
                Say = new[]
                {
                    "Left: MassLOD, the crowd system in Unreal Engine 5. Right: PARITY. Same 6,000 people, same start, same camera.",
                    "Both save time by giving some people less detail. Work a frame: MassLOD {mb} ms, PARITY at most {pb} ms.",
                },
                Try = "F: fly in (WASD, right-drag to look).  F again: back to the orbit.  N: next.",
                Scene = Plaza, Agents = 6000, BudgetMs = 0f, Look = Look.Natural,
            },
            new Chapter
            {
                Title = "Who has drifted?",
                Say = new[]
                {
                    "Everyone is now coloured by how far their behaviour has drifted from what the full simulation would do.",
                    "Pale: fine.   Amber: close to the limit.   Red: past it.   Green flash: PARITY just put them right.",
                },
                Try = "Watch the left side turn red. The two maps show each whole crowd, including behind the camera.",
                Scene = Plaza, Agents = 6000, BudgetMs = 0f, Look = Look.Divergence,
                Show = new[] { Widget.Maps, Widget.Score },
            },
            new Chapter
            {
                Title = "Look inside one person",
                Say = new[]
                {
                    "Click anyone, on either side: the panel shows that same person in both crowds.",
                    "What each method is spending on them, how far they have drifted, and how often PARITY has repaired them.",
                },
                Try = "Click a person.   1: fly to them.   X: let go.",
                Scene = Plaza, Agents = 6000, BudgetMs = 0f, Look = Look.Divergence,
                Show = new[] { Widget.Maps, Widget.Inspect },
            },
            new Chapter
            {
                Title = "What happens when nobody is looking?",
                Say = new[]
                {
                    "Game crowds cut corners on people you can't see. Look away from this person and see what each method does.",
                    "MassLOD gives unseen people its cheapest settings and never checks on them. PARITY's limit holds wherever you look.",
                },
                Try = "2: look away.   Wait ten seconds.   1: come back and read the panel.",
                Scene = Plaza, Agents = 6000, BudgetMs = 0f, Look = Look.Divergence,
                Show = new[] { Widget.Inspect, Widget.Trace },
                Enter = d => { if (d.Follow < 0) d.Tag(); },
            },
            new Chapter
            {
                Title = "The error meter",
                Say = new[]
                {
                    "Now PARITY gets only 1.5 ms, less than MassLOD's {mb} ms, so it must use cheap stand-ins, and stand-ins drift.",
                    "But every person carries an error meter: before it reaches the limit, PARITY must spend time to repair them.",
                },
                Try = "Off: PARITY drifts like MassLOD.   On again: a wave of green repairs.   (Key: L)",
                Scene = Plaza, Agents = 6000, BudgetMs = 1.5f, Look = Look.Divergence, Knob = Knob.Ledger,
                Show = new[] { Widget.Maps, Widget.Score },
            },
            new Chapter
            {
                Title = "How PARITY decides",
                Say = new[]
                {
                    "Each dot is one person in PARITY's crowd: left is near you, right is far away; higher means more work spent on them.",
                    "PARITY puts a price on a millisecond and gives everyone the best detail worth it: all of them, every frame, in {alloc} ms.",
                },
                Try = "Drag PARITY's budget: the whole crowd re-plans at once. Dot colour is the body each person gets; white: just repaired.",
                Scene = Plaza, Agents = 6000, BudgetMs = 0f, Look = Look.Tiers, Knob = Knob.Budget,
                Show = new[] { Widget.XRay },
            },
            new Chapter
            {
                Title = "Where the prices come from",
                Say = new[]
                {
                    "Nobody typed these costs in: at start-up PARITY times its own crowd, in microseconds per person per level of detail.",
                    "Drawing a full body costs about {geo}x more than a full behaviour. PARITY prices every choice with these numbers.",
                },
                Try = "Make every skeleton 10x heavier (or K): PARITY times its crowd again and the animation price goes up.",
                Scene = Plaza, Agents = 6000, BudgetMs = 0f, Look = Look.Tiers, Knob = Knob.Rig,
                Show = new[] { Widget.Costs },
            },
            new Chapter
            {
                Title = "Doesn't changing detail make people pop?",
                Say = new[]
                {
                    "When a person's detail changes you can sometimes see them 'pop'. The worst case is one person flickering again and again.",
                    "PARITY caps it: nobody pops more than {pop} times in any 2 seconds. MassLOD has no cap. 'Free' is PARITY without its cap.",
                },
                Try = "Cycle the modes and compare the worst person on each side. The averages show too: PARITY switches more often overall.",
                Scene = Plaza, Agents = 6000, BudgetMs = 0f, Look = Look.Natural, Knob = Knob.Pops,
                Show = new[] { Widget.Score },
            },
            new Chapter
            {
                Title = "People hidden behind people",
                Say = new[]
                {
                    "Someone standing behind a nearer person doesn't need a detailed body, so PARITY works out who is hidden.",
                    "The time that saves goes to the people you can actually see.",
                },
                Try = "Switch occlusion off and on: watch PARITY's 'hidden' count and its animation and geometry bars (top right).",
                Scene = Plaza, Agents = 6000, BudgetMs = 0f, Look = Look.Tiers, Knob = Knob.Occlusion,
                Show = new[] { Widget.Panels },
            },
            new Chapter
            {
                Title = "Two players, one world",
                Say = new[]
                {
                    "Both halves now show PARITY's one crowd, seen by two players standing on opposite sides.",
                    "Each person has ONE behaviour, so both players see the same world; each player gets their own body detail.",
                },
                Try = "This is the multiplayer or VR case: one budget, two views.   N: on to the palace.",
                Scene = Plaza, Agents = 6000, BudgetMs = -1f, Look = Look.Natural, CoOp = true,
                Show = new[] { Widget.Panels },
            },
            new Chapter
            {
                Title = "Mysore Palace, Dasara night",
                Say = new[]
                {
                    "8,000 seated people get up and leave the forecourt through four open gates. Work a frame: MassLOD {mb} ms, PARITY at most {pb} ms.",
                    "Colours as before: watch the first 25 seconds as people stand up and start walking.",
                },
                Try = "Before going on, guess: how many people are still inside after 10 minutes?",
                Scene = Palace, BudgetMs = 0f, Look = Look.Divergence,
                Show = new[] { Widget.Maps, Widget.Score },
            },
            new Chapter
            {
                Title = "How many are still inside?",
                Say = new[]
                {
                    "The big numbers count people still inside; the chart compares them with a recorded full-detail run (dashed).",
                    "The orange band is where MassLOD's answer lands depending on where the camera looks. PARITY's does not move.",
                },
                Try = "Fly anywhere you like (F, WASD, right-drag) and watch the counts.",
                Scene = Palace, BudgetMs = 0f, Look = Look.Natural, Speed = 8, Knob = Knob.Speed,
                Show = new[] { Widget.Egress, Widget.Counts },
            },
            new Chapter
            {
                Title = "Why MassLOD empties the palace too fast",
                Say = new[]
                {
                    "A real crowd queues at the gates: each gate only lets so many people through a minute.",
                    "MassLOD's simplified people pass the gates as if nobody were ahead of them. PARITY keeps everyone's place in the queue.",
                },
                Try = "3: fly to each open gate in turn, and compare each crowd's flow with the full-detail figure for that gate.",
                Scene = Palace, BudgetMs = 0f, Look = Look.Natural, Speed = 8, Knob = Knob.Speed,
                Show = new[] { Widget.Gates, Widget.Counts },
            },
        };
    }
}
