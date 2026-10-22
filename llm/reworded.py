"""The museum with memory, its situations worded in one of four styles (round 17, open-ended prompts): style 0 is the
paper's prompt word for word, then a plain paraphrase, terse notes, and the second person. Each visitor's prompts keep the
style drawn on arrival (a hash of the place and the person, so the world's own random draws are unchanged), the six
actions mean the same in every style, and unlike llm/granular.py the model's answers may differ by style: a scheduler
sees four times the contexts, and a reply at one wording says nothing exact about another.
"""
import numpy as np

from . import museum_mem as base
from .museum import N_ACT

W = 4
STYLES = (
    None,  # style 0: base.prompt
    dict(intro="This simulates a single visitor in a big museum. Choose what they do next.",
         person="The visitor is {}.",
         personas=("someone who comes here often and knows the building", "a first-time tourist who is unfamiliar with the layout",
                   "a mother or father with two small kids", "an older visitor who uses a cane and moves slowly",
                   "a teenager out with a few friends", "a guard working at the museum today"),
         alarm=("All is quiet and no alarm has gone off.", "The fire alarm is going off, but nobody can see a fire.",
                "The fire alarm is going off and there is a smell of smoke."),
         exit=("Nobody is in the way at the main exit.", "People are lining up at the main exit.",
               "A crowd is shoving at the main exit and it is blocked."),
         company=("They are here on their own.", "Their companions are right next to them.", "They can no longer see their companions."),
         memory=("Nothing special is on their mind.", "They are here for one exhibit in particular and still have not found it.",
                 "After two hours of standing they are worn out.", "Their bag, with a laptop and passport inside, is in the cloakroom.",
                 "They need to catch a train in twenty minutes.",
                 "Earlier a guard was overheard saying the fire alarm would be tested today.",
                 "Not long ago they passed the emergency exit in the side gallery.",
                 "Their phone is out of battery, so they cannot call anybody."),
         zone="Right now they are {}.",
         zones=("in a gallery a long way from any exit", "in the main hall", "in a side gallery beside an emergency exit",
                "right at the main exit"),
         question="What will they do now?"),
    dict(intro="Museum crowd simulation. One visitor; pick their next action.",
         person="Visitor: {}.",
         personas=("regular, knows the building", "first-time tourist, does not know the layout", "parent with two young children",
                   "elderly, slow, walks with a cane", "teenager with a group of friends", "museum guard on duty"),
         alarm=("Alarm: none, all calm.", "Alarm: fire alarm ringing, no sign of fire.", "Alarm: fire alarm ringing, smoke smelled."),
         exit=("Main exit: clear.", "Main exit: queue.", "Main exit: jammed, people pushing."),
         company=("Companions: none, came alone.", "Companions: beside them.", "Companions: lost sight of them."),
         memory=("On their mind: nothing in particular.", "On their mind: an exhibit they came for and have not found.",
                 "On their mind: tired after two hours on their feet.",
                 "On their mind: a bag with laptop and passport left in the cloakroom.",
                 "On their mind: a train to catch in twenty minutes.",
                 "On their mind: a guard said the alarm would be tested today.",
                 "On their mind: passed the side-gallery emergency exit a few minutes ago.",
                 "On their mind: phone battery dead, cannot call anyone."),
         zone="Location: {}.",
         zones=("gallery far from the exits", "central hall", "side gallery next to an emergency exit", "main exit"),
         question="Next action?"),
    dict(intro="Imagine you are visiting a large museum. Decide what you do next.",
         person="You are {}.",
         personas=("a regular here who knows the building well", "a tourist on your first visit, unsure of the layout",
                   "a parent looking after two young children", "an elderly visitor walking slowly with a cane",
                   "a teenager here with a group of friends", "a guard on duty in the museum"),
         alarm=("Everything around you is calm; no alarm has sounded.", "A fire alarm is ringing, though you see no sign of fire.",
                "A fire alarm is ringing and you can smell smoke."),
         exit=("The main exit is clear.", "You can see a queue at the main exit.", "The main exit is jammed with people pushing."),
         company=("You came alone.", "The people you came with are beside you.", "You have lost sight of the people you came with."),
         memory=("Nothing in particular is on your mind.", "You came to see one particular exhibit and have not found it yet.",
                 "You have been on your feet for two hours and are very tired.",
                 "You left a bag with your laptop and passport in the cloakroom.", "You have a train to catch in twenty minutes.",
                 "Earlier you overheard a guard say the fire alarm would be tested today.",
                 "A few minutes ago you walked past the emergency exit in the side gallery.",
                 "Your phone battery is dead, so you cannot call anyone."),
         zone="You are {}.",
         zones=base.ZONES,
         question="What do you do next?",
         actions=("keep looking at the exhibits", "walk to the main exit", "walk to the nearest emergency exit",
                  "look for the people you came with", "stay where you are and wait for instructions",
                  "go to the cloakroom to collect your coat and bag")),
)

for _k, _v in vars(base).items():
    if not _k.startswith("__") and _k not in ("prompt", "ctx_parts", "ctx_index", "World", "SIZES", "N_CTX"):
        globals()[_k] = _v
SIZES = tuple(base.SIZES) + (W,)
N_CTX = base.N_CTX * W
STYLE_PART = len(base.SIZES)


def ctx_parts(c):
    c = np.asarray(c)
    return tuple(base.ctx_parts(c // W)) + (c % W,)


def ctx_index(*p):
    return np.asarray(base.ctx_index(*p[:-1])) * W + np.asarray(p[-1])


def prompt(c, rot=0):
    b, w = divmod(int(c), W)
    if w == 0:
        return base.prompt(b, rot)
    s = STYLES[w]
    p, a, x, g, z, m = (int(v) for v in base.ctx_parts(b))
    acts = s.get("actions", base.ACTIONS)
    opts = "\n".join(f"{'ABCDEF'[i]}) {acts[(i + rot) % N_ACT]}" for i in range(N_ACT))
    return (f"{s['intro']}\n{s['person'].format(s['personas'][p])}\n{s['alarm'][a]}\n{s['exit'][x]}\n{s['company'][g]}\n"
            f"{s['memory'][m]}\n{s['zone'].format(s['zones'][z])}\n{s['question']}\n{opts}\nAnswer with a single letter.")


class World(base.World):
    """The museum with memory; each visitor's prompts are worded in the style of their place and generation."""

    def style(self, idx):
        return (idx * 7919 + self.gen[idx] * 104729) % W

    def context(self, step, idx=None, *a, **kw):
        ii = np.arange(self.n) if idx is None else np.atleast_1d(idx)
        return np.asarray(base.World.context(self, step, idx, *a, **kw)) * W + self.style(ii)
