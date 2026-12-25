"""Stage 12 scenes: more objects than the double build's shared memory held (blocker 6), with k_post's shared-memory
capacity set to 64 contacts (engine.post_shared) so that a world with more contacts runs on its state in global
memory. The four-object GRAB scenes with the objects of many convex pieces stage 8 had to drop (a hand scooping the
apple next to the mug took 150 contacts), the phone among five more objects, and the G1 among three OMOMO objects."""
from ..datasets.scenes4 import g1_scene
from ..datasets.scenes5 import LABEL, grab_scene

HEAVY4 = {"phone": ("apple", "cup", "banana", "stapler"), "mug": ("banana", "stapler", "apple", "cubesmall")}
FIVE = ("apple", "cup", "banana", "cubesmall", "knife")


def _shared(make, ncand=None, cvq=None, shared=64, f32_flags=()):
    sc = make()
    sc.meta["post_shared"] = shared
    if f32_flags:
        sc.meta["f32_flags"] = list(f32_flags)
    if ncand:
        sc.meta["ncand"] = ncand
    if cvq:
        sc.meta["cvq"] = cvq
    return sc


def stage12():
    S = {}

    def grab(name, *a, shared=64, f32_flags=(), **kw):
        S[name] = lambda: _shared(lambda: grab_scene(name, *a, stage=12, **kw), shared=shared, f32_flags=f32_flags)

    def g1(name, *a, ncand=None, cvq=None, **kw):
        S[name] = lambda: _shared(lambda: g1_scene(name, *a, stage=12, **kw), ncand, cvq)

    for o, cl in HEAVY4.items():
        grab(f"s12_clutter4_{o}", o, clutter=cl, max_contacts=160,
             what=f"Shadow hand replays GRAB clips with {LABEL[o]} among four GRAB objects of up to 16 convex pieces "
                  "(160 contacts, 64 in shared memory)")
    # 64 dofs: k_pre's per-dof state and k_post's at 64 contacts do not fit one block together; 32 contacts do. In
    # float32 with k_post's state in shared memory below 64 contacts, nvcc's code for the force-inlined, fully unrolled
    # matvec reads addresses whose upper word is the lane number (compute-sanitizer: invalid global reads); not inlined
    # it runs clean, and the double build gives the same numbers either way
    grab("s12_clutter5_phone", "phone", clutter=FIVE, max_contacts=128, shared=32,
         f32_flags=("-DDK_INL_MATVEC=__noinline__",),
         what="Shadow hand replays GRAB clips with a phone among five more GRAB objects (128 contacts, 32 in shared memory)")
    g1("s12_g1_largebox_with_smallbox_suitcase", "largebox", extra=("smallbox", "suitcase"), max_contacts=128,
       what="G1 replays OMOMO clips with a large box, a small box and a suitcase on the floor beside it")
    # lying among the objects, the robot queues more than 64 box and mesh pairs per world for k_ccd (a queue of 256), and more than 2,048 of its 2,709 pairs can pass the broad phase (all of them kept)
    g1("s12_g1_smallbox_free_with_largebox_suitcase", "smallbox", mode="free", extra=("largebox", "suitcase"),
       max_contacts=128, ncand=4096, cvq=256, what="G1 with a small box among a large box and a suitcase; free pelvis: the robot falls among them")
    return S
