"""index.html: why Cassandra was done and what it found, the pages that show it, and a few of their figures."""

from view import charts
from view.labels import RUNS
from view.page import HEADINGS, HOLDS, PAGES, Page, listed

SHOWN = ["open", "nextitem", "single", "steer", "blind", "edits"]  # the figures the index lifts from their pages, by key, in its opening's order
# Where the sections went that the index held when it was one page, by their anchors.
MOVED = {"sA": "codes.html#captions", "sB": "codes.html#next-video", "sC": "profiles.html#layers", "sD": "profiles.html#single", "sE": "steering.html#moved", "sF": "profiles.html#components",
         "sG": "neurons.html#edits", "sH": "neurons.html#blind", "sI": "neurons.html#downstream", **{s: f"runs.html#{s}" for s in RUNS}}


def site_map(p):
    """Every page with its sections, each a link, and the page of each of the twelve neurons."""
    p.h2("Site map", "site-map")
    neurons = [(n, f) for n, f in PAGES.items() if isinstance(n, str) and n != "A.0"]
    rows = [[str(n), (HEADINGS[f], f), p.barred([(text, f"{f}#{anchor}") for text, anchor in HOLDS[f]])] for n, f in PAGES.items() if isinstance(n, int) and n or n == "A.0"]
    rows.append([f"{neurons[0][0]} to {neurons[-1][0]}", ("The twelve neurons, a page each", f"{PAGES[5]}#chosen"), p.barred([(HEADINGS[f].removeprefix("Neuron "), f) for _, f in neurons])])
    p.table(["Page", "Title", "Sections"], rows)


def untested(best):
    """What of the claim overheard the profiles cannot test, since s_decode reads a label only with enough users on each side."""
    missing = [w for k, w in (("search_stakes", "gambling"), ("search_debt", "debt")) if k not in best.index]
    return f"Too few users had searched for {listed(missing, 'or')} to test {'those' if len(missing) > 1 else 'that'}. " if missing else ""


def index(out):
    p = Page(0)
    _, _, best = charts.readouts()
    gain = best.held_out - best["first codes watched"]
    assert (gain[["pays_games", "tips_live", "search_distress"]] > 0).all(), "a label the opening names is read no better than from the videos"
    reads, _ = charts.described()
    assert reads[~reads.control].groupby("unit").revised_cls.apply(lambda c: (c == "cannot_tell").all()).sum() == 5, "the opening says for how many neither reader could say"
    p.h1("User representations in a short-video recommender")
    # The author's own words, from the README, with two words put in where they were missing.
    p.say("At IASEAI '26 in Paris I overheard a (possibly ex?) YouTube employee say that no one does interpretability on their recommender models, but that if they did, they'd be able to catch \"a compulsive gambler on the upcycle of a "
          "manic binge\" by their representation signature. I seem to remember her point being a broader one about evaluations for recommenders, but it seems quite intuitive that in order for large recommender models to effectively "
          "recommend content, they would learn sophisticated representations of human emotions.")
    p.lead(("Recommender architectures and OneRec-8B-Pro", "model.html"))
    p.say("These tests (conducted autonomously by Claude Opus 5.5) are on OneRec-8B-Pro, a Qwen architecture language model (re)trained with a new token structure to encode recommender preferences. Kuaishou, a Chinese "
          "short-video platform, released it openly. Most deployed recommenders [retrieve candidates and rank them in stages](cascade), with [an embedding for each item and one vector for the user](softmax). Here there's no such vector - "
          "[the model reads the videos a user was shown and writes the next one as tokens](open), so whatever it represents about a person has to be in its activations.")
    p.lead(("Semantic IDs and next video prediction", "codes.html"))
    p.say("What the model reads is a user's history, the videos they were shown in order, each as a semantic ID of three codes made from its caption. [It reads these codes as the right videos](codebook) for the dataset released with it, though hardly at all for a later one with other codes. For about half of the held-out users "
          "(those whose data didn't train it), [their own history made their next video likelier than any of nine other histories did](nextitem), where chance is one in ten.")
    p.lead(("User profile read-outs", "profiles.html"))
    p.say("Kuaishou records a profile of each user, with their gender, age bracket, ads clicked, payments, live-stream tips and searches. It isn't in the prompt, so these tests compare what can be read from the neurons with what the "
          "videos alone give. [With the best layer taken for each, most of these labels can be read a little better from the neurons than from the videos](readout), though for gender nearly all of it is already in which videos someone was shown. "
          "[Single neurons that follow a label among users whose data trained the model mostly follow it among held-out users too](single).")
    p.lead(("Steering along profile labels", "steering.html"))
    p.say("[Adding the average difference between a label's users and the others to the neurons of every layer shifts the prediction toward the videos those users are shown](steer), though the amount of probability that moves is small. "
          "Moving the neurons as far in a random direction doesn't do this, and moving one layer does little.")
    p.lead(("Twelve neurons", "neurons.html"))
    p.say("Twelve of these neurons were then read one by one. For some, [a Claude session given only the neuron's data could name a theme and predict which unseen videos fire it](blind) - schools and admissions, clothing and "
          "outfits, mobile shooting games and phone sales. For five of the twelve neither of two sessions could say. When the model comes to predict the next video, though, [the same neurons seem to follow the whole history](edits), as taking out the videos they fire "
          "for changes them on average no more than taking out random ones.")
    p.say("As for the gambler, the profiles do record payments for games and tips on live streams, and both can be read a little better from the neurons than from the videos, while searches about distress come through only weakly. "
          f"{untested(best)}The closest to an emotion among the twelve is probably [L35.2096](reels-L35-2096.html), which goes weakly with those distress searches and has its strongest negative activations on videos about relationships and "
          "break-ups. Nothing in the data records a mood or a diagnosis, so these tests can't say if the claim holds. It would probably take following the same person over time, as a profile is one snapshot.")
    site_map(p)
    p.h2("Selected figures", "figures")
    p.say("See full results on linked pages.")
    for key in SHOWN:
        p.lift(key)
    p.moved = MOVED
    p.write(out)
