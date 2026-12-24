"""codes.html: one user's history as the model reads it, and two checks made before reading a neuron: whether the model reads
semantic IDs as their videos (s_codebook), and whether a user's history predicts their next video (s_nextitem)."""

from view import charts
from view.labels import record
from view.page import Page, portion, spelled

# English glosses, by hand, of the descriptions of the videos of s_sample's run: by semantic ID, and for a predicted first
# code, of the video shown for it.
GLOSS = {
    "<|sid_begin|><s_a_5135><s_b_3846><s_c_6239><|sid_end|>": 'a young man in black under dim light; text: "sunny days are for meeting, rainy days for missing you"',
    "<|sid_begin|><s_a_2180><s_b_3767><s_c_3204><|sid_end|>": "a woman showing her outfits in an office, a corridor and a stairwell",
    "<|sid_begin|><s_a_134><s_b_7082><s_c_5642><|sid_end|>": '"the streamer\'s trousers got wet": a close-up of ankles, as a joke',
    "<|sid_begin|><s_a_176><s_b_4717><s_c_3083><|sid_end|>": "a woman's selfie, her changing feelings, missing the past",
    "<|sid_begin|><s_a_1409><s_b_4173><s_c_1647><|sid_end|>": "a boy's feelings for his mother as he grows up",
    "<|sid_begin|><s_a_3607><s_b_2405><s_c_7452><|sid_end|>": "a young man alone on a snowy city street at night",
    "<|sid_begin|><s_a_5006><s_b_6846><s_c_2880><|sid_end|>": "a playful, cute selfie of a young woman",
    "<s_a_3607>": "a man in period costume, lost in thought on a quiet street at night",
    "<s_a_176>": "a young woman between dreams and reality, missing the past",
    "<s_a_1409>": "two friends growing up together",
    "<s_a_7084>": "a young woman showing her outfit in her bedroom",
    "<s_a_1901>": "a young woman sharing her longing for love, and her disappointment",
}


def gloss(code):
    if code not in GLOSS:
        raise KeyError(f"no gloss for {code}: write one for s_sample's run")
    return GLOSS[code]


def codes_page(out):
    p = Page(2)
    s = record("s_sample", "sample.json")
    chart, captions = charts.captions()
    nexts, users, (by_history, by_video) = charts.next_videos()
    n = int(captions.captions.iloc[0])
    p.nav()
    p.h1("Semantic IDs and next video prediction")
    p.say("OneRec-8B-Pro reads the videos a user was shown and predicts the next one. Before reading any neuron, Cassandra checked that it reads the codes as videos and that a user’s history says something about what comes next. "
          "[Captions were likeliest after their own video’s semantic ID](codebook), the three codes that stand for it. For "
          f"{portion(by_history, 1)} of the users, [their own history made their next video likelier than any of nine other users’ histories did](nextitem). A history is the videos a user was shown, oldest first.")
    p.contents()

    p.h2("One user’s history and the model’s prediction", "history")
    p.say("The prompt is a fixed system line, then the semantic IDs of the last 512 videos the user was shown, or of all of them if there are fewer, then a line that asks for the next videos. "
          f"One held-out user, whose data did not train the model, was shown {s['videos']} videos.")
    short = lambda c: c.removeprefix("<|sid_begin|>").removesuffix("<|sid_end|>")  # noqa: E731
    p.h3(f"Last {spelled(len(s['history']))} videos in one held-out user’s history")
    p.table(["Semantic ID", "Description in English", "RecIF’s caption"], [[(short(h["code"]), None), gloss(h["code"]), h["description"]] for h in s["history"]])
    p.say("The model answers in codes, one token at a time. Cassandra reads the probability it gives each of the 8,192 possible first codes, the first of the next video’s three.")
    p.h3("Likeliest first codes for the same user’s next video")
    p.table(["First code", "Probability", "A video with this first code, in English", "RecIF’s caption"],
            [[(q["first_code"], None), f"{q['p']:.3f}", gloss(q["first_code"]), q["description"]] for q in s["predicted"]], numeric=("Probability",))
    p.note("RecIF is the dataset Kuaishou released with the model, and the English is Claude’s gloss of its captions.")
    mine = {h["code"].split("><")[1] for h in s["history"]}
    hits, k = sum(q["first_code"].strip("<>") in mine for q in s["predicted"]), len(s["predicted"])
    p.say(f"{spelled(hits).capitalize()} of these {spelled(k)} {'is a first code' if hits == 1 else 'are first codes'} of videos among the user’s last {spelled(len(s['history']))}. "
          f"The video they were in fact shown next was {gloss(s['next']['code'])}, and its first code is {'' if any(q['next_is_it'] for q in s['predicted']) else 'not '}among the {spelled(k)}.")

    p.h2("Caption likelihood after a video’s semantic ID", "captions")
    p.say(f"For each of {n} videos, Cassandra compared how likely the model finds its caption after its own semantic ID and after those of nine other videos. This was done for RecIF, the dataset released with the model, "
          "and for Explorer, a later dataset whose codes come from another tokeniser. The caption, or its first 120 characters, was asked for in three ways, as in the benchmark, in the model card and in pre-training. "
          "In a fourth, the last two codes were taken from another video.")
    p.fig("Captions likeliest after their own video’s semantic ID, by dataset and prompt", "codebook")
    p.chart(chart)
    p.note(f"Each point is a share of {n} captions. The dashed line is chance, one in ten.")
    whole, first = (captions[(captions.dataset == "RecIF") & ((captions.form == charts.FORMS["recif, own a only"]) == own)].share.min() for own in (False, True))
    p.say(f"With RecIF, {portion(whole, 1)} of the captions were likeliest after their own video’s semantic ID, whichever of the three prompts was used, and {'nearly as many' if whole - first < 0.1 else 'fewer'} were when only the first code was right. "
          "With Explorer the share was close to chance, if a little above it with the benchmark prompt. Since the first code carries so much, the later pages read the prediction at that code. "
          "Explorer has timestamps, which RecIF lacks, but the model does not read its codes as videos.")

    p.h2("Next video likelihood by user history", "next-video")
    p.say(f"Cassandra took {users} held-out users in groups of ten. For each user, it ranked the ten histories by how likely each made that user’s next video, and the ten next videos "
          "by how likely each was after that user’s own history.")
    p.fig("Rank of the user’s own history, and of their own next video, among ten", "nextitem")
    p.chart(nexts)
    p.note(f"The histories are on the left and the next videos on the right. Each bar is a share of the {users} users. The dashed line is chance, one in ten.")
    p.say(f"The user’s own history came first for {portion(by_history, 1)} of the users, and their own next video for {'more than a third' if 1 / 3 < by_video < 0.4 else portion(by_video, 1)} of them. Both are well above chance.")
    p.write(out)
