"""neurons.html: twelve neurons that follow a profile label, what blind readers made of them (s_read), what edits to a history do to
them (s_battery) and which downstream neurons they move (s_reach); and a page for each of the twelve (view/neuron.py)."""

from view import charts, neuron
from view.page import PAGES, Page, listed, signed, spelled

NEURONS = 5  # the page's number


def neurons_page(r, out):
    p = Page(NEURONS)
    chart, reads = charts.blind()
    edited, m = charts.edits()
    moved, d = charts.downstream()
    p.nav()
    p.h1("Twelve neurons that follow user profile labels")
    p.say("OneRec-8B-Pro reads the videos a user was shown and predicts the next one. Cassandra picked twelve of its neurons whose activation follows a profile label, something Kuaishou records about a user or how often they did something with their videos. "
          "[For some of them a blind reader could name a theme and predict which unseen videos fire the neuron](blind). A blind reader is a Claude session given only one neuron’s data. For others neither of two readers could "
          "say what the neuron responds to.")
    p.say("On average, [taking out the videos a neuron fires for most changed it no more at the end of the prompt than taking out random ones](edits). [Scaling one neuron moved some neurons of later layers](downstream) but hardly "
          "changed the prediction of the next video.")
    p.contents()

    p.h2("Choice and descriptions of the twelve neurons", "chosen")
    p.say("The twelve are from the lists of [single neurons that go with a profile label](profiles.html#single). For each, Cassandra looked at what the users with its highest activations are shown more than others are, and picked neurons for young women alone at night, "
          "selfies about past pain, coloured contact lenses, paid games and boys’ love dramas. Some set female celebrities and selfies against shooting games, Minecraft and Eggy Party. One is from the last layer. "
          "For 600 training users, whose data trained the model, and 600 held-out users, whose data did not, Cassandra recorded each neuron at the last token of every video in the user’s history.")
    p.h3("Description, scores and profile label by neuron")
    p.table(["Neuron", "Blind reader’s description", "Score before answers", "Score after answers", "Variance between videos", "Profile label it was picked for", "Downstream neurons"],
            [[(x, neuron.file_of(x)), r.neurons.loc[x, "fires_for"], *r.scores(x), f"{r.reel['units'][x]['own']:.2f}", "{} ({})".format(*r.chosen_for(x)),
              "; ".join(f"{y}, {r.scaled(y)}" for y in r.downstream(x)) or "–"] for x in r.chosen], numeric=("Score before answers", "Score after answers", "Variance between videos"))
    p.note("L11.7632 is neuron 7632 of layer 11. The description is that of the reader who did better on the second set of videos, and the scores are the average of both readers’ balanced accuracy, before and after they saw how the first set went. Chance is 0.5. "
           "The variance between videos is that of the mean activation of each video seen three or more times, over that of all the activations at these videos. Near 1, a video moves the neuron much alike each time. Beside a label is its association with the "
           "neuron among training users, Spearman’s ρ for age, amounts and shares and AUC minus 0.5 for the rest. The downstream neurons are those moved most when the neuron is scaled at the end of the prompt or before it.")

    p.h2("Blind descriptions scored on unseen videos", "blind")
    p.say("Each reader was a Claude Opus 5.5 session without tools. It got a sheet on one neuron with the captions of the videos it fires for most and of some with middling, negative and random activations, "
          "what the profiles say on average of the tenths of users it is highest and lowest for, the results of the [edits](#edits), and videos whose first codes its output weights raise and lower most. It was told that a network recommends short videos, but not which model or neuron this was or what was expected of it.")
    p.say("The reader described what the neuron responds to. It then got the captions of 20 videos from held-out users’ histories and predicted which of them fire the neuron strongly, with at least 30% of the highest activation on the sheet, and which hardly do, with under 5%. "
          "It saw the answers, revised its description and predicted 20 more. Every neuron had two readers. "
          "Five controls, three neurons and two directions drawn at random, went through the same.")
    seen, tests = charts.seen_before()
    p.fig("Balanced accuracy of blind descriptions, by neuron", "blind")
    p.chart(chart)
    p.note("Balanced accuracy is the mean of the share right among videos that fire the neuron and among those that hardly do, over both readers. The dashed line is chance. L11.d0 and L16.d1 are the two directions. "
           f"Of the {tests} videos the readers were tested on, {spelled(seen)} had also been on their neuron’s sheet.")
    unsaid = reads[~reads.control].groupby("unit").revised_cls.apply(lambda c: (c == "cannot_tell").all())
    of = reads.groupby("control")[["a_balanced", "b_balanced"]].mean()
    assert (of.loc[False] > of.loc[True]).all(), "the controls were predicted as well as the twelve: say so in the text"
    clear = reads[~reads.control].groupby("unit").b_balanced.mean().sort_values(ascending=False)
    assert clear.index[0] == "L11.7632" and set(clear.index[1:3]) == {"L13.11069", "L12.10742"}, "other neurons were predicted best: say which in the text"
    p.say("The clearest is L11.7632, whose videos are about schools and admissions, and the readers predicted it well before they saw any answers. Clothing and outfits for L13.11069 held up on unseen videos too, as did mobile shooting games and phone sales "
          f"for L12.10742 once the readers had seen the answers. For {spelled(int(unsaid.sum()))} of the twelve both readers ended by saying they could not tell. On average the twelve were predicted better than the controls, though one control did as well as some of them.")

    p.h2("Neuron activation at the end of the prompt after edits to the history", "edits")
    p.say("Cassandra edited histories to see how far the videos a neuron fires for set its activation at the end of the prompt, where the model predicts the next video. For each neuron it took the 20 training users with the highest activation there and the 20 with the lowest. From each history "
          "it took out the 20 videos the neuron fires for most, or 20 at random. In the histories of the lowest it also replaced the last 20 videos with 20 from one of the highest, either those the neuron fires for most or others of that user.")
    p.fig("Change in each neuron at the end of the prompt after an edit to the history", "edits")
    p.chart(edited)
    p.note("Each point is a median over 40 users where videos were taken out and over 20 where they were replaced, in standard deviations of the neuron across users. The five controls are marked “at random”.")
    ours = m[~m.unit.map(charts.is_control)].pivot(index="unit", columns="edit", values="change_sd")
    assert (ours[["graft fired", "graft random"]] > 0).all().all(), "a replacement lowered a neuron: say so in the text"
    more = int((ours["graft fired"] > ours["graft random"]).sum())
    assert ours["graft fired"].mean() <= ours["graft random"].mean() and ours["drop fired"].abs().mean() < 0.1, "the videos a neuron fires for changed it more than others: say so in the text"
    p.say("On average over the twelve, taking out the videos a neuron fires for most changed it no more than taking out random ones. Both replacements raised every one of them. "
          f"The videos the neuron fires for most raised it more than the same user’s other videos did for {spelled(more)} of them, and by no more on average. "
          "So at the end of the prompt these neurons seem to follow the kind of history a user has more than the presence of the videos they fire for.")

    p.h2("Downstream neurons after scaling each of the twelve", "downstream")
    p.say("For each neuron, Cassandra took the 40 training users whose videos move it most and multiplied its activation by 0 and by 3, at the end of the prompt alone or at every token before it. "
          "It recorded every downstream neuron, those of the later layers, at the end of the prompt. The difference between the two runs, divided by three, estimates what the neuron itself contributes where the model responds linearly.")
    p.fig("Change in downstream neurons for each of the twelve", "downstream")
    p.chart(moved)
    p.note("Each point is a downstream neuron, and its change is in its own standard deviations across users. Up to 15 are shown for each neuron and place, those whose change has |t| of 4 or more over the 40 users.")
    size = d.assign(size=d.effect_sd.abs()).groupby("writer")["size"].max().sort_values()
    still = [x for x in size.index if size[x] < 0.03]
    assert size.index[-1] == "L14.1423", "another neuron moved others most: say which in the text"
    p.say(f"The largest changes by far were in neurons one layer after L14.1423, which goes with being female. {listed(sorted(still))} moved no neuron by much. L35.2096 is in the last layer, so nothing comes after it. "
          "Scaling a single neuron hardly changed the probabilities of the next video’s first code.")
    p.say(f"Blind readers also described the {spelled(len(r.readers))} downstream neurons that moved most. They read L12.10451 as firing early in any history, and L15.1154 when a video is shown again in the same history.")
    p.h3("Downstream neurons, their descriptions and scores")
    p.table(["Downstream neuron", "Moved by", "Scaled", "Change, sd", "Blind reader’s description", "Score before answers", "Score after answers"],
            [[y, (v.reads, neuron.file_of(v.reads)), r.scaled(y), signed(v.effect_sd, 3), v.fires_for, *r.scores(y)] for y, v in r.readers.iterrows()],
            numeric=("Change, sd", "Score before answers", "Score after answers"))
    p.note("The change is an estimate of what the first neuron itself contributes, in the downstream neuron’s standard deviations across users. The scores are the readers’ balanced accuracy on unseen videos, where chance is 0.5.")
    p.write(out)


def neuron_page(x, num, r, out):
    p = Page(num)
    u, scrolls = r.reel["units"][x], r.reel["scrolls"][x]
    (before, after), (label, v, measure) = r.scores(x), r.chosen_for(x)
    p.nav()
    p.h1(f"Neuron {x}")
    p.say(f"A blind reader, a Claude session given only this neuron’s data, described what it responds to as “{r.neurons.loc[x, 'fires_for']}”. The [readers’ balanced accuracy](neurons.html#blind) on unseen videos was {before} before they saw any answers and "
          f"{after} after, where chance is 0.5. The neuron was picked because its activation when OneRec-8B-Pro predicts the next video goes with the profile label “{label}” among users whose data trained the model ({measure} of {v}).")

    p.h3("Videos with the highest activation")
    neuron.shelf(p, r, u["reels"])
    p.note("The activation is the neuron’s at the video’s last token, averaged over the times the video was seen in 1,200 users’ histories, each the videos one user was shown, oldest first. RecIF is the dataset, and the English is Claude’s gloss of its captions.")
    p.h3("Videos with the highest activation among those seen three or more times")
    neuron.shelf(p, r, u["repeated"])
    p.h3("Videos with the lowest activation")
    neuron.shelf(p, r, u["opposite"])

    p.fig("Activation at the same video each time it was seen")
    p.chart(neuron.spread(u, r))
    p.note("Each tick is a video’s activation one of the times it was seen, at most 40 of them. The videos are those of the three tables above, in their order.")
    p.say(f"Among videos seen three or more times, the variance of their mean activations is {u['own']:.2f} of the variance of all their activations. Near 1, a video moves the neuron much alike each time.")

    p.fig("Activation at videos and at the end of the prompt")
    p.chart(neuron.histogram(u))
    p.note("Bars count the videos of the 1,200 histories by the activation at their last token. Each tick below them is the activation at the end of one prompt, where the model predicts the next video.")

    for pole, name, way in (("pos", "high", "or more"), ("neg", "low", "or less")):
        s = scrolls[pole]
        p.fig(f"One history with {name} activations")
        p.chart(neuron.history(x, s, r))
        p.note(f"The history is that of {'a held-out user, whose data did not train the model' if s['held_out'] else 'a training user'}. Of the 1,200 histories it has the most of the neuron’s 200 {name}est activations. {spelled(s['fired']).capitalize()} of its {len(s['acts'][x])} videos are at {signed(s['threshold'], 3)} {way}. "
               + ("Its downstream neurons are below it, each on its own scale. " if len(s["acts"]) > 1 else "") + "The diamond is the end of the prompt.")
        p.table(["Number", "Video", "Activation", "Description in English", "RecIF’s caption"],
                [[k + 1, i + 1, signed(s["acts"][x][i], 3), r.gloss(s["pids"][i]), r.caption(s["pids"][i])] for k, i in enumerate(s["spikes"])], numeric=("Video", "Activation"))
        p.note(f"The numbered videos are the {spelled(len(s['spikes']))} with the {name}est activations in this history.")

    p.fig("Mean activation by first code")
    p.chart(neuron.codes(u, r.reel))
    p.note("Each point is one of the 8,192 first codes, the first of the three that stand for a video. They are placed by t-SNE of the model’s input embeddings of them, and coloured by the neuron’s mean activation at videos with that code. "
           "Grey codes were seen fewer than five times. The ringed ones are in the table below.")
    p.say(f"Across the codes seen five or more times, a code’s mean activation correlates with the average of its ten nearest codes, by cosine of the input embeddings, at a Spearman’s ρ of {u['near_rho']:.2f}.")
    p.h3("First codes with the highest mean activation")
    p.table(["", "First code", "Mean activation", "Videos", "A video with this first code, in English", "RecIF’s caption"],
            [[i + 1, (f"<s_a_{b['a']}>", None), signed(b["mean"], 3), b["n"], r.gloss(b["pid"]), r.caption(b["pid"])] for i, b in enumerate(u["best"])], numeric=("Mean activation", "Videos"))

    ys = r.downstream(x)
    if ys:
        p.h3("Downstream neurons")
        p.table(["Neuron", "Scaled", "Change, sd", "Blind reader’s description", "Score before answers", "Score after answers", "Variance between videos", "Videos with the highest activation, in English"],
                [[y, r.scaled(y), signed(r.readers.loc[y, "effect_sd"], 3), r.readers.loc[y, "fires_for"], *r.scores(y), f"{r.reel['units'][y]['own']:.2f}",
                  " / ".join(r.gloss(v["pid"]) for v in r.reel["units"][y]["reels"][:4])] for y in ys],
                numeric=("Change, sd", "Score before answers", "Score after answers", "Variance between videos"))
        p.note(f"Neurons of later layers that move most when {x} is scaled at the end of the prompt or before it. The change is an estimate of what {x} itself contributes, in the downstream neuron’s standard deviations across users.")
    else:
        p.say("No downstream neuron was kept for this neuron, since " + ("it is in the last layer." if x.startswith("L35.") else "none moved by 0.06 standard deviations or more."))
    p.write(out)


def neuron_pages(r, out):
    for num, path in list(PAGES.items()):
        if isinstance(num, str) and num != "A.0":
            neuron_page(next(x for x in r.chosen if neuron.file_of(x) == path), num, r, out)
