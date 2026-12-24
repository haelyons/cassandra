"""profiles.html: what of a user's profile can be read from the MLP neurons at the end of the prompt, layer by layer and neuron by
neuron (s_decode), and the directions along which users differ (s_axes)."""

import numpy as np

from cassandra import units
from view import charts
from view.labels import ADS, named, record
from view.page import Page, listed, portion, spelled

# The age brackets the profiles give, by the midpoint users.labels makes of each.
BRACKETS = {6.0: "0 to 12", 14.5: "12 to 17", 20.5: "18 to 23", 27.0: "24 to 30", 35.5: "31 to 40"}
SPENT = (("pays_games", "game payments"), ("pays_drama", "drama payments"), ("tips_live", "live-stream tips"), ("buys", "purchases"), ("searched", "searches"))
EARLY = 22  # the first layers, after which no component holds much of the variance


def one_profile():
    """The profile of a held-out user drawn at random, in sentences."""
    pr = record("s_sample", "sample.json")["profile"]
    ads = [ADS[k[3:]] for k, v in pr.items() if k.startswith("ad_") and v == 1]
    yes, no = [w for k, w in SPENT if pr.get(k) == 1], [w for k, w in SPENT if pr.get(k) == 0]
    return (f"One held-out user drawn at random, for example, is {'female' if pr['female'] == 1 else 'male'}, aged {BRACKETS[pr['age']]}, and clicked {'ads for ' + listed(ads) if ads else 'no ads'}. "
            + (f"The profile records {listed(yes)}" + (f" and no {listed(no, 'or')}" if no else "") if yes else f"The profile records no {listed(no, 'or')}") + ".")


def profiles_page(out):
    p = Page(3)
    r, layers, best = charts.readouts()
    seen = best[best.held_out.notna()]
    gain = (seen.held_out - seen["first codes watched"]).sort_values(ascending=False)
    points, n, edge = charts.single()
    split, axes = charts.components()
    same, above = int((np.sign(n.trained) == np.sign(n.held_out)).sum()), int((n.held_out.abs() > edge).sum())
    leading = [axes[str(l)]["share"][0] for l in range(36)]
    p.nav()
    p.h1("User profile read-outs from MLP neurons")
    p.say("OneRec-8B-Pro is given the videos a user was shown, oldest first, each as three codes. The prompt leaves out the user’s profile, what Kuaishou records about them. Cassandra measured how much of it can be read from the neurons of each layer, and how much the videos alone already give. "
          "The neurons are read at the end of the prompt, where the model predicts the first of the next video’s three codes.")
    p.say(f"With the best layer taken for each label, [{spelled(int((gain > 0).sum()))} of {spelled(len(gain))} profile labels were read a little better than from the videos alone](readout). "
          f"[{portion(same, len(n)).capitalize()} of the single neurons chosen among training users follow their label in the same direction among held-out users](single). "
          f"In most of the first {EARLY} layers, [one direction holds a fifth or more of the variance across users](axes).")
    p.contents()

    p.h2("Users and profile labels", "labels")
    p.say("The users are those of RecIF, the dataset Kuaishou released with the model, and are anonymous. Cassandra used 6,000 training users, whose data trained the model, and 1,310 held-out users, whose data did not. A profile label is one thing the profile says of a user. The profile gives "
          "their gender and age bracket, the industries of the ads they clicked, and what they searched for. It also says whether they paid for games or dramas, whether and how much they tipped live streams, and "
          "whether they bought something. For training users there are also labels for what they did with their videos, the share they watched for long, liked, forwarded, followed someone from or marked as not interesting.")
    p.say(f"{one_profile()} This is not the user whose [history](codes.html#history) is shown, since Cassandra never shows a history and a profile of the same person.")

    p.h2("Linear read-outs by layer", "layers")
    p.say("For each label and each layer, Cassandra fitted a ridge regression of the label on the layer’s 12,288 neurons, over 4,800 training users. Its strength was chosen on 1,200 other training users, and it was scored on "
          "the held-out users. The comparison, the videos alone, is the same read-out without the model, from the share of a user’s videos that has each first code.")
    p.fig("Read-out scores by layer for each profile label", "readout")
    p.chart(charts.by_layer(r, layers))
    p.note("Solid lines are the read-outs of a layer and dashed lines those of the videos alone. The score is AUC for a yes-or-no label, where chance is 0.5, and Spearman’s ρ for a number, where chance is 0. "
           "What users did with their videos is recorded for training users only, so those panels have no line for held-out users.")
    lost = [named(k) for k, v in gain.items() if v <= 0]
    ahead = int((seen["predicted first code"] > seen["first codes watched"]).sum())
    middle = int(best.layer.between(14, 24).sum())
    assert seen.held_out.idxmax() == "female", "another label read best: say which in the text"
    p.say(f"Being female was the easiest label to read, though the videos alone read it nearly as well. The gain over the videos was small for every label, and largest for “{named(gain.index[0])}”. "
          f"For {listed(f'“{x}”' for x in lost)} the videos alone did as well or better. {portion(middle, len(best)).capitalize()} of the labels were read best somewhere in layers 14 to 24.")
    p.h3("Read-out scores for held-out users")
    p.table(["Profile label", "Score", "Best layer", "Neurons of that layer", "Videos alone", "Model’s prediction"],
            [[named(k), "ρ" if charts.number(k) else "AUC", int(v.layer), f"{v.held_out:.3f}", f"{v['first codes watched']:.3f}", f"{v['predicted first code']:.3f}"]
             for k, v in seen.loc[gain.index].iterrows()], numeric=("Best layer", "Neurons of that layer", "Videos alone", "Model’s prediction"))
    p.note("The best layer is the one that did best on the 1,200 training users left out of the fit. “Model’s prediction” is a read-out of the log probabilities the model gives the 8,192 first codes of the next video. "
           "Rows are in order of the gain of the neurons over the videos.")
    p.say(f"Much of what can be read from the neurons can also be read from what the model predicts. A read-out of its log probabilities for the next first code did better than the videos alone for {portion(ahead, len(seen))} of the labels.")

    p.h2("Single neurons for training and held-out users", "single")
    p.say("For each label, Cassandra took the ten neurons of any layer whose activation at the end of the prompt goes with it most among the 6,000 training users, and measured them again among the held-out users. "
          "As a floor, each label was shuffled five times among users and the strongest association of any neuron kept.")
    p.fig("Association with a profile label for training and held-out users, by neuron", "single")
    p.chart(points)
    p.note(f"Each of the {len(n)} points is one neuron and one of {n.label.nunique()} labels. The association is AUC minus 0.5 for a yes-or-no label and Spearman’s ρ for a number. The dotted diagonal is an equal association in both groups, "
           "and the dashed lines are the highest floor of any label.")
    assert n.loc[n.trained.abs().idxmax(), "label"] == "female" and 0.4 < (n.beyond_codes / n.trained).median() < 0.6, "the strongest neurons, or what the videos account for, changed: say so in the text"
    p.say(f"{portion(same, len(n)).capitalize()} of the neurons kept their direction among held-out users, and {portion(above, len(n))} stayed above the floor. The strongest go with being female. "
          "The videos account for part of this too. Among training users, the associations are about half as large once what the first codes predict of each neuron is taken out.")

    p.h2("Principal components across users by layer", "components")
    p.say("At each layer, Cassandra standardised every neuron’s activation at the end of the prompt across the training users and took the principal components. It measured the share of the variance the first three hold, "
          "and how strongly the first two correlate with being female, clicking ads for games, and the share of videos watched for long.")
    p.fig("Variance held by the first principal components, and their correlation with three profile labels", "axes")
    p.chart(split)
    p.note("The shares are on the left and the correlations on the right. A point is shown only where the correlation is among the six strongest of that component. The sign of a component is arbitrary, so the size of the correlation is shown.")
    chosen = [abs(v[0]) for l in range(36) for u, v in axes[str(l)]["units"].items() if not charts.is_control(u)]
    drawn = [abs(v[0]) for l in range(36) for u, v in axes[str(l)]["units"].items() if u in {f"L{l}.{int(np.random.default_rng(1000 + l).integers(units.WIDTH))}" for l in units.RANDOM_NEURONS}]
    close = sum(v >= np.median(chosen) for v in drawn)
    first, second = (sorted(range(a, b), key=lambda l: -leading[l])[:2] for a, b in ((8, 16), (17, EARLY)))
    p.say(f"The first component’s share is largest in layers {listed(map(str, sorted(first)))}, large in the first layers and around layer {second[0]}, and small in the last ones. In layers 11 to 16 it goes with being female, and in "
          "layers 17 to 28 with clicking ads for games. So a neuron may follow gender because many neurons of its layer vary together along one direction. "
          f"{spelled(close).capitalize()} of the {spelled(len(drawn))} neurons Cassandra drew at random {'goes' if close == 1 else 'go'} with the first component of its layer more strongly than the median of the [twelve it chose](neurons.html#chosen).")
    p.write(out)
