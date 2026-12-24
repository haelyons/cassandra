"""steering.html: the prediction of the next video after the neurons are moved toward a profile label's users (s_steer)."""

from view import charts
from view.labels import named
from view.page import Page, listed, portion, spelled


def steering_page(out):
    p = Page(4)
    chart, t = charts.steered()
    every, one = (t[(t.scope == s) & (t.move == "label")] for s in ("every layer", "best layer"))
    labels = t.label.nunique()
    along, back = (int((every[every.k == k].toward_label * k > 0).sum()) for k in (1, -1))
    assert along == back == labels, "a label's move did not go its way: say so in the text"
    p.nav()
    p.h1("Steering along user profile labels")
    p.say("OneRec-8B-Pro reads the videos a user was shown and predicts the next one. A profile label is one thing Kuaishou’s profile says of a user, such as having paid for games. [Adding the average difference between a label’s users and the others "
          "to the neurons of every layer shifted the prediction toward the videos those users are shown](steer). Moving the neurons as far in random directions did not.")

    p.h2("Next video prediction after moving neurons toward a label’s users", "moved")
    p.say(f"Cassandra took the {spelled(labels)} labels that [read best](profiles.html#layers) among held-out users, those with an AUC of 0.6 or a Spearman’s ρ of 0.1 and more. For each, it took the average activations of the training users who have the label, "
          "whose data trained the model, and subtracted the averages of those who do not. For a label that is a number, these were the users above its median and the rest. For 300 held-out users, whose data did not train the model, "
          "k times this difference was added to the neurons at the end of the prompt, "
          "where the model predicts the first of the next video’s three codes. It was added at the layer where the label reads best, or at every layer. "
          "As a control, a random direction of the same length was added at each layer.")
    p.say("The score is Spearman’s ρ, over first codes, between the average change in a code’s log probability and how much more often the label’s users are shown videos with it than the others are.")
    p.fig("Shift of the predicted first codes toward a label’s users, by size of the move", "steer")
    p.chart(chart)
    p.note("Each line is one label and one sign of k. At a ρ of 0 there is no shift toward the label’s codes. k was −1, −½, ½ and 1. Only codes of at least one in 10,000 of the training users’ videos are counted.")
    top = every[every.k == 1].set_index("label")
    assert top.toward_label.idxmax() == "female", "another label moved most: say which in the text"
    fell = top.index[top.mass_on_label_codes < 0]
    assert len(fell), "every label's codes gained: leave out the last sentence"
    moved, base = top.loc["female", ["mass_on_label_codes", "base_mass_on_label_codes"]]
    p.say(f"With every layer moved, {portion(along, labels)} of the labels shifted the prediction their way, and the other way when k was negative. The shift was strongest for being female. The random moves gave no such shift. "
          "Moving one layer gave little or no shift toward the label’s codes. At that layer even a random move a thousandth as long changes the prediction by about as much, "
          "which fits rounding in the model’s 16-bit arithmetic.")
    p.say(f"The amount of probability that moved was small even with every layer. For being female it was about {moved * 100:.0f} percentage point, onto the 200 first codes most typical of those users, which held {base * 100:.0f}% before. For {listed(f'“{named(x)}”' for x in fell)} these codes lost a little.")
    p.write(out)
