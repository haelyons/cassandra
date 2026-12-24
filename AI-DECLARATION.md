---
version: "0.1.2"
level: auto
---
This format is based on [AI-DECLARATION.md](https://ai-declaration.md/en/0.1.2).

## Notes
- The author set the question and its direction: the model to study, what to look for in it, which results to
  follow further, and how the results are shown.
- Claude Code designed and ran the experiments on Lambda Cloud machines, wrote all of the code
  and the commit messages, and chose the methods, asking the author at a few points (access to the gated
  dataset, the page's wording, making the Space public).
- The neuron labels in the dataset (s_read, s_labels) were written by Claude in bare sessions without tools,
  from plain recorded data, and are scored against videos those sessions did not see.
- The English glosses of the platform's Chinese captions, on the page of semantic IDs (view/codes.py) and on the pages of
  single neurons (scripts/s_gloss.py), are Claude's translations.
- The pages are laid out as the author's Styx pages are, and written by the skill made from the author's corrections to
  those. GPT-6.3 Astra drafted the text from facts Claude had checked, and Claude edited it. The first paragraph of the
  first page, and the first sentence of the second, are the author's.
- The diagrams of other models are by the authors named beneath each.
