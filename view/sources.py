"""The work of others the pages show or cite. A diagram is not kept in this repo: fetch() downloads it from where it was published,
checks that it is the file we looked at, crops it where it is part of a page, and writes it beside the pages. Each one's licence
lets it be shown here, and its credit names the authors, the figure, the licence and what was changed."""

import hashlib
import io
import os
import urllib.request
from dataclasses import dataclass

CACHE = os.path.expanduser("~/.cache/cassandra/diagrams")
CC_BY = ("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
APACHE = ("Apache 2.0", "https://www.apache.org/licenses/LICENSE-2.0")


@dataclass(frozen=True)
class Work:
    authors: str
    year: int
    title: str
    url: str
    used: str  # what the pages take from it


@dataclass(frozen=True)
class Diagram:
    work: Work
    figure: str
    url: str
    sha256: str  # of the file at `url`
    licence: tuple[str, str]
    file: str
    alt: str
    width: int
    changes: str = "Unchanged."
    crop: tuple[int, tuple[int, int, int, int]] | None = None  # a PDF's page, from 1, and the box on it at 300 dots an inch

    def credit(self):
        return [f"Diagram: {self.work.authors} ({self.work.year}), ", (self.work.title, self.work.url), f", {self.figure}. Licence: ", self.licence, f". {self.changes}"]


def arxiv(authors, year, title, number, used):
    return Work(authors, year, title, f"https://arxiv.org/abs/{number}", used)


ONEREC = arxiv("Deng et al.", 2025, "OneRec: Unifying Retrieve and Rank with Generative Recommender and Iterative Preference Alignment", "2502.18965", "Cascades, and the first OneRec's encoder and decoder")
COURSE = Work("Google for Developers", 2025, "Recommendation Systems course: Deep neural network models", "https://developers.google.com/machine-learning/recommendation/dnn/softmax", "User and item embeddings")
SINGH = arxiv("Singh et al.", 2023, "Better Generalization with Semantic IDs: A Case Study in Ranking for Recommendations", "2306.08121", "Residual quantisation")
PLUM = arxiv("He et al.", 2025, "PLUM: Adapting Pre-trained Language Models for Industrial-scale Generative Recommendations", "2510.07784", "Recommendation as next token prediction, and embedding tables")
CARD = Work("OneRec Team", 2025, "OneRec-8B-Pro, model card", "https://huggingface.co/OpenOneRec/OneRec-8B-pro", "The model, its sizes and its training stages")
GERSTNER = arxiv("Gerstner and Schütze", 2025, "Understanding Gated Neurons in Transformers from Their Input-Output Functionality", "2505.17936", "One gated MLP neuron")
REPORT = arxiv("Zhou et al.", 2025, "OpenOneRec Technical Report", "2512.24762", "The model's codes, prompt, training stages and data, and the RecIF dataset")
RECIF = Work("OneRec Team", 2025, "OpenOneRec-RecIF, dataset", "https://huggingface.co/datasets/OpenOneRec/OpenOneRec-RecIF", "Users, histories, profiles, codes and captions, under Apache 2.0")
WORKS = [
    ONEREC, COURSE, SINGH, PLUM, CARD, GERSTNER, REPORT, RECIF,
    arxiv("Zhou et al.", 2025, "OneRec Technical Report", "2506.13695", "The OneRec that Kuaishou runs in its app, and k-means on residuals"),
    Work("Covington, Adams and Sargin", 2016, "Deep Neural Networks for YouTube Recommendations", "https://doi.org/10.1145/2959100.2959190", "A retrieval model with a user vector"),
    arxiv("Rajput et al.", 2023, "Recommender Systems with Generative Retrieval", "2305.05065", "TIGER, which recommends by writing semantic IDs"),
    arxiv("Luo et al.", 2024, "QARM: Quantitative Alignment Multi-Modal Recommendation at Kuaishou", "2411.11739", "K-means on residuals"),
    arxiv("Yang et al.", 2025, "Qwen3 Technical Report", "2505.09388", "The language model OneRec-8B-Pro starts from"),
    arxiv("Shazeer", 2020, "GLU Variants Improve Transformer", "2002.05202", "Gated MLPs"),
    arxiv("Geva et al.", 2021, "Transformer Feed-Forward Layers Are Key-Value Memories", "2012.14913", "What an MLP neuron reads and writes"),
    arxiv("Wang et al.", 2024, "Understanding Internal Representations of Recommendation Models with Sparse Autoencoders", "2411.06112", "Interpretability of recommenders"),
    arxiv("Spišák et al.", 2026, "From Knots to Knobs: Towards Steerable Collaborative Filtering Using Sparse Autoencoders", "2601.11182", "Interpretability of recommenders"),
    arxiv("Alfasi, Rzezak and Schechter", 2026, "Monosemanticity in Recommender Systems", "2606.29341", "Interpretability of recommenders"),
    arxiv("Kozaczuk et al.", 2026, "User Embeddings are Superpositions of Interpretable Behavioral Modes", "2611.08487", "Interpretability of recommenders"),
    arxiv("Luo et al.", 2026, "The Vocabulary Is Already Here: Adapting Pretrained Interpretable Features for Generative Recommendation", "2610.36763", "Interpretability of recommenders"),
]

CASCADE = Diagram(ONEREC, "Figure 1", "https://arxiv.org/html/2502.18965v1/fig1.png", "fcc7222327ac70b2587fb2035140f9912dd4d4d082686f4ab1b5a22c4e0112fd", CC_BY, "diagram-cascade.png",
                  "Two designs side by side: an encoder and a decoder that write dozens of videos from a corpus of ten billion, and a cascade of retrieval, coarse ranking and fine ranking that narrows them down", 900)
SOFTMAX = Diagram(COURSE, "Figure 3", "https://developers.google.com/machine-learning/recommendation/images/Ppd.svg", "54784bdd2d82b6d58c3f5c3fe277c2e871a6a993aee2866f012b736a13b45281", CC_BY, "diagram-softmax.svg",
                  "Features x pass through hidden layers to a vector psi of x, whose product with an item matrix V gives a probability for every item", 620)
RQVAE = Diagram(SINGH, "Figure 1", "https://arxiv.org/html/2306.08121v2/rqvae_sid_spm.png", "1a6fa6782f7e321b48c13a001de6a37284d671d1af47c30393ca94c98bceb51c", CC_BY, "diagram-semantic-id.png",
                "A vector is matched to the nearest entry of a codebook, the entry is subtracted and the remainder matched to the next codebook, four times, giving the codes 1, 4, 6 and 2", 900)
NEXT = Diagram(PLUM, "Figure 2", "https://arxiv.org/html/2510.07784v1/gen_retrieval.png", "104c7016f18e46c5fb2570576602e55f58a23d7a081af17ba04b06b30a2bd723", CC_BY, "diagram-plum.png",
               "A prompt holding a watch history as semantic IDs, with the user's region, age, gender and device, goes into a language model that writes the next item's semantic ID token by token", 680)
ENCODER = Diagram(ONEREC, "Figure 2", "https://arxiv.org/html/2502.18965v1/fig2.png", "5f74ff48a0a9ae0a498ec3f6fe995cbda41c138a8ce50ab19d21450d7c539dd5", CC_BY, "diagram-onerec.png",
                  "The first OneRec: an encoder over the user's behaviour, a decoder with cross-attention and a mixture of experts that writes sessions, and preference training from a reward model's choices", 860)
OPEN = Diagram(CARD, "overall framework", "https://huggingface.co/OpenOneRec/OneRec-8B-pro/resolve/17b594d1e6b322752d939a769a07860f7e4a0261/assets/framework.png", "428b5244d4e0d8049c2e7991995b525772334dafb9e7187f9442969b8a8b858b",
               APACHE, "diagram-openonerec.png", "A Qwen decoder reads text tokens and video tokens in one sequence. Below it, the stages of pre-training, post-training and evaluation", 860, "Shown on white.")
GATED = Diagram(GERSTNER, "Figure 6", "https://arxiv.org/pdf/2505.17936v1", "7ebae27cf6ad4de32fb81a30363c72c185dad0351b0cebed7081a25e3cea6ed5", CC_BY, "diagram-neuron.png",
                "The normalised residual stream is multiplied by an input vector and by a gate vector; the gate passes through Swish and multiplies the other, and the product scales an output vector", 760,
                "Cropped from page 12 of the PDF.", (12, (545, 270, 1935, 705)))
DIAGRAMS = [CASCADE, SOFTMAX, RQVAE, NEXT, ENCODER, OPEN, GATED]


def held(d):
    """The bytes of a diagram's file as published, from the local cache if it is there."""
    path = os.path.join(CACHE, d.sha256)
    if not os.path.exists(path):
        with urllib.request.urlopen(urllib.request.Request(d.url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
            b = r.read()
        if hashlib.sha256(b).hexdigest() != d.sha256:
            raise ValueError(f"{d.url} is not the file {d.file} was made from")
        os.makedirs(CACHE, exist_ok=True)
        with open(path, "wb") as f:
            f.write(b)
    return open(path, "rb").read()


def fetch(out):
    """Writes every diagram to `out`."""
    for d in DIAGRAMS:
        b = held(d)
        if d.crop:
            import pypdfium2

            page, box = d.crop
            png = io.BytesIO()
            pypdfium2.PdfDocument(b)[page - 1].render(scale=300 / 72).to_pil().crop(box).save(png, "PNG", optimize=True)
            b = png.getvalue()
        with open(os.path.join(out, d.file), "wb") as f:
            f.write(b)
