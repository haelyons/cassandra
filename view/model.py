"""model.html: how recommenders are built, how OneRec-8B-Pro differs, and which of its numbers Cassandra reads."""

from view import sources
from view.page import Page

# OneRec-8B-Pro's sizes, from config.json of OpenOneRec/OneRec-8B-pro at 17b594d, and the codes from the report's section 4.1.
SIZES = [("Layers", "36"), ("Width of the residual stream", "4,096"), ("Attention heads in a layer", "32"), ("MLP neurons in a layer", "12,288"),
         ("Entries in the vocabulary", "176,384"), ("Codes for videos among them", "24,576, three sets of 8,192")]
# The report's sections 4.2 and 5, and its table 14 for the Pro version.
STAGES = [("Pre-training, stage 1", "Trains the input and output vectors of the added tokens, with the rest of the model frozen", "30 billion tokens, 81% of them recommendation data"),
          ("Pre-training, stage 2", "Trains every parameter", "130 billion tokens, 47% of them recommendation data"),
          ("Supervised fine-tuning", "Trains on instructions and their answers, for recommendation and for general tasks", "Conversations made from the data of 160,000 users, and open general datasets"),
          ("On-policy distillation", "Restores general reasoning, with the original Qwen3 as the teacher", "200,000 general questions"),
          ("Reinforcement learning", "Rewards an answer that contains the target video, ad or product", "The fine-tuning data")]
READ = [(("Read-outs of profile labels", "profiles.html#layers"), "Input to `down_proj`, all 36 layers", "The end of the prompt", "6,000 training users and 1,310 held-out users"),
        (("Next video prediction after steering", "steering.html#moved"), "Probabilities of the 8,192 first codes", "The end of the prompt", "300 held-out users"),
        (("Twelve neurons", "neurons.html#chosen"), "Input to `down_proj`, in each neuron’s layer", "The last token of every video, and the end of the prompt", "600 training users and 600 held-out users"),
        (("Downstream neurons", "neurons.html#downstream"), "Input to `down_proj`, every later layer", "The end of the prompt", "40 training users for each of the twelve")]


def model_page(out):
    p = Page(1)
    p.nav()
    p.h1("Recommender architectures and OneRec-8B-Pro")
    p.say("A video recommender has to pick a few videos out of billions for one person. OneRec-8B-Pro does it the way a language model writes, one token at a time. Most recommenders split the choice "
          "between several models. Here it is made by one, whose MLP neurons can be read one by one. A neuron computes a number at each token, its activation.")
    p.say("All OneRec-8B-Pro gets of a video is [three codes made from the video’s caption](rqvae), and it has [no vector for the user](softmax). "
          "Its training text also included [written portraits of users, with their age, gender and searches alongside their videos](#training). So it has seen these things in words, "
          "though none of the prompts Cassandra uses include them.")
    p.contents()

    p.h2("Retrieval and ranking cascades", "cascade")
    p.say("Deng et al. compare two ways of choosing the videos. In a cascade (bottom), each stage ranks the videos the last one passed on, in more detail as there are fewer of them. From about ten billion videos, "
          "retrieval leaves hundreds of thousands, the first ranking thousands and the last a few dozen. In OneRec (top), one model writes the videos.")
    p.fig("OneRec’s single model and a cascade of retrieval and ranking", "cascade")
    p.diagram(sources.CASCADE)
    p.say("Each stage of a cascade has its own model and [limits what the next can choose from](https://arxiv.org/abs/2502.18965), so what the recommender represents about a person is spread over several networks. "
          "With one model there is one set of activations to read. The OneRec that Kuaishou [reports running in its app](https://arxiv.org/abs/2506.13695) has an encoder and a decoder. "
          "Cassandra’s results are for OneRec-8B-Pro, another model of the family, which Kuaishou released openly.")

    p.h2("User and item embeddings", "embeddings")
    p.say("Google’s course on recommenders gives a common design for a retrieval model. The user’s features x, such as their watch history, country and age, go through hidden layers to one vector ψ(x). "
          "The model learns a vector for each item, a row of V, and scores the item by its dot product with ψ(x). [YouTube described a model of this kind in 2016](https://doi.org/10.1145/2959100.2959190).")
    p.fig("A softmax recommender’s user vector and item matrix", "softmax")
    p.diagram(sources.SOFTMAX)
    p.say("In models like this most of the parameters are in [tables with a vector for each item](https://arxiv.org/abs/2510.07784). What the model has learnt about a person would be in ψ(x), and "
          "[recent work takes user embeddings apart with sparse autoencoders](https://arxiv.org/abs/2611.08487). OneRec-8B-Pro has neither a vector for each video nor one for the user.")

    p.h2("Semantic IDs by residual quantisation", "semantic-ids")
    p.say("A semantic ID replaces an item’s own number with a few codes made from its content. In the diagram by Singh et al., an encoder first turns the item into a vector z. The nearest vector in the first codebook is found and "
          "subtracted, the nearest to what is left is found in the second codebook, and so on. The indices of those vectors make up the ID, here (1, 4, 6, 2). The authors of [TIGER](https://arxiv.org/abs/2305.05065) "
          "say theirs was the first model to recommend by writing semantic IDs.")
    p.fig("Residual quantisation of one item into four codes", "rqvae")
    p.diagram(sources.RQVAE)
    p.say("For OneRec-8B-Pro, Kuaishou [embeds each video’s text description with Qwen3-Embedding-8B](https://arxiv.org/abs/2512.24762) and uses [k-means on the residuals](https://arxiv.org/abs/2411.11739) in place of the "
          "trained encoder and decoder above. A video gets three codes, each from its own set of 8,192. Videos with the same first code tend to be alike, and the next two make finer distinctions.")
    p.say("In Cassandra’s prompts the model gets no frame of a video, no sound and no caption. What a neuron makes of a video can depend on its three codes, on what the model learnt about them in training, on its place in the history and on the videos before it.")

    p.h2("Recommendation as next token prediction", "next-token")
    p.say("Once videos are tokens, a language model can recommend by continuing a sequence. YouTube’s PLUM does this with Gemini. Its prompt gives the user’s watch history as semantic IDs, with the share of each video "
          "they watched, then their region, age, gender and device, and the video they are watching now. The model writes the next video’s ID one code at a time.")
    p.fig("PLUM’s prompt and the next video it writes", "plum")
    p.diagram(sources.NEXT)
    p.say("Cassandra gives OneRec-8B-Pro the prompt of the [benchmark released with it](https://arxiv.org/abs/2512.24762), which has far less. Between two fixed lines of Chinese is the user’s history, the semantic IDs of the "
          "videos they were shown, oldest first. There is no time, no like, no age and no gender. If something Kuaishou records about a person, like their age bracket, can be read from the activations, "
          "it comes from the videos, through what the model learnt about the people who watch them.")

    p.h2("OneRec and OneRec-8B-Pro", "onerec")
    p.say("The first OneRec was built for recommendation alone. An encoder reads the user’s history, and a decoder with a mixture of experts writes a session of videos. "
          "A reward model picks better and worse sessions to train on.")
    p.fig("The first OneRec’s encoder, decoder and preference training", "encoder")
    p.diagram(sources.ENCODER)
    p.say("OneRec-8B-Pro keeps the semantic IDs and drops that architecture. It is [Qwen3-8B](https://arxiv.org/abs/2505.09388), a decoder on its own, unchanged apart from the added tokens. Text and videos are read in one sequence "
          "and share one vocabulary.")
    p.fig("OneRec-8B-Pro’s input, output and training stages", "open")
    p.diagram(sources.OPEN)
    p.note("Grey squares are text tokens and orange ones are the codes of videos, which the diagram calls items.")
    p.say("The codes and the markers around them were added to the end of Qwen3’s vocabulary. The rest of the architecture is Qwen3’s, down to the sizes of its layers, so methods made for reading language models apply to it as they are.")
    p.h3("OneRec-8B-Pro’s layer and vocabulary sizes")
    p.table(["Part", "Size"], SIZES)
    p.note("From the model’s ", ("published configuration", "https://huggingface.co/OpenOneRec/OneRec-8B-pro/blob/main/config.json"), ".")

    p.h2("OneRec-8B-Pro’s training stages and data", "training")
    p.say("Kuaishou describes the training in its [report on the model](https://arxiv.org/abs/2512.24762). Pro is the version pre-trained on Kuaishou’s in-house data too, from about 20 million users.")
    p.h3("Stages of pre-training and post-training")
    p.table(["Stage", "What it does", "Data"], STAGES)
    p.say("One of the three kinds of recommendation data is written portraits of users. Sentences about a user’s age, gender, searches and interests have the semantic IDs of videos among them. "
          "The users Cassandra calls held out were left out of the training. The portraits may be part of why gender and age can be read from a history alone. Cassandra’s runs don’t separate what the model learnt from them "
          "from what it would learn by predicting the next video.")

    p.h2("MLP neurons in a Qwen3 layer", "neuron")
    p.say("Each layer has attention and then an MLP, and both add to the residual stream. Gerstner and Schütze draw one neuron of such an MLP. Two weight vectors each take a dot product with the normalised residual stream. "
          "One product passes through Swish and acts as a gate, multiplying the other. The result f(x) is the neuron’s activation. It scales one output vector, which is added back to the residual stream.")
    p.fig("One gated MLP neuron, from the residual stream to its output", "gated")
    p.diagram(sources.GATED)
    p.note("Boxes are vectors and ellipses are single numbers.")
    p.say("Cassandra reads f(x), the input to `down_proj`. Since [the gate multiplies a signed number](https://arxiv.org/abs/2002.05202), an activation can be negative as well as positive. For [L35.2096](reels-L35-2096.html), one of "
          "the twelve Cassandra looked at closely, it is the videos with negative activations that have a theme.")
    p.say("Neurons are [a common place to start](https://arxiv.org/abs/2012.14913) because what each one reads and writes is known from its weights. One neuron can respond to several things, though, and one thing can be "
          "spread over many neurons.")

    p.h2("Tokens and tensors Cassandra reads", "read")
    p.say("With a marker before and after its three codes, a video is five tokens, and a history of 512 videos is 2,560. Cassandra keeps activations at the last token of each video and at the end of the prompt, the last token of all, where the model predicts "
          "the first code of the next video.")
    p.h3("Tensors, tokens and users by result")
    code = lambda t: [(x, None) if i % 2 else x for i, x in enumerate(t.split("`"))]  # noqa: E731
    p.table(["Results", "Tensor", "Token", "Users"], [[what, code(tensor), token, users] for what, tensor, token, users in READ])
    p.note("L11.7632 is neuron 7632 of layer 11. Layers and neurons count from 0.")

    p.h2("Interpretability of recommenders", "related")
    p.say("The published work cited here mostly reads other kinds of recommender. [RecSAE](https://arxiv.org/abs/2411.06112) trains sparse autoencoders on the activations of several recommenders and links what they find to concepts. "
          "[Spišák et al.](https://arxiv.org/abs/2601.11182) put one between the encoder and decoder of a collaborative filtering autoencoder, and steer with it. [Alfasi et al.](https://arxiv.org/abs/2606.29341) use one on the item "
          "vectors of a matrix factorisation, and [Kozaczuk et al.](https://arxiv.org/abs/2611.08487) on user embeddings. [Luo et al.](https://arxiv.org/abs/2610.36763) make semantic IDs out of the features of a pretrained sparse autoencoder.")
    p.say("Cassandra reads the MLP neurons directly, without training a sparse autoencoder.")

    p.h2("Diagram sources and references", "references")
    p.h3("Diagrams by source and licence")
    p.table(["Figure", "Source", "Licence", "Changes"], [[p.see(k)[1], [f"{d.work.authors} ({d.work.year}), ", (d.work.title, d.work.url), f", {d.figure}"], d.licence, d.changes]
                                                         for k, d in SHOWN.items()])
    p.h3("Works cited")
    p.table(["Work", "Year", "Used for"], [[[f"{w.authors}, ", (w.title, w.url)], w.year, w.used] for w in sorted(sources.WORKS, key=lambda w: (w.authors, w.year))])
    p.write(out)


SHOWN = dict(cascade=sources.CASCADE, softmax=sources.SOFTMAX, rqvae=sources.RQVAE, plum=sources.NEXT, encoder=sources.ENCODER, open=sources.OPEN, gated=sources.GATED)  # by the key of its figure
