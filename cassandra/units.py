"""The units read one at a time. A unit is a vector over its layer's 12288 neurons (model.py): one-hot for a
neuron, a random unit vector for a direction. Its activation is that vector's dot product with the layer's
neurons, so a neuron's is the neuron's own.

The neurons are from s_decode's lists (run 20261202-3348aca, neurons.json), chosen by what the users they
fire most for over-watch: three first codes of lone young women at night, selfies of past pain and coloured
contact lenses (404, 176, 7060), female celebrities and selfies against shooting games, Minecraft and Eggy
Party, paid games, boys'-love dramas, and the last layer. Neurons and directions drawn at random in the same
layers are the controls.
"""

from dataclasses import dataclass

import numpy as np

CHOSEN = ((11, 7632), (11, 7881), (16, 1240), (20, 5357), (14, 1423), (12, 10742), (13, 11069), (11, 5524), (18, 10644), (18, 1598), (27, 876), (35, 2096))
RANDOM_NEURONS = (11, 16, 20)
RANDOM_DIRECTIONS = (11, 16)
WIDTH = 12288


@dataclass(frozen=True)
class Unit:
    name: str
    layer: int
    neuron: int | None  # None for a direction
    seed: int | None

    def vector(self):
        if self.neuron is not None:
            v = np.zeros(WIDTH, dtype=np.float32)
            v[self.neuron] = 1
            return v
        v = np.random.default_rng(self.seed).standard_normal(WIDTH).astype(np.float32)
        return v / np.linalg.norm(v)


def every():
    chosen = [Unit(f"L{l}.{n}", l, n, None) for l, n in CHOSEN]
    drawn = [int(np.random.default_rng(1000 + l).integers(WIDTH)) for l in RANDOM_NEURONS]
    if any((l, n) in CHOSEN for l, n in zip(RANDOM_NEURONS, drawn)):
        raise ValueError("a random neuron is one of the chosen")
    return chosen + [Unit(f"L{l}.{n}", l, n, None) for l, n in zip(RANDOM_NEURONS, drawn)] + [Unit(f"L{l}.d{k}", l, None, 2000 + k) for k, l in enumerate(RANDOM_DIRECTIONS)]


def control(u):
    return u.neuron is None or (u.layer, u.neuron) not in CHOSEN
