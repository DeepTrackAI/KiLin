"""Provide shared synthetic paper and reference text.

Use stable citation and bibliography examples for full tool execution
and independent recovery tests.

"""


PAPER = """Introduction
Brain networks can be analysed with graph theory [1]. Software such as
BRAPH implements these measures [2, 3]. Deep learning helps too [4].
Methods
We followed the protocol of [2].
References
1. Sporns, O. The human connectome: a structural description. PLoS
Comput. Biol. 1, e42 (2005).
2. Mijalkov, M. et al. BRAPH: A graph theory software for the analysis of
brain connectivity. PLoS ONE 12, e0178798 (2017).
3. Chang, Y.-W. et al. BRAPH 2: a flexible, open-source framework for
network analyses in neurosciences. bioRxiv (2025).
4. LeCun, Y., Bengio, Y. & Hinton, G. Deep learning. Nature 521,
436–444 (2015).
5. Never, C. A reference the text does not cite at all. Cell 1, 2 (2020).
"""


BRAPH = """BRAPH: A graph theory software for the analysis of brain
connectivity
Mite Mijalkov, Ehsan Kakaei, Joana B. Pereira
Abstract. Graph theory ...
"""


# Another version of the cited preprint: same title and server, another
# first author, so it is only probable.
BRAPH2 = """bioRxiv preprint
BRAPH 2: A flexible, open-source framework for network analyses
in neurosciences
Iok-ui Tiunn, Blanca Zufiria-Gerboles
"""
