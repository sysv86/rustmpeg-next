# Generated AV2 regression data

These files are synthetic media generated with the repository's
`scripts/generate-av2-oracle-fixtures.py` and stock AVM
`e0e3aa88112d9852cd18443c693148b73fb3fdf7`. No reference implementation source,
configuration or external media corpus is included.

```sh
python3 scripts/generate-av2-oracle-fixtures.py --avmenc /path/to/avmenc --out /tmp/av2-fixtures
```

| Checked-in stream | Generated stream |
| --- | --- |
| `bidir-pyramid.ivf` | `bidir.ivf` |
| `sef-pyramid.ivf` | `sef-down.ivf` |
| `sef-grain-stock.ivf` | `fg-down.ivf` |
| `sef-grain-pyramid.ivf` | `fg-down-active-sef.ivf` |

All are seven-picture, 8-bit I420 streams, with coded geometry 128x96 for
the first picture and 102x77 for the subsequent six. The first stream uses
implicit output; the others use derived-order show-existing OBUs.
`bidir-pyramid.raw` contains the clean display-order planar reconstructions
of all four streams, concatenated without headers or padding. Chroma dimensions are
rounded up for odd picture dimensions. The external AVM decoder and dav2d
`cef32808c0e78979e2fbec52d73033f1ef681cb9` independently produce identical
samples with film grain disabled. The regression checks all samples, not just
the picture count.

The stock grain stream carries film-grain model 0, but its two SEFs disable
grain. The active-SEF stream is a separately identified normative header
rewrite of that stock stream; only the two SEF OBUs and their IVF packet
lengths change. The generator selects model slot 0 and seeds 0x1234 and
0xabcd. Both external decoders accept the result and produce identical
grain-enabled output in `sef-grain-pyramid.raw`. The regression also verifies
that applying grain does not change stored reference pixels or CDFs.

SHA-256:

```text
6552cb2cbb37632d3040588a0aa139bd55b462b13bac61bbc07fe95db95523ba  bidir-pyramid.ivf
54679b789f48de672640a9b191d2b2cbf9177213a61f87347647d96fe3087029  sef-pyramid.ivf
efec489a5fa13818229c5664fd195f646ef41892de56b5281d405e09d855fba6  bidir-pyramid.raw
f4f68e87889d7e8a7eba06440987b0a30c06356ab6b1a44b5b0ce53d0c62cf5f  sef-grain-stock.ivf
0ee6c3a3b70c6334954c1396e503e15b8165d0e7857a321c987ebc7d15054ac9  sef-grain-pyramid.ivf
95ff01cf332038b3e33c35a1070708e0e5dc1b55f8cc02e6637dc3f9d06c5cc8  sef-grain-pyramid.raw
```
