# Generated VVC regression data

All streams are synthetic, native-depth 10-bit I420 pictures generated
using the repository's `scripts/generate-vvc-oracle-fixtures.py` with stock
VTM 24.0. No external source code, configuration or test corpus is included.
VTM 24.0 and VVdeC 3.3 independently decoded each checked-in stream to the
identical little-endian 16-bit planar sample data in the matching YUV file.

```sh
python3 scripts/generate-vvc-oracle-fixtures.py \
  --vtmenc /path/to/EncoderApp --config-dir /path/to/vtm/cfg \
  --out /tmp/vvc-fixtures --crop-matrix
```

The generator records the source and bitstream SHA-256 hashes, geometry,
frame count and complete external encoder arguments. All fixtures contain
two pictures, with the original input sampled directly on the synthetic
moving stripe grid (except the independent joint ISP chroma probe).

| Checked-in stream stem | Generated stream stem | Luma geometry | Source crop (x,y) |
| --- | --- | --- | --- |
| joint_isp_chroma_10bit | joint_isp_chroma_10bit | 32x32 | separate ISP source |
| sbt_implicit_mts_10bit | sbt_implicit_mts_10bit | 32x32 | 0,0 |
| sbt_zeroout_vertical_10bit | sbt_zeroout_vertical_10bit | 32x32 | 16,80 |
| sbt_zeroout_horizontal_10bit | sbt_zeroout_horizontal_10bit | 32x32 | 48,80 |
| local_dual_tree_10bit | local_dual_tree_10bit | 32x32 | 0,32 |
| merge_halfpel_filter_10bit | merge_halfpel_filter_10bit | 32x32 | 48,16 |
| amvp_history_10bit | amvp_history_10bit | 32x32 | 16,32 |
| gpm_motion_field_10bit | stripe_lowdelay10 | 128x128 | uncropped |
| affine_spatial_10bit | affine_spatial_10bit | 32x32 | 32,80 |
| affine_ra_prefix_10bit | affine_ra_prefix_10bit | 128x128 | uncropped RA prefix |

The five-picture 128x128 moving stripe source has SHA-256
`1affb20b5e3e107242fec5872cae51bccae3d13f60b4dadacfc5d46acd690b73`.
The crop matrix uses its first two pictures. The formula reconstructs
the previous generated input byte-for-byte, including the low two bits.
The RA prefix contains the complete IDR and POC 4 coded pictures from the
five-picture random-access stream, ending at byte 1460. The generator
guards the complete stream's digest before taking this prefix and extracts
the two corresponding display-order reconstructions. The complete
five-picture RA stream is still a failing conformance case.

The generated `.recon.yuv` files are checked byte-for-byte against the
checked-in expected reconstructions, and the checked-in bitstreams are
reproduced byte-for-byte.
