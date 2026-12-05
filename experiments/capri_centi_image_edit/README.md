# Capri-Centi instruction-guided image editing

Can Capri-Centi produce a requested local change and preserve the rest of an RGB image? A first run can use 96 training pairs and 96 held-out pairs from the natural-scene split of MaskEdit-10k. The two Parquet files together occupy 959,942,625 bytes. This is a pipeline and overfitting pilot. Generalization across natural scenes can be evaluated on the full scene split.

## Fetch the pairs

From this directory, run the following commands with Bash, curl, jq, GNU coreutils, awk and flock.

```sh
./fetch.sh --size             # Read the pinned Hub manifest and print the pilot size.
./fetch.sh                    # Fetch and verify the two pilot files.
./fetch.sh scene              # Expand the same files to the full natural-scene split.
./fetch.sh --size all         # Inspect the total before opting into the larger download.
```

| Profile | Contents | Shards | Parquet bytes |
| --- | --- | ---: | ---: |
| `pilot` (default) | First scene train shard (96 pairs) and first scene test shard (96 pairs) | 2 | 959,942,625 |
| `scene` | All 4,804 scene train and 800 scene test pairs | 60 | 28,139,496,955 |
| `maskedit` | All scenes and both infographic configurations, 9,613 train and 1,600 test | 111 | 44,039,756,191 |
| `magic-dev` | Independent evaluation on the 528 MagicBrush dev turns | 4 | 1,521,199,493 |
| `all` | Full MaskEdit and MagicBrush dev | 115 | 45,560,955,684 |

Each larger MaskEdit profile includes the pilot shards. Repeated runs verify and reuse existing files. Size is the compressed download on disk. The pilot row counts and column names were read from both Parquet footers. No model metrics have been measured. [MaskEdit files at the pinned revision](https://huggingface.co/datasets/ReyChiaro/MaskEdit-10k/tree/3e0c54f7a6aeca5fb3e12758cb93d0be14310f55/data) · [MagicBrush files at the pinned revision](https://huggingface.co/datasets/osunlp/MagicBrush/tree/6c254560879df7851233ea0fd2ae2a62764d0ef2/data)

The default destination is `data/<owner>/<dataset>/data/...` beside the script. Use `--dest /path/to/datasets` to change the parent directory. The downloader caches pinned manifests in `.cache/`, resumes partial transfers, and publishes each file after its byte count and SHA-256 match the manifest. Both local directories are ignored by Git.

## Turn a record into a training pair

Use `source`, `edit_instruction` and `target` from MaskEdit. The instruction names the edit and its location. The alternative `prompt` contains a `[MASK_AREA]` placeholder. Keep the supplied `mask` for measuring change inside the edited region and preservation outside it. Preserve the published train/test split. Group any validation holdout taken from train by `source_id`, since several edits can share an original. MagicBrush supplies the analogous fields `source_img`, `instruction` and `target_img`. [MaskEdit dataset card](https://huggingface.co/datasets/ReyChiaro/MaskEdit-10k/blob/3e0c54f7a6aeca5fb3e12758cb93d0be14310f55/README.md) · [MagicBrush dataset card](https://huggingface.co/datasets/osunlp/MagicBrush/blob/6c254560879df7851233ea0fd2ae2a62764d0ef2/README.md)

Convert both images to RGB8 with matching height and width. Apply any paired crop or resize identically. Each example uses this regional sequence.

```text
<SRC> source tiles </SRC> <TXT> instruction characters </TXT> <TARGET> edited tiles </TARGET>
```

The Lean profile uses width 512, eight 64-channel heads, 16 layers, an FFN of width 2,048, and 32 passes through the middle of the stack. An image tile of shape `1 × 8 × 8 × 3` holds up to 192 integer channel values from 0 to 255. Each source tile becomes one regional embedding. The table has 256 RGB rows, 12 marker rows (six grid markers and six segment delimiters), and one row per active text character. For the English experiment build the character inventory from the training instructions and save its exact order with the checkpoint. The compact encoder reports an unseen character. The formal Unicode profile accepts every scalar directly. For example, `한글` occupies two token positions, `日本語` three, and the decomposed jamo `한` three.

Training averages cross-entropy over the target's real RGB channels. Each channel competes among the 256 RGB rows of the same table that encodes the source. Uniform output therefore costs ln(256) per channel with either alphabet. At generation time, the local decoder emits RGB values, the local encoder reads those emitted values back into the regional context, and the planner predicts the next tile. The host closes the target segment after the requested extent. [Lean format](../../src/Transformer/CapriCenti/ImageEdit/Format.lean) · [Training](../../src/Transformer/CapriCenti/ImageEdit/Training.lean) · [Generation](../../src/Transformer/CapriCenti/ImageEdit/Inference.lean)

A task with a text answer can reuse the table and score the active characters plus a text-end marker at each text position. If a model must choose the answer format, its first supervised choice can select the text-start or image-start marker. Mixed replies also need supervised transitions at the allowed segment boundaries. This experiment fixes the answer format to an image of known extent.
