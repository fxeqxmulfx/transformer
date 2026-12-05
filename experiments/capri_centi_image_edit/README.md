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

Each larger MaskEdit profile includes the pilot shards. Repeated runs verify and reuse existing files. Size is the compressed download on disk. The pilot row counts and column names were read from both Parquet footers. [MaskEdit files at the pinned revision](https://huggingface.co/datasets/ReyChiaro/MaskEdit-10k/tree/3e0c54f7a6aeca5fb3e12758cb93d0be14310f55/data) · [MagicBrush files at the pinned revision](https://huggingface.co/datasets/osunlp/MagicBrush/tree/6c254560879df7851233ea0fd2ae2a62764d0ef2/data)

The default destination is `data/<owner>/<dataset>/data/...` beside the script. Use `--dest /path/to/datasets` to change the parent directory. The downloader caches pinned manifests in `.cache/`, resumes partial transfers, and publishes each file after its byte count and SHA-256 match the manifest. Both local directories are ignored by Git.

## Build the C++ and CUDA experiment

The two native programs use C++20, CMake 3.24+, a CUDA-enabled LibTorch distribution, cuBLAS, libpng and the Arrow/Parquet C++ libraries. The measured runs used CUDA 13.5, LibTorch 2.13.0+cu130, Arrow 25 and a GeForce RTX 5070 Ti. Point `TORCH_ROOT` at the directory containing `include/` and `lib/`. For a non-system Arrow installation, set `ARROW_ROOT` to the prefix containing its headers and shared libraries.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DTORCH_ROOT="$TORCH_ROOT" -DARROW_ROOT="$ARROW_ROOT"
cmake --build build -j4
build/centi-edit check
./fetch.sh pilot
build/centi-prepare data/ReyChiaro/MaskEdit-10k/data/scene data/prepared-16x8 16 8
```

The preparation step reads the three required Parquet columns in batches, decodes both PNGs to RGB8, and samples both on the same nearest-neighbor grid. The positional arguments are output **width, height**. Sorted shards retain their published split and row order. Both prepared splits appear together under a new output directory. Build products, data and checkpoints are ignored by Git.

```sh
data=data/prepared-16x8
ckpt=runs/centi-wsd/checkpoint.pt
build/centi-edit train --data "$data" --checkpoint "$ckpt" --steps 1 --budget 100
build/centi-edit eval --data "$data" --checkpoint "$ckpt" --limit 1
build/centi-edit train --data "$data" --checkpoint "$ckpt" --resume --steps 1
build/centi-edit generate --data "$data" --checkpoint "$ckpt" --output runs/held-out.png
build/centi-edit generate --data "$data" --checkpoint "$ckpt" \
  --source input.png --instruction 'make the car red' --output runs/my-edit.png
```

New runs use FP32 AdamW with β₁ = 0.9, β₂ = 0.98 and ε = 1e-8. Decoupled weight decay is 0.1 for the tied table, projection matrices and head gains. The frequency offsets have zero decay and their joint gradient norm is clipped to 1. Set the peak learning rate with `--lr`. The best peak for MaskEdit remains open. The CLI defaults to the pilot value of 0.001. For a budget B, the one-based schedule warms up linearly for max(1, floor(B/100)) updates and cools down to zero with a cosine over the last floor(B/10). The intervening updates use the peak. With fewer than ten updates the cooldown length is zero.

`--steps` counts additional AdamW updates. `--budget` sets the schedule horizon. Defaults are 100 budgeted updates, one update per invocation, seed 17 and one training example per update. The optimizer reads successive training rows cyclically. A batch larger than one accumulates per-example gradients before updating. Each completed update atomically saves the FP32 weights, both moments, step, alphabet, optimizer profile and peak rate. Resuming restores the saved profile, including the historical profile for an original pilot checkpoint. Repeat any nondefault training settings when loading a checkpoint. `--fp32` selects strict FP32 projections for a control run.

Evaluation without `--limit` visits the whole test split and reports mean channel cross-entropy in nats, eligible examples and examples with unseen characters. Generation defaults to the first encodable held-out pair. An explicit source PNG is resized to the training geometry, and every character in the instruction must belong to the saved alphabet. The greedy decoder recomputes local prefixes one byte at a time. The two-tile geometry exercises both local and regional feedback on a single GPU.

## What happened on the RTX 5070 Ti?

The measurements below used the original pilot optimizer (β₂ = 0.95, weight decay 0.0001, warmup 2%, cooldown 20%, peak LR 0.001). Both 512-wide runs below used the same initialized weights, seed, first training pair, BF16 forward projections, TF32 backward projections and FP32 reductions. Only the pass count changed between them. The first training loss was measured before the optimizer changed the weights.

| Run | Image and model | Measured channel cross-entropy |
| --- | --- | ---: |
| Centi profile | 16 × 8 RGB, width 512, 16 layers, FFN 2,048, 32 passes | 1.29978 × 10¹⁵ on the first train pair. After one update, 1.16855 × 10¹⁵ on the first eligible test pair. |
| One-pass control | Same data and weights, `--passes 1` | 489.233 on the first train pair |
| Pipeline check | 3 × 1 RGB, width 16, 2 heads, 3 layers, FFN 32, 1 pass, 2 × 2 tiles. Two updates, budget 10 | 16.5909 across 90 eligible test pairs. Six instructions contained unseen characters. |

The full profile resumed from disk and completed a second update with finite weights and AdamW state. The loss entering that update was 1.20897 × 10¹⁵ on the second training pair. In the small profile, separate and uninterrupted runs printed the same losses on both steps (19.6572, 16.8492). The tied table and its moments differed at FP32 rounding scale across the two executions. Both a held-out instruction and a user-supplied PNG and instruction completed greedy decoding.

Uniform predictions cost ln(256) ≈ 5.54518 per channel. The full model starts far above that reference. Each of the 14 middle blocks adds the raw previous-pass row with gain 1/√32. The coefficient of that row along the direct additive path through one pass is 14/√32 ≈ 2.475. Across 31 replays this path contributes a factor of about 1.59 × 10¹². The local RGB head reads the raw final hidden row. The other learned writes also affect the logits, so this factor alone does not predict an exact loss. These checks measure initialization and execution. Image-edit quality after sustained training is still open.

To reproduce the one-pass control, train into a fresh checkpoint with `--passes 1`. For the pipeline check, prepare a second directory at width 3 and height 1. Use `--width 16 --heads 2 --depth 3 --ffn 32 --passes 1 --tile 2 --budget 10` for train, eval and generate. The built-in GPU checks compare BF16 and FP32 projections and their gradients to a reference, compare checkpointed block gradients to direct differentiation, and verify padded tile reassembly, causal RGB prediction, generated-tile feedback, Unicode scalar counting and the uniform-loss identity.

## Turn a record into a training pair

Use `source`, `edit_instruction` and `target` from MaskEdit. The instruction names the edit and its location. The alternative `prompt` contains a `[MASK_AREA]` placeholder. Keep the supplied `mask` for measuring change inside the edited region and preservation outside it. Preserve the published train/test split. Group any validation holdout taken from train by `source_id`, since several edits can share an original. MagicBrush supplies the analogous fields `source_img`, `instruction` and `target_img`. [MaskEdit dataset card](https://huggingface.co/datasets/ReyChiaro/MaskEdit-10k/blob/3e0c54f7a6aeca5fb3e12758cb93d0be14310f55/README.md) · [MagicBrush dataset card](https://huggingface.co/datasets/osunlp/MagicBrush/blob/6c254560879df7851233ea0fd2ae2a62764d0ef2/README.md)

Convert both images to RGB8 with matching height and width. Apply any paired crop or resize identically. Each example uses this regional sequence.

```text
<SRC> source tiles </SRC> <TXT> instruction characters </TXT> <TARGET> edited tiles </TARGET>
```

The Lean profile uses width 512, eight 64-channel heads, 16 layers, an FFN of width 2,048, and 32 passes through the middle of the stack. An image tile of shape `1 × 8 × 8 × 3` holds up to 192 integer channel values from 0 to 255. Each source tile becomes one regional embedding. The table has 256 RGB rows, 13 marker rows (six grid markers, six segment delimiters, and end-of-answer), and one row per active text character. For the English experiment build the character inventory from the training instructions and save its exact order with the checkpoint. The compact encoder reports an unseen character. The formal Unicode profile accepts every scalar directly. For example, `한글` occupies two token positions, `日本語` three, and the decomposed jamo `한` three.

Training averages cross-entropy over the target's real RGB channels. Each channel competes among the 256 RGB rows of the same table that encodes the source. Uniform output therefore costs ln(256) per channel with either alphabet. At generation time, the local decoder emits RGB values, the local encoder reads those emitted values back into the regional context, and the planner predicts the next tile. The host closes the target segment after the requested extent. [Lean format](../../src/Transformer/CapriCenti/ImageEdit/Format.lean) · [Training](../../src/Transformer/CapriCenti/ImageEdit/Training.lean) · [Generation](../../src/Transformer/CapriCenti/ImageEdit/Inference.lean)

## When the model chooses the answer format

The mixed-reply model sees the source and instruction through `</TXT>`. The next token is supervised. All decisions gather logits from the shared embedding table.

| Position | Candidates in the softmax |
| --- | --- |
| First answer position | `<TEXT>`, `<IMAGE>` |
| Inside text | Each active character and `</TEXT>` |
| Each physical RGB channel | Integers 0 through 255 |
| Between completed segments | `<TEXT>`, `<IMAGE>`, `<END_ANSWER>` |

`<IMAGE>` and `<TARGET>` name the same opening row, and `<TEXT>` reuses the instruction’s `<TXT>` row. Each corresponding closing marker is also shared. Each image in an answer uses the declared height and width and a local coordinate grid. After the last channel the host closes the image and the model chooses whether to continue. Completed tiles, emitted characters and markers remain in the regional prefix for later segments.

For one text character followed by a one-pixel image, uniform logits give a total loss of **ln 2 + 2 ln(A + 1) + 3 ln 256 + 2 ln 3**, with A active text characters. The two three-way decisions start the image after the text and end the answer after the image. Lean proves this identity for arbitrary image dimensions and differentiates the full teacher-forced loss through the shared checkpoint. The mixed training objective averages total loss per reply. The greedy decoder uses the same legal candidates and returns a complete answer when it reaches end-of-answer within its control-step budget. [Protocol](../../src/Transformer/CapriCenti/ImageEdit/Reply/Protocol.lean) · [Loss](../../src/Transformer/CapriCenti/ImageEdit/Reply/Loss.lean) · [Mixed training](../../src/Transformer/CapriCenti/ImageEdit/Reply/Training.lean) · [Mixed generation](../../src/Transformer/CapriCenti/ImageEdit/Reply/Generation.lean)

MaskEdit supplies image targets for the fixed-format experiment. Learning when to answer with text or switch segments requires examples with those target formats.
