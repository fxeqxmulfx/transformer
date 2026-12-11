import type { Article } from "./articles.ts";
import dataset from "../../../capri_centi_image_recognize/README.md?url&no-inline";
import constants from "./capri-centi-explained/section-00.txt?raw";
import read from "./capri-centi-explained/section-01.txt?raw";
import embeddings from "./capri-centi-explained/section-02.txt?raw";
import block from "./capri-centi-explained/section-03.txt?raw";
import passOne from "./capri-centi-explained/section-04.txt?raw";
import passTwo from "./capri-centi-explained/section-05.txt?raw";
import passThree from "./capri-centi-explained/section-06.txt?raw";
import losses from "./capri-centi-explained/section-07.txt?raw";
import batch from "./capri-centi-explained/section-08.txt?raw";
import optimizer from "./capri-centi-explained/section-09.txt?raw";
import recognition from "./capri-centi-explained/section-10.txt?raw";
import data from "./capri-centi-explained/section-11.txt?raw";
import training from "./capri-centi-explained/section-12.txt?raw";
import drawing from "./capri-centi-explained/section-13.txt?raw";

const readme = { label: "Capri-Centi README: the runs in C++", href: dataset };

export const capriCentiExplained: Article = {
  id: "capri-centi-explained",
  title: "Capri-Centi (SD19): mathematical pseudocode, v3 (WIP)",
  lead: "The whole v3 model of Capri-Centi, one stream that reads a handwritten digit and names it or is given a digit and draws it, as mathematics and its PyTorch code. This is an English translation of the working notes, model_v3.md at revision 20f247b with the count of junction targets in §7 corrected, and a work in progress.",
  topic: "methods",
  createdAt: "2026-12-07T17:08:44Z",
  updatedAt: "2026-12-11T11:32:51Z",
  minutes: 45,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-Centi puts a digit and its 128 × 128 picture into one causal stream, the picture as 289 overlapping 9 × 9 tiles in one unbroken snake. Every tile is read twice, all tiles at once both times: alone in pass 1, which turns it into one vector of the stream, and in pass 2 as a continuation of the stream before it, where its pixels are predicted. Every row predicts the first token of the next row, with no exception, and one loss over the whole vocabulary trains recognition and drawing together.",
      ],
    },
    {
      title: "The model in brief",
      paragraphs: [
        "We lay out the whole context and assign positions (§1). We have B contexts at once, padded with PAD to the length of the longest; the rows of a context are tokens and tiles.",
        "In each context the picture is padded with the background, 255, to a canvas with an odd number of tiles along each axis. For SD19, 128 × 128 becomes 137 × 137, with 17 × 17 = 289 tiles; half of the padding goes above and on the left, the rest below and on the right. The canvas is cut into s × s tiles with a stride of s − 1: neighbouring tiles share a row or a column of pixels.",
        "The tiles follow one snake: the strips of tiles run alternately left to right and right to left, and inside a tile the snake runs along its rows. A tile starts at the last pixel of the previous one, and every step goes to a neighbouring pixel, so the snake is unbroken across the whole picture and runs from the top left corner of the canvas to the bottom right one. That is what the odd number of tiles is for: with an even number across, the snake breaks at the turns; with an even number down, it ends in the bottom left corner.",
        "Positions are two-dimensional: tokens go along the diagonal, and a pixel sits at its cell of the canvas. Positions are assigned before the canvas is cut into tiles, so a pixel shared by neighbouring tiles has the same position in both. The row of a tile sits at the center of its tile. RoPE sees only differences of positions.",
        "Pass 1 (§4) is the first reading of the tiles: all tiles at once and independently, each without context, only its own pixels. The rms of the output of step at the last pixel gives the vector of the tile. Nothing is predicted in pass 1 and no loss is computed: its pixel rows would predict the same pixels as the continuation in pass 2, only without context, and such a prediction would never be used. Nothing gets linked here either: the tiles are linked neither to each other, nor to the text, nor to the size, nor to their place on the canvas. A tile read alone, with relative RoPE, knows of its place only the parities of its strip and its column: its walk depends on them.",
        "Pass 2 (§5) is one pass; everything in it is computed at once. The vectors of the tiles take the places of their tiles in the stream, at the positions of their centers, and the same step runs through the stream by one rule, without exceptions: a row, given all the rows before it, predicts the first token of the next row. That is the token itself if the next row is a token, and the pixel the tile starts with if it is a tile. The last row of the context predicts EOS, and PAD rows predict nothing. So the size row predicts the first pixel of the canvas (padding, for SD19), the row of a tile before a tile predicts its own last pixel, which the next tile starts with, and the row of the last tile predicts END_IMAGE. This is where the vectors get linked: to each other, to the text, to IMAGE and the size, and to their places on the canvas, through the attention of the stream and the 2D positions.",
        "The same pass holds the second reading of the tiles: for each tile, the stream before it is continued with all the pixels of the tile by the same rule (in the code, this is the branch of the tile). The only new rows here are pixel rows; the stream rows before the tile are the same as in the stream. The row of each pixel predicts the next pixel of the tile, and the row of the last one predicts the same as the row of the tile in the stream: the next tile starts with this very pixel, so it is a copy; after the last tile, END_IMAGE. The tile does not see its own vector here: the vector already knows all of its pixels. This is where the pixels get linked: the pixels of a tile see the stream rows before the tile, namely the text (the digit) if it stands before the picture, as in a drawing example, IMAGE, the size row and the vectors of all earlier tiles at their positions, and through the positions the place of their own tile on the canvas. The stream and the continuations read only the vectors of pass 1 and do not wait for each other. The output at the last pixel, a summary of the tile in context, is computed but does not go into the stream: the stream keeps the vector read without context.",
        "So every tile is read twice, and both times all tiles at once: in pass 1 without context, for its vector, and in pass 2 on top of the stream, for the predictions of its pixels. This is the price of parallel training with a short stream: otherwise a tile would wait for the previous one, or all pixels would go in one long stream, which for SD19 costs 30 to 50 times more in attention.",
        "Neighbouring tiles are linked in two more ways. The first is the overlap: shared pixels lie in both tiles, and the pixels of a tile that come after the shared ones in its snake see their values, in training the bytes of the picture, in drawing what the neighbour has already drawn: shared pixels are taken from the canvas.",
        "The junction, the last pixel of the previous tile, always comes first in the snake of a tile.",
        "The column shared with the previous tile of the strip comes at the start or at the end of each row of the tile.",
        "The row shared with the tile above comes first in tiles with an even g_x and last in tiles with an odd one, and then it does not help the other pixels of the tile.",
        "The second is the gradient: the loss of the pixels of later tiles reaches pass 1 through attention to the vectors, and a vector learns to keep what its neighbours need; the loss of the text reaches there too.",
        "The loss (§7) is a sum of cross-entropies over the whole vocabulary, and all of it is computed in pass 2. The stream rows predict the first tokens of the next rows. The loss covers all pixels of every tile, each once within its own tile: the pixel a tile starts with is predicted by the stream row before the tile, and each next one by the row of the previous pixel in the continuation; the pixel the next tile starts with is copied once more by the row of the last pixel.",
        "So a shared pixel is a target in every tile it lies in: in two, and an interior corner of the grid of tiles in four, and these predictions differ. The first time, it is predicted by the tile that comes before all others. In every later tile the pixel is already known from the vectors of the earlier ones, if they kept it; the junction after the row of a tile is that row's own last pixel. Padding is a target too.",
        "For SD19 this makes 289·81 + 288 = 23,697 pixel targets per picture against 137² = 18,769 pixels of the canvas.",
        "16,384 are the predictions the picture is drawn from, each of its pixels once, where the snake first meets it.",
        "2,385 are padding, which is given in drawing.",
        "4,928 are repeated predictions of shared pixels, padding among them, which in drawing are taken from the canvas.",
        "In a batch (§8) even examples come in recognition order (the picture, then the digit) and odd ones in drawing order (the digit, then the picture). The loss is split into the text and everything else, and with modalityNorm each part gives a gradient of unit norm.",
        "Recognition (§10) is the softmax of the TEXT row after the picture: it needs pass 1 and the stream of pass 2, but no continuations.",
        "Drawing (§13) runs on top of the cache: the prompt in one step, then tile after tile. The first pixel of the canvas is predicted by the size row in the stream; for SD19 it is padding, and it is given. The pixels of a tile are drawn while the stream before it is continued: a step of the continuation takes all pixels up to the next one to draw, and that one is drawn from the output of the last row of the step; the rows from the last drawn pixel of the tile on are not computed: they predict no pixel that is drawn, and no other row sees the branch. Padding is given, and the already drawn pixels of the overlap, including the last pixel of the previous tile, which the next one starts with, are taken from the canvas. A finished tile is read once more without context, as in pass 1, and its vector goes into the stream. So in drawing, too, every tile is read twice: on top of the stream while it is drawn, and without context once it is finished.",
        "The document describes two models, the two-pass and the three-pass one (§4–§6), but the two-pass model is the one to be used: it recognizes well. Its scheme, tiles without context and then the stream and the branches, gave 98.76% on validation and 95.55% on hsf_4 in the C++ run two-pass-w64-both. The three-pass model is described for comparison and has not been trained.",
      ],
      sources: [readme],
    },
    {
      title: "Notation and configuration",
      paragraphs: [
        "Notation. [n] = {0..n−1}. A^n is the set of vectors of length n with elements from A. A^{m × n} is the set of matrices of m rows and n columns with elements from A, for example [256]^{H_img × W_img}; likewise A^{m × n × k} for arrays with three axes. Seq[A] is the set of finite sequences of elements of A; A | B is an element of A or of B, for example Seq[Text | Image]. {x : condition} is the set of x for which the condition holds.",
        "Configuration. d is the length of the vectors of the context (the embeddings and the elements of the residual stream). H is the number of attention heads. I is the width of the hidden layer of the MLP (inner in the code). depth is the number of blocks in the stack. loops is how many times the middle blocks run (see E in §3). dh = d/H is the size of one head, even. passes is the number of passes, 2 or 3: the two-pass or the three-pass model (§4–§6); passes = 2 is used.",
      ],
    },
    {
      title: "0. Constants",
      paragraphs: [
        "Image = [256]^{H_img × W_img} is a picture: a matrix of H_img × W_img bytes; its size token gives its size, and a tile is an s × s submatrix of its canvas (§1).",
        "s = 9 is the side of a tile, odd: neighbouring tiles share a row or a column of pixels, and the snake goes from tile to tile through a shared corner (§1).",
        "bytes = [256] are the bytes of the pixels of a picture.",
        "TEXT = 0 is a control token: the start of a text. D_c = TEXT + 1 + c, c ∈ [10], is a text token: the digit c. END_TEXT = 11 is a control token: the end of a text. Text = Seq[{tok : TEXT < tok < END_TEXT}] is a text: the tokens between TEXT and END_TEXT.",
        "IMAGE = 12 is a control token: the start of a picture. pixel(v) = IMAGE + 1 + v, v ∈ bytes, is the token of a pixel with the byte v, between IMAGE and END_IMAGE. END_IMAGE = 269 is a control token: the end of a picture. MEDIUM_IMAGE = 270 is a size control token: a 128 × 128 picture, SD19.",
        "EOS = 271 is a control token: the end of an example; it never enters X as a row, it is the target of the last row of an example (§1). V = 272 is the size of the vocabulary.",
        "TILE = −1 is not a token: it marks a tile row in X (§1). PAD = −2 is not a token: a row after the end of an example in a batch (§1); as a target, it means nothing (§1).",
      ],
      pseudocode: constants,
    },
    {
      title: "1. Tokenization and linearization of the input by a Peano-type curve",
      paragraphs: [
        "A position p = (p_y, p_x) ∈ ℕ² gives the row first, then the column.",
        "The input is seq ∈ Seq[Text | Image] (§0); reading is a pure function of the input, and the parameters of the model take no part in it.",
        "The output is L rows of the context X ∈ ([V] ∪ {TILE})^L and their positions P ∈ ℕ^{L × 2}; a row is a token or a tile, and a tile has TILE in X. The pixels of the n_t tiles of all pictures are the bytes v ∈ bytes^{n_t × s²} and the positions p ∈ ℕ^{n_t × s² × 2}: pixel k of tile j is the byte v[j, k] at the position p[j, k]. Tile j is the j-th TILE row of X: a tile has no index in X, and only this order ties its row to its pixels.",
        "The layout of X: a text is TEXT, its tokens, END_TEXT; a picture is IMAGE, the size token, the tiles, END_IMAGE; N is the row of the size token.",
        "The size token is MEDIUM_IMAGE; read accepts neither a picture of another size nor a text with a token outside TEXT < tok < END_TEXT.",
        "The canvas is the picture padded at the edges with the background 255 to n_y × n_x tiles, H_c × W_c = (n_y·(s − 1) + 1) × (n_x·(s − 1) + 1) pixels: n_y and n_x are the smallest odd numbers no less than ⌈(H_img − 1)/(s − 1)⌉ and ⌈(W_img − 1)/(s − 1)⌉. With an even n_x the snake breaks at the turns, and with an even n_y it ends in the bottom left corner.",
        "The padding: above and on the left, half of it rounded down; the rest below and on the right.",
        "Positions are set by a cursor c ∈ ℕ², at first (0, 0): a token sits at the cursor and moves it by (1, 1); a canvas starts at the cursor and moves it by its size. Positions after a picture depend on its size, not on the number of its tiles. A token: p = c, then c = c + (1, 1). Pixel (y, x) of the canvas: p = c + (y, x), and after the canvas c = c + (H_c, W_c). A tile: p is the position of its center, pixel (s² − 1)/2. Before the first picture the token in row t sits at (t, t), and pixel (y, x) of its canvas at (N + 1 + y, N + 1 + x); a square canvas leaves the cursor on the diagonal: for SD19 the canvas is 137 × 137.",
        "segment lays out a text or a picture from its start: the rows, their positions, the pixels of the tiles and the shift of the cursor; read joins the pieces, and the cursor at the start of each is the sum of the shifts of the ones before.",
        "Pixels get their positions before the canvas is cut into tiles, so a pixel shared by neighbouring tiles has the same position in both.",
        "Tiles are s × s submatrices of the canvas with a stride of s − 1: neighbouring tiles share a row or a column of pixels.",
        "The order is one snake: the strips of tiles run alternately left to right and right to left; a tile with an even column index g_x goes through its rows top to bottom, one with an odd index bottom to top, each row as a snake; a tile starts at the last pixel of the previous one, and every step goes to a neighbouring pixel. The snake runs from the top left corner of the canvas to the bottom right one, so the cursor enters and leaves the canvas by a step of (1, 1).",
        "walk gives the canvas cell of pixel k of tile j for all pixels at once: each of the four levels, the strip, the tile in it, the row of the tile and the pixel in the row, has its own axis of the array; snake chooses the direction elementwise by parity.",
        "The row of a tile sits at its center: with s odd every tile has a center, and it lies in that tile only, the shared pixels being on the edges. In any walk it is pixel (s² − 1)/2 of the snake of the tile: the middle row and in it the middle column. So different tiles have different positions, and RoPE tells their rows apart. The last pixel of a tile is a corner of the grid of tiles, and two diagonal neighbours often end in one corner: for SD19 the 289 tile rows would share 161 corners.",
        "unread(X, v) is the inverse of read: unread(X, v) = seq for X, P, v, p = read(seq); the canvas is put back together by walk, and the size of the picture comes from its size token.",
        "target(X, v) gives the targets of the main stream (§5, §6): the first tokens of the rows, shifted by one, and EOS after the last. Row t predicts the first token of row t + 1, and the last row of an example predicts EOS. The first token of a token is the token itself, and of tile j the token of the pixel the tile starts with, pixel(v[j, 0]): after the size row this is the first pixel of the canvas, after a tile row it is the row's own last pixel, shared with the neighbour. There are no exceptions. The target that means nothing is PAD, which the PAD rows of a stack batch get. The other pixels of a tile are predicted by the rows of its branch (§5, §7). EOS never enters X as a row: read also lays out the prompt that the model continues in recognition and drawing.",
        "stack is a batch of B reads: X and P are padded at the end with PAD rows at the position (0, 0) to the length of the longest example, and the tiles of all examples go one after another, example after example, so tile j is the j-th TILE row of the batch when X is walked row by row. The PAD rows come after all rows of their example, so the rows of the example do not see them (§3).",
        "Constants holds the values of §0; other values are allowed if the layout is valid: s odd and s ≥ 3, at least 10 tokens in the block of the text, exactly 256 in the block of the picture, the blocks, the size token and EOS filling [V] once each, and a picture of at least 1 × 1.",
      ],
      pseudocode: read,
    },
    {
      title: "2. Embeddings and angles",
      paragraphs: [
        "The rows the block works on (§3), and their angles; e is Euler's number. A token enters as its row of the embedding table Ê, a pixel of a tile as the row of its token, a tile row in the stream as its enc (§4), and in pass 3 of the three-pass model as a clean row (§6). Ê and the angles depend on the parameters, so they are computed anew on every forward pass.",
        "rms(x) = x / √(mean(x²) + ε), ε = 10⁻⁵, normalizes along the last axis, without weights.",
        "Emb ∈ ℝ^{V × d}, initialized with elements ~ N(0, 1/d). The rows of Emb are both the input and the output of the model. Ê = rms(Emb) row by row: the table is normalized once rather than every input row, rms(Emb[tok]) = Ê[tok].",
        "LeRoPE gives the angles of a position p = (p_y, p_x): θ_j = pos_j·ω_j, ω_j = e^{δ_j}·10000^{−4⌊j/2⌋/dh}, j ∈ [dh/2], where pos_j = p_y for even j and p_x for odd j. δ ∈ ℝ^{dh/2} is one parameter for all blocks and heads, initialized to 0. The angles only rotate the queries and keys in the block (§3) and do not change the rows of the stream, so attention sees only the shift p_t − p_u along each axis.",
        "pixels(v, p) gives the rows Ê[pixel(v)] and the angles rope(p) of pixels, of all tiles at once: the input of enc (§4) and of the branches (§5).",
        "The arrays of read and stack (numpy) become tensors once, at the input of the forward pass; the functions work over leading axes, so one read and a stack batch (§1), rows [B, L] and the tiles of all examples one after another [n_t, s²], go through them unchanged.",
      ],
      pseudocode: embeddings,
    },
    {
      title: "3. The block and the stack",
      paragraphs: [
        "The block works over a sequence of rows (§2): the stream (§5, §6), a tile in enc (§4) or a branch (§5). Row t sees the rows u ≤ t of its sequence.",
        "rot(x, θ) rotates the pairs (x_j, x_{dh/2 + j}) by the angles θ_j: concat(cos θ ⊙ x_lo − sin θ ⊙ x_hi, sin θ ⊙ x_lo + cos θ ⊙ x_hi).",
        "The parameters of a block: W_q, W_k, W_v, W_O ∈ ℝ^{d × d}, W_up ∈ ℝ^{d × I}, W_down ∈ ℝ^{I × d}, κ ∈ ℝ^H. Initialization: the elements of W_q, W_k, W_v, W_O, W_up ~ N(0, 1/d), the elements of W_down ~ N(0, 1/I), κ = 1.",
        "The projections of head h: Q = (S·W_q)_h, K = (S·W_k)_h, v = (S·W_v)_h; concat(q, k) = rms(concat(Q, K)), one divisor for q and k of the head, the mean taken over 2·dh, so the ratio of their lengths is kept; q̂ = rot(q, θ), k̂ = rot(k, θ).",
        "The attention of row t: r_u = q̂[t, h]·k̂[u, h] over the visible rows u ≤ t, σ = √(mean(r²) + ε) over the same rows, a = softmax(κ_h·ln(t + e)·r/σ), the ssmax of t + 1 visible rows; att[t, h] = Σ_u a_u·v[u, h]. All rows, heads and sequences are computed at once: the scores are one matrix, and visibility is a mask.",
        "The output: Y = S + γ·rms(concat(att[h] : h ∈ [H])·W_O), OUT = Y + γ·rms(silu(Y·W_up)·W_down).",
        "The stack: visits = (0, (1, …, depth − 2) loops times, depth − 1), and for depth = 1 just (0). E = |visits| is the number of visits of blocks per step, and γ = 1/√(2E) is the scale of the residual connection. step(S, θ) goes through the visits in order: visit e gets the output of visit e − 1, so the visits run one after another, and a block that is passed several times gets its own input at each visit.",
        "There is no normalization of its own after SiLU: it would add nothing but a floor. For b = a·W, rms(rms(a)·W) = b/√(mean(b²) + ε·(mean(a²) + ε)), while rms(a·W) = b/√(mean(b²) + ε). So the inner rms only changes the ε floor of the outer one from ε to ε·(mean(a²) + ε).",
        "Only attention mixes rows; row t reads the rows u < t only through their k̂[u], v[u], and its own index only in ln(t + e). So for rows A followed by rows B, the output of the block on the rows A does not depend on B, and on the rows B it depends on A only through the k̂, v of the rows A.",
        "The cache. The stack is causal, like the block: visit e gets, on the rows A, the output of the earlier visits on A, and that does not depend on the rows B after them. So the output of step(concat(A, B), concat(θ_A, θ_B)) on the rows B depends on A only through the k̂, v of the rows A at every visit, the cache KV_A. We write this output, together with the cache KV of the rows concat(A, B), as step(B, θ_B, KV_A). It costs |B| new rows on top of the cache, not all |A| + |B| rows anew; step(S, θ) without a cache gives the output and the cache of the rows S.",
        "Several sequences on top of one cache are computed at once, and each may see only the start of the cache: m is how many first rows of the cache it sees. Row i of such a sequence is row t = m + i: it sees the rows u < m of the cache and its own rows up to i. This is how the branch of the tile in row t sees the rows 0 … t − 1 of the stream of pass 2, the tokens before the picture and the rows of all tiles before it in snake order, and, of its own rows, its pixels up to the current one (§5).",
      ],
      pseudocode: block,
    },
    {
      title: "4. Pass 1: the tile rows",
      paragraphs: [
        "Each tile is compressed into a vector, one row of the stream: the rms of the output of step (§3) at the last pixel of the tile. A tile is read without context: only its own pixels, without the rows of the stream and without other tiles. So all tiles are read in parallel, and pass 2 (§5) stitches their rows into the stream. Nothing is predicted in pass 1 and no loss is computed: the pixel rows would predict the same pixels as the branches in pass 2 (§5), only without context, and such a prediction would never be used. Pass 1 is the same in both models; in the three-pass model its tile row is a draft: in pass 3 the clean row takes its place (§6).",
        "enc(T) = rms(OUT[s² − 1]), where OUT, _ = step(pixels(T)), is the vector of the tile T, its row in the stream; there it sits at the center of the tile (§1).",
        "All tiles, of all pictures of all examples of a batch, are computed at once, by one call of step: each tile is its own sequence of s² rows, and pixel k is its row k.",
        "The stream: S[b, t] = Ê[X[b, t]] for a token, enc(T_j) for the j-th TILE row, tile j (§1), and 0 for PAD; the angles are θ = rope(P); the input is one read or a stack batch (§1).",
        "A tile does not read the history before its picture. Otherwise the tiles of the second picture would wait for the stream before it, and with it the tile rows of the first: the passes would run one after another, one per picture. Reading only the rows before the first tile of the example would not help: the second picture would get the history of the first, without its own IMAGE and without the text between the pictures. Nor does a tile read the size row: that row predicts the first pixel of the canvas in pass 2, and the pixels of the tiles see it there (§5).",
        "A tile row depends only on the bytes of the tile and on the differences of the positions of its pixels: attention sees only shifts of positions (§2), and ssmax the index of the pixel in the tile. So tiles with the same bytes in the same walk give one row wherever they stand. The place of the tile on the canvas reaches its row in the stream, where the row stands at the center of the tile, and its pixels in the branch, where they see the rows of the stream at their positions (§5).",
      ],
      pseudocode: passOne,
    },
    {
      title: "5. Pass 2: the stream and the branches",
      paragraphs: [
        "The stream reads the rows of pass 1; the branch of a tile reads on through all pixels of the tile after the rows of the stream before it.",
        "The stream: OUT, KV = step(S, θ), where S, θ = stream(X, P, v, p) (§4) and KV is the cache of its rows at every visit (§3).",
        "The branch of the tile in row t of example b: branch(t) = step(concat(S[b, 0 : t], S_T), concat(θ[b, 0 : t], θ_T))[t :], where S_T, θ_T = pixels(v[j], p[j]) (§2) are all s² pixels of the tile. Row k of the branch is pixel k, and for k < s² − 1 it predicts pixel k + 1 (§7). The row of the last pixel predicts the same as the row of the tile in the stream, y[b, t] (§1): the branch is the stream with the tile unfolded into its pixels, and after the last pixel comes the row of the stream after the tile. Its first token is the pixel the next tile starts with, that is, this row's own pixel, and after the last tile END_IMAGE.",
        "The tile's own row S[b, t] does not enter the branch: it knows all pixels of the tile.",
        "The row of the stream before the tile predicts, by the rule of the stream, the pixel the tile starts with (§1, target): after the size row the first pixel of the canvas, after the row of the previous tile the last pixel of that tile. The branch does not compute this row: it takes the rows of the stream before the tile as they are, and its own rows are only the pixel rows.",
        "By the cache (§3) the rows S[b, 0 : t] of the branch coincide with the rows of the stream at every visit; so branch(t) = step(S_T, θ_T, KV[b]) with m = t: the branch computes only its s² rows and sees the rows 0 … t − 1 of the stream, the tokens before the picture and the rows of all tiles before it in snake order, each at its position.",
        "The branches of all tiles of a batch are computed at once, by one call of step: the branch of tile j reads the cache of its example b_j and sees its first m = t_j rows. No branch sees PAD rows: they come after all rows of the example.",
        "The stream and the branches read only the rows of pass 1 and do not wait for each other, so this is one pass. Thus every tile is read twice: in pass 1 without context, for its row, and in a branch on top of the stream, for the predictions of its pixels.",
        "In the two-pass model the output of the branch at the last pixel, a summary of the tile in context, predicts the same as the row of the tile in the stream but does not go into the stream; the stream keeps the tile row of pass 1, read without context. The stream is the main one: its rows predict the first tokens of the next rows, target (§1, §7), and the rows before tiles predict the pixels the tiles start with.",
        "In the three-pass model the rms of the output of the branch at the last pixel is the clean row of the tile (§6), a summary of the tile in context: the text and the draft rows of earlier tiles. The stream here is the stream of draft rows: its rows predict nothing and only give the branches context. target is predicted by the stream of pass 3, including the pixels the tiles start with: the size row with the same output as here, since the rows before the first tile are tokens only, and a tile row with its clean row. The branches do not wait for the clean rows: they see the earlier tiles as drafts.",
      ],
      pseudocode: passTwo,
    },
    {
      title: "6. Pass 3: the clean rows",
      paragraphs: [
        "Pass 3 exists only in the three-pass model. The stream of pass 2 gets clean rows in the places of the tiles and goes through step anew.",
        "S¹ = S except the tile rows: S¹[b, t] = rms(branch(t)[s² − 1]); OUT = step(S¹, θ) is the main stream of the three-pass model. The angles are the same: a clean row stands at the center of its tile.",
        "The rows of OUT predict the first tokens of the next rows, target (§1, §7), like the stream of the two-pass model; the rows before the first tile are tokens only, and in passes 2 and 3 they coincide.",
        "Pass 3 waits for the branches: the clean rows are their outputs. So there are three sequential passes, however many tiles there are.",
        "Drawing (§13) does not need pass 3: the pixels are predicted by the size row and the branches, and those see the draft rows. The clean rows are needed by the rows after the picture, END_IMAGE and the text.",
        "Model holds the parameters of both models, and passes chooses the model: forward is all of its passes over a batch.",
      ],
      pseudocode: passThree,
    },
    {
      title: "7. Losses",
      paragraphs: [
        "Every row that has something to predict gives a cross-entropy of a softmax over the whole vocabulary: the logits are the scalar products of the output row with the rows of Ê. The vocabulary is whole because the kind of the next token is not always known: after a text token comes a text token or END_TEXT, after END_TEXT comes TEXT, IMAGE or EOS.",
        "ce(o, tok) = ln Σ_u e^{z_u} − z_tok, with z = o·Êᵀ, the same table as at the input (§2).",
        "The rows and their targets: a row of the main stream predicts the first token of the next row, y (§1), a token or the pixel a tile starts with, except the rows whose target is PAD; row k < s² − 1 of the branch of a tile predicts its pixel k + 1; the row of the last pixel predicts the target y of the row of this tile in the stream (§5).",
        "loss is the sum of ce over all these rows. The targets are the same in both models; y is predicted by the stream of pass 2 in the two-pass model and of pass 3 in the three-pass one (§5, §6).",
        "Within its tile every pixel is the target of exactly one row: the pixel the tile starts with of the row of the stream before the tile, pixel k ≥ 1 of row k − 1 of its branch. On top of that, the pixel tile j starts with is the target of the row of the last pixel of the branch of tile j − 1; this is a copy, as for the row of tile j − 1 in the stream: the pixel is that row's own. After the last tile this row predicts END_IMAGE. So a pixel of the canvas is a target as many times as the tiles it lies in, and once more for every junction in it: the last pixel of tile j − 1, which tile j starts with, is copied once more by the row of the last pixel of the branch of tile j − 1. A junction on the edge of the canvas lies in two tiles and is a target three times: in the branch of tile j − 1 by the rows of the second to last and the last pixel, and after the row of this tile in the stream. Two diagonal neighbours often end in one interior corner of the grid: such a corner lies in four tiles and is a junction twice, a target six times. For SD19 the 288 junctions lie in 160 cells: 32 on the edge of the canvas, 128 inside. The shared columns and rows of neighbouring tiles are targets in both tiles. Padding is a target too. For SD19 a picture has 289·81 + 288 = 23,697 pixel targets against 137² = 18,769 pixels of the canvas: 16,384 are the predictions the picture is drawn from (§13), each of its pixels once, where the snake first meets it; 2,385 are padding, which is given in drawing; 4,928 are repeated predictions of shared pixels, padding among them, which in drawing are taken from the canvas.",
      ],
      pseudocode: losses,
    },
    {
      title: "8. The batch",
      paragraphs: [
        "A batch is B pairs (img_i, c_i): an SD19 picture and its digit. Even examples are read in recognition order, odd ones in drawing order. All examples of a batch are one stack (§1) and one forward pass. The losses are split by the kind of target: a text token, or everything else, the pixels and the control tokens.",
        "L_text, L_img = (1/B)·Σ_i losses(example(i)) (§7).",
        "modalityNorm: g = ∇L_text/max(‖∇L_text‖, 10⁻³⁰) + ∇L_img/max(‖∇L_img‖, 10⁻³⁰), where ‖·‖ is the norm over all parameters together; otherwise g = ∇(L_text + L_img).",
      ],
      pseudocode: batch,
    },
    {
      title: "9. The optimizer",
      paragraphs: [
        "AdamW with warmup and cosine decay: k is the number of the step, from 1, K is the number of steps, and g is the gradient of the batch (§8).",
        "lr(k, K): a linear warmup over max(1, ⌊K/100⌋) steps to η_max = 0.003, then a constant rate, and over the last ⌊K/10⌋ steps a cosine decay η_max/2·(1 + cos(π·(k − start)/(cool + 1))): it would reach 0 at step K + 1, so the last step is not empty.",
        "AdamW: β1 = 0.9, β2 = 0.98, ε = 10⁻⁸, decay λ = 0.1 on all parameters except δ of LeRoPE (§2) and κ of the blocks (§3). The decay θ·(1 − η·λ) comes before the Adam step, and ε is added after the bias corrections, as torch.optim.AdamW computes it.",
      ],
      pseudocode: optimizer,
    },
    {
      title: "10. Recognition",
      paragraphs: [
        "Recognition is the distribution of the token after the TEXT row that follows the picture: the same softmax over the whole vocabulary as in the losses (§7); the probability of the digit c is its element D_c. The TEXT row sees only the rows before it, so the rows after it are not needed. In the two-pass model it needs pass 1 and the stream of pass 2, without the branches. In the three-pass model it needs all three passes: the tile rows in the stream of pass 3 are clean rows, and the branches give them.",
      ],
      pseudocode: recognition,
    },
    {
      title: "11. Data",
      paragraphs: [
        "The digits of NIST SD19 and their split by writers, as in C++: training and validation are the partitions hsf_{0,1,2,3,6,7}, and the test is hsf_4, other writers. An example is a pair (PNG, c).",
        "load reads a grey PNG: SD19 stores RGB with R = G = B, so grey is exact; 0 is ink and 255 the background.",
        "The writer of a file comes from writer-index/3c/hsf_p.mit.",
        "Validation is whole writers, ⌊(n + 2)/5⌋ of n examples, the closest to 20%: the writers go in the order (r_w, w), where r_w are the 32-bit numbers of mt19937(17), one per writer in the order of their names. A 0/1 subset sum in this order stops as soon as the goal is reached, and parent[m] is the first writer at which the sum m is reached.",
        "The test hsf_4: the digits in order, and the files of a digit in the order of their names.",
      ],
      pseudocode: data,
    },
    {
      title: "12. Training",
      paragraphs: [
        "K updates (§9) on batches of B examples (§8). The examples go by epochs, each in a new random order; a batch can take the end of one epoch and the start of the next. The evaluation is recognition (§10): the answer is the most probable digit.",
        "The settings of the C++ run two-pass-w64-both: d = 64, H = 4, I = 128, depth = 4, loops = 1, K = 1650, B = 256, η_max = 0.003, modalityNorm. main is this run: training on the training part of SD19 (§11), with passes = 2 by default, then the accuracy and ce on validation; report prints the losses of every update. The v3 model has not been trained, in either two or three passes.",
      ],
      pseudocode: training,
      sources: [readme],
    },
    {
      title: "13. Drawing",
      paragraphs: [
        "Drawing is reading a drawing example ((D_c), img) (§8) in which the pixels are chosen along the way: a pixel is drawn from the row that predicts it in the losses (§7). That a pixel comes next is known from the layout, so the softmax over the whole vocabulary under this condition is the softmax over the pixel tokens.",
        "The rows go on top of the cache of the rows before them (§3): the stream is the prompt TEXT, D_c, END_TEXT, IMAGE, MEDIUM_IMAGE in one step, then the rows of finished tiles one by one; the branch of tile j is its pixels on top of the cache of the stream before the tile. A step of the branch takes all pixels up to the next one to draw, and that one is drawn from the output of the last row of the step; the pixels known by then, padding and those shared with earlier tiles, need no steps of their own.",
        "The branch does not compute the rows from the last drawn pixel of the tile on: they predict nothing that is drawn, and the cache of the branch is not needed after the tile.",
        "The first pixel of the canvas is predicted by the size row in the stream (§1, §5), and pixel k ≥ 1 of a tile by row k − 1 of its branch; if the first pixel of the canvas is padding, as for SD19, the prediction of the size row is not needed.",
        "The pixels of the padding are given: the background 255, as in reading. A pixel shared with an earlier tile is taken from the canvas: its value was already chosen where reading first meets it. The last pixel of tile j − 1, which tile j starts with, is taken the same way.",
        "A finished tile is read once more, without context, as in pass 1 (§4), and its row goes into the stream: so in drawing, too, every tile is read twice, by its branch while it is drawn and without context once it is finished. Of a tile row only its cache k̂, v is needed, for the rows after it: the branches of the next tiles, and for the last tile the END_IMAGE row and the rows after it. The tile row itself predicts the last pixel of this tile, which is already on the canvas, and for the last tile the token END_IMAGE, which the layout gives.",
        "Drawing is the same in both models: in the three-pass model neither the clean rows nor pass 3 are needed, and the branches see the draft rows, as in training.",
        "All B digits are drawn at once: the prompts have one length, and the pictures one layout.",
        "Every row is computed once on top of the cache of all rows before it, so drawing computes the same rows as reading a drawing example for training, only in parts, without the tile rows from the last drawn pixel on and without the END_IMAGE row: the ln p of the chosen pixels is the −ce of their rows in the losses under the softmax over the pixel tokens.",
      ],
      pseudocode: drawing,
    },
  ],
};
