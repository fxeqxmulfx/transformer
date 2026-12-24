//! The canvas, its tiles and the rows of the two orders: §0 and §1 of `model_v5.md`, as `v5.hpp` and `v5.cu` of
//! `capri_centi_image_recognize` lay them out.

/// §0: the side of a tile and its pixels.
pub const SIDE: usize = 9;
pub const PIXELS: usize = SIDE * SIDE;
/// §0: the vocabulary. The digit `c` is `TEXT + 1 + c` and the byte `v` is `IMAGE + 1 + v`.
pub const TEXT: u32 = 0;
pub const END_TEXT: u32 = 11;
pub const IMAGE: u32 = 12;
pub const END_IMAGE: u32 = 269;
pub const MEDIUM_IMAGE: u32 = 270;
pub const END_OF_SEQUENCE: u32 = 271;
pub const VOCABULARY: usize = 272;
/// The token of the first byte, 0.
pub const FIRST_PIXEL: u32 = IMAGE + 1;

pub const fn digit_token(digit: u32) -> u32 {
    TEXT + 1 + digit
}

pub const fn pixel_token(byte: u8) -> u32 {
    FIRST_PIXEL + byte as u32
}

/// Whether a target is text, `L_text`: a digit, the tokens strictly between TEXT and END_TEXT.
pub const fn is_text(token: u32) -> bool {
    TEXT < token && token < END_TEXT
}

/// Row `index` of a snake of `length`: forward on even rows, backward on odd ones.
fn snake(row: usize, length: usize) -> impl Iterator<Item = usize> {
    (0..length).map(move |index| if row % 2 == 0 { index } else { length - 1 - index })
}

/// §1: the canvas of background 255 around an image of `height` by `width`, `strips` by `columns` tiles of 9 by 9 that
/// share a row or a column with their neighbours, both counts odd, read in one snake from the top left corner to the
/// bottom right one, strip after strip, tile after tile, each tile starting at the last pixel of the one before. The
/// walk inside a tile is one of four, `2 (strip mod 2) + column mod 2`.
pub struct Canvas {
    pub height: usize,
    pub width: usize,
    pub strips: usize,
    pub columns: usize,
    pub canvas_height: usize,
    pub canvas_width: usize,
    /// The image starts at this row and column of the canvas.
    pub top: usize,
    pub left: usize,
    pub tiles: usize,
    /// `[tiles · PIXELS]`: `y · canvas_width + x` of pixel `k` of tile `j`.
    pub place: Vec<usize>,
    /// `[tiles · PIXELS]`: its `(y, x)`.
    pub point: Vec<(usize, usize)>,
    /// `[tiles · PIXELS]`: a pixel of the image that no earlier pixel visits, what drawing samples.
    pub fresh: Vec<bool>,
    /// `[tiles]`: the walk of each tile.
    pub walk: Vec<usize>,
    /// `[4 · PIXELS]`: `(dy, dx)` of pixel `k` from the top left corner of its tile, for each walk.
    pub local: Vec<(usize, usize)>,
}

impl Canvas {
    pub fn new(height: usize, width: usize) -> Self {
        assert!(height >= 1 && width >= 1, "an image is at least 1 by 1");
        // Odd counts: with an even number of columns the snake breaks at the turns, and with an even number of strips
        // it ends at the bottom left corner.
        let count = |side: usize| 2 * (((side - 1) + (SIDE - 2)) / (SIDE - 1) / 2) + 1;
        let (strips, columns) = (count(height), count(width));
        let canvas_height = strips * (SIDE - 1) + 1;
        let canvas_width = columns * (SIDE - 1) + 1;
        let (top, left) = ((canvas_height - height) / 2, (canvas_width - width) / 2);
        let mut canvas = Self {
            height,
            width,
            strips,
            columns,
            canvas_height,
            canvas_width,
            top,
            left,
            tiles: strips * columns,
            place: Vec::new(),
            point: Vec::new(),
            fresh: Vec::new(),
            walk: Vec::new(),
            local: Vec::new(),
        };
        let mut seen = vec![false; canvas_height * canvas_width];
        for strip in 0..strips {
            for column in snake(strip, columns) {
                canvas.walk.push(2 * (strip % 2) + column % 2);
                for down in snake(column, SIDE) {
                    for right in snake(strip + down, SIDE) {
                        let (y, x) = (strip * (SIDE - 1) + down, column * (SIDE - 1) + right);
                        let inside = (top..top + height).contains(&y) && (left..left + width).contains(&x);
                        canvas.place.push(y * canvas_width + x);
                        canvas.point.push((y, x));
                        canvas.fresh.push(inside && !seen[y * canvas_width + x]);
                        seen[y * canvas_width + x] = true;
                    }
                }
            }
        }
        for strip in 0..2 {
            for column in 0..2 {
                for down in snake(column, SIDE) {
                    for right in snake(strip + down, SIDE) {
                        canvas.local.push((down, right));
                    }
                }
            }
        }
        canvas
    }

    /// The bytes `[tiles · PIXELS]` of the tiles of an image `[height · width]`, 255 outside it.
    pub fn tiles_of(&self, image: &[u8], bytes: &mut [u8]) {
        for (byte, &(y, x)) in bytes.iter_mut().zip(&self.point) {
            let inside =
                (self.top..self.top + self.height).contains(&y) && (self.left..self.left + self.width).contains(&x);
            *byte = if inside { image[(y - self.top) * self.width + x - self.left] } else { 255 };
        }
    }
}

/// A row of the main stream before its example fills it in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Slot {
    Token(u32),
    /// The row of tile `j`, which pass 1 makes.
    Tile(usize),
    /// The example's digit.
    Digit,
}

/// What a row of the main stream predicts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    Token(u32),
    /// The pixel that tile `j` starts with.
    FirstPixel(usize),
    Digit,
}

/// §1: the rows of one order. Recognition: IMAGE, MEDIUM_IMAGE, the tiles, END_IMAGE, TEXT, the digit, END_TEXT;
/// drawing: TEXT, the digit, END_TEXT, IMAGE, MEDIUM_IMAGE, the tiles, END_IMAGE. Row `t` predicts the first token of
/// row `t + 1`, the last row END_OF_SEQUENCE; the first token of a tile is the pixel it starts with.
pub struct Order {
    pub drawing: bool,
    /// The row of the size token, MEDIUM_IMAGE: tile `j` is row `size_row + 1 + j`.
    pub size_row: usize,
    /// The row of TEXT.
    pub text_row: usize,
    pub slots: Vec<Slot>,
    pub targets: Vec<Target>,
    /// `[rows]`: `(y, x)` of each row; a tile row at the center of its tile.
    pub position: Vec<(u32, u32)>,
    /// `[tiles · PIXELS]`: the position of each pixel of each fork.
    pub pixel_position: Vec<(u32, u32)>,
    /// Targets of an example outside the text: the row before each tile, every row of each fork, and the other rows
    /// of the main stream whose target is not the digit.
    pub image_targets: usize,
}

impl Order {
    pub fn new(canvas: &Canvas, drawing: bool) -> Self {
        let tiles = canvas.tiles;
        let words = [Slot::Token(TEXT), Slot::Digit, Slot::Token(END_TEXT)];
        let mut slots = Vec::new();
        if drawing {
            slots.extend(words);
        }
        slots.extend([Slot::Token(IMAGE), Slot::Token(MEDIUM_IMAGE)]);
        let size_row = slots.len() - 1;
        slots.extend((0..tiles).map(Slot::Tile));
        slots.push(Slot::Token(END_IMAGE));
        if !drawing {
            slots.extend(words);
        }
        let rows = slots.len();
        let text_row = slots.iter().position(|&slot| slot == Slot::Token(TEXT)).expect("every order has TEXT");
        // The cursor: a token at row t ≤ size_row sits at (t, t), canvas pixel (y, x) at (size_row + 1 + y, size_row
        // + 1 + x), the token at row size_row + 1 + tiles + i at (size_row + 1 + canvas_height + i, ..).
        let center = (PIXELS - 1) / 2;
        let position = (0..rows)
            .map(|row| {
                if row <= size_row {
                    (row as u32, row as u32)
                } else if row <= size_row + tiles {
                    let (y, x) = canvas.point[(row - size_row - 1) * PIXELS + center];
                    ((size_row + 1 + y) as u32, (size_row + 1 + x) as u32)
                } else {
                    ((row - tiles + canvas.canvas_height) as u32, (row - tiles + canvas.canvas_width) as u32)
                }
            })
            .collect();
        let pixel_position =
            canvas.point.iter().map(|&(y, x)| ((size_row + 1 + y) as u32, (size_row + 1 + x) as u32)).collect();
        let targets: Vec<Target> = (0..rows)
            .map(|row| match slots.get(row + 1) {
                None => Target::Token(END_OF_SEQUENCE),
                Some(Slot::Token(token)) => Target::Token(*token),
                Some(Slot::Tile(tile)) => Target::FirstPixel(*tile),
                Some(Slot::Digit) => Target::Digit,
            })
            .collect();
        let others = targets.iter().filter(|target| matches!(target, Target::Token(_))).count();
        Self {
            drawing,
            size_row,
            text_row,
            slots,
            targets,
            position,
            pixel_position,
            image_targets: tiles * (PIXELS + 1) + others,
        }
    }

    pub fn rows(&self) -> usize {
        self.slots.len()
    }

    /// The main-stream rows a fork of tile `j` reads: those up to the row before the tile.
    pub fn visible(&self, tile: usize) -> usize {
        self.size_row + 1 + tile
    }

    /// The token row `row` of an example of `digit` and tile bytes `[tiles · PIXELS]` predicts.
    pub fn target_token(&self, row: usize, digit: u32, bytes: &[u8]) -> u32 {
        match self.targets[row] {
            Target::Token(token) => token,
            Target::Digit => digit_token(digit),
            Target::FirstPixel(tile) => pixel_token(bytes[tile * PIXELS]),
        }
    }

    /// The token pixel `k` of the fork of tile `j` predicts: the next pixel of its tile, and from its last pixel what
    /// the tile's row predicts, the pixel the next tile starts with or, after the last tile, END_IMAGE.
    pub fn fork_target(&self, tiles: usize, tile: usize, pixel: usize, bytes: &[u8]) -> u32 {
        if pixel + 1 < PIXELS {
            pixel_token(bytes[tile * PIXELS + pixel + 1])
        } else if tile + 1 < tiles {
            pixel_token(bytes[(tile + 1) * PIXELS])
        } else {
            match self.targets[self.size_row + tiles] {
                Target::Token(token) => token,
                other => panic!("the last tile's row predicts {other:?}"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 128 by 128 digit: 289 tiles of a 137 by 137 canvas, 295 rows in each order, and 23,703 image targets, which
    /// with the digit make the 23,704 of `Transformer.CapriCenti.V5.loss_zero`.
    #[test]
    fn digit_layout() {
        let canvas = Canvas::new(128, 128);
        assert_eq!(
            (canvas.strips, canvas.columns, canvas.canvas_height, canvas.top, canvas.tiles),
            (17, 17, 137, 4, 289)
        );
        for drawing in [false, true] {
            let order = Order::new(&canvas, drawing);
            assert_eq!((order.rows(), order.image_targets), (295, 23_703));
            assert_eq!(order.targets.iter().filter(|&&target| target == Target::Digit).count(), 1);
        }
        let recognition = Order::new(&canvas, false);
        assert_eq!((recognition.size_row, recognition.text_row), (1, 292));
        let drawing = Order::new(&canvas, true);
        assert_eq!((drawing.size_row, drawing.text_row), (4, 0));
    }

    /// The snake visits each pixel of the canvas, each step to a neighbour, each tile starts at the last pixel of the
    /// one before, pixel 40 is a tile's center, and the walk ends at the bottom right corner.
    #[test]
    fn snake_covers_the_canvas() {
        for (height, width) in [(128, 128), (20, 27), (9, 9), (25, 25), (1, 1)] {
            let canvas = Canvas::new(height, width);
            let mut seen = vec![false; canvas.canvas_height * canvas.canvas_width];
            for (index, &(y, x)) in canvas.point.iter().enumerate() {
                seen[y * canvas.canvas_width + x] = true;
                if index > 0 && index % PIXELS != 0 {
                    let (before_y, before_x) = canvas.point[index - 1];
                    assert_eq!(y.abs_diff(before_y) + x.abs_diff(before_x), 1);
                }
                if index % PIXELS == 0 && index > 0 {
                    assert_eq!(canvas.point[index - 1], (y, x));
                }
            }
            assert!(seen.iter().all(|&visited| visited));
            assert_eq!(*canvas.point.last().unwrap(), (canvas.canvas_height - 1, canvas.canvas_width - 1));
            assert_eq!(canvas.fresh.iter().filter(|&&fresh| fresh).count(), height * width);
            for tile in 0..canvas.tiles {
                let (y, x) = canvas.point[tile * PIXELS + 40];
                assert_eq!((y % 8, x % 8), (4, 4));
                let walk = canvas.walk[tile];
                let (corner_y, corner_x) =
                    canvas.point[tile * PIXELS..(tile + 1) * PIXELS].iter().min().copied().unwrap();
                for pixel in 0..PIXELS {
                    let (down, right) = canvas.local[walk * PIXELS + pixel];
                    let (y, x) = canvas.point[tile * PIXELS + pixel];
                    assert_eq!((y - corner_y, x - corner_x), (down, right));
                }
            }
        }
    }
}
