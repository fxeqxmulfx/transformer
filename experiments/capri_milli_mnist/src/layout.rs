//! The tokens and the two orders of an example: a 28 by 28 MNIST digit of black and white pixels, read as one snake of
//! 784 pixel tokens that visits each pixel once, and the rows of an example numbered end to end.

pub use capri_centi_v5::layout::{END_TEXT, TEXT, digit_token, is_text};

/// The side of an MNIST digit, and its pixels.
pub const SIDE: usize = 28;
pub const PIXELS: usize = SIDE * SIDE;
/// The vocabulary: TEXT, the digit `c` at `TEXT + 1 + c` and END_TEXT as Capri-Centi has them, then the image's.
pub const IMAGE: u32 = 12;
pub const BLACK: u32 = 13;
pub const WHITE: u32 = 14;
pub const END_IMAGE: u32 = 15;
pub const END_OF_SEQUENCE: u32 = 16;
pub const VOCABULARY: usize = 17;
/// The byte of MNIST from which a pixel is white, the ink: MNIST's background is 0.
pub const THRESHOLD: u8 = 128;

pub const fn pixel_token(byte: u8) -> u32 {
    if byte >= THRESHOLD { WHITE } else { BLACK }
}

/// The byte a drawn pixel token stands for.
pub const fn token_byte(token: u32) -> u8 {
    if token == WHITE { 255 } else { 0 }
}

/// The pixel `(y, x)` at step `step` of the snake: the rows from the top, the even ones from the left and the odd ones
/// from the right, so that each step goes to a neighbour.
pub const fn snake(step: usize) -> (usize, usize) {
    let (y, along) = (step / SIDE, step % SIDE);
    if y % 2 == 0 { (y, along) } else { (y, SIDE - 1 - along) }
}

/// What a row of an example holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Token(u32),
    Digit,
    /// The pixel at a step of the snake.
    Pixel(usize),
}

/// The rows of one order: recognition, `IMAGE, pixels, END_IMAGE, TEXT, digit, END_TEXT`, or drawing, `TEXT, digit,
/// END_TEXT, IMAGE, pixels, END_IMAGE`. Row `t` predicts row `t + 1`, and the last row END_OF_SEQUENCE.
pub struct Order {
    pub drawing: bool,
    pub slots: Vec<Slot>,
    /// The row of IMAGE: the pixel of step `s` is row `image_row + 1 + s`.
    pub image_row: usize,
    /// The row of TEXT, which predicts the digit.
    pub text_row: usize,
    /// `(y, x)` of each row, which 2D LeRoPE rotates by: a token at row `t` up to IMAGE sits at `(t, t)`, the pixel
    /// `(y, x)` at `(image_row + 1 + y, image_row + 1 + x)`, and the `i`-th row after the last pixel at
    /// `(image_row + 1 + SIDE + i, image_row + 1 + SIDE + i)`.
    pub position: Vec<(u32, u32)>,
}

impl Order {
    pub fn new(drawing: bool) -> Self {
        let words = [Slot::Token(TEXT), Slot::Digit, Slot::Token(END_TEXT)];
        let mut slots = Vec::new();
        if drawing {
            slots.extend(words);
        }
        let image_row = slots.len();
        slots.push(Slot::Token(IMAGE));
        slots.extend((0..PIXELS).map(Slot::Pixel));
        slots.push(Slot::Token(END_IMAGE));
        if !drawing {
            slots.extend(words);
        }
        let text_row = slots.iter().position(|&slot| slot == Slot::Token(TEXT)).expect("every order has TEXT");
        let corner = image_row + 1;
        let position = slots
            .iter()
            .enumerate()
            .map(|(row, slot)| match *slot {
                Slot::Pixel(step) => {
                    let (y, x) = snake(step);
                    ((corner + y) as u32, (corner + x) as u32)
                }
                _ if row <= image_row => (row as u32, row as u32),
                _ => {
                    let after = (corner + SIDE + row - (corner + PIXELS)) as u32;
                    (after, after)
                }
            })
            .collect();
        Self { drawing, slots, image_row, text_row, position }
    }

    pub fn rows(&self) -> usize {
        self.slots.len()
    }

    /// The token of `slot` in an example of `digit` and image `bytes`, 28 by 28 row by row.
    pub fn token(slot: Slot, digit: u32, bytes: &[u8]) -> u32 {
        match slot {
            Slot::Token(token) => token,
            Slot::Digit => digit_token(digit),
            Slot::Pixel(step) => {
                let (y, x) = snake(step);
                pixel_token(bytes[y * SIDE + x])
            }
        }
    }

    /// The tokens of the rows, and the token each row predicts.
    pub fn tokens(&self, digit: u32, bytes: &[u8]) -> (Vec<i32>, Vec<i32>) {
        let sources: Vec<i32> = self.slots.iter().map(|&slot| Self::token(slot, digit, bytes) as i32).collect();
        let targets = sources[1..].iter().copied().chain([END_OF_SEQUENCE as i32]).collect();
        (sources, targets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The snake visits each of the 784 pixels once, each step to a neighbour, from the top left corner.
    #[test]
    fn snake_visits_each_pixel_once() {
        let mut seen = [false; PIXELS];
        for step in 0..PIXELS {
            let (y, x) = snake(step);
            assert!(!seen[y * SIDE + x], "step {step} comes back to ({y}, {x})");
            seen[y * SIDE + x] = true;
            if step > 0 {
                let (before_y, before_x) = snake(step - 1);
                assert_eq!(y.abs_diff(before_y) + x.abs_diff(before_x), 1, "step {step}");
            }
        }
        assert!(seen.iter().all(|&visited| visited));
        assert_eq!((snake(0), snake(PIXELS - 1)), ((0, 0), (SIDE - 1, 0)));
    }

    /// 789 rows in each order, one digit target, and positions that no two rows share.
    #[test]
    fn orders() {
        let bytes: Vec<u8> = (0..PIXELS).map(|pixel| if pixel % 3 == 0 { 255 } else { 0 }).collect();
        for drawing in [false, true] {
            let order = Order::new(drawing);
            assert_eq!(order.rows(), 789);
            let (sources, targets) = order.tokens(7, &bytes);
            assert_eq!(targets.iter().filter(|&&target| is_text(target as u32)).count(), 1);
            assert_eq!(targets[order.text_row], digit_token(7) as i32);
            assert_eq!(*targets.last().unwrap(), END_OF_SEQUENCE as i32);
            assert_eq!(sources[order.image_row + 1 + 3], WHITE as i32);
            assert_eq!(sources[order.image_row + 1 + 4], BLACK as i32);
            let mut positions = order.position.clone();
            positions.sort_unstable();
            positions.dedup();
            assert_eq!(positions.len(), order.rows());
        }
        assert_eq!((Order::new(false).image_row, Order::new(false).text_row), (0, 786));
        assert_eq!((Order::new(true).image_row, Order::new(true).text_row), (3, 0));
        // The row after the last pixel sits one step past the canvas's corner.
        let drawing = Order::new(true);
        assert_eq!(drawing.position[drawing.image_row + 1 + PIXELS], (4 + 28, 4 + 28));
    }
}
