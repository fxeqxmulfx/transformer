use crate::{Error, Rng};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

pub struct Panel {
    w: usize,
    h: usize,
    gray: Vec<u8>,
}

impl Panel {
    pub fn scan(gray: &[u8]) -> Self {
        Self {
            w: 128,
            h: 128,
            gray: gray.to_vec(),
        }
    }
    pub fn load(path: &Path) -> Result<Self, Error> {
        let mut decoder = png::Decoder::new(BufReader::new(File::open(path)?));
        decoder.set_transformations(png::Transformations::normalize_to_color8());
        let mut reader = decoder.read_info()?;
        let mut buffer = vec![0; reader.output_buffer_size().ok_or("PNG too large")?];
        let info = reader.next_frame(&mut buffer)?;
        let channels = info.color_type.samples();
        let gray = buffer[..info.buffer_size()]
            .chunks_exact(channels)
            .map(|pixel| {
                let v = if channels < 3 {
                    pixel[0] as u32
                } else {
                    (299 * pixel[0] as u32 + 587 * pixel[1] as u32 + 114 * pixel[2] as u32 + 500)
                        / 1000
                };
                let alpha = if channels == 2 || channels == 4 {
                    pixel[channels - 1] as u32
                } else {
                    255
                };
                ((v * alpha + 255 * (255 - alpha) + 127) / 255) as u8
            })
            .collect();
        Ok(Self {
            w: info.width as usize,
            h: info.height as usize,
            gray,
        })
    }

    // Fit the ink inside a square with a one-pixel margin. Sample 4 x 4 subpixels per output pixel.
    pub fn fit(&self, side: usize) -> Vec<u8> {
        let (mut x0, mut y0, mut x1, mut y1) = (self.w, self.h, 0, 0);
        for (i, &v) in self.gray.iter().enumerate() {
            if v < 128 {
                let (x, y) = (i % self.w, i / self.w);
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
        let mut out = vec![255; side * side];
        if x1 <= x0 {
            return out;
        }
        let scale = (x1 - x0).max(y1 - y0) as f64 / (side - 2) as f64;
        let cx = (x0 + x1) as f64 / 2.;
        let cy = (y0 + y1) as f64 / 2.;
        for (i, value) in out.iter_mut().enumerate() {
            let mut total = 0u32;
            for sy in 0..4 {
                for sx in 0..4 {
                    let coordinate = |p: usize, sub: usize, middle: f64| {
                        ((p as f64 + (sub as f64 + 0.5) / 4. - side as f64 / 2.) * scale + middle)
                            .floor() as isize
                    };
                    let x = coordinate(i % side, sx, cx);
                    let y = coordinate(i / side, sy, cy);
                    total += if x >= 0 && y >= 0 && x < self.w as isize && y < self.h as isize {
                        self.gray[y as usize * self.w + x as usize] as u32
                    } else {
                        255
                    };
                }
            }
            *value = ((total + 8) / 16) as u8;
        }
        out
    }

    /// Slant the bitmap font at native resolution before fitting it into a panel.
    pub fn printed(value: usize, rng: &mut Rng) -> Self {
        let h = 24 + rng.index(17);
        let w = 3 * h;
        let rgb = target(value, h);
        let mut gray = vec![255; w * h];
        let slope = rng.index(45) as isize - 22;
        for y in 0..h {
            let shift = (y as isize - h as isize / 2) * slope / 100;
            for x in 0..w {
                let from = x as isize - shift;
                if (0..w as isize).contains(&from) {
                    gray[y * w + x] = rgb[3 * (y * w + from as usize)];
                }
            }
        }
        Self { w, h, gray }
    }

    /// Normalize each scanned digit to the same height and join the ink boxes in reading order.
    pub fn beside(&self, right: &Self) -> Result<Self, Error> {
        const H: usize = 64;
        let crop = |panel: &Self| -> Result<_, Error> {
            let pixels = panel.fit(H);
            let mut columns = (0..H).filter(|&x| (0..H).any(|y| pixels[y * H + x] < 128));
            let left = columns.next().ok_or("Empty scanned digit")?;
            let end = columns.next_back().unwrap_or(left) + 1;
            Ok((pixels, left, end - left))
        };
        let (a, x0, wa) = crop(self)?;
        let (b, x1, wb) = crop(right)?;
        let gap = 5;
        let w = wa + gap + wb;
        let mut gray = vec![255; w * H];
        for y in 0..H {
            gray[y * w..y * w + wa].copy_from_slice(&a[y * H + x0..y * H + x0 + wa]);
            gray[y * w + wa + gap..(y + 1) * w].copy_from_slice(&b[y * H + x1..y * H + x1 + wb]);
        }
        Ok(Self { w, h: H, gray })
    }
}

pub fn plus(seed: u64) -> Panel {
    operator(0, seed)
}

pub fn operator(op: u32, seed: u64) -> Panel {
    let mut rng = Rng(seed);
    let mut draw = |lo, hi| lo + rng.index(hi - lo + 1);
    let horizontal = draw(30, 50) as f64;
    let vertical = draw(30, 50) as f64;
    let hx = draw(4, 9) as f64;
    let vy = draw(4, 9) as f64;
    let tilt = (draw(0, 32) as f64 - 16.) / 64.;
    let lean = (draw(0, 32) as f64 - 16.) / 64.;
    let mut gray = vec![255; 128 * 128];
    for (i, v) in gray.iter_mut().enumerate() {
        let x = (i % 128) as f64 - 63.5;
        let y = (i / 128) as f64 - 63.5;
        let bar = x.abs() <= horizontal && (y - tilt * x).abs() <= hx;
        let stem = y.abs() <= vertical && (x - lean * y).abs() <= vy;
        let slash = y.abs() <= vertical && (x + (0.7 + lean) * y).abs() <= vy;
        let backslash = y.abs() <= vertical && (x - (0.7 + tilt) * y).abs() <= hx;
        let ink = match op {
            0 => bar || stem,
            1 => bar,
            2 => bar || slash || backslash,
            3 => slash,
            _ => unreachable!(),
        };
        if ink {
            *v = 0;
        }
    }
    Panel {
        w: 128,
        h: 128,
        gray,
    }
}

pub fn save_plus(path: &Path, seed: u64) -> Result<(), Error> {
    save_operator(path, 0, seed)
}
pub fn save_operator(path: &Path, op: u32, seed: u64) -> Result<(), Error> {
    let p = operator(op, seed);
    save(path, p.w, p.h, png::ColorType::Grayscale, &p.gray)
}

pub fn compose(left: &Panel, operator: &Panel, right: &Panel, side: usize) -> Vec<u8> {
    triptych(
        [&left.fit(side), &operator.fit(side), &right.fit(side)],
        side,
    )
}

pub fn triptych(panels: [&[u8]; 3], side: usize) -> Vec<u8> {
    let mut rgb = vec![0; 3 * side * side * 3];
    for (panel, region) in panels.iter().enumerate() {
        for (i, &v) in region.iter().enumerate() {
            let offset = 3 * ((i / side * 3 + panel) * side + i % side);
            rgb[offset..offset + 3].fill(v);
        }
    }
    rgb
}

// Seven rows of five bits per numeral, in reading order.
const FONT: [[u8; 7]; 10] = [
    [14, 17, 19, 21, 25, 17, 14],
    [4, 12, 4, 4, 4, 4, 14],
    [14, 17, 1, 2, 4, 8, 31],
    [30, 1, 1, 14, 1, 1, 30],
    [2, 6, 10, 18, 31, 2, 2],
    [31, 16, 16, 30, 1, 1, 30],
    [14, 16, 16, 30, 17, 17, 14],
    [31, 1, 2, 4, 8, 8, 8],
    [14, 17, 17, 14, 17, 17, 14],
    [14, 17, 17, 15, 1, 1, 14],
];

pub fn target(value: usize, side: usize) -> Vec<u8> {
    let digits = value.to_string();
    let height = side - 2;
    let width = (6 * digits.len() - 1) * height / 7;
    let mut rgb = vec![255; 3 * side * side * 3];
    for y in 0..height {
        for x in 0..width {
            let col = x * 7 / height;
            if col % 6 < 5
                && FONT[(digits.as_bytes()[col / 6] - b'0') as usize][y * 7 / height]
                    & (16 >> (col % 6))
                    != 0
            {
                let i = 3 * ((y + 1) * 3 * side + (3 * side - width) / 2 + x);
                rgb[i..i + 3].fill(0);
            }
        }
    }
    rgb
}

fn save(path: &Path, w: usize, h: usize, color: png::ColorType, bytes: &[u8]) -> Result<(), Error> {
    let file = File::create_new(path)?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), w as u32, h as u32);
    encoder.set_color(color);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(bytes)?;
    writer.finish()?;
    Ok(())
}

pub fn save_rgb(path: &Path, side: usize, rgb: &[u8]) -> Result<(), Error> {
    save(path, 3 * side, side, png::ColorType::Rgb, rgb)
}

pub fn save_gray(path: &Path, side: usize, gray: &[u8]) -> Result<(), Error> {
    save(path, side, side, png::ColorType::Grayscale, gray)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expression_preserves_the_three_panels_in_order() {
        let side = 12;
        let (left, operator, right) = (plus(1), plus(2), plus(3));
        let panels = [left.fit(side), operator.fit(side), right.fit(side)];
        assert_ne!(panels[0], panels[1]);
        assert_ne!(panels[1], panels[2]);
        assert_eq!(panels[1], plus(2).fit(side));
        let rgb = compose(&left, &operator, &right, side);
        for y in 0..side {
            for x in 0..3 * side {
                let start = 3 * (y * 3 * side + x);
                assert_eq!(
                    rgb[start..start + 3],
                    [panels[x / side][y * side + x % side]; 3]
                );
            }
        }
    }

    #[test]
    fn all_possible_remainders_have_distinct_visible_targets() {
        for side in [9, 12, 128] {
            let mut targets = std::collections::HashSet::new();
            for residue in 0..100 {
                let rgb = target(residue, side);
                assert!(rgb.contains(&0));
                assert_eq!(rgb.len(), 3 * side * side * 3);
                assert!(targets.insert(rgb));
            }
        }
    }

    #[test]
    fn four_operators_remain_distinct_after_resizing() {
        for seed in [0, 1, 17, 91] {
            let panels: std::collections::HashSet<_> =
                (0..4).map(|op| operator(op, seed).fit(12)).collect();
            assert_eq!(panels.len(), 4);
        }
    }
}
