//! Convert signed PCM16 WAV data to dense ND audio tokens and back.
mod wav;

use crate::{
    Result,
    engine::{Engine, Position, Shape},
    nd_input::Input,
};
use serde_json::{Value, json};
use std::{fs, num::NonZeroUsize, path::Path};
use wav::Format;

const BLOCK_FRAMES: usize = 128;
const BYTES_PER_SAMPLE: usize = 2;
const VOCAB: usize = 256;
const PACKET: &str = "capri-pcm16-nd-v1";

pub(crate) fn pcm16_input(pcm: &[u8], channels: usize) -> Result<Input<3>> {
    let frame_width = channels
        .checked_mul(BYTES_PER_SAMPLE)
        .filter(|&width| width > 0)
        .ok_or("invalid PCM16 channel count")?;
    if !pcm.len().is_multiple_of(frame_width) {
        return Err("PCM16 data must contain whole frames".into());
    }
    Input::new(
        [pcm.len() / frame_width, channels, BYTES_PER_SAMPLE],
        pcm.iter().copied().map(u32::from).collect(),
    )
}

struct Audio {
    format: Format,
    input: Input<3>,
}

impl Audio {
    fn read_wave(bytes: &[u8]) -> Result<Self> {
        let (format, samples) = wav::read(bytes)?;
        Ok(Self {
            format,
            input: pcm16_input(samples, usize::from(format.channels))?,
        })
    }

    fn new(format: Format, extent: [usize; 3], tokens: Vec<u32>) -> Result<Self> {
        if extent[1] != usize::from(format.channels) || extent[2] != BYTES_PER_SAMPLE {
            return Err("PCM16 tokens require extent [frames, channels, 2]".into());
        }
        format.frames(tokens.len())?;
        if tokens.iter().any(|&token| token >= VOCAB as u32) {
            return Err("PCM16 token IDs must be bytes from 0 to 255".into());
        }
        Ok(Self {
            format,
            input: Input::new(extent, tokens)?,
        })
    }

    fn read_packet(bytes: &[u8]) -> Result<Self> {
        let mut packet: Value = serde_json::from_slice(bytes)?;
        if packet["format"] != PACKET {
            return Err("unrecognized Capri audio token format".into());
        }
        let object = packet
            .as_object_mut()
            .ok_or("expected an audio packet object")?;
        let mut take = |name| {
            object
                .remove(name)
                .ok_or_else(|| format!("missing audio field {name}"))
        };
        let extent: [usize; 3] = serde_json::from_value(take("extent")?)?;
        let rate = serde_json::from_value(take("sample_rate")?)?;
        let tokens = serde_json::from_value(take("tokens")?)?;
        Self::new(
            Format {
                sample_rate: rate,
                channels: u16::try_from(extent[1])?,
            },
            extent,
            tokens,
        )
    }

    fn packet(&self) -> Value {
        json!({
            "format": PACKET, "sample_rate": self.format.sample_rate,
            "extent": self.input.extent(), "tokens": self.input.tokens(),
        })
    }

    fn wave(&self) -> Result<Vec<u8>> {
        let samples: Vec<_> = self
            .input
            .tokens()
            .iter()
            .map(|&token| token as u8)
            .collect();
        wav::write(self.format, &samples)
    }

    fn blocks(&self) -> impl Iterator<Item = Result<Input<3>>> {
        let [_, channels, bytes] = self.input.extent();
        let frame_width = channels * bytes;
        self.input
            .tokens()
            .chunks(BLOCK_FRAMES * frame_width)
            .map(move |tokens| {
                Input::new(
                    [tokens.len() / frame_width, channels, bytes],
                    tokens.to_vec(),
                )
            })
    }

    fn check_nd(&self) -> Result<Value> {
        let [frames, channels, bytes] = self.input.extent();
        let capacity = frames.min(BLOCK_FRAMES);
        let shape = Shape {
            vocab: VOCAB,
            width: 32,
            heads: 1,
            layers: 1,
            max_batch: 1,
            max_length: capacity * channels * bytes,
            ffn_width: None,
            middle_passes: 1,
        };
        let training = [BLOCK_FRAMES, channels, bytes].map(|n| NonZeroUsize::new(n).unwrap());
        let mut model = Engine::with_position(shape, 11, Position::LeRope)?;
        let mut blocks = 0;
        let mut sites = 0;
        for block in self.blocks() {
            let block = block?;
            block.forward(&mut model, training)?;
            let count = block.tokens().len();
            let logits = model
                .logits
                .part((count - 1) * VOCAB..count * VOCAB)
                .unwrap()
                .read()?;
            if logits.iter().any(|value| !value.is_finite()) {
                return Err("nonfinite PCM16 ND forward pass".into());
            }
            blocks += 1;
            sites += count;
        }
        Ok(json!({
            "gpu": model.gpu(), "extent": self.input.extent(),
            "block_frames": BLOCK_FRAMES, "blocks": blocks, "sites": sites,
        }))
    }
}

pub fn command(args: &[String]) -> Result<()> {
    match args {
        [mode, input, output] if mode == "encode" => {
            let audio = Audio::read_wave(&fs::read(input)?)?;
            fs::write(Path::new(output), serde_json::to_vec(&audio.packet())?)?;
        }
        [mode, input, output] if mode == "decode" => {
            let audio = Audio::read_packet(&fs::read(input)?)?;
            fs::write(Path::new(output), audio.wave()?)?;
        }
        [mode, input, output] if mode == "roundtrip" => {
            let audio = Audio::read_wave(&fs::read(input)?)?;
            fs::write(Path::new(output), audio.wave()?)?;
        }
        [mode, input] if mode == "check" => {
            let audio = Audio::read_wave(&fs::read(input)?)?;
            println!("{}", audio.check_nd()?);
        }
        _ => return Err("usage: capri audio encode IN.wav OUT.json | capri audio decode IN.json OUT.wav | capri audio roundtrip IN.wav OUT.wav | capri audio check IN.wav".into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_pcm16_word_survives_a_token_packet() -> Result<()> {
        let format = Format {
            sample_rate: 48_000,
            channels: 2,
        };
        let samples: Vec<_> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let wave = wav::write(format, &samples)?;
        let audio = Audio::read_wave(&wave)?;
        assert_eq!(audio.input.extent(), [32_768, 2, 2]);
        assert_eq!(&audio.input.tokens()[..8], &[0, 0, 1, 0, 2, 0, 3, 0]);
        let restored = Audio::read_packet(&serde_json::to_vec(&audio.packet())?)?;
        assert_eq!(restored.wave()?, wave);
        assert!(Audio::new(format, [1, 2, 2], vec![0, 256, 0, 0]).is_err());
        assert!(Audio::new(format, [1, 1, 2], vec![0; 4]).is_err());
        Ok(())
    }

    #[test]
    fn trailing_audio_block_keeps_whole_stereo_frames() -> Result<()> {
        let format = Format {
            sample_rate: 16_000,
            channels: 2,
        };
        let samples = [(1, 2); BLOCK_FRAMES + 1];
        let bytes: Vec<_> = samples
            .iter()
            .flat_map(|&(l, r): &(i16, i16)| [l, r].into_iter().flat_map(i16::to_le_bytes))
            .collect();
        let audio = Audio::read_wave(&wav::write(format, &bytes)?)?;
        let blocks = audio.blocks().collect::<Result<Vec<_>>>()?;
        assert_eq!(
            blocks.iter().map(Input::extent).collect::<Vec<_>>(),
            [[128, 2, 2], [1, 2, 2]]
        );
        assert_eq!(blocks[1].tokens(), &[1, 0, 2, 0]);
        Ok(())
    }
}
