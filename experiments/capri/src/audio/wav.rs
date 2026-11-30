//! RIFF/WAVE transport for interleaved signed, little-endian PCM16.
//!
//! See Microsoft's RIFF and PCM Data Packing reference. Preserve the format
//! and sample payload while writing a canonical RIFF with fmt and data chunks.
use crate::Result;

const PCM: u16 = 1;
const BITS: u16 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    pub sample_rate: u32,
    pub channels: u16,
}

impl Format {
    pub fn frame_bytes(self) -> Result<u16> {
        if self.channels == 0 || self.sample_rate == 0 {
            return Err("WAV requires a positive sample rate and channel count".into());
        }
        self.channels
            .checked_mul(BITS / 8)
            .ok_or_else(|| "WAV block align overflows".into())
    }

    fn byte_rate(self) -> Result<u32> {
        self.sample_rate
            .checked_mul(u32::from(self.frame_bytes()?))
            .ok_or_else(|| "WAV byte rate overflows".into())
    }

    fn parse(chunk: &[u8]) -> Result<Self> {
        let header = chunk.first_chunk::<16>().ok_or("truncated WAV format")?;
        let word = |start| u16::from_le_bytes(header[start..start + 2].try_into().unwrap());
        let long = |start| u32::from_le_bytes(header[start..start + 4].try_into().unwrap());
        if word(0) != PCM || word(14) != BITS {
            return Err("expected signed 16-bit PCM in a RIFF/WAVE file".into());
        }
        let format = Self {
            channels: word(2),
            sample_rate: long(4),
        };
        if format.frame_bytes()? != word(12) || format.byte_rate()? != long(8) {
            return Err("invalid WAV block align or byte rate".into());
        }
        Ok(format)
    }

    pub fn frames(self, bytes: usize) -> Result<usize> {
        let align = usize::from(self.frame_bytes()?);
        if bytes == 0 || !bytes.is_multiple_of(align) {
            return Err("PCM payload must contain a nonempty number of whole frames".into());
        }
        Ok(bytes / align)
    }
}

pub fn read(bytes: &[u8]) -> Result<(Format, &[u8])> {
    let header = bytes.first_chunk::<12>().ok_or("truncated WAV header")?;
    if &header[..4] != b"RIFF" || &header[8..] != b"WAVE" {
        return Err("expected a RIFF/WAVE file".into());
    }
    let size = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
    let end = size.checked_add(8).ok_or("RIFF size overflows")?;
    let mut rest = bytes.get(12..end).ok_or("truncated RIFF payload")?;
    let (mut format, mut data) = (None, None);
    while !rest.is_empty() {
        let (header, tail) = rest
            .split_first_chunk::<8>()
            .ok_or("truncated WAV chunk header")?;
        let len = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
        let (chunk, tail) = tail.split_at_checked(len).ok_or("truncated WAV chunk")?;
        rest = tail
            .get(len % 2..)
            .ok_or("missing RIFF chunk alignment byte")?;
        match &header[..4] {
            b"fmt " if format.is_none() => format = Some(Format::parse(chunk)?),
            b"data" if data.is_none() => data = Some(chunk),
            b"fmt " | b"data" => return Err("duplicate WAV format or data chunk".into()),
            _ => {}
        }
    }
    let format = format.ok_or("missing WAV format chunk")?;
    let data = data.ok_or("missing WAV data chunk")?;
    format.frames(data.len())?;
    Ok((format, data))
}

pub fn write(format: Format, data: &[u8]) -> Result<Vec<u8>> {
    format.frames(data.len())?;
    let size = u32::try_from(data.len())?;
    let riff_len = size
        .checked_add(36)
        .ok_or("PCM payload exceeds RIFF size")?;
    let extent = data.len().checked_add(44).ok_or("WAV size overflows")?;
    let mut bytes = Vec::with_capacity(extent);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend(riff_len.to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend(16_u32.to_le_bytes());
    bytes.extend(PCM.to_le_bytes());
    bytes.extend(format.channels.to_le_bytes());
    bytes.extend(format.sample_rate.to_le_bytes());
    bytes.extend(format.byte_rate()?.to_le_bytes());
    bytes.extend(format.frame_bytes()?.to_le_bytes());
    bytes.extend(BITS.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend(size.to_le_bytes());
    bytes.extend_from_slice(data);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_metadata_is_skipped_and_invalid_wav_is_rejected() -> Result<()> {
        let format = Format {
            sample_rate: 16_000,
            channels: 1,
        };
        let data = [1, 128];
        let mut bytes = write(format, &data)?;
        bytes.splice(12..12, *b"LIST\x01\x00\x00\x00X\x00");
        let len = u32::try_from(bytes.len() - 8)?;
        bytes[4..8].copy_from_slice(&len.to_le_bytes());
        assert_eq!(read(&bytes)?, (format, data.as_slice()));
        assert!(read(&bytes[..bytes.len() - 1]).is_err());
        bytes[22 + 8] = 3;
        assert!(read(&bytes).is_err());
        Ok(())
    }
}
