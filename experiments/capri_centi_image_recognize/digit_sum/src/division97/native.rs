//! Bridge between the Rust batch sampler and the native CUDA model. The caller owns the
//! raster buffers and releases the opaque stream after its last use.
use super::{Batches, Example, Split};
use crate::Error;
use std::ffi::{c_char, CStr, OsStr};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr;

struct Stream {
    data: Batches,
    current: Vec<Example>,
}

// The caller supplies 512 writable bytes for errors and a NUL-terminated dataset path.
unsafe fn report(error: *mut c_char, cause: Error) {
    let message = cause.to_string();
    let n = message.len().min(511);
    ptr::copy_nonoverlapping(message.as_ptr(), error.cast(), n);
    error.add(n).write(0);
}

#[no_mangle]
unsafe extern "C" fn centi_div97_open(
    path: *const c_char,
    test: bool,
    side: usize,
    split_seed: u32,
    render_seed: u64,
    size: *mut usize,
    fingerprint: *mut u64,
    error: *mut c_char,
) -> *mut Stream {
    let root = Path::new(OsStr::from_bytes(CStr::from_ptr(path).to_bytes()));
    let split = if test { Split::Test } else { Split::Train };
    match Batches::open(root, split, side, split_seed, render_seed) {
        Ok(data) => {
            *size = data.membership().len();
            // Checkpoint identity covers the ordered, relative SD19 class/file index.
            let mut hash = 14695981039346656037u64;
            for file in data.files.iter().flatten() {
                for &b in file
                    .as_os_str()
                    .as_bytes()
                    .iter()
                    .chain(std::iter::once(&0))
                {
                    hash = (hash ^ u64::from(b)).wrapping_mul(1099511628211);
                }
            }
            *fingerprint = hash;
            Box::into_raw(Box::new(Stream {
                data,
                current: Vec::new(),
            }))
        }
        Err(cause) => {
            report(error, cause);
            ptr::null_mut()
        }
    }
}

#[no_mangle]
unsafe extern "C" fn centi_div97_close(stream: *mut Stream) {
    drop(Box::from_raw(stream));
}

#[no_mangle]
unsafe extern "C" fn centi_div97_skip(
    stream: &mut Stream,
    count: usize,
    batch: usize,
    error: *mut c_char,
) -> bool {
    match stream.data.skip(count, batch) {
        Ok(()) => true,
        Err(cause) => {
            report(error, cause);
            false
        }
    }
}

#[no_mangle]
unsafe extern "C" fn centi_div97_batch(
    stream: &mut Stream,
    batch: usize,
    error: *mut c_char,
) -> usize {
    stream.current.clear();
    match stream.data.next_batch(batch) {
        Ok(examples) => {
            stream.current = examples;
            stream.current.len()
        }
        Err(cause) => {
            report(error, cause);
            0
        }
    }
}

// The caller supplies three words and two contiguous 9 * side² byte buffers.
#[no_mangle]
unsafe extern "C" fn centi_div97_example(
    stream: &Stream,
    i: usize,
    equation: *mut u32,
    src: *mut u8,
    dst: *mut u8,
) -> bool {
    let Some(example) = stream.current.get(i) else {
        return false;
    };
    ptr::copy_nonoverlapping(example.equation.as_ptr(), equation, 3);
    let source = example.source_rgb();
    let target = example.target_rgb();
    ptr::copy_nonoverlapping(source.as_ptr(), src, source.len());
    ptr::copy_nonoverlapping(target.as_ptr(), dst, target.len());
    true
}
