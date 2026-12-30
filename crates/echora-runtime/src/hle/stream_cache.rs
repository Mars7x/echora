//! A bounded record of one successful streaming decode. The same content
//! can be requested many times, even though each request arrives in pieces.
//! Retain the inputs and the output of each decoder step. Guest reads,
//! writes, cursor accounting and errors still go through the streaming API.

use echora_guest::Trap;
use zstd::zstd_safe::{DCtx, InBuffer, OutBuffer};

const PAYLOAD_LIMIT: usize = 24 << 20;
const MAX_EVENTS: usize = 256;
const MIN_DECODED_SIZE: usize = 64 << 10;

#[derive(Default)]
pub(super) struct History {
    recent: std::collections::VecDeque<Hint>,
    record: Record,
    mode: Mode,
    #[cfg(test)]
    pub(super) hits: usize,
}

// Used only to decide whether to record a second occurrence. Reuse always
// checks the entire dictionary, each input packet and each output capacity.
#[derive(PartialEq, Eq)]
struct Hint {
    size: u32,
    source: usize,
    prefix: [u8; 16],
}

#[derive(Default)]
struct Record {
    dictionary: Option<Vec<u8>>,
    events: Vec<Event>,
    bytes: usize,
}

enum Event {
    Input(std::sync::Arc<[u8]>),
    Output {
        capacity: usize,
        bytes: Box<[u8]>,
        consumed: usize,
        remaining: usize,
    },
}

#[derive(Default, Clone, Copy)]
enum Mode {
    #[default]
    Empty,
    Recording(u64),
    Ready,
    Reading {
        stream: u64,
        next: usize,
    },
}

impl History {
    pub(super) fn reset(&mut self, stream: u64) {
        match self.mode {
            Mode::Recording(active) if stream == active => self.discard(),
            Mode::Reading { stream: active, .. } if stream == active => self.mode = Mode::Ready,
            _ => {}
        }
    }

    fn discard(&mut self) {
        self.mode = Mode::Empty;
        self.record = Record::default();
    }

    /// Candidate for a checked guest read. Keep the packet alive across
    /// history changes, including a dictionary mismatch or a decoder restart.
    pub(super) fn expected_input(&self, stream: u64, first: bool) -> Option<&std::sync::Arc<[u8]>> {
        let index = match self.mode {
            Mode::Ready if first => 0,
            Mode::Reading {
                stream: active,
                next,
            } if !first && active == stream => next,
            _ => return None,
        };
        match self.record.events.get(index)? {
            Event::Input(bytes) => Some(bytes),
            Event::Output { .. } => None,
        }
    }

    fn new_frame(&mut self, stream: u64, size: u32, dictionary: Option<Vec<u8>>, input: &[u8]) {
        // A second stream uses its own decoder. It cannot displace an
        // active read because that decoder may still need the prefix.
        if !matches!(self.mode, Mode::Empty | Mode::Ready)
            || !(MIN_DECODED_SIZE..=PAYLOAD_LIMIT).contains(&(size as usize))
            || (!cfg!(test) && std::env::var_os("ECHORA_ZSTD_CACHE").is_some_and(|v| v == "0"))
        {
            return;
        }
        if matches!(self.mode, Mode::Ready)
            && self
                .expected_input(stream, true)
                .is_some_and(|previous| std::ptr::eq(&**previous, input) || &**previous == input)
            && self.record.dictionary == dictionary
        {
            self.mode = Mode::Reading { stream, next: 1 };
            return;
        }
        let Some(&prefix) = input.first_chunk() else {
            return;
        };
        let hint = Hint {
            size,
            source: input.len(),
            prefix,
        };
        if !self.recent.contains(&hint) {
            // Keep a small history so that two interleaved frames can
            // still reach the second observation needed for recording.
            if self.recent.len() >= 4 {
                self.recent.pop_front();
            }
            self.recent.push_back(hint);
            return;
        }
        let bytes = dictionary.as_ref().map_or(0, Vec::len);
        if bytes
            .saturating_add(input.len())
            .saturating_add(size as usize)
            <= PAYLOAD_LIMIT
        {
            self.mode = Mode::Recording(stream);
            self.record = Record {
                dictionary,
                events: Vec::new(),
                bytes,
            };
        }
    }

    fn reserve(&mut self, stream: u64, length: usize) -> bool {
        if !matches!(self.mode, Mode::Recording(active) if active == stream) {
            return false;
        }
        if self.record.events.len() >= MAX_EVENTS || length > PAYLOAD_LIMIT - self.record.bytes {
            self.discard();
            return false;
        }
        self.record.bytes += length;
        true
    }

    // The decoder was left in its initial state while serving matching
    // output. When a later input byte or room changes, advance the real
    // decoder over just the matched prefix, without repeating guest writes.
    fn resume(
        record: &Record,
        decoder: &mut DCtx<'_>,
        scratch: &mut [u8],
        next: usize,
    ) -> Result<(), Trap> {
        let mut input = InBuffer::around(&[]);
        for step in &record.events[..next] {
            match step {
                Event::Input(bytes) => input = InBuffer::around(bytes),
                Event::Output {
                    capacity,
                    bytes,
                    consumed,
                    remaining,
                } => {
                    let mut output = OutBuffer::around(&mut scratch[..*capacity]);
                    if decoder.decompress_stream(&mut output, &mut input) != Ok(*remaining)
                        || output.pos() != bytes.len()
                        || input.pos != *consumed
                    {
                        return Err(Trap::InvalidState {
                            message: "zstd decoder could not resume a matching prefix".into(),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn input(
        &mut self,
        stream: u64,
        start: Option<(u32, Option<Vec<u8>>)>,
        bytes: &[u8],
        decoder: &mut DCtx<'_>,
        scratch: &mut [u8],
    ) -> Result<(), Trap> {
        if let Some((size, dictionary)) = start {
            self.new_frame(stream, size, dictionary, bytes);
        } else if let Mode::Reading {
            stream: active,
            next,
        } = self.mode
            && active == stream
        {
            if self
                .expected_input(stream, false)
                .is_some_and(|known| std::ptr::eq(&**known, bytes) || &**known == bytes)
            {
                self.mode = Mode::Reading {
                    stream,
                    next: next + 1,
                };
            } else {
                self.mode = Mode::Ready;
                Self::resume(&self.record, decoder, scratch, next)?;
            }
        }
        if self.reserve(stream, bytes.len()) {
            self.record.events.push(Event::Input(bytes.into()));
        }
        Ok(())
    }

    pub(super) fn decode<'a>(
        &'a mut self,
        stream: u64,
        decoder: &mut DCtx<'_>,
        input: &mut InBuffer<'_>,
        scratch: &'a mut [u8],
        limit: usize,
    ) -> Result<Decoded<'a>, Trap> {
        if let Mode::Reading {
            stream: active,
            next,
        } = self.mode
            && active == stream
        {
            if let Some(Event::Output {
                capacity,
                bytes,
                consumed,
                remaining,
            }) = self.record.events.get(next)
                && *capacity == limit
            {
                input.pos = *consumed;
                self.mode = Mode::Reading {
                    stream,
                    next: next + 1,
                };
                #[cfg(test)]
                {
                    self.hits += 1;
                }
                return Ok(Decoded {
                    bytes,
                    status: Ok(*remaining),
                });
            }
            self.mode = Mode::Ready;
            Self::resume(&self.record, decoder, scratch, next)?;
            return Ok(decode_once(decoder, input, scratch, limit));
        }
        let decoded = decode_once(decoder, input, scratch, limit);
        if let Ok(remaining) = decoded.status
            && self.reserve(stream, decoded.bytes.len())
        {
            self.record.events.push(Event::Output {
                capacity: limit,
                bytes: decoded.bytes.into(),
                consumed: input.pos,
                remaining,
            });
        }
        Ok(decoded)
    }

    pub(super) fn finish(&mut self, stream: u64, success: bool) {
        if success && matches!(self.mode,Mode::Recording(active) if active == stream) {
            self.mode = Mode::Ready;
        } else {
            self.reset(stream);
        }
    }
}

fn decode_once<'a>(
    decoder: &mut DCtx<'_>,
    input: &mut InBuffer<'_>,
    scratch: &'a mut [u8],
    limit: usize,
) -> Decoded<'a> {
    let mut output = OutBuffer::around(&mut scratch[..limit]);
    let status = decoder.decompress_stream(&mut output, input);
    let length = output.pos();
    Decoded {
        bytes: &scratch[..length],
        status,
    }
}

pub(super) struct Decoded<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) status: Result<usize, usize>,
}
