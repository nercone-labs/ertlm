//! Buffers, copies beside the main queue, and what is refused.

mod common;

use std::sync::Arc;

use common::Fixture;
use ertlm_device::{
    Device, DeviceBuffer, DeviceError, DeviceEvent, DeviceRoutes, ExpertGate, ExpertLists, ExpertRouting, ExpertShape,
    ExpertWeights, Gating, PinnedSource,
};
use ertlm_quant::GGMLType;

#[test]
fn bad_sizes_are_refused_before_launching() {
    Fixture::each(|device| {
        let q4_0 = GGMLType::Q4_0;
        let weights: DeviceBuffer = device.zeros(64 * 18).unwrap();
        let mut small: DeviceBuffer = device.zeros(64 * 4).unwrap();
        // 64 blocks of 32 values do not fit 64 floats.
        assert!(device.dequantize(q4_0, &weights, 64, &mut small).is_err());
        // More blocks than the weights hold.
        let mut out: DeviceBuffer = device.zeros(128 * 32 * 4).unwrap();
        assert!(device.dequantize(q4_0, &weights, 128, &mut out).is_err());
        // Rows that are not whole blocks, or claim fewer bytes than they hold.
        let x: DeviceBuffer = device.zeros(64 * 4).unwrap();
        let mut y: DeviceBuffer = device.zeros(64 * 4).unwrap();
        assert!(device.matmul(q4_0, &weights, 8, 48, 18, &x, 1, &mut y).is_err());
        assert!(device.matmul(q4_0, &weights, 8, 64, 0, &x, 1, &mut y).is_err());
        // Sizes whose products overflow.
        assert!(device.matmul(q4_0, &weights, usize::MAX / 2, 64, 36, &x, 1, &mut y).is_err());
        for (n, k, shared, host) in
            [(usize::MAX, 2, false, false), (usize::MAX, 1, true, false), (usize::MAX, 1, false, true)]
        {
            assert!(device.moe_combine(&weights, &x, shared, host, n, k, 1, &mut y).is_err());
        }
        // A failed call leaves no error behind for the next one.
        assert!(device.alloc(1usize << 50).is_err());
        assert!(device.matmul(q4_0, &weights, 8, 64, 36, &x, 1, &mut y).is_ok());
        device.synchronize().unwrap();
    });
}

/// A size no memory holds is refused, by every kind of allocation: none
/// returns a buffer said to hold it.
#[test]
fn sizes_no_memory_holds_are_refused() {
    Fixture::each(|device| {
        for bytes in [usize::MAX, usize::MAX - 1, usize::MAX - 255, usize::MAX - 256, usize::MAX / 2, 1usize << 60] {
            assert!(device.alloc_persistent(bytes, usize::MAX).map_or(true, |b| b.is_none()), "persistent {bytes}");
            assert!(device.alloc(bytes).is_err(), "pooled {bytes}");
            assert!(device.alloc_exact(bytes).is_err(), "exact {bytes}");
            assert!(device.zeros(bytes).is_err(), "zeros {bytes}");
        }
        // What can be held still is, afterwards.
        let values: Vec<f32> = Fixture::random(64, 71);
        assert_eq!(device.upload_f32(&values).unwrap().download_f32(64).unwrap(), values);
    });
}

/// A copy of `bytes` to the start of `target` beside the main queue.
fn copy_behind(
    device: &Arc<Device>,
    target: &DeviceBuffer,
    bytes: &[u8],
    after: Option<&DeviceEvent>,
) -> Result<DeviceEvent, DeviceError> {
    let whole = 0..bytes.len();
    device.stream_behind(target, std::slice::from_ref(&whole), after, |parts| {
        parts.iter_mut().for_each(|(_, part)| part.copy_from_slice(bytes));
    })
}

/// Memory whose buffer was dropped while a copy alongside the main stream
/// was still to be made into it goes to later work only after that copy:
/// what the later work writes there is what is read back, not the copy.
#[test]
fn memory_dropped_under_a_copy_alongside_is_not_written_by_it_later() {
    Fixture::each(|device| {
        let bytes: usize = 1 << 20;
        let stale: Vec<u8> = vec![0xAA; bytes];
        let fresh: Vec<u8> = (0..bytes).map(|i| (i % 251) as u8).collect();
        // Work for the copy to wait behind, so that it is still to be made
        // when its target is dropped.
        let weights: DeviceBuffer = device.upload(&vec![0u8; 512 * 4096 * 4]).unwrap();
        let x: DeviceBuffer = device.upload_f32(&Fixture::random(64 * 4096, 81)).unwrap();
        for round in 0..40 {
            let mut y: DeviceBuffer = device.alloc(64 * 512 * 4).unwrap();
            for _ in 0..4 {
                device.matmul(GGMLType::F32, &weights, 512, 4096, 4096 * 4, &x, 64, &mut y).unwrap();
            }
            let after = device.event().unwrap();
            let target: DeviceBuffer = device.alloc(bytes).unwrap();
            let _done = copy_behind(device, &target, &stale, Some(&after)).unwrap();
            drop(target);
            // The next buffer of the size takes the memory just given back.
            let reused: DeviceBuffer = device.alloc(bytes).unwrap();
            reused.write_bytes_at(0, &fresh).unwrap();
            assert!(reused.download().unwrap() == fresh, "round {round}: the copy alongside wrote the reused memory");
        }
    });
}

/// Memory of a dropped buffer goes to the next one while queued work still
/// uses it. A copy beside the main queue into the new buffer waits for that
/// work, whether the caller knows of it or not.
#[test]
fn a_copy_alongside_waits_for_the_memorys_former_user() {
    Fixture::each(|device| {
        const VALUES: usize = 1 << 18;
        let mut heavy = device.upload_f32(&vec![1.0; 1 << 22]).unwrap();
        let other = device.upload_f32(&vec![0.5; 1 << 22]).unwrap();
        let (old, new) = (vec![1.0f32; VALUES], vec![2.0f32; VALUES]);
        for round in 0..12 {
            for _ in 0..20 {
                device.add(&mut heavy, &other, 1 << 22).unwrap();
            }
            let mut result = device.alloc(VALUES * 4).unwrap();
            let before = device.event().unwrap();
            let temporary = device.upload_f32(&old).unwrap();
            result.copy_f32(0, &temporary, 0, VALUES).unwrap();
            drop(temporary);
            let target = device.alloc(VALUES * 4).unwrap();
            let bytes: Vec<u8> = new.iter().flat_map(|v| v.to_le_bytes()).collect();
            // Neither no event nor one from before the memory was given on.
            let after = if round % 2 == 0 { None } else { Some(&before) };
            copy_behind(device, &target, &bytes, after).unwrap().wait_on_device().unwrap();
            assert!(result.download_f32(VALUES).unwrap() == old, "round {round}: the copy came too early");
            assert!(target.download_f32(VALUES).unwrap() == new);
        }
    });
}

#[test]
fn a_pinned_batch_copies_all_ranges_after_its_dependency() {
    Fixture::each(|device| {
        let page = Device::page_size();
        let memory: Vec<u8> = (0..4 * page).map(|i| (i % 251) as u8).collect();
        let start = memory.as_ptr().align_offset(page);
        let data = &memory[start..start + 3 * page];
        // Pin the middle page on its own so the whole source takes three DMA ranges.
        // SAFETY: memory outlives both registrations and is never mutated.
        let _middle = unsafe { device.register(&data[page..2 * page], None) }.unwrap();
        // SAFETY: as above, the complete range remains mapped until unregistered.
        let whole = unsafe { device.register(data, None) }.unwrap();
        let mut tail = device.pinned(4).unwrap();
        // SAFETY: no copy from it was made yet.
        unsafe { tail.as_mut_slice() }.unwrap().copy_from_slice(b"tail");
        let target = device.zeros(data.len() + 4).unwrap();
        let after = device.event().unwrap();
        let invalid = [(PinnedSource::Registered(&whole, data), 0), (PinnedSource::Buffer(&tail, 1, 4), data.len())];
        assert!(device.copy_pinned_batch(&target, &invalid, Some(&after)).is_err());
        assert!(target.download().unwrap().iter().all(|&byte| byte == 0));
        let copies = [(PinnedSource::Registered(&whole, data), 0), (PinnedSource::Buffer(&tail, 0, 4), data.len())];
        device.copy_pinned_batch(&target, &copies, Some(&after)).unwrap().wait_on_device().unwrap();
        assert_eq!(target.download().unwrap(), [data, b"tail"].concat());
    });
}

#[test]
fn a_stream_fills_its_pieces_and_leaves_the_gaps() {
    Fixture::each(|device| {
        let part = Device::STREAM_PART;
        // More than all host memory it goes through, so that parts are reused.
        let sizes = [5, part, 3, part - 256, 1000, part / 2 + 1, part / 2, part, part, 77];
        let mut pieces = Vec::new();
        let mut end = 8usize;
        for size in sizes {
            pieces.push(end..end + size);
            end = (end + size).next_multiple_of(256);
        }
        let value = |at: usize| (at % 251) as u8;
        let target = device.alloc(end).unwrap();
        target.write_bytes_at(0, &vec![0xFFu8; end]).unwrap();
        let after = device.event().unwrap();
        let filled = device.stream_behind(&target, &pieces, Some(&after), |parts| {
            for (piece, bytes) in parts {
                assert_eq!(bytes.len(), pieces[*piece].len());
                bytes.iter_mut().zip(pieces[*piece].start..).for_each(|(byte, at)| *byte = value(at));
            }
        });
        filled.unwrap().wait_on_device().unwrap();
        let mut expected = vec![0xFFu8; end];
        for at in pieces.iter().cloned().flatten() {
            expected[at] = value(at);
        }
        assert!(target.download().unwrap() == expected);
        let one = |start: usize, end: usize| vec![std::ops::Range { start, end }];
        for wrong in [one(8, 4), vec![0..8, 4..12], one(0, part + 1), one(0, 0), one(end, end + 1), vec![]] {
            assert!(device.stream_behind(&target, &wrong, None, |_| ()).is_err(), "{wrong:?}");
        }
    });
}

/// Tensors of a file lie next to each other and share pages. Where the device
/// uses the processor's memory, each can still be read in place.
#[test]
fn neighbours_on_a_shared_page_are_both_read_in_place() {
    Fixture::each(|device| {
        if !device.info().unified_memory {
            return;
        }
        let page = Device::page_size();
        let memory: Vec<u8> = (0..5 * page).map(|i| (i % 251) as u8).collect();
        let start = memory.as_ptr().align_offset(page);
        let data = &memory[start..start + 4 * page];
        let (first, rest) = data.split_at(page + page / 2);
        let (second, third) = rest.split_at(page);
        let buffers = [first, second, third].map(|part| {
            // SAFETY: memory outlives the registrations and is never mutated.
            let registration = unsafe { device.register(part, None) }.unwrap();
            registration.buffer(part).unwrap().expect("a buffer in place")
        });
        for (buffer, part) in buffers.iter().zip([first, second, third]) {
            assert_eq!(buffer.download().unwrap(), part);
            assert_eq!(buffer.duplicate().unwrap().download().unwrap(), part);
            assert!(buffer.write_bytes_at(0, &[1, 2, 3, 4]).is_err(), "memory that is only read was written");
            assert!(copy_behind(device, buffer, &[1, 2, 3, 4], None).is_err());
        }
        // SAFETY: as above.
        let registration = unsafe { device.register(data, None) }.unwrap();
        assert!(registration.buffer(&data[16..16]).is_err(), "a buffer of nothing");
        drop(registration);
        // A length that is not whole words.
        let odd = &data[8..13];
        // SAFETY: as above.
        let registration = unsafe { device.register(odd, None) }.unwrap();
        let buffer = registration.buffer(odd).unwrap().unwrap();
        assert_eq!(buffer.duplicate().unwrap().download().unwrap(), odd);
        // Pages that end inside of a word cannot be copied, which is an error.
        let end = &data[page - 3..page];
        // SAFETY: as above.
        let registration = unsafe { device.register(end, None) }.unwrap();
        let buffer = registration.buffer(end).unwrap().unwrap();
        for copy in [buffer.duplicate().and_then(|copy| copy.download()), buffer.download()] {
            assert!(copy.map_or(true, |copy| copy == end));
        }
    });
}

/// A buffer of one device context is refused by another (two contexts of the
/// same device stand for two devices: the pointer would be used on a stream
/// that does not order it), by every kind of operation.
#[test]
fn buffers_of_another_gpu_are_refused() {
    Fixture::each(|a| {
        let b: Arc<Device> = Device::open(a.info(), Default::default()).unwrap();
        let theirs: DeviceBuffer = a.upload_f32(&[1.0; 64]).unwrap();
        let mut mine: DeviceBuffer = b.upload_f32(&[1.0; 64]).unwrap();
        assert!(b.add(&mut mine, &theirs, 64).is_err());
        let mut theirs_out: DeviceBuffer = a.zeros(64 * 4).unwrap();
        assert!(b.add(&mut theirs_out, &mine, 64).is_err());
        assert!(b.matmul(GGMLType::F32, &theirs, 8, 8, 32, &mine, 1, &mut b.zeros(8 * 4).unwrap()).is_err());
        let rows = a.upload_rows(&[0, 1], 8).unwrap();
        assert!(b.gather_rows(&mine, &rows, 8, &mut b.zeros(16 * 4).unwrap()).is_err());
        let mut copy: DeviceBuffer = b.zeros(64 * 4).unwrap();
        assert!(copy.copy_f32(0, &theirs, 0, 64).is_err());
        // The same operations with its own buffers work.
        assert!(b.add(&mut mine, &copy, 64).is_ok());
        assert!(copy.copy_f32(0, &mine, 0, 64).is_ok());
        // Routes and the lists made of them are buffers too.
        let (n, experts, k, hidden, ff): (usize, usize, usize, usize, usize) = (40, 4, 2, 64, 32);
        let rule = ExpertRouting {
            experts,
            top_k: k,
            gating: Gating::Softmax,
            normalize: true,
            normalize_epsilon: None,
            scale: 1.0,
            bias: None,
            bias_on_logits: false,
        };
        let routes_of = |device: &Arc<Device>| -> DeviceRoutes {
            let logits: DeviceBuffer = device.upload_f32(&Fixture::random(n * experts, 61)).unwrap();
            device.moe_route(&logits, n, &rule, None).unwrap()
        };
        let (theirs, mine): (DeviceRoutes, DeviceRoutes) = (routes_of(a), routes_of(&b));
        let refused = |error: DeviceError| assert!(error.to_string().contains("another device"), "{error}");
        let Err(error) = b.expert_lists(&theirs) else { panic!("routes of another device were taken") };
        refused(error);
        let shape = ExpertShape { hidden, ff, gate_type: GGMLType::F32, down_type: GGMLType::F32 };
        let (their_lists, my_lists): (ExpertLists, ExpertLists) =
            (a.expert_lists(&theirs).unwrap(), b.expert_lists(&mine).unwrap());
        let stored: Vec<[DeviceBuffer; 3]> = (0..experts)
            .map(|_| {
                [
                    b.zeros(ff * hidden * 4).unwrap(),
                    b.zeros(ff * hidden * 4).unwrap(),
                    b.zeros(hidden * ff * 4).unwrap(),
                ]
            })
            .collect();
        let weights: Vec<ExpertWeights<'_>> =
            stored.iter().map(|[g, u, d]| ExpertWeights { gate: g, up: u, down: d, offsets: [0, 0, 0] }).collect();
        let x: DeviceBuffer = b.zeros(n * hidden * 4).unwrap();
        let mut out: DeviceBuffer = b.zeros(n * k * hidden * 4).unwrap();
        let Err(error) = b.moe_experts_listed(
            shape,
            &weights,
            &their_lists,
            &x,
            ExpertGate::SwiGLU { limit: None },
            &mut out,
            n * k,
        ) else {
            panic!("lists of another device were taken")
        };
        refused(error);
        b.moe_experts_listed(shape, &weights, &my_lists, &x, ExpertGate::SwiGLU { limit: None }, &mut out, n * k)
            .unwrap();
        b.synchronize().unwrap();
    });
}
