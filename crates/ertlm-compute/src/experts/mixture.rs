//! A mixture-of-experts call: routed on the device when it holds every
//! expert, else on the host, with the experts shared between the device and the
//! processor.

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::sync::Arc;

use ertlm_device::{Activation, DeviceBuffer, DeviceEvent, ExpertGate, ExpertJob, ExpertRouting, ExpertShape};
use ertlm_quant::GGMLType;

use super::Experts;
use super::copies::{Copying, Prefetch};
use super::layout::{ExpertLayout, ExpertParts};
use crate::backend::{Backend, Tensor};
use crate::error::ComputeError;
use crate::lock::Locked;
use crate::operands::SharedExpert;
use crate::ops::Ops;
use crate::routing::{ExpertBatches, Route, Routing};
use crate::values::HostValues;
use crate::weights::Weight;

/// An expert and the `(token, slot)` pairs that chose it: `slot` is its rank
/// in the token's route.
type ExpertBatch = (usize, Vec<(usize, usize)>);

/// What the experts of a call read and write: token `t`'s result for slot `s`
/// goes to row `t * k + s` of the slots; those of the shared expert follow.
#[derive(Clone, Copy)]
struct Call<'a> {
    x: &'a DeviceBuffer,
    n: usize,
    k: usize,
    /// Rows of the slots.
    rows: usize,
    /// What the routed experts do.
    gate: ExpertGate,
}

/// An expert to queue: the tokens it reads, and the slots it writes.
struct Queued<'a> {
    parts: ExpertParts<'a>,
    tokens: Vec<usize>,
    targets: Vec<usize>,
    gate: ExpertGate,
}

impl<'a> Queued<'a> {
    fn routed(call: &Call<'_>, parts: ExpertParts<'a>, batch: &ExpertBatch) -> Queued<'a> {
        Queued {
            parts,
            tokens: batch.1.iter().map(|(t, _)| *t).collect(),
            targets: batch.1.iter().map(|(t, slot)| t * call.k + slot).collect(),
            gate: call.gate,
        }
    }

    /// The shared expert reads every token and writes the slots after the routed ones.
    fn shared(call: &Call<'_>, parts: ExpertParts<'a>, limit: Option<f32>) -> Queued<'a> {
        let gate = ExpertGate::SwiGLU { limit };
        let first = call.n * call.k;
        Queued { parts, tokens: (0..call.n).collect(), targets: (first..first + call.n).collect(), gate }
    }
}

impl Backend {
    /// Without pinned experts, calls of at least this many tokens compute
    /// every expert on the device, copying the ones it does not hold for the
    /// call: a prompt chunk routes most tokens' experts to most experts, and
    /// copying an expert over PCIe costs less than the CPU's product over its
    /// tokens. (With pinned experts, the copies are weighed against the CPU
    /// expert by expert: share_misses.)
    const STREAM_TOKENS: usize = 64;
    /// The most bytes of experts copied at a time for one call.
    const STREAM_BYTES: usize = 256 << 20;
    /// Groups of STREAM_BYTES whose copies run ahead of the products.
    const STREAM_AHEAD: usize = 3;

    /// The CPU's cost of an expert (measured on a Ryzen 9 5900XT, 16
    /// threads, Q8_0 experts of 3.3 MB read from RAM): about 90 µs, and
    /// about 10 µs more per token.
    const CPU_EXPERT_MICROS: f64 = 90.0;
    const CPU_TOKEN_MICROS: f64 = 10.0;
    /// Copies from pinned memory to the device: about 25 GB/s over PCIe 4.0
    /// x16 (measured), and some 20 µs to start one expert's copies.
    const PCIE_BYTES_PER_MICRO: f64 = 25_000.0;
    const PCIE_COPY_MICROS: f64 = 20.0;

    /// Inputs of at most this many values are fetched for the host's experts
    /// with the router's logits, before it is known whether the host computes
    /// any: one wait instead of two for decoding, where it usually does. Longer
    /// inputs (64 tokens of 2048 values and more) are fetched only when needed;
    /// fetching 8192 tokens' for every layer took 10% of a prompt on Qwen4.
    const EAGER_INPUT_VALUES: usize = 1 << 17;

    /// Results of the host's experts packed for one transfer, at most.
    const PACKED_BYTES: usize = 64 << 20;

    /// Calls routed on the device whose work may still be queued when a layer
    /// starts copying its experts: a call routed there does not wait for the
    /// device, so the host runs ahead, and the copies it starts then hold
    /// memory the queued work has not freed yet (on Qwen4 35B A3B, 8192-token
    /// prompts: free memory fell from 2.5 GB to 0.6 GB over 11 layers, then a
    /// copy's allocation waited 0.42 s for the GPU to finish, and the copy no
    /// longer overlapped any work). Waiting for the call this many before
    /// keeps each layer's copy running while the layer before computes.
    const CALLS_AHEAD: usize = 2;

    /// Wait on the host until fewer than CALLS_AHEAD calls routed on the
    /// device are still queued.
    pub(super) fn pace(&self) -> Result<(), ComputeError> {
        loop {
            let oldest = {
                let mut queued = self.calls.locked();
                if queued.len() < Backend::CALLS_AHEAD { None } else { queued.pop_front() }
            };
            match oldest {
                Some(event) => event.synchronize()?,
                None => return Ok(()),
            }
        }
    }

    /// Remember the end of a call routed on the device. Only the last
    /// CALLS_AHEAD are ever waited for: the calls before them have run once
    /// those have.
    fn call_queued(&self) -> Result<(), ComputeError> {
        let end = self.device.event()?;
        let mut queued = self.calls.locked();
        queued.push_back(end);
        while queued.len() > Backend::CALLS_AHEAD {
            queued.pop_front();
        }
        Ok(())
    }

    /// Queue experts on the device that holds them and the input, those of one
    /// shape in one launch.
    fn queue_experts(
        &self,
        call: &Call<'_>,
        experts: Vec<Queued<'_>>,
        slots: &mut DeviceBuffer,
    ) -> Result<(), ComputeError> {
        let mut groups: Vec<(ExpertShape, ExpertGate, Vec<ExpertJob<'_>>)> = Vec::new();
        for e in &experts {
            let Some(shape) = e.parts.shape() else {
                self.queue_apart(call, e, slots)?;
                continue;
            };
            let job = ExpertJob { weights: e.parts.weights(), rows: &e.tokens, targets: &e.targets };
            match groups.iter_mut().find(|(s, gate, _)| *s == shape && *gate == e.gate) {
                Some((_, _, members)) => members.push(job),
                None => groups.push((shape, e.gate, vec![job])),
            }
        }
        for (shape, gate, group) in &groups {
            call.x.device().moe_experts(*shape, group, call.x, call.n, *gate, slots, call.rows)?;
        }
        Ok(())
    }

    /// One expert by the general kernels, for matrices that those of experts
    /// do not read.
    fn queue_apart(&self, call: &Call<'_>, e: &Queued<'_>, slots: &mut DeviceBuffer) -> Result<(), ComputeError> {
        let device = call.x.device();
        let (hidden, ff, count) = (e.parts.up.place.columns, e.parts.up.place.rows, e.tokens.len());
        let floats = |values: usize| device.alloc(values * size_of::<f32>());
        let tokens = device.upload_rows(&e.tokens, call.n)?;
        let targets = device.upload_rows(&e.targets, call.rows)?;
        let mut input = floats(count * hidden)?;
        device.gather_rows(call.x, &tokens, hidden, &mut input)?;
        let mut middle = floats(count * ff)?;
        match e.gate {
            ExpertGate::SwiGLU { limit } => {
                let mut up = floats(count * ff)?;
                e.parts.gate.product(&input, count, &mut middle)?;
                e.parts.up.product(&input, count, &mut up)?;
                device.swiglu(&mut middle, &up, count * ff, limit)?;
            }
            ExpertGate::ClampedSquare => {
                e.parts.up.product(&input, count, &mut middle)?;
                device.activate(&mut middle, count * ff, 1.0, Activation::ClampedSquare)?;
            }
        }
        let mut y = floats(count * hidden)?;
        e.parts.down.product(&middle, count, &mut y)?;
        Ok(device.scatter_rows(&y, &targets, hidden, slots)?)
    }

    /// The rows of the experts that the processor computes, one batch after
    /// another, for `input` (`n` rows).
    fn on_processor(
        &self,
        experts: &Experts,
        batches: &[&ExpertBatch],
        input: &[f32],
        n: usize,
        gate: ExpertGate,
    ) -> Result<Vec<f32>, ComputeError> {
        let processor = self.processor()?;
        let x = processor.upload_f32(input)?;
        let mut rows = 0;
        let queued = batches
            .iter()
            .map(|(e, tokens)| {
                let first = rows;
                rows += tokens.len();
                let tokens = tokens.iter().map(|(t, _)| *t).collect();
                Queued { parts: experts.host[*e].parts(), tokens, targets: (first..rows).collect(), gate }
            })
            .collect();
        let values = rows * (input.len() / n);
        let mut slots = processor.alloc(values * size_of::<f32>())?;
        self.queue_experts(&Call { x: &x, n, k: 1, rows, gate }, queued, &mut slots)?;
        Ok(slots.download_f32(values)?)
    }

    /// Split the experts the device does not hold between the host and copies
    /// over PCIe (from pinned memory), which run at the same time: each
    /// expert, most tokens first, goes where the work queued so far ends
    /// sooner. Without pinned memory, all go to the host. Returns the host's,
    /// then those to copy.
    fn share_misses<'a>(
        &self,
        experts: &Experts,
        mut misses: Vec<&'a ExpertBatch>,
    ) -> (Vec<&'a ExpertBatch>, Vec<&'a ExpertBatch>) {
        // On a short decoding step, sending a few multi-megabyte matrices
        // over PCIe costs more than computing those rows on the host.
        let quick = |batch: &&ExpertBatch| {
            batch.1.len() <= 4 && experts.matrices[batch.0].matrices().all(|m| m.element_type == GGMLType::Q8_0)
        };
        if experts.pinned.is_empty() || misses.len() < 2 || (misses.len() <= 8 && misses.iter().all(quick)) {
            return (misses, Vec::new());
        }
        misses.sort_by_key(|(e, tokens)| (Reverse(tokens.len()), *e));
        let (mut host, mut copied) = (Vec::new(), Vec::new());
        let (mut host_time, mut copy_time): (f64, f64) = (0.0, 0.0);
        for batch in misses {
            let (e, tokens) = batch;
            let expert = &experts.matrices[*e];
            let on_host = Backend::CPU_EXPERT_MICROS + Backend::CPU_TOKEN_MICROS * tokens.len() as f64;
            let bytes: usize = expert.matrices().map(|m| self.device_bytes(m)).sum();
            let over_pcie = bytes as f64 / Backend::PCIE_BYTES_PER_MICRO + Backend::PCIE_COPY_MICROS;
            let pinned = || experts.pinned.holds(*e, expert, |m| self.device_bytes(m));
            if copy_time + over_pcie < host_time + on_host && pinned() {
                copy_time += over_pcie;
                copied.push(batch);
            } else {
                host_time += on_host;
                host.push(batch);
            }
        }
        (host, copied)
    }

    /// Compute experts on the device by copying them there for the call, a
    /// group at a time, beside the work of the group before.
    fn stream_experts(
        &self,
        call: &Call<'_>,
        experts: &Experts,
        batches: &[&ExpertBatch],
        budget: usize,
        slots: &mut DeviceBuffer,
    ) -> Result<(), ComputeError> {
        // Groups of at most a third of the budget, up to three copied ahead.
        let limit = (budget / Backend::STREAM_AHEAD).clamp(1, Backend::STREAM_BYTES);
        let mut rest = batches;
        let mut ahead: VecDeque<(&[&ExpertBatch], Vec<ExpertLayout>, DeviceBuffer, Copying)> = VecDeque::new();
        loop {
            // A group's copy starts when its memory is allocated (in the main
            // queue's order), and its products wait for the copy.
            while !rest.is_empty() && ahead.len() < Backend::STREAM_AHEAD {
                let matrices = rest.iter().map(|batch| &experts.matrices[batch.0]);
                let (layouts, bytes) = self.packed_layout(matrices, limit);
                let (group, later) = rest.split_at(layouts.len());
                rest = later;
                let memory = self.device.alloc(bytes)?;
                let after = Arc::new(self.device.event()?);
                let chosen = group.iter().map(|batch| batch.0).zip(layouts.iter().copied()).collect();
                let copy = self.expert_copy(experts, chosen, after, true).run(&memory)?;
                ahead.push_back((group, layouts, memory, Copying::queued(Ok(copy))));
            }
            let Some((group, layouts, memory, copy)) = ahead.pop_front() else { return Ok(()) };
            copy.wait_on_device()?;
            let queued = group
                .iter()
                .zip(&layouts)
                .map(|(batch, layout)| Queued::routed(call, ExpertParts::within(&memory, layout), batch))
                .collect();
            self.queue_experts(call, queued, slots)?;
        }
    }

    /// The parts of a shared expert whose matrices are on the device in a
    /// form the expert kernels read: it then runs with the routed ones.
    fn fused<'a>(shared: Option<&SharedExpert<'a>>, hidden: usize) -> Option<ExpertParts<'a>> {
        let SharedExpert { gate: Weight::Device(gate), up: Weight::Device(up), down: Weight::Device(down), .. } =
            shared?
        else {
            return None;
        };
        let parts = ExpertParts { gate: gate.view(), up: up.view(), down: down.view() };
        parts.shape().filter(|shape| shape.hidden == hidden).map(|_| parts)
    }

    /// See [`Backend::moe`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mixture(
        &self,
        x: &Tensor,
        n: usize,
        logits: &Tensor,
        fixed: Option<&[usize]>,
        experts: &Experts,
        routing: &Routing,
        shared: Option<SharedExpert<'_>>,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        Backend::check(
            n > 0
                && routing.experts > 0
                && experts.matrices.len() == routing.experts
                && n.checked_mul(routing.experts) == Some(logits.len),
            "router size",
        )?;
        let hidden = experts.matrices[0].up.columns;
        Backend::check(hidden > 0 && n.checked_mul(hidden) == Some(x.len) && out.len == x.len, "expert input size")?;
        Backend::check((1..=routing.experts).contains(&routing.top_k), "number of routed experts")?;
        let fused = Backend::fused(shared.as_ref(), hidden);
        // The logit of the shared expert's gate, if it runs with the others.
        let gate = shared.as_ref().filter(|_| fused.is_some()).and_then(|shared| shared.gate_logits);
        Backend::check(gate.is_none_or(|gate| gate.len >= n), "shared expert gate size")?;
        let fused = fused.map(|parts| (parts, shared.as_ref().and_then(|shared| shared.limit)));
        let on_device = fixed.is_none()
            && self
                .timed("moe:on_device", || self.route_on_device(x, n, logits, experts, routing, fused, gate, out))?;
        if !on_device {
            self.route_on_host(x, n, logits, fixed, experts, routing, fused, gate, out)?;
        }
        if let (Some(shared), None) = (&shared, &fused) {
            shared.add_to(self, x, n, hidden, out)?;
        }
        Ok(())
    }

    /// A call routed on the device, when every expert of the layer is on it
    /// (resident, or in a copy ahead): the routes, the experts' token lists
    /// and the weights for the sum are made there, and the experts run in one
    /// launch per matrix whose kernels read the number of tiles on the
    /// device. The host queues the call without waiting for the router's
    /// logits. Returns false, having done nothing, when it does not apply.
    /// The routes do not count toward the experts' placement (their counts
    /// stay on the device).
    #[allow(clippy::too_many_arguments)]
    fn route_on_device(
        &self,
        x: &Tensor,
        n: usize,
        logits: &Tensor,
        experts: &Experts,
        routing: &Routing,
        fused: Option<(ExpertParts<'_>, Option<f32>)>,
        gate: Option<&Tensor>,
        out: &mut Tensor,
    ) -> Result<bool, ComputeError> {
        let (k, count) = (routing.top_k, routing.experts);
        if n < Backend::PREFETCH_TOKENS
            || count > ertlm_device::Device::ROUTE_EXPERTS
            || k > ertlm_device::Device::ROUTE_TOP_K
        {
            return Ok(false);
        }
        let cache = experts.cache.locked();
        let mut prefetch = experts.prefetch.locked();
        let copied = |e: usize| prefetch.as_ref().and_then(|prefetch| prefetch.parts(e));
        let parts: Option<Vec<ExpertParts<'_>>> = (0..count).map(|e| cache.parts(e).or_else(|| copied(e))).collect();
        // One launch takes experts of one shape.
        let Some(parts) = parts else { return Ok(false) };
        let Some(shape) = parts[0].shape() else { return Ok(false) };
        if parts.iter().any(|parts| parts.shape() != Some(shape)) {
            return Ok(false);
        }
        let hidden = shape.hidden;
        let weights: Vec<_> = parts.iter().map(ExpertParts::weights).collect();
        let bias = routing.bias.as_deref().map(|bias| self.tensor(bias)).transpose()?;
        let rule = ExpertRouting {
            experts: count,
            top_k: k,
            gating: routing.gating,
            normalize: routing.normalize,
            normalize_epsilon: routing.normalize_epsilon,
            scale: routing.scale,
            bias: bias.as_ref().map(|bias| &bias.buffer),
            bias_on_logits: routing.bias_on_logits,
        };
        // Routing and lists need no expert: queued before the wait for the copy.
        let shared_gate = fused.map(|_| gate.map(|gate| &gate.buffer));
        let routes = self.device.moe_route(&logits.buffer, n, &rule, shared_gate)?;
        let lists = self.device.expert_lists(&routes)?;
        let rows = n * k + if fused.is_some() { n } else { 0 };
        let mut slots = self.output(rows * hidden)?;
        let waited = prefetch.as_ref().map_or(Ok(()), |prefetch| prefetch.copy.wait_on_device());
        if let Err(error) = waited {
            // The next pass copies the experts again.
            drop((weights, parts));
            prefetch.take();
            return Err(error);
        }
        let expert = routing.gate;
        self.device.moe_experts_listed(shape, &weights, &lists, &x.buffer, expert, &mut slots.buffer, rows)?;
        // The copy ahead was used; its slot is free after the queued work.
        drop((weights, parts));
        prefetch.take();
        drop((prefetch, cache));
        if let Some((parts, limit)) = fused {
            let call = Call { x: &x.buffer, n, k, rows, gate: routing.gate };
            self.queue_experts(&call, vec![Queued::shared(&call, parts, limit)], &mut slots.buffer)?;
        }
        let shared = fused.is_some();
        self.device.moe_combine(&slots.buffer, routes.weights(), shared, false, n, k, hidden, &mut out.buffer)?;
        experts.count(self, &[])?;
        self.call_queued()?;
        Ok(true)
    }

    /// A call routed on the host. The experts on the device are queued first
    /// and run while the host computes others and their results are added in
    /// the order of the routes.
    #[allow(clippy::too_many_arguments)]
    fn route_on_host(
        &self,
        x: &Tensor,
        n: usize,
        logits: &Tensor,
        fixed: Option<&[usize]>,
        experts: &Experts,
        routing: &Routing,
        fused: Option<(ExpertParts<'_>, Option<f32>)>,
        gate: Option<&Tensor>,
        out: &mut Tensor,
    ) -> Result<(), ComputeError> {
        let (k, hidden) = (routing.top_k, experts.matrices[0].up.columns);
        // One wait for the router's logits, the input (for the experts the
        // host computes) and the shared expert's gate. A long window's input
        // is fetched only if the host computes some of its experts.
        let eager = x.len <= Backend::EAGER_INPUT_VALUES;
        let mut scores = HostValues::zeros(logits.len)?;
        let mut input = HostValues::zeros(if eager { x.len } else { 0 })?;
        let mut shared_logits = HostValues::zeros(if gate.is_some() { n } else { 0 })?;
        let mut downloads: Vec<(&DeviceBuffer, &mut [f32])> = vec![(&logits.buffer, &mut scores)];
        if eager {
            downloads.push((&x.buffer, &mut input));
        }
        if let Some(gate) = gate {
            downloads.push((&gate.buffer, &mut shared_logits));
        }
        self.timed("moe:download", || Ok(self.device.download_many(&mut downloads)?))?;
        let routes: Vec<Route> = self.timed("moe:routes", || routing.routes(&self.workers, &scores, n, fixed))?;
        let batches = ExpertBatches::new(&routes, routing.experts).batches;

        let cache = experts.cache.locked();
        let prefetch: Option<Prefetch> = experts.prefetch.locked().take();
        // The experts on the device, those copied ahead, and the others.
        let (mut resident, mut early, mut misses) = (Vec::new(), Vec::new(), Vec::new());
        for batch in &batches {
            if let Some(parts) = cache.parts(batch.0) {
                resident.push((parts, batch));
            } else if let Some(parts) = prefetch.as_ref().and_then(|prefetch| prefetch.parts(batch.0)) {
                early.push((parts, batch));
            } else {
                misses.push(batch);
            }
        }
        // The others: from pinned memory, shared between the host and copies
        // to the device by their costs (which sends nearly all of a long
        // prompt's to the device); without it, all copied for calls of many
        // tokens, else all computed by the host.
        let stream = experts.pinned.is_empty() && n >= Backend::STREAM_TOKENS && experts.moves();
        let (on_host, streamed) = if stream { (Vec::new(), misses) } else { self.share_misses(experts, misses) };
        // What the copy ahead holds is not available to the rest.
        let held = prefetch.as_ref().map_or(0, |prefetch| prefetch.memory.bytes());
        let budget = self.stream_budget().saturating_sub(held).max(Backend::STREAM_FLOOR);
        if !on_host.is_empty() && !eager {
            // It waits for the work queued before: done before queuing the
            // experts, so that the host can work while their weights cross
            // the bus and the device computes.
            input = self.timed("moe:input", || self.read(x))?;
        }
        // Small sets of the host's rows are packed in route order and share
        // one transfer with the weights. The space for them is bounded on
        // long or predominantly host-computed passes, which add one partial
        // sum per token to the slots instead.
        let host_rows = on_host.iter().map(|batch| batch.1.len()).fold(0usize, usize::saturating_add);
        let packed_bytes = host_rows.saturating_mul(hidden).saturating_add(n * k).saturating_mul(size_of::<f32>());
        let packed = packed_bytes <= (budget / 4).min(Backend::PACKED_BYTES);
        let sums = !on_host.is_empty() && !packed;
        let shared_rows = if fused.is_some() { n } else { 0 };
        let rows = n
            .checked_mul(k)
            .and_then(|rows| rows.checked_add(shared_rows))
            .and_then(|rows| rows.checked_add(if sums { n } else { 0 }))
            .filter(|rows| rows.checked_mul(hidden).is_some())
            .ok_or_else(|| ComputeError::Invalid("expert buffer size overflow".into()))?;
        let mut slots = self.output(rows * hidden)?;
        let call = Call { x: &x.buffer, n, k, rows, gate: routing.gate };

        self.timed("moe:resident", || {
            let mut queued: Vec<Queued<'_>> =
                resident.iter().map(|(parts, batch)| Queued::routed(&call, *parts, batch)).collect();
            queued.extend(fused.map(|(parts, limit)| Queued::shared(&call, parts, limit)));
            self.queue_experts(&call, queued, &mut slots.buffer)
        })?;
        if let Some(prefetch) = &prefetch {
            self.timed("moe:wait", || prefetch.copy.wait_on_device())?;
            self.timed("moe:early", || {
                let queued = early.iter().map(|(parts, batch)| Queued::routed(&call, *parts, batch)).collect();
                self.queue_experts(&call, queued, &mut slots.buffer)
            })?;
        }
        self.timed("moe:stream", || self.stream_experts(&call, experts, &streamed, budget, &mut slots.buffer))?;
        drop(early);
        drop(prefetch);
        drop(resident);
        drop(cache);

        let mut weights: Vec<f32> = routes.iter().flatten().map(|(_, weight)| *weight).collect();
        if fused.is_some() {
            match gate {
                Some(_) => weights.extend(shared_logits.iter().map(|logit| Ops::sigmoid(*logit))),
                None => weights.resize(n * k + n, 1.0),
            }
        }
        let results = if on_host.is_empty() {
            Vec::new()
        } else {
            self.device.start()?;
            self.timed("moe:processor", || self.on_processor(experts, &on_host, &input, n, routing.gate))?
        };
        // Every result of the processor at its route, whatever the work's order.
        let mut by_slot: Vec<Option<&[f32]>> = vec![None; if on_host.is_empty() { 0 } else { n * k }];
        let slots_of = on_host.iter().flat_map(|(_, tokens)| tokens.iter().map(|(t, slot)| t * k + slot));
        for (slot, row) in slots_of.zip(results.chunks_exact(hidden)) {
            by_slot[slot] = Some(row);
        }
        let shared = fused.is_some();
        if !by_slot.is_empty() && packed {
            self.timed("moe:mixed", || {
                Ok(self.device.moe_combine_rows(
                    &slots.buffer,
                    &weights,
                    &by_slot,
                    shared,
                    n,
                    k,
                    hidden,
                    &mut out.buffer,
                )?)
            })?;
        } else {
            if sums {
                let mut partial = HostValues::zeros(x.len)?;
                for (i, row) in by_slot.iter().enumerate() {
                    if let Some(row) = row {
                        Ops::axpy(&mut partial[i / k * hidden..][..hidden], weights[i], row);
                        weights[i] = 0.0;
                    }
                }
                slots.buffer.write_f32_at((n * k + shared_rows) * hidden, &partial)?;
            }
            let weights = self.tensor(&weights)?;
            self.timed("moe:combine", || {
                Ok(self.device.moe_combine(
                    &slots.buffer,
                    &weights.buffer,
                    shared,
                    sums,
                    n,
                    k,
                    hidden,
                    &mut out.buffer,
                )?)
            })?;
        }
        self.timed("moe:count", || experts.count(self, &routes))
    }
}

/// The ends of the latest calls routed on the device, oldest first.
pub(crate) type CallQueue = VecDeque<DeviceEvent>;
