// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `last_mean_input_tps` measured from requests, as Pylon measures it (SDD 3.6, D-PRL-08; SDD
//! 3.2, D-SG-12).
//!
//! Stargate sums `last_mean_input_tps` across a pool's replicas and weighs pools by it, so every
//! pool proxy must report the same quantity (SRD BKD-08): the prefill throughput of the replica
//! while it is busy. [`InputIntervalWindow`] computes it from each request's submit-to-first-output
//! interval and prompt size.
//!
//! Ported from nvcf `pylon-lib/src/stats/aggregator.rs` (`RequestInputIntervalWindow`), with
//! Pylon's defaults (`stats/collector.rs`): the newest [`INPUT_RATE_WINDOW_REQUESTS`] (8) resolved
//! requests by first output define the busy time, the union of their submit-to-first-output
//! intervals; the rate is the prompt tokens of every resolved request whose first output falls in
//! that busy time, each credited at most its own token rate over it, divided by the busy time (at
//! least [`INPUT_RATE_DURATION_FLOOR`], 10 ms). Prompt tokens are the uncached ones when the
//! engine reported its prefix-cache hits, else all of them; a cache hit with fewer than
//! [`MIN_CACHE_HIT_UNCACHED_INPUT_TOKENS`] (256) uncached tokens measures request overhead, not
//! prefill, and is left out. A rate is published only when it is positive and finite
//! (`wire::common::valid_last_mean_input_tps`), and the last one stays until the next: an idle
//! replica keeps reporting the throughput it last measured.
//!
//! Pending requests, as in Pylon: an engine that reports its cache hits only at the end of a
//! response (with its usage) would otherwise have every request counted with its cached prompt
//! tokens, since the request leaves the window before the report arrives. So a request observed
//! as `pending` (its report is expected) keeps its first-output position but is not counted, and
//! the rate covers only the resolved requests before the oldest pending one, a contiguous run;
//! newer resolved requests wait. A later observation of the request with the report (or without
//! one, once it is known none will come) resolves it. A pending request whose first output lags
//! the newest by more than [`MAX_PENDING_INPUT_INTERVAL_LAG`] (120 s) stops holding the others
//! back and is dropped.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::wire::common::valid_last_mean_input_tps;

/// Requests whose submit-to-first-output intervals define the busy time (Pylon's
/// `DEFAULT_SMOOTHING_WINDOW_SIZE`).
pub const INPUT_RATE_WINDOW_REQUESTS: usize = 8;

/// Shortest busy time a rate is divided by (Pylon's `DEFAULT_DURATION_FLOOR`).
pub const INPUT_RATE_DURATION_FLOOR: Duration = Duration::from_millis(10);

/// A cache hit with fewer uncached prompt tokens is left out (Pylon's constant of that name).
pub const MIN_CACHE_HIT_UNCACHED_INPUT_TOKENS: u64 = 256;

/// How far behind the newest first output a pending request may be before it is dropped (Pylon's
/// constant of that name): a longer decode stops holding newer requests back.
pub const MAX_PENDING_INPUT_INTERVAL_LAG: Duration = Duration::from_secs(120);

/// Most requests retained (Pylon's `MAX_RETAINED_INPUT_INTERVALS`).
const MAX_RETAINED_INPUT_INTERVALS: usize = 1024;

// D-PRL-08 (SRD PRL-07, BKD-08): one request's prefill, as the proxy saw it.
/// One request's prompt and its submit-to-first-output interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestInputInterval {
    /// Identifies the request among this window's observations (with `submitted_at`).
    pub request: u64,
    /// When the proxy started the request (the start of its time to first token).
    pub submitted_at: Instant,
    /// When its first output arrived.
    pub first_output_at: Instant,
    /// Its prompt tokens.
    pub prompt_tokens: u64,
    /// Its prompt tokens the engine did not serve from its prefix cache, when the engine reported
    /// its cache hits.
    pub uncached_tokens: Option<u64>,
    /// The engine's cache report is still expected: the request keeps its place but is not
    /// counted, and holds newer requests back, until an observation resolves it.
    pub pending: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Retained {
    interval: RequestInputInterval,
    /// The rate numerator: uncached prompt tokens when known, else all of them.
    input_tokens: u64,
}

impl Retained {
    fn explicit(&self) -> bool {
        self.interval.uncached_tokens.is_some()
    }

    fn pending(&self) -> bool {
        self.interval.pending
    }
}

// D-PRL-08 (SRD PRL-07, BKD-08), D-SG-12 (SRD SEL-06): Pylon's input-rate window.
/// The input rate of one model on one proxy replica, from its requests' submit-to-first-output
/// intervals (see the module docs).
#[derive(Debug, Default)]
pub struct InputIntervalWindow {
    /// Ordered by first output.
    intervals: VecDeque<Retained>,
    /// The first output of the newest entry evicted; older observations are ignored.
    evicted_through: Option<Instant>,
    /// The newest first output observed, against which pending requests' lag is measured.
    newest_first_output: Option<Instant>,
}

impl InputIntervalWindow {
    /// An empty window.
    pub fn new() -> Self {
        Self::default()
    }

    /// Requests retained, pending ones included.
    pub fn len(&self) -> usize {
        self.intervals.len()
    }

    /// Whether no request is retained.
    pub fn is_empty(&self) -> bool {
        self.intervals.is_empty()
    }

    /// Takes `observed` into account and returns the window's rate, in input tokens per second,
    /// when it has one (positive and finite) and this observation changed the window.
    pub fn observe(&mut self, observed: RequestInputInterval) -> Option<f64> {
        if observed.first_output_at <= observed.submitted_at {
            return None;
        }
        self.newest_first_output = self.newest_first_output.max(Some(observed.first_output_at));
        let input_tokens = observed.uncached_tokens.unwrap_or(observed.prompt_tokens);
        let existing = self.intervals.iter().position(|entry| {
            entry.interval.request == observed.request
                && entry.interval.submitted_at == observed.submitted_at
        });
        // A cache hit with a short uncached remainder measures request overhead, not prefill.
        let short_cache_hit = input_tokens < observed.prompt_tokens
            && input_tokens < MIN_CACHE_HIT_UNCACHED_INPUT_TOKENS;
        if short_cache_hit || observed.prompt_tokens == 0 {
            if let Some(index) = existing
                && observed.uncached_tokens.is_some()
            {
                self.intervals.remove(index);
            }
            // The newest first output still advanced, so a lagging pending request can expire.
            return self.refresh();
        }
        let retained = Retained {
            interval: observed,
            input_tokens,
        };
        if let Some(index) = existing {
            let entry = &mut self.intervals[index];
            // A resolved request is not reopened, and the engine's cache report is authoritative
            // over an observation without it.
            if (retained.pending() && !entry.pending())
                || (entry.explicit() && !retained.explicit())
                || *entry == retained
            {
                return None;
            }
            *entry = retained;
        } else {
            if self
                .evicted_through
                .is_some_and(|evicted| observed.first_output_at <= evicted)
            {
                return None;
            }
            let at = self
                .intervals
                .iter()
                .position(|entry| entry.interval.first_output_at > observed.first_output_at)
                .unwrap_or(self.intervals.len());
            self.intervals.insert(at, retained);
        }
        self.refresh()
    }

    fn refresh(&mut self) -> Option<f64> {
        self.enforce_bounds();
        self.rate()
    }

    /// Entries before the oldest pending one, which the rate may use.
    fn resolved_prefix_len(&self) -> usize {
        self.intervals
            .iter()
            .position(Retained::pending)
            .unwrap_or(self.intervals.len())
    }

    fn enforce_bounds(&mut self) {
        // Pending entries are ordered by first output, so lagging ones are the oldest. A later
        // observation of a dropped request comes back through the insert path; still pending, it
        // is dropped again.
        if let Some(newest) = self.newest_first_output {
            self.intervals.retain(|entry| {
                !entry.pending()
                    || newest.saturating_duration_since(entry.interval.first_output_at)
                        <= MAX_PENDING_INPUT_INTERVAL_LAG
            });
        }
        let retained_limit =
            MAX_RETAINED_INPUT_INTERVALS.max(INPUT_RATE_WINDOW_REQUESTS.saturating_mul(8));
        loop {
            let resolved_prefix = self.resolved_prefix_len();
            let window_start = resolved_prefix.saturating_sub(INPUT_RATE_WINDOW_REQUESTS);
            // Older resolved entries stay while their first output can still fall inside the
            // window's busy time, where `rate` counts them.
            let keep_from = self
                .intervals
                .range(window_start..resolved_prefix)
                .map(|entry| entry.interval.submitted_at)
                .min()
                .map_or(window_start, |window_submitted_at| {
                    self.intervals
                        .partition_point(|entry| {
                            entry.interval.first_output_at <= window_submitted_at
                        })
                        .min(window_start)
                });
            self.evict_oldest(keep_from);
            if self.intervals.len() <= retained_limit {
                return;
            }
            // Drop the oldest pending entry so held-back entries can resolve, or else the oldest
            // entry counted only for overlap.
            let resolved_prefix = resolved_prefix - keep_from;
            if resolved_prefix < self.intervals.len() {
                self.intervals.remove(resolved_prefix);
            } else {
                self.evict_oldest(1);
            }
        }
    }

    fn evict_oldest(&mut self, count: usize) {
        if let Some(evicted) = self.intervals.drain(..count).next_back() {
            self.evicted_through = self
                .evicted_through
                .max(Some(evicted.interval.first_output_at));
        }
    }

    // The newest INPUT_RATE_WINDOW_REQUESTS resolved entries define the busy time: the union of
    // their submit-to-first-output intervals. The rate is the input tokens of every resolved
    // request whose first output falls in that busy time, divided by its length. With more
    // requests in prefill at once than the window holds, older requests finish inside the busy
    // time too, and counting them balances the time the window also spends on requests that have
    // not reached first output yet. Each request is credited at most its own token rate over the
    // busy time, so one long prefill that ends inside a short window cannot inflate the rate.
    fn rate(&self) -> Option<f64> {
        let resolved_prefix = self.resolved_prefix_len();
        let window_start = resolved_prefix.saturating_sub(INPUT_RATE_WINDOW_REQUESTS);
        let mut window: Vec<RequestInputInterval> = self
            .intervals
            .range(window_start..resolved_prefix)
            .map(|entry| entry.interval)
            .collect();
        window.sort_unstable_by_key(|interval| interval.submitted_at);
        let mut busy: Vec<(Instant, Instant)> = Vec::new();
        for interval in window {
            match busy.last_mut() {
                Some((_, end)) if interval.submitted_at <= *end => {
                    *end = (*end).max(interval.first_output_at);
                }
                _ => busy.push((interval.submitted_at, interval.first_output_at)),
            }
        }
        let busy_duration = busy.iter().fold(Duration::ZERO, |total, (start, end)| {
            total.saturating_add(end.saturating_duration_since(*start))
        });
        let in_busy_time = |at: Instant| {
            let index = busy.partition_point(|(_, end)| *end < at);
            busy.get(index).is_some_and(|(start, _)| *start < at)
        };
        let mut input_tokens = 0.0;
        for entry in self
            .intervals
            .range(..resolved_prefix)
            .filter(|entry| in_busy_time(entry.interval.first_output_at))
        {
            let duration = entry
                .interval
                .first_output_at
                .saturating_duration_since(entry.interval.submitted_at);
            let credit = (busy_duration.as_secs_f64() / duration.as_secs_f64()).min(1.0);
            input_tokens += entry.input_tokens as f64 * credit;
        }
        if input_tokens <= 0.0 {
            return None;
        }
        let input_tps = input_tokens / busy_duration.max(INPUT_RATE_DURATION_FLOOR).as_secs_f64();
        valid_last_mean_input_tps(input_tps).then_some(input_tps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Clock(Instant);

    impl Clock {
        fn at(&self, ms: u64) -> Instant {
            self.0 + Duration::from_millis(ms)
        }

        fn request(
            &self,
            request: u64,
            submitted_ms: u64,
            first_output_ms: u64,
            prompt_tokens: u64,
        ) -> RequestInputInterval {
            RequestInputInterval {
                request,
                submitted_at: self.at(submitted_ms),
                first_output_at: self.at(first_output_ms),
                prompt_tokens,
                uncached_tokens: None,
                pending: false,
            }
        }
    }

    fn close(rate: Option<f64>, expected: f64) -> bool {
        rate.is_some_and(|rate| (rate - expected).abs() < 1e-6)
    }

    // D-PRL-08 (SRD PRL-07, BKD-08): sequential requests: tokens over the busy time, not over the
    // wall time between them (the idle gaps do not count).
    #[test]
    fn sequential_requests_measure_prefill_over_busy_time() {
        let clock = Clock(Instant::now());
        let mut window = InputIntervalWindow::new();
        // 1,000 tokens in 100 ms each, with 900 ms idle between requests.
        let mut rate = None;
        for index in 0..4u64 {
            let start = index * 1_000;
            rate = window.observe(clock.request(index, start, start + 100, 1_000));
        }
        assert!(close(rate, 10_000.0), "{rate:?}");
    }

    // D-PRL-08 (SRD PRL-07): concurrent prefills share the busy time.
    #[test]
    fn concurrent_requests_share_the_busy_time() {
        let clock = Clock(Instant::now());
        let mut window = InputIntervalWindow::new();
        window.observe(clock.request(1, 0, 200, 1_000));
        let rate = window.observe(clock.request(2, 0, 200, 1_000));
        // 2,000 tokens over 200 ms of busy time.
        assert!(close(rate, 10_000.0), "{rate:?}");
    }

    // D-PRL-08 (SRD PRL-07): uncached tokens count when the engine reports its cache hits, the
    // report replaces the first observation, and a short cache hit is left out.
    #[test]
    fn engine_cache_reports_count_uncached_tokens() {
        let clock = Clock(Instant::now());
        let mut window = InputIntervalWindow::new();
        let first = clock.request(1, 0, 100, 4_000);
        assert!(close(window.observe(first), 40_000.0));
        // The engine reports 3,000 cached tokens: 1,000 uncached in 100 ms.
        let reported = RequestInputInterval {
            uncached_tokens: Some(1_000),
            ..first
        };
        assert!(close(window.observe(reported), 10_000.0));
        // A later observation without the report changes nothing.
        assert_eq!(window.observe(first), None);
        // A cache hit leaving 100 uncached tokens measures overhead: it leaves the window.
        let short_hit = RequestInputInterval {
            uncached_tokens: Some(100),
            ..first
        };
        assert_eq!(window.observe(short_hit), None);
        assert!(window.is_empty());
    }

    // D-PRL-08 (SRD PRL-07): an older, long prefill whose first output falls inside the window's
    // short busy time is credited at most its own token rate over that busy time.
    #[test]
    fn a_long_prefill_cannot_inflate_a_short_window() {
        let clock = Clock(Instant::now());
        let mut window = InputIntervalWindow::new();
        // A 10 s prefill of 10,000 tokens: first output at 10,000 ms.
        window.observe(clock.request(1, 0, 10_000, 10_000));
        // Eight overlapping 20 ms requests of 10 tokens from 9,990 ms on: the window's busy time
        // is 9,990 to 10,080 ms, which holds the long request's first output.
        let mut rate = None;
        for index in 0..8u64 {
            let start = 9_990 + index * 10;
            rate = window.observe(clock.request(10 + index, start, start + 20, 10));
        }
        let busy = 0.09;
        let expected = (10_000.0 * (busy / 10.0) + 80.0) / busy;
        assert!(close(rate, expected), "{rate:?}, expected {expected}");
    }

    // D-PRL-08 (SRD PRL-07): nothing but positive, finite rates; old requests are evicted.
    #[test]
    fn invalid_observations_give_no_rate_and_old_ones_are_evicted() {
        let clock = Clock(Instant::now());
        let mut window = InputIntervalWindow::new();
        assert_eq!(window.observe(clock.request(1, 100, 100, 1_000)), None);
        assert_eq!(window.observe(clock.request(2, 0, 100, 0)), None);
        assert!(window.is_empty());
        for index in 0..100u64 {
            let start = index * 1_000;
            window.observe(clock.request(index, start, start + 100, 1_000));
        }
        assert!(window.len() <= INPUT_RATE_WINDOW_REQUESTS);
        // An observation older than the evicted ones is ignored.
        assert_eq!(window.observe(clock.request(1_000, 0, 50, 1_000)), None);
    }

    // D-PRL-08 (SRD PRL-07, BKD-08): a request whose cache report comes after eight newer first
    // outputs is held back as pending, so the rate never counts its cached tokens; resolved by
    // the report, it counts its uncached tokens only.
    #[test]
    fn a_late_cache_report_resolves_a_pending_request() {
        let clock = Clock(Instant::now());
        let mut window = InputIntervalWindow::new();
        // Request 1: 10,000 prompt tokens, 9,000 of them cached, first output after 100 ms; the
        // engine's report is expected later.
        let first = RequestInputInterval {
            pending: true,
            ..clock.request(1, 0, 100, 10_000)
        };
        assert_eq!(window.observe(first), None);
        // Eight newer requests resolve at once: they wait behind the pending one.
        for index in 0..8u64 {
            let start = 1_000 + index * 1_000;
            let rate = window.observe(clock.request(10 + index, start, start + 100, 1_000));
            assert_eq!(rate, None, "held back behind the pending request");
        }
        // The report (1,000 uncached tokens) resolves it. The rate covers the eight newer
        // requests, 1,000 tokens in 100 ms each; the 9,000 cached tokens were never counted
        // (counting them would have published 55,000 tokens per second after the first one).
        let reported = RequestInputInterval {
            uncached_tokens: Some(1_000),
            pending: false,
            ..first
        };
        let rate = window.observe(reported);
        assert!(close(rate, 10_000.0), "{rate:?}");
        // A pending observation never reopens a resolved request.
        assert_eq!(window.observe(first), None);
    }

    // D-PRL-08 (SRD PRL-07, BKD-08): resolved by the report while still in the window, the
    // request counts its uncached tokens, not its prompt.
    #[test]
    fn a_resolved_request_counts_its_uncached_tokens() {
        let clock = Clock(Instant::now());
        let mut window = InputIntervalWindow::new();
        let first = RequestInputInterval {
            pending: true,
            ..clock.request(1, 0, 100, 10_000)
        };
        window.observe(first);
        for index in 0..3u64 {
            let start = 1_000 + index * 1_000;
            window.observe(clock.request(10 + index, start, start + 100, 1_000));
        }
        let rate = window.observe(RequestInputInterval {
            uncached_tokens: Some(1_000),
            pending: false,
            ..first
        });
        // 4,000 tokens over 400 ms of busy time, not 13,000.
        assert!(close(rate, 10_000.0), "{rate:?}");
    }

    // D-PRL-08 (SRD PRL-07): a request known to get no report resolves with all its tokens.
    #[test]
    fn a_request_without_a_report_resolves_with_all_its_tokens() {
        let clock = Clock(Instant::now());
        let mut window = InputIntervalWindow::new();
        let pending = RequestInputInterval {
            pending: true,
            ..clock.request(1, 0, 100, 1_000)
        };
        assert_eq!(window.observe(pending), None);
        let resolved = RequestInputInterval {
            pending: false,
            ..pending
        };
        assert!(close(window.observe(resolved), 10_000.0));
    }

    // D-PRL-08 (SRD PRL-07): a pending request 120 s behind the newest first output stops holding
    // the others back.
    #[test]
    fn a_lagging_pending_request_is_dropped() {
        let clock = Clock(Instant::now());
        let mut window = InputIntervalWindow::new();
        window.observe(RequestInputInterval {
            pending: true,
            ..clock.request(1, 0, 100, 1_000)
        });
        assert_eq!(window.observe(clock.request(2, 1_000, 1_100, 1_000)), None);
        let start = 100 + MAX_PENDING_INPUT_INTERVAL_LAG.as_millis() as u64 + 1;
        let rate = window.observe(clock.request(3, start, start + 100, 1_000));
        assert!(rate.is_some(), "the lagging pending request was dropped");
    }
}
