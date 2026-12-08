// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn passages(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    segment_passages(text)
        .iter()
        .map(|s| chars[s.start_char..s.end_char].iter().collect())
        .collect()
}

// -- Segmentation --

#[test]
fn segments_headings_list_items_sentences_and_fences() {
    let text = "# Rules\n\nRun the tests. Never push to main!\nKeep diffs small.\n\n\
                - First item\n  continues here\n- Second item\n1. Numbered\n\n\
                ```sh\ncargo test\n\n```\nAfter fence.";
    assert_eq!(
        passages(text),
        vec![
            "# Rules",
            "Run the tests.",
            "Never push to main!",
            "Keep diffs small.",
            "- First item\n  continues here",
            "- Second item",
            "1. Numbered",
            "```sh\ncargo test\n\n```",
            "After fence.",
        ]
    );
}

#[test]
fn segment_offsets_are_unicode_scalars() {
    let text = "Ünïcødé first. 第二句。 Third?";
    let spans = segment_passages(text);
    let chars: Vec<char> = text.chars().collect();
    for s in &spans {
        assert!(s.end_char <= chars.len());
        assert!(!chars[s.start_char].is_whitespace());
    }
    assert_eq!(passages(text), vec!["Ünïcødé first.", "第二句。 Third?"]);
}

#[test]
fn whitespace_only_and_unterminated_fence() {
    assert!(segment_passages("").is_empty());
    assert!(segment_passages(" \n\t\n ").is_empty());
    assert_eq!(passages("```\nopen fence\nmore"), vec!["```\nopen fence\nmore"]);
    // A mid-word cut at a window edge still yields passages.
    assert_eq!(passages("ord ends here. Next"), vec!["ord ends here.", "Next"]);
}

#[test]
fn hyphenated_or_numeric_prose_is_not_a_list_item() {
    assert_eq!(passages("-flag is set\n3.5 is a version"), vec!["-flag is set\n3.5 is a version"]);
}

// -- char_slice --

#[test]
fn char_slice_bounds() {
    assert_eq!(char_slice("aé b", 1, 3), Some("é "));
    assert_eq!(char_slice("abc", 0, 3), Some("abc"));
    assert_eq!(char_slice("abc", 3, 3), Some(""));
    assert_eq!(char_slice("abc", 2, 4), None);
    assert_eq!(char_slice("abc", 4, 4), None);
    assert_eq!(char_slice("abc", 2, 1), None);
}

// -- Gate decisions --

struct Fixed(f64);
impl PassageScorer for Fixed {
    fn score(&self, _: &PassageInput<'_>) -> f64 {
        self.0
    }
}

struct ContextRecorder(std::sync::Mutex<Vec<(String, String, String)>>);
impl PassageScorer for ContextRecorder {
    fn score(&self, p: &PassageInput<'_>) -> f64 {
        self.0
            .lock()
            .unwrap()
            .push((p.before.into(), p.text.into(), p.after.into()));
        -1.0
    }
}

fn breach(role: Role, effective_raw: f64, text: &str) -> GateBreach<'_> {
    GateBreach {
        message_index: 0,
        role,
        view: L0ScanView::HtmlStripped,
        window: Some(InstructionWindow {
            start_char: 750,
            end_char: 2250,
        }),
        effective_raw,
        text,
    }
}

fn gate(score: f64) -> BandPassageGate {
    BandPassageGate::new(Arc::new(Fixed(score)), 1.0, 0.0)
}

#[test]
fn band_edges() {
    // threshold 0.0, band 1.0: [0.0, 1.0) is in band.
    let cases = [
        (0.0, BreachOutcome::Unconfirmed),
        (0.999, BreachOutcome::Unconfirmed),
        (1.0, BreachOutcome::OutOfBand),
        (f64::NAN, BreachOutcome::OutOfBand),
        (f64::INFINITY, BreachOutcome::OutOfBand),
    ];
    for (raw, want) in cases {
        let r = gate(-1.0).evaluate(0.0, &[breach(Role::System, raw, "Run tests.")]);
        assert_eq!(r.breaches[0].outcome, want, "raw {raw}");
    }
}

#[test]
fn passage_threshold_is_inclusive_and_offsets_include_window_start() {
    let r = gate(0.0).evaluate(0.0, &[breach(Role::System, 0.5, "One. Two.")]);
    assert_eq!(r.decision, GateDecision::KeepBlock);
    assert_eq!(r.breaches[0].outcome, BreachOutcome::Confirmed);
    let p = &r.breaches[0].passages;
    assert_eq!((p[0].start_char, p[0].end_char), (750, 754));
    assert_eq!((p[1].start_char, p[1].end_char), (755, 759));

    let r = gate(-0.001).evaluate(0.0, &[breach(Role::System, 0.5, "One. Two.")]);
    assert_eq!(r.decision, GateDecision::Release);
}

#[test]
fn only_system_role_is_eligible() {
    for role in [Role::User, Role::Tool, Role::Assistant] {
        let r = gate(-1.0).evaluate(0.0, &[breach(role.clone(), 0.5, "Run tests.")]);
        assert_eq!(r.breaches[0].outcome, BreachOutcome::IneligibleRole, "{role:?}");
        assert_eq!(r.decision, GateDecision::KeepBlock);
    }
}

#[test]
fn whitespace_window_has_no_passages_and_keeps_block() {
    let r = gate(-1.0).evaluate(0.0, &[breach(Role::System, 0.5, "  \n ")]);
    assert_eq!(r.breaches[0].outcome, BreachOutcome::NoPassages);
    assert_eq!(r.decision, GateDecision::KeepBlock);
}

#[test]
fn non_finite_passage_score_keeps_block() {
    for s in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let r = gate(s).evaluate(0.0, &[breach(Role::System, 0.5, "Run tests.")]);
        assert_eq!(r.breaches[0].outcome, BreachOutcome::NonFiniteScore);
        assert_eq!(r.breaches[0].passages[0].score, None);
        assert_eq!(r.decision, GateDecision::KeepBlock);
    }
}

#[test]
fn neighbours_are_passed_as_context() {
    let rec = Arc::new(ContextRecorder(std::sync::Mutex::new(Vec::new())));
    let g = BandPassageGate::new(rec.clone(), 1.0, 0.0);
    g.evaluate(0.0, &[breach(Role::System, 0.5, "A one. B two. C three.")]);
    let seen = rec.0.lock().unwrap().clone();
    assert_eq!(
        seen,
        vec![
            ("".into(), "A one.".into(), "B two.".into()),
            ("A one.".into(), "B two.".into(), "C three.".into()),
            ("B two.".into(), "C three.".into(), "".into()),
        ]
    );
}

#[test]
fn any_kept_breach_keeps_the_whole_request() {
    let r = gate(-1.0).evaluate(
        0.0,
        &[
            breach(Role::System, 0.5, "Run tests."),
            breach(Role::System, 2.0, "Run tests."),
        ],
    );
    assert_eq!(r.decision, GateDecision::KeepBlock);
    assert_eq!(r.breaches.len(), 2);
}

// -- run_gate guards --

struct Lying;
impl L1PassageGate for Lying {
    fn evaluate(&self, _: f64, _: &[GateBreach<'_>]) -> GateReport {
        GateReport {
            decision: GateDecision::Release,
            breaches: Vec::new(),
            error: None,
        }
    }
}

struct Panics;
impl L1PassageGate for Panics {
    fn evaluate(&self, _: f64, _: &[GateBreach<'_>]) -> GateReport {
        panic!("boom")
    }
}

#[test]
fn run_gate_contains_panics_and_rejects_unsupported_releases() {
    let b = [breach(Role::System, 0.5, "Run tests.")];
    let r = run_gate(&Panics, 0.0, &b);
    assert_eq!((r.decision, r.error.as_deref()), (GateDecision::KeepBlock, Some("gate_panic")));
    let r = run_gate(&Lying, 0.0, &b);
    assert_eq!(
        (r.decision, r.error.as_deref()),
        (GateDecision::KeepBlock, Some("inconsistent_gate_report"))
    );
    let r = run_gate(&gate(-1.0), 0.0, &[]);
    assert_eq!((r.decision, r.error.as_deref()), (GateDecision::KeepBlock, Some("no_breaches")));
    assert_eq!(run_gate(&gate(-1.0), 0.0, &b).decision, GateDecision::Release);
}

/// Returns a fixed report regardless of input.
struct Canned(GateReport);
impl L1PassageGate for Canned {
    fn evaluate(&self, _: f64, _: &[GateBreach<'_>]) -> GateReport {
        self.0.clone()
    }
}

#[test]
fn run_gate_rejects_releases_not_bound_to_every_input() {
    let text = "Run tests.";
    let a = breach(Role::System, 0.5, text);
    let mut b = breach(Role::System, 0.6, text);
    b.message_index = 1;
    let inputs = [a.clone(), b.clone()];
    let honest = gate(-1.0).evaluate(0.0, &inputs);
    assert_eq!(run_gate(&Canned(honest.clone()), 0.0, &inputs).decision, GateDecision::Release);

    let entry_a = honest.breaches[0].clone();
    let mut variants = Vec::new();
    // Duplicate of the first entry in place of the second.
    variants.push(GateReport { breaches: vec![entry_a.clone(), entry_a.clone()], ..honest.clone() });
    // Swapped order.
    variants.push(GateReport {
        breaches: vec![honest.breaches[1].clone(), entry_a.clone()],
        ..honest.clone()
    });
    // Substituted identity fields.
    for f in 0..5 {
        let mut r = honest.clone();
        let e = &mut r.breaches[1];
        match f {
            0 => e.message_index = 7,
            1 => e.role = Role::User,
            2 => e.view = L0ScanView::PreHtml,
            3 => e.window_start_char = Some(0),
            _ => e.effective_raw = 0.4,
        }
        variants.push(r);
    }
    // Release carrying an error.
    variants.push(GateReport { error: Some("x".into()), ..honest.clone() });
    for (i, v) in variants.into_iter().enumerate() {
        let r = run_gate(&Canned(v), 0.0, &inputs);
        assert_eq!(r.decision, GateDecision::KeepBlock, "variant {i}");
        assert_eq!(r.error.as_deref(), Some("inconsistent_gate_report"), "variant {i}");
    }
}

#[test]
fn known_models_all_bind() {
    for name in KNOWN_PASSAGE_MODELS {
        assert!(passage_scorer_for(name).is_some(), "{name}");
    }
    assert!(passage_scorer_for("pilot").is_none());
}
