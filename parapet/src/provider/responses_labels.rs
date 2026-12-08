// Copyright 2026 The Parapet Project
// SPDX-License-Identifier: Apache-2.0

// Wire-order label collection for OpenAI Responses stream events.
//
// Decoded objects iterate in sorted key order, but a released stream keeps the
// upstream member order. Output policy joins labels, so it needs the order the
// client will see. This module only orders labels; the decoders validate them,
// and the caller requires both label sets to be equal.

use serde::de::{DeserializeSeed, Deserializer, Error, IgnoredAny, MapAccess, Visitor};
use std::fmt;

/// Where labels live inside one event.
#[derive(Clone, Copy)]
pub(super) enum LabelShape {
    /// A label string, or null.
    Label,
    /// An object whose every key is a label; values hold none.
    Keys,
    /// An object with labels under these members; others hold none.
    Members(&'static [(&'static str, LabelShape)]),
}

use LabelShape::{Keys, Label, Members};

pub(super) const LIFECYCLE: LabelShape = Members(&[(
    "response",
    Members(&[
        ("access_programs", Members(&[("cyber", Label)])),
        ("image", Members(&[("context_compression", Label)])),
        ("reasoning", Members(&[("context", Label), ("mode", Label)])),
        (
            "usage",
            Members(&[("attribution", Members(&[("items", Keys)]))]),
        ),
    ]),
)]);

/// Labels of `data` in wire order, or `None` if it does not fit `shape`.
pub(super) fn wire_order(data: &[u8], shape: LabelShape) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut de = serde_json::Deserializer::from_slice(data);
    Walk {
        shape,
        out: &mut out,
    }
    .deserialize(&mut de)
    .ok()?;
    de.end().ok()?;
    Some(out)
}

struct Walk<'a> {
    shape: LabelShape,
    out: &'a mut Vec<String>,
}

impl<'de> DeserializeSeed<'de> for Walk<'_> {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Walk<'_> {
    type Value = ();

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a validated event shape")
    }

    fn visit_unit<E: Error>(self) -> Result<(), E> {
        Ok(())
    }

    fn visit_str<E: Error>(self, value: &str) -> Result<(), E> {
        match self.shape {
            Label => {
                self.out.push(value.to_string());
                Ok(())
            }
            _ => Err(E::custom("unexpected string")),
        }
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<String>()? {
            let child = match self.shape {
                Keys => {
                    self.out.push(key);
                    None
                }
                Members(members) => members.iter().find(|(name, _)| *name == key),
                _ => return Err(A::Error::custom("unexpected object")),
            };
            match child {
                Some((_, shape)) => map.next_value_seed(Walk {
                    shape: *shape,
                    out: &mut *self.out,
                })?,
                None => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(())
    }
}
