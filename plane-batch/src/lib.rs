// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 Busbar Inc and contributors

//! Standalone Batch API (`/v1/batches` + `/v1/files`) plane plugin targeting Busbar's frozen 1.6.0
//! plugin ABI with zero core engine changes.

#![forbid(unsafe_code)]
#![doc(test(attr(forbid(unsafe_code))))]
#![deny(missing_docs)]

pub mod plane;
pub mod settings;
pub mod state;
pub mod translate;
pub mod wire;

pub use plane::BatchPlane;

busbar_plugin_sdk::typed_plugin!(Plane, BatchPlane, former_names: "batches,batch");
