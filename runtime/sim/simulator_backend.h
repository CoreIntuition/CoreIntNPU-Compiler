/*
 * Copyright 2026 Google LLC
 * Modifications Copyright 2026 CoreIntuition
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef RUNTIME_SIM_SIMULATOR_BACKEND_H_
#define RUNTIME_SIM_SIMULATOR_BACKEND_H_

#include <stdbool.h>

#include "runtime/driver/coreintnpu_exec_backend.h"
#include "runtime/sim/simulator_api.h"
#include "runtime/sim/simulator_inline.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Constructs an iree_hal_coreintnpu_exec_backend_t named |name| (e.g. "mpact"),
// wrapping |factory| with simulator-reuse policy |reuse_sim| and binding
// staging region |staging_region|. SRAM staging requires |reuse_sim| == true.
iree_hal_coreintnpu_exec_backend_t iree_hal_coreintnpu_simulator_backend_make(
    coreintnpu_simulator_create_fn_t factory, iree_string_view_t name,
    bool reuse_sim, iree_hal_coreintnpu_staging_region_t staging_region);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // RUNTIME_SIM_SIMULATOR_BACKEND_H_
