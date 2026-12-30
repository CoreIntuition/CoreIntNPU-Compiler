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

#include "runtime/sim/simulator_inline.h"

#include <inttypes.h>

#include "crt/coreintnpu_dispatch.h"
#include "crt/coreintnpu_dma.h"
#include "iree/base/api.h"
#include "runtime/sim/simulator_api.h"
#include "runtime/sim/simulator_elf_loader.h"

// Reads the memory of the simulator |self| for the run hooks.
static void iree_hal_coreintnpu_simulator_read_mem(void* self, uint32_t address,
                                                 void* data, size_t size) {
  coreintnpu_simulator_read_mem((coreintnpu_simulator_t*)self, address, data, size);
}

// Writes the memory of the simulator |self| for the run hooks.
static void iree_hal_coreintnpu_simulator_write_mem(void* self, uint32_t address,
                                                  const void* data,
                                                  size_t size) {
  coreintnpu_simulator_write_mem((coreintnpu_simulator_t*)self, address, data,
                               size);
}

// Installs or clears the instruction-trace callback on |self| for run hooks.
static bool iree_hal_coreintnpu_simulator_set_trace_callback(
    void* self, iree_hal_coreintnpu_trace_callback_fn_t callback,
    void* user_data) {
  return coreintnpu_simulator_set_trace_callback((coreintnpu_simulator_t*)self,
                                               callback, user_data);
}

// Installs or clears the core memory-access callback on |self| for run hooks.
static bool iree_hal_coreintnpu_simulator_set_memory_access_callback(
    void* self, iree_hal_coreintnpu_memory_access_callback_fn_t callback,
    void* user_data) {
  return coreintnpu_simulator_set_memory_access_callback(
      (coreintnpu_simulator_t*)self, callback, user_data);
}

// Returns the access of the run hooks to the core of |sim|.
static iree_hal_coreintnpu_core_access_t iree_hal_coreintnpu_simulator_core_access(
    coreintnpu_simulator_t* sim) {
  iree_hal_coreintnpu_core_access_t core = {
      .self = sim,
      .read_mem = iree_hal_coreintnpu_simulator_read_mem,
      .write_mem = iree_hal_coreintnpu_simulator_write_mem,
      .set_trace_callback = iree_hal_coreintnpu_simulator_set_trace_callback,
      .set_memory_access_callback =
          iree_hal_coreintnpu_simulator_set_memory_access_callback,
  };
  return core;
}

// Bump-allocates |size| bytes aligned to |alignment| below |limit|. Appends
// optional |hint| to the RESOURCE_EXHAUSTED message when non-empty.
static iree_status_t iree_hal_coreintnpu_allocate(
    uint32_t* cursor, uint64_t limit, uint32_t alignment, size_t size,
    const char* region, const char* hint, uint32_t* out_address) {
  uint64_t aligned = iree_align_uint64((uint64_t)*cursor, alignment);
  uint64_t allocation_end = aligned + size;

  if (allocation_end < aligned || allocation_end > limit) {
    if (hint && *hint) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "dispatch data exceeds the %s (%s)", region,
                              hint);
    }
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "dispatch data exceeds the %s", region);
  }

  *out_address = (uint32_t)aligned;
  *cursor = (uint32_t)allocation_end;
  return iree_ok_status();
}

// Simulated 1 GiB DDR window [0x80000000, 0xC0000000): writeable staging grows
// up from IREE_HAL_COREINTNPU_DDR_START (above the guest DMA trace when enabled);
// cached read-only bindings grow down from IREE_HAL_COREINTNPU_DDR_END.
#define IREE_HAL_COREINTNPU_DDR_BASE 0x80000000u
#define IREE_HAL_COREINTNPU_DDR_END 0xC0000000u
#define IREE_HAL_COREINTNPU_STAGING_RESERVE (128u * 1024 * 1024)

// On-chip 4 MiB System SRAM window [0x20000000, 0x20400000) emulating fast
// external DDR per dispatch (stateless bump allocation).
#define IREE_HAL_COREINTNPU_SRAM_START 0x20000000u
#define IREE_HAL_COREINTNPU_SRAM_END 0x20400000u
#define IREE_HAL_COREINTNPU_SRAM_EXHAUSTED_HINT \
  "4 MiB limit; try compiling with --iree-scheduling-optimize-bindings=false"

// Nexus FPGA SPI/TL-UL data beat size; beat-aligned writes avoid RMW reads.
#define IREE_HAL_COREINTNPU_BUS_BEAT_BYTES 16u
// Required alignment for staged external bindings and DTCM workgroup memory.
#define IREE_HAL_COREINTNPU_BINDING_ALIGN_BYTES 64u

_Static_assert((IREE_HAL_COREINTNPU_SRAM_START &
                (IREE_HAL_COREINTNPU_BINDING_ALIGN_BYTES - 1u)) == 0 &&
                   (IREE_HAL_COREINTNPU_SRAM_END &
                    (IREE_HAL_COREINTNPU_BINDING_ALIGN_BYTES - 1u)) == 0 &&
                   IREE_HAL_COREINTNPU_SRAM_START < IREE_HAL_COREINTNPU_SRAM_END,
               "SRAM window must be 64-byte aligned and non-empty");

#if COREINTNPU_DMA_TRACE_CAPACITY > 0
// Computed in 64-bit so large ADDR/CAPACITY values cannot wrap 32-bit before
// the static_assert below.
#define IREE_HAL_COREINTNPU_DMA_TRACE_END                   \
  ((uint64_t)COREINTNPU_DMA_TRACE_ADDR + sizeof(uint32_t) + \
   (uint64_t)COREINTNPU_DMA_TRACE_CAPACITY * sizeof(coreintnpu_dma_trace_t))
_Static_assert(COREINTNPU_DMA_TRACE_ADDR >= IREE_HAL_COREINTNPU_DDR_BASE &&
                   ((IREE_HAL_COREINTNPU_DMA_TRACE_END + 63u) & ~63ull) <=
                       IREE_HAL_COREINTNPU_DDR_END -
                           IREE_HAL_COREINTNPU_STAGING_RESERVE,
               "DMA trace region must stay in DDR below the staging reserve");
_Static_assert(
    (COREINTNPU_DMA_TRACE_ADDR & (IREE_HAL_COREINTNPU_BUS_BEAT_BYTES - 1u)) == 0 &&
        IREE_HAL_COREINTNPU_DMA_TRACE_END - (uint64_t)COREINTNPU_DMA_TRACE_ADDR >=
            IREE_HAL_COREINTNPU_BUS_BEAT_BYTES,
    "DMA trace region must be 16-byte aligned and at least 16 bytes");
#define IREE_HAL_COREINTNPU_DDR_START \
  ((uint32_t)((IREE_HAL_COREINTNPU_DMA_TRACE_END + 63u) & ~63ull))
#else
#define IREE_HAL_COREINTNPU_DDR_START IREE_HAL_COREINTNPU_DDR_BASE
#endif  // COREINTNPU_DMA_TRACE_CAPACITY > 0

// Guarded by |iree_hal_coreintnpu_simulator_mutex| in simulator_backend.c.
static coreintnpu_simulator_t* iree_hal_coreintnpu_ro_cache_sim = NULL;

void iree_hal_simulator_inline_forget(coreintnpu_simulator_t* sim) {
  if (iree_hal_coreintnpu_ro_cache_sim == sim) {
    iree_hal_coreintnpu_ro_cache_sim = NULL;
  }
}

// FNV-1a over <=4 KiB buffers or 256 evenly spaced 8B samples of larger ones,
// so sparse changes to a large buffer at the same address go undetected.
static uint64_t iree_hal_coreintnpu_sample_hash(const uint8_t* bytes,
                                              size_t length) {
  uint64_t h = 14695981039346656037ull ^ length, w = 0;
  if (length <= 4096) {
    size_t i = 0;
    for (; i + 8 <= length; i += 8) {
      memcpy(&w, bytes + i, 8);
      h = (h ^ w) * 1099511628211ull;
    }
    for (; i < length; ++i) h = (h ^ bytes[i]) * 1099511628211ull;
    return h;
  }
  for (size_t k = 0; k < 256; ++k) {
    memcpy(&w, bytes + (length - 8) * k / 255, 8);
    h = (h ^ w) * 1099511628211ull;
  }
  return h;
}

// Annotates |status| with core execution and trap CSRs from |sim| when status
// annotations are enabled and the backend supports ReadCoreState.
static iree_status_t iree_hal_coreintnpu_annotate_core_state(
    coreintnpu_simulator_t* sim, iree_status_t status) {
#if (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) != 0
  coreintnpu_core_state_t state = {0};
  if (!coreintnpu_simulator_read_core_state(sim, &state)) {
    return status;
  }
  return iree_status_annotate_f(
      status,
      "core state: halted=%u fault=%u pc=0x%08" PRIx32 " mepc=0x%08" PRIx32
      " mcause=0x%08" PRIx32 " mtval=0x%08" PRIx32 " minstret=%" PRIu64,
      (unsigned)state.halted, (unsigned)state.fault, state.pc, state.mepc,
      state.mcause, state.mtval, state.minstret);
#else
  (void)sim;
  return status;
#endif  // IREE_STATUS_FEATURE_ANNOTATIONS
}

// Packs push constants, binding pointers, and binding lengths into one stack
// buffer and writes them to |metadata_addr| in a single call. When
// |metadata_addr| is 16-byte aligned and the rounded length fits below
// |heap_end_addr|, zero-pads the wire transfer to a 16-byte beat so
// SpiMaster::v2_write_data avoids RMW SPI reads without advancing heap_cursor.
// Because workgroup local memory is 64-byte aligned (a multiple of the 16-byte
// beat), any 16-byte-padded write stays strictly below local_memory_addr too.
static void iree_hal_coreintnpu_write_heap_metadata(
    coreintnpu_simulator_t* sim, uint32_t metadata_addr, uint32_t heap_end_addr,
    const iree_hal_executable_dispatch_state_v0_t* dispatch_state,
    const uint32_t* binding_addresses, const uint32_t* binding_sizes) {
  const size_t constants_size =
      (size_t)dispatch_state->constant_count * sizeof(uint32_t);
  const size_t binding_table_size =
      (size_t)dispatch_state->binding_count * sizeof(uint32_t);
  const size_t metadata_size = constants_size + 2 * binding_table_size;
  if (metadata_size == 0) return;

  _Static_assert(
      (IREE_HAL_COREINTNPU_BUS_BEAT_BYTES % sizeof(uint32_t)) == 0 &&
          (IREE_HAL_COREINTNPU_BUS_BEAT_BYTES &
           (IREE_HAL_COREINTNPU_BUS_BEAT_BYTES - 1u)) == 0,
      "bus beat size must be a power-of-two multiple of 32-bit words");
  enum {
    kBeatWords = IREE_HAL_COREINTNPU_BUS_BEAT_BYTES / sizeof(uint32_t),
    kMaxMetadataWords = IREE_HAL_EXECUTABLE_MAX_CONSTANT_COUNT +
                        2 * IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT,
    kPaddedMetadataWords =
        ((kMaxMetadataWords + kBeatWords - 1u) / kBeatWords) * kBeatWords,
  };
  uint32_t metadata[kPaddedMetadataWords] = {0};
  size_t words = 0;
  if (constants_size != 0) {
    memcpy(&metadata[words], dispatch_state->constants, constants_size);
    words += dispatch_state->constant_count;
  }
  if (binding_table_size != 0) {
    memcpy(&metadata[words], binding_addresses, binding_table_size);
    words += dispatch_state->binding_count;
    memcpy(&metadata[words], binding_sizes, binding_table_size);
  }

  size_t write_size = metadata_size;
  const size_t aligned_size =
      iree_host_align(metadata_size, IREE_HAL_COREINTNPU_BUS_BEAT_BYTES);
  if ((metadata_addr & (IREE_HAL_COREINTNPU_BUS_BEAT_BYTES - 1u)) == 0 &&
      (uint64_t)metadata_addr + aligned_size <= heap_end_addr) {
    write_size = aligned_size;
  }
  coreintnpu_simulator_write_mem(sim, metadata_addr, metadata, write_size);
}

// Returns the address of an earlier binding that shares |binding_ptr| and
// covers |binding_length|, or 0 if no earlier slot covers it.
static uint32_t iree_hal_coreintnpu_find_covering_binding(
    const iree_hal_executable_dispatch_state_v0_t* dispatch_state,
    const uint32_t* binding_addresses, uint32_t index, const void* binding_ptr,
    size_t binding_length) {
  for (uint32_t j = 0; j < index; ++j) {
    if (dispatch_state->binding_ptrs[j] == binding_ptr &&
        dispatch_state->binding_lengths[j] >= binding_length) {
      return binding_addresses[j];
    }
  }
  return 0;
}

// Plans stateless 64-byte-aligned addresses for all dispatch bindings inside
// the 4 MiB on-chip System SRAM window before touching device memory.
static iree_status_t iree_hal_coreintnpu_plan_sram_bindings(
    const iree_hal_executable_dispatch_state_v0_t* dispatch_state,
    uint32_t* binding_addresses, uint32_t* binding_sizes, bool* needs_write) {
  uint32_t sram_cursor = IREE_HAL_COREINTNPU_SRAM_START;
  for (uint32_t i = 0; i < dispatch_state->binding_count; ++i) {
    void* binding_ptr = dispatch_state->binding_ptrs[i];
    const size_t binding_length = dispatch_state->binding_lengths[i];

    uint32_t binding_address = iree_hal_coreintnpu_find_covering_binding(
        dispatch_state, binding_addresses, i, binding_ptr, binding_length);

    if (binding_address == 0) {
      IREE_RETURN_IF_ERROR(iree_hal_coreintnpu_allocate(
          &sram_cursor, IREE_HAL_COREINTNPU_SRAM_END,
          IREE_HAL_COREINTNPU_BINDING_ALIGN_BYTES, binding_length, "SRAM region",
          IREE_HAL_COREINTNPU_SRAM_EXHAUSTED_HINT, &binding_address));
      needs_write[i] = (binding_length != 0);
    }

    binding_addresses[i] = binding_address;
    binding_sizes[i] = (uint32_t)binding_length;
  }
  return iree_ok_status();
}

// Stages dispatch bindings into the 1 GiB DDR window, reusing the process-wide
// read-only binding cache across dispatches on |sim|.
static iree_status_t iree_hal_coreintnpu_stage_ddr_bindings(
    coreintnpu_simulator_t* sim,
    const iree_hal_executable_dispatch_state_v0_t* dispatch_state,
    const bool* binding_writeable, uint32_t* binding_addresses,
    uint32_t* binding_sizes) {
  // Guarded by |iree_hal_coreintnpu_simulator_mutex| in simulator_backend.c.
  enum { kRoCacheCapacity = 2048 };
  static struct {
    const void* ptr;
    size_t length;
    uint32_t addr;
    uint64_t hash;
  } ro_cache[kRoCacheCapacity];
  static uint32_t ro_count = 0;
  // Lowest address held by the cache.
  static uint32_t ro_floor = IREE_HAL_COREINTNPU_DDR_END;
  if (sim != iree_hal_coreintnpu_ro_cache_sim) {
    iree_hal_coreintnpu_ro_cache_sim = sim;
    ro_count = 0;
    ro_floor = IREE_HAL_COREINTNPU_DDR_END;
  }

  uint32_t ddr_cursor = IREE_HAL_COREINTNPU_DDR_START;
  bool use_ro_cache = true;

  for (uint32_t i = 0; i < dispatch_state->binding_count; ++i) {
    void* binding_ptr = dispatch_state->binding_ptrs[i];
    size_t binding_length = dispatch_state->binding_lengths[i];

    uint32_t binding_address = iree_hal_coreintnpu_find_covering_binding(
        dispatch_state, binding_addresses, i, binding_ptr, binding_length);

    if (binding_address == 0 && use_ro_cache && !binding_writeable[i] &&
        binding_length > 0) {
      uint64_t h = iree_hal_coreintnpu_sample_hash(binding_ptr, binding_length);
      for (uint32_t c = 0; c < ro_count; ++c) {
        if (ro_cache[c].ptr == binding_ptr &&
            ro_cache[c].length == binding_length) {
          if (ro_cache[c].hash != h) {
            coreintnpu_simulator_write_mem(sim, ro_cache[c].addr, binding_ptr,
                                         binding_length);
            ro_cache[c].hash = h;
          }
          binding_address = ro_cache[c].addr;
          break;
        }
      }
      // Guard binding_length <= ro_floor before subtracting to avoid unsigned
      // wraparound on oversized bindings.
      if (binding_address == 0 && ro_count < kRoCacheCapacity &&
          binding_length <= ro_floor) {
        uint64_t floor = ((uint64_t)ro_floor - binding_length) &
                         ~((uint64_t)IREE_HAL_COREINTNPU_BINDING_ALIGN_BYTES - 1);
        uint64_t staging_end = (uint64_t)IREE_HAL_COREINTNPU_DDR_START +
                               IREE_HAL_COREINTNPU_STAGING_RESERVE;
        if (ddr_cursor > staging_end) staging_end = ddr_cursor;
        if (floor >= staging_end) {
          ro_floor = binding_address = (uint32_t)floor;
          coreintnpu_simulator_write_mem(sim, binding_address, binding_ptr,
                                       binding_length);
          ro_cache[ro_count].ptr = binding_ptr;
          ro_cache[ro_count].length = binding_length;
          ro_cache[ro_count].addr = binding_address;
          ro_cache[ro_count].hash = h;
          ++ro_count;
        }
      }
    }

    if (binding_address == 0) {
      iree_status_t status = iree_hal_coreintnpu_allocate(
          &ddr_cursor, ro_floor, IREE_HAL_COREINTNPU_BINDING_ALIGN_BYTES,
          binding_length, "DDR region", /*hint=*/NULL, &binding_address);
      if (!iree_status_is_ok(status) && ro_count != 0) {
        // Cached bindings leave too little room for this dispatch: empty the
        // cache and restage the dispatch in the whole window without it.
        iree_status_ignore(status);
        ro_count = 0;
        ro_floor = IREE_HAL_COREINTNPU_DDR_END;
        use_ro_cache = false;
        ddr_cursor = IREE_HAL_COREINTNPU_DDR_START;
        i = UINT32_MAX;  // Restart from binding 0.
        continue;
      }
      IREE_RETURN_IF_ERROR(status);
      if (binding_length != 0) {
        coreintnpu_simulator_write_mem(sim, binding_address, binding_ptr,
                                     binding_length);
      }
    }

    binding_addresses[i] = binding_address;
    binding_sizes[i] = (uint32_t)binding_length;
  }
  return iree_ok_status();
}

iree_status_t iree_hal_simulator_issue_dispatch_inline_in_region(
    coreintnpu_simulator_t* sim, iree_const_byte_span_t dispatch_image,
    const iree_hal_executable_dispatch_state_v0_t* dispatch_state,
    const bool* binding_writeable, iree_host_size_t ordinal,
    iree_host_size_t local_memory_size,
    iree_hal_coreintnpu_staging_region_t staging_region,
    const iree_hal_coreintnpu_run_hooks_t* hooks) {
  IREE_ASSERT_ARGUMENT(dispatch_state);
  if (staging_region != IREE_HAL_COREINTNPU_STAGING_REGION_DDR &&
      staging_region != IREE_HAL_COREINTNPU_STAGING_REGION_SRAM) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unknown CoreIntNPU staging region %d",
                            (int)staging_region);
  }
  if (dispatch_state->constant_count > IREE_HAL_EXECUTABLE_MAX_CONSTANT_COUNT) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "dispatch uses %" PRIu16 " constants but only %d are supported",
        dispatch_state->constant_count, IREE_HAL_EXECUTABLE_MAX_CONSTANT_COUNT);
  }
  if (dispatch_state->binding_count > IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "dispatch uses %" PRIu8 " bindings but only %d are supported",
        dispatch_state->binding_count, IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT);
  }

  const bool use_sram =
      (staging_region == IREE_HAL_COREINTNPU_STAGING_REGION_SRAM);
  uint32_t binding_addresses[IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT] = {0};
  uint32_t binding_sizes[IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT] = {0};
  bool sram_needs_write[IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT] = {false};
  if (use_sram) {
    // Plan SRAM layout before loading the ELF so > 4 MiB dispatches fail closed
    // with zero device writes.
    IREE_RETURN_IF_ERROR(iree_hal_coreintnpu_plan_sram_bindings(
        dispatch_state, binding_addresses, binding_sizes, sram_needs_write));
  }

  iree_hal_coreintnpu_simulator_elf_layout_t elf_layout;

  IREE_RETURN_IF_ERROR(iree_hal_coreintnpu_simulator_load_elf_with_layout(
      sim, dispatch_image, &elf_layout));

  coreintnpu_dispatch_request_t request = {0};

  if (elf_layout.dispatch_request_size != sizeof(request)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "CoreIntNPU dispatch ABI size mismatch: ELF=%" PRIu32
                            " runtime=%zu",
                            elf_layout.dispatch_request_size, sizeof(request));
  }

  request.magic = COREINTNPU_DISPATCH_MAGIC;
  request.version = COREINTNPU_DISPATCH_VERSION;
  request.status = COREINTNPU_DISPATCH_STATUS_READY;

  request.workgroup_size_x = dispatch_state->workgroup_size_x;
  request.workgroup_size_y = dispatch_state->workgroup_size_y;
  request.workgroup_size_z = dispatch_state->workgroup_size_z;

  request.workgroup_count_x = dispatch_state->workgroup_count_x;
  request.workgroup_count_y = dispatch_state->workgroup_count_y;
  request.workgroup_count_z = dispatch_state->workgroup_count_z;

  request.max_concurrency = dispatch_state->max_concurrency;
  request.push_constant_count = (uint8_t)dispatch_state->constant_count;
  request.binding_count = dispatch_state->binding_count;
  request.ordinal = (uint32_t)ordinal;

  uint32_t heap_cursor = elf_layout.heap_start_addr;

  const size_t constants_size =
      (size_t)dispatch_state->constant_count * sizeof(uint32_t);
  const size_t binding_table_size =
      (size_t)dispatch_state->binding_count * sizeof(uint32_t);
  const size_t metadata_size = constants_size + 2 * binding_table_size;
  uint32_t metadata_addr = 0;
  if (metadata_size != 0) {
    IREE_RETURN_IF_ERROR(iree_hal_coreintnpu_allocate(
        &heap_cursor, elf_layout.heap_end_addr, /*alignment=*/4, metadata_size,
        "firmware heap", /*hint=*/NULL, &metadata_addr));
    uint32_t offset = 0;
    if (constants_size != 0) {
      request.push_constants_addr = metadata_addr + offset;
      offset += (uint32_t)constants_size;
    }
    if (binding_table_size != 0) {
      request.binding_ptrs_addr = metadata_addr + offset;
      offset += (uint32_t)binding_table_size;
      request.binding_lengths_addr = metadata_addr + offset;
    }
  }

  // Without local memory, the address and the size in the request stay 0.
  if (local_memory_size != 0) {
    IREE_RETURN_IF_ERROR(iree_hal_coreintnpu_allocate(
        &heap_cursor, elf_layout.heap_end_addr,
        IREE_HAL_COREINTNPU_BINDING_ALIGN_BYTES, local_memory_size,
        "firmware heap", /*hint=*/NULL, &request.local_memory_addr));
    // The local memory fits in the firmware heap, so its size fits in 32 bits.
    request.local_memory_size = (uint32_t)local_memory_size;

    iree_hal_coreintnpu_simulator_zero_mem(sim, request.local_memory_addr,
                                         local_memory_size);
  }

#if COREINTNPU_DMA_TRACE_CAPACITY > 0
  if (!use_sram) {
    // DDR outlives the dispatch, so reset the trace count (zeroing one full
    // 16-byte beat avoids an RMW SPI read on FPGA); SRAM staging skips this
    // write so SRAM runs never touch DDR4.
    iree_hal_coreintnpu_simulator_zero_mem(sim, COREINTNPU_DMA_TRACE_ADDR,
                                         IREE_HAL_COREINTNPU_BUS_BEAT_BYTES);
  }
#endif  // COREINTNPU_DMA_TRACE_CAPACITY > 0

  if (use_sram) {
    for (uint32_t i = 0; i < dispatch_state->binding_count; ++i) {
      if (sram_needs_write[i]) {
        coreintnpu_simulator_write_mem(sim, binding_addresses[i],
                                     dispatch_state->binding_ptrs[i],
                                     binding_sizes[i]);
      }
    }
  } else {
    IREE_RETURN_IF_ERROR(iree_hal_coreintnpu_stage_ddr_bindings(
        sim, dispatch_state, binding_writeable, binding_addresses,
        binding_sizes));
  }

  iree_hal_coreintnpu_write_heap_metadata(
      sim, metadata_addr, elf_layout.heap_end_addr, dispatch_state,
      binding_addresses, binding_sizes);

  coreintnpu_simulator_write_mem(sim, elf_layout.dispatch_request_addr, &request,
                               sizeof(request));

  const uint32_t window_start =
      use_sram ? IREE_HAL_COREINTNPU_SRAM_START : IREE_HAL_COREINTNPU_DDR_START;
  const uint32_t window_end =
      use_sram ? IREE_HAL_COREINTNPU_SRAM_END : IREE_HAL_COREINTNPU_DDR_END;
  iree_hal_coreintnpu_run_t run = {
      .core = iree_hal_coreintnpu_simulator_core_access(sim),
      .heap_cursor = heap_cursor,
      .ddr_start = window_start,
      .ddr_size = window_end - window_start,
  };
  if (hooks && hooks->before_run) hooks->before_run(hooks->self, &run);
  // Sample host cycles strictly around coreintnpu_simulator_run (after before_run
  // and before any post-run read_mem) because Verilator advances cycles on
  // memory reads and writes.
  const uint64_t cycle_start = coreintnpu_simulator_get_cycle_count(sim);
  const bool halted = coreintnpu_simulator_run(sim, elf_layout.start_pc);
  const uint64_t cycle_end = coreintnpu_simulator_get_cycle_count(sim);
  // Clear callbacks registered by before_run immediately after the core stops
  // so collector pointers never dangle across reused simulator instances.
  coreintnpu_simulator_set_trace_callback(sim, /*callback=*/NULL,
                                        /*user_data=*/NULL);
  coreintnpu_simulator_set_memory_access_callback(sim, /*callback=*/NULL,
                                                /*user_data=*/NULL);
  run.halted = halted;
  if (cycle_end > cycle_start) {
    run.cycles = cycle_end - cycle_start;
  }
  if (halted) {
    coreintnpu_simulator_read_mem(sim, elf_layout.dispatch_request_addr, &request,
                                sizeof(request));
    run.dispatch_request = &request;
  }
  if (hooks && hooks->after_run) hooks->after_run(hooks->self, &run);
  if (!halted) {
    return iree_hal_coreintnpu_annotate_core_state(
        sim,
        iree_make_status(IREE_STATUS_INTERNAL, "CoreIntNPU core did not halt"));
  }

  if (request.magic != COREINTNPU_DISPATCH_MAGIC ||
      request.version != COREINTNPU_DISPATCH_VERSION) {
    return iree_hal_coreintnpu_annotate_core_state(
        sim,
        iree_make_status(IREE_STATUS_DATA_LOSS,
                         "firmware corrupted the CoreIntNPU dispatch request"));
  }

  if (request.status != COREINTNPU_DISPATCH_STATUS_COMPLETE) {
    iree_status_t status = iree_make_status(
        IREE_STATUS_INTERNAL,
        "firmware dispatch did not complete: status=%u return_code=%" PRId32,
        (unsigned)request.status, request.return_code);
    // Clean software errors via coreintnpu_dispatch_fail do not represent core
    // traps; skip ReadCoreState to avoid cold-path SPI/AXI reads.
    if (request.status != COREINTNPU_DISPATCH_STATUS_ERROR) {
      status = iree_hal_coreintnpu_annotate_core_state(sim, status);
    }
    return status;
  }

  for (uint32_t i = 0; i < dispatch_state->binding_count; ++i) {
    if (!binding_writeable[i] || binding_sizes[i] == 0) {
      continue;
    }
    // Skip if an earlier writeable binding already read back this range.
    bool already_read = false;
    for (uint32_t j = 0; j < i; ++j) {
      if (binding_writeable[j] && binding_sizes[j] >= binding_sizes[i] &&
          binding_addresses[j] == binding_addresses[i]) {
        already_read = true;
        break;
      }
    }
    if (!already_read) {
      coreintnpu_simulator_read_mem(sim, binding_addresses[i],
                                  dispatch_state->binding_ptrs[i],
                                  binding_sizes[i]);
    }
  }

  return iree_ok_status();
}

iree_status_t iree_hal_simulator_issue_dispatch_inline(
    coreintnpu_simulator_t* sim, iree_const_byte_span_t dispatch_image,
    const iree_hal_executable_dispatch_state_v0_t* dispatch_state,
    const bool* binding_writeable, iree_host_size_t ordinal,
    iree_host_size_t local_memory_size,
    const iree_hal_coreintnpu_run_hooks_t* hooks) {
  return iree_hal_simulator_issue_dispatch_inline_in_region(
      sim, dispatch_image, dispatch_state, binding_writeable, ordinal,
      local_memory_size, IREE_HAL_COREINTNPU_STAGING_REGION_DDR, hooks);
}
