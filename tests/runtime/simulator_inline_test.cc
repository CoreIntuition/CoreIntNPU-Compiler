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

// Unit tests for runtime/sim/simulator_inline.c staging, cycle/mailbox hook
// contracts, and core-state failure annotations, plus runtime/sim/simulator.cpp
// null guards using an in-process FakeSimulator.
//
// Usage:
//   simulator_inline_test <default_elf> <highmem_8k_32k_elf>

#include "runtime/sim/simulator_inline.h"

#include "crt/coreintnpu_dispatch.h"
#include "crt/coreintnpu_dma.h"
#include "hw_sim/coreintnpu_simulator.h"
#include "runtime/driver/coreintnpu_executable.h"
#include "runtime/driver/coreintnpu_run_hooks.h"
#include "runtime/sim/simulator_api.h"
#include "tests/runtime/test_utils.h"

// IREE:
#include "iree/base/api.h"
#include "iree/hal/local/elf/elf_types.h"
#include "iree/hal/local/executable_library.h"

// Standard library:
#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kSramStart = 0x20000000u;
constexpr uint32_t kSramEnd = 0x20400000u;
constexpr uint32_t kSramSize = kSramEnd - kSramStart;
constexpr uint32_t kDdrBase = 0x80000000u;
constexpr uint32_t kDdrEnd = 0xC0000000u;
constexpr size_t kMiB = 1024u * 1024u;

struct MemTransfer {
  uint32_t addr = 0;
  std::vector<uint8_t> bytes;
};

// Resolves |symbol_name| in |image|; returns 0 on lookup failure.
uint32_t FindElfSymbol(const std::vector<uint8_t>& image,
                       const char* symbol_name) {
  uint32_t addr = 0;
  iree_status_t status = iree_hal_coreintnpu_executable_find_symbol(
      iree_make_const_byte_span(image.data(), image.size()), symbol_name, &addr,
      /*out_size=*/nullptr);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return 0;
  }
  return addr;
}

// Rewrites st_value of |symbol_name| in a copy of |image| to |new_value|.
bool PatchElfSymbol(std::vector<uint8_t>* image, const char* symbol_name,
                    uint32_t new_value) {
  auto* data = image->data();
  const auto* ehdr = reinterpret_cast<const iree_elf32_ehdr_t*>(data);
  const auto* shdrs =
      reinterpret_cast<const iree_elf32_shdr_t*>(data + ehdr->e_shoff);
  for (uint16_t i = 0; i < ehdr->e_shnum; ++i) {
    if (shdrs[i].sh_type != IREE_ELF_SHT_SYMTAB) continue;
    const auto* strtab =
        reinterpret_cast<const char*>(data + shdrs[shdrs[i].sh_link].sh_offset);
    auto* syms = reinterpret_cast<iree_elf32_sym_t*>(data + shdrs[i].sh_offset);
    const size_t count = shdrs[i].sh_size / sizeof(iree_elf32_sym_t);
    for (size_t j = 0; j < count; ++j) {
      if (syms[j].st_shndx == IREE_ELF_SHN_UNDEF) continue;
      if (std::strcmp(strtab + syms[j].st_name, symbol_name) == 0) {
        syms[j].st_value = new_value;
        return true;
      }
    }
  }
  return false;
}

// Rewrites p_memsz of the first PT_LOAD segment at |segment_paddr| in |image|.
bool PatchPtLoadMemsz(std::vector<uint8_t>* image, uint32_t segment_paddr,
                      uint32_t new_memsz) {
  auto* data = image->data();
  const auto* ehdr = reinterpret_cast<const iree_elf32_ehdr_t*>(data);
  auto* phdrs = reinterpret_cast<iree_elf32_phdr_t*>(data + ehdr->e_phoff);
  for (uint16_t i = 0; i < ehdr->e_phnum; ++i) {
    if (phdrs[i].p_type == IREE_ELF_PT_LOAD && phdrs[i].p_memsz != 0 &&
        phdrs[i].p_paddr == segment_paddr) {
      phdrs[i].p_memsz = new_memsz;
      return true;
    }
  }
  return false;
}

// In-process fake simulator backed by 4 KiB pages (fast for 4 MiB SRAM tests),
// modeling Verilator-like cycle advancement on memory accesses, recording
// writes, scripting WaitForTermination/mailbox mutations, and logging event
// ordering.
class FakeSimulator final : public CoreIntNPUSimulator {
 public:
  static constexpr uint32_t kPageSize = 4096u;
  static constexpr uint32_t kPageMask = kPageSize - 1u;

  bool wait_result = true;
  bool supports_read_core_state = true;
  bool dirty_state_on_failure = false;
  bool log_detail_events = false;
  uint64_t cycles = 0;
  uint64_t cycles_per_mem = 0;
  uint64_t cycles_per_run = 0;
  CoreIntNPUCoreState core_state{};
  int read_core_state_calls = 0;
  int mailbox_read_calls = 0;
  uint32_t dispatch_request_addr = 0;
  std::vector<MemTransfer> writes;
  std::vector<std::string>* events = nullptr;
  std::function<void(FakeSimulator&)> on_run;

  void ReadMem(uint32_t addr, size_t size, char* data) override {
    cycles += cycles_per_mem;
    if (dispatch_request_addr != 0 && addr == dispatch_request_addr &&
        size == sizeof(coreintnpu_dispatch_request_t)) {
      ++mailbox_read_calls;
      if (log_detail_events && events) {
        events->push_back("read_mailbox");
      }
    }
    ReadBacking(addr, size, reinterpret_cast<uint8_t*>(data));
  }

  const CoreIntNPUMailbox& ReadMailbox(void) override {
    static const CoreIntNPUMailbox dummy{};
    return dummy;
  }

  void WriteMem(uint32_t addr, size_t size, const char* data) override {
    cycles += cycles_per_mem;
    const auto* bytes = reinterpret_cast<const uint8_t*>(data);
    WriteBacking(addr, size, bytes);
    writes.push_back({addr, std::vector<uint8_t>(bytes, bytes + size)});
  }

  void WriteMailbox(const CoreIntNPUMailbox& /*mailbox*/) override {}

  void Run(uint32_t /*start_addr*/) override {
    if (log_detail_events && events) {
      events->push_back("run");
    }
    cycles += cycles_per_run;
    if (on_run) {
      on_run(*this);
    }
  }

  bool WaitForTermination(int /*timeout*/) override { return wait_result; }

  uint64_t GetCycleCount() const override {
    if (log_detail_events && events) {
      events->push_back("get_cycle_count");
    }
    return cycles;
  }

  bool ReadCoreState(CoreIntNPUCoreState* state) override {
    ++read_core_state_calls;
    if (events) {
      events->push_back("read_core_state");
    }
    if (!supports_read_core_state || !state) {
      if (dirty_state_on_failure && state) {
        state->pc = 0xFFFFFFFFu;
      }
      return false;
    }
    *state = core_state;
    return true;
  }

  // Reads |size| bytes directly from backing storage without accounting.
  void ReadBacking(uint32_t addr, size_t size, uint8_t* out) const {
    size_t offset = 0;
    while (offset < size) {
      const uint32_t cur = addr + static_cast<uint32_t>(offset);
      const uint32_t page = cur & ~kPageMask;
      const uint32_t page_off = cur & kPageMask;
      const size_t chunk =
          std::min(size - offset, static_cast<size_t>(kPageSize - page_off));
      auto it = pages_.find(page);
      if (it != pages_.end()) {
        std::memcpy(out + offset, it->second.data() + page_off, chunk);
      } else {
        std::memset(out + offset, 0, chunk);
      }
      offset += chunk;
    }
  }

  // Writes |size| bytes directly to backing storage without accounting.
  void WriteBacking(uint32_t addr, size_t size, const uint8_t* in) {
    size_t offset = 0;
    while (offset < size) {
      const uint32_t cur = addr + static_cast<uint32_t>(offset);
      const uint32_t page = cur & ~kPageMask;
      const uint32_t page_off = cur & kPageMask;
      const size_t chunk =
          std::min(size - offset, static_cast<size_t>(kPageSize - page_off));
      auto& page_bytes = pages_[page];
      std::memcpy(page_bytes.data() + page_off, in + offset, chunk);
      offset += chunk;
    }
  }

  // Reads the guest coreintnpu_dispatch_request_t from |dispatch_request_addr|
  // directly from backing storage without triggering ReadMem accounting.
  coreintnpu_dispatch_request_t ReadRequest() const {
    coreintnpu_dispatch_request_t request{};
    ReadBacking(dispatch_request_addr, sizeof(request),
                reinterpret_cast<uint8_t*>(&request));
    return request;
  }

  // Writes |request| directly to backing storage without triggering WriteMem
  // accounting.
  void WriteRequest(const coreintnpu_dispatch_request_t& request) {
    WriteBacking(dispatch_request_addr, sizeof(request),
                 reinterpret_cast<const uint8_t*>(&request));
  }

 private:
  std::unordered_map<uint32_t, std::array<uint8_t, kPageSize>> pages_;
};

struct HookState {
  std::vector<std::string>* events = nullptr;
  bool log_before_run = false;
  uint32_t captured_heap_cursor = 0;
  uint32_t captured_ddr_start = 0;
  uint32_t captured_ddr_size = 0;
  bool captured_halted = false;
  uint64_t captured_cycles = 0;
  bool captured_has_request = false;
  coreintnpu_dispatch_request_t captured_request{};
  std::function<void(const iree_hal_coreintnpu_run_t*)> extra_before_run;
  std::function<void(const iree_hal_coreintnpu_run_t*)> extra_after_run;
};

// Captures window/heap metadata and runs optional test-specific actions.
void OnBeforeRun(void* self, const iree_hal_coreintnpu_run_t* run) {
  auto* state = static_cast<HookState*>(self);
  state->captured_heap_cursor = run->heap_cursor;
  state->captured_ddr_start = run->ddr_start;
  state->captured_ddr_size = run->ddr_size;
  if (state->log_before_run && state->events) {
    state->events->push_back("before_run");
  }
  if (state->extra_before_run) {
    state->extra_before_run(run);
  }
}

// Records hook ordering and post-run snapshot fields immediately after run.
void OnAfterRun(void* self, const iree_hal_coreintnpu_run_t* run) {
  auto* state = static_cast<HookState*>(self);
  state->captured_halted = run->halted;
  state->captured_cycles = run->cycles;
  state->captured_has_request = (run->dispatch_request != nullptr);
  if (run->dispatch_request != nullptr) {
    state->captured_request = *run->dispatch_request;
  }
  if (state->events) {
    state->events->push_back("after_run");
  }
  if (state->extra_after_run) {
    state->extra_after_run(run);
  }
}

// Formats |status| via iree_status_format into a std::string.
std::string FormatStatus(iree_status_t status) {
  iree_host_size_t length = 0;
  iree_status_format(status, /*buffer_capacity=*/0, /*buffer=*/nullptr,
                     &length);
  std::vector<char> buffer(length + 1, '\0');
  iree_host_size_t written = 0;
  iree_status_format(status, buffer.size(), buffer.data(), &written);
  return std::string(buffer.data(), written);
}

// Issues a 1-workgroup dispatch of |image| on |sim|, logs before/after hook
// events, and forgets cached state for |sim|.
iree_status_t IssueDispatch(
    FakeSimulator* sim, const std::vector<uint8_t>& image,
    std::vector<std::string>* events,
    const iree_hal_executable_dispatch_state_v0_t* custom_state = nullptr,
    const bool* binding_writeable = nullptr,
    HookState* out_hook_state = nullptr) {
  if (sim->dispatch_request_addr == 0) {
    sim->dispatch_request_addr =
        FindElfSymbol(image, "coreintnpu_dispatch_request");
  }
  HookState local_hook_state;
  HookState* hook_state = out_hook_state ? out_hook_state : &local_hook_state;
  hook_state->events = events;
  const iree_hal_coreintnpu_run_hooks_t hooks = {
      /*self=*/hook_state,
      /*before_run=*/OnBeforeRun,
      /*after_run=*/OnAfterRun,
  };

  const iree_hal_executable_dispatch_state_v0_t default_state =
      coreintnpu::runtime_test::MakeSingleWorkgroupDispatchState();
  const iree_hal_executable_dispatch_state_v0_t* state =
      custom_state ? custom_state : &default_state;

  iree_status_t status = iree_hal_simulator_issue_dispatch_inline(
      sim, iree_make_const_byte_span(image.data(), image.size()), state,
      binding_writeable, /*ordinal=*/0, /*local_memory_size=*/0, &hooks);
  iree_hal_simulator_inline_forget(sim);
  return status;
}

// Verifies post-run hook ordering and core-state status annotations according
// to IREE_STATUS_FEATURE_ANNOTATIONS.
bool ExpectCoreStateAnnotated(const char* test_name,
                              const std::vector<std::string>& events,
                              const std::string& text,
                              const CoreIntNPUCoreState& expected) {
#if (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) != 0
  if (events.size() != 2 || events[0] != "after_run" ||
      events[1] != "read_core_state") {
    std::fprintf(stderr,
                 "FAIL %s: expected [after_run, read_core_state], got %zu "
                 "events\n",
                 test_name, events.size());
    return false;
  }
  char buf[256];
  std::snprintf(
      buf, sizeof(buf),
      "core state: halted=%u fault=%u pc=0x%08" PRIx32 " mepc=0x%08" PRIx32
      " mcause=0x%08" PRIx32 " mtval=0x%08" PRIx32 " minstret=%" PRIu64,
      static_cast<unsigned>(expected.halted),
      static_cast<unsigned>(expected.fault), expected.pc, expected.mepc,
      expected.mcause, expected.mtval, expected.minstret);
  if (text.find(buf) == std::string::npos) {
    std::fprintf(stderr, "FAIL %s: expected \"%s\" in status:\n%s\n", test_name,
                 buf, text.c_str());
    return false;
  }
  return true;
#else
  (void)text;
  (void)expected;
  if (events.size() != 1 || events[0] != "after_run") {
    std::fprintf(stderr,
                 "FAIL %s: expected [after_run] without annotations, got %zu "
                 "events\n",
                 test_name, events.size());
    return false;
  }
  return true;
#endif  // IREE_STATUS_FEATURE_ANNOTATIONS
}

// Returns a distinct 7-field core state snapshot for annotation checks.
CoreIntNPUCoreState SampleCoreState(bool halted, bool fault) {
  CoreIntNPUCoreState state{};
  state.halted = halted;
  state.fault = fault;
  state.pc = 0x00001040u;
  state.mepc = 0x0000103Cu;
  state.mcause = 0x00000019u;
  state.mtval = 0xDEADBEEFu;
  state.minstret = 0x000000010000000DULL;
  return state;
}

// Compares two coreintnpu_core_state_t values field-by-field (avoiding memcmp on
// struct padding bytes).
bool CoreStatesEqual(const coreintnpu_core_state_t& a,
                     const coreintnpu_core_state_t& b) {
  return a.halted == b.halted && a.fault == b.fault && a.pc == b.pc &&
         a.mepc == b.mepc && a.mtval == b.mtval && a.mcause == b.mcause &&
         a.minstret == b.minstret;
}

// Checks coreintnpu_simulator_read_core_state null guards and unchanged out_state
// on backend failure.
bool TestNullCoreStateBridge() {
  coreintnpu_core_state_t sentinel{};
  sentinel.halted = true;
  sentinel.fault = true;
  sentinel.pc = 0x11223344u;
  sentinel.mepc = 0x55667788u;
  sentinel.mtval = 0x99AABBCCu;
  sentinel.mcause = 0xDDEEFF00u;
  sentinel.minstret = 0x123456789ABCDEF0ULL;

  coreintnpu_core_state_t state = sentinel;
  if (coreintnpu_simulator_read_core_state(/*sim=*/nullptr, &state)) {
    std::fprintf(stderr,
                 "FAIL TestNullCoreStateBridge: null sim returned true\n");
    return false;
  }
  if (!CoreStatesEqual(state, sentinel)) {
    std::fprintf(stderr,
                 "FAIL TestNullCoreStateBridge: null sim modified out_state\n");
    return false;
  }

  FakeSimulator sim;
  if (coreintnpu_simulator_read_core_state(&sim, /*out_state=*/nullptr)) {
    std::fprintf(stderr,
                 "FAIL TestNullCoreStateBridge: null out_state returned "
                 "true\n");
    return false;
  }
  if (sim.read_core_state_calls != 0) {
    std::fprintf(stderr,
                 "FAIL TestNullCoreStateBridge: null out_state called "
                 "ReadCoreState\n");
    return false;
  }

  // Even if a failing backend mutates its temporary CoreIntNPUCoreState*, the C
  // bridge must leave *out_state unchanged.
  sim.supports_read_core_state = false;
  sim.dirty_state_on_failure = true;
  state = sentinel;
  if (coreintnpu_simulator_read_core_state(&sim, &state) ||
      !CoreStatesEqual(state, sentinel)) {
    std::fprintf(
        stderr,
        "FAIL TestNullCoreStateBridge: failing backend modified out_state\n");
    return false;
  }
  return true;
}

// Checks that passing COMPLETE dispatches make zero ReadCoreState calls.
bool TestCompleteSkipsReadCoreState(const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.on_run = [](FakeSimulator& s) {
    auto req = s.ReadRequest();
    req.status = COREINTNPU_DISPATCH_STATUS_COMPLETE;
    s.WriteRequest(req);
  };

  iree_status_t status = IssueDispatch(&sim, image, &events);
  const bool is_ok = iree_status_is_ok(status);
  iree_status_ignore(status);

  if (!is_ok || sim.read_core_state_calls != 0) {
    std::fprintf(stderr,
                 "FAIL TestCompleteSkipsReadCoreState: ok=%d calls=%d\n", is_ok,
                 sim.read_core_state_calls);
    return false;
  }
  return true;
}

// Checks that clean software ERROR skips ReadCoreState and keeps return_code.
bool TestCleanErrorSkipsReadCoreState(const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.core_state = SampleCoreState(/*halted=*/true, /*fault=*/false);
  sim.on_run = [](FakeSimulator& s) {
    auto req = s.ReadRequest();
    req.status = COREINTNPU_DISPATCH_STATUS_ERROR;
    req.return_code = -4;
    s.WriteRequest(req);
  };

  iree_status_t status = IssueDispatch(&sim, image, &events);
  const iree_status_code_t code = iree_status_code(status);
  const std::string text = FormatStatus(status);
  iree_status_ignore(status);

  if (code != IREE_STATUS_INTERNAL || sim.read_core_state_calls != 0) {
    std::fprintf(stderr,
                 "FAIL TestCleanErrorSkipsReadCoreState: code=%d calls=%d\n",
                 static_cast<int>(code), sim.read_core_state_calls);
    return false;
  }
#if (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) != 0
  if (text.find("status=4 return_code=-4") == std::string::npos ||
      text.find("core state:") != std::string::npos) {
    std::fprintf(stderr,
                 "FAIL TestCleanErrorSkipsReadCoreState: unexpected text:\n%s"
                 "\n",
                 text.c_str());
    return false;
  }
#else
  (void)text;
#endif  // IREE_STATUS_FEATURE_ANNOTATIONS
  return true;
}

// Checks timeout (!halted) hook ordering, NULL dispatch_request, zero mailbox
// reads, and 7-field status annotation.
bool TestTimeoutAnnotatesCoreStateAfterRunHook(
    const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.wait_result = false;
  sim.core_state = SampleCoreState(/*halted=*/false, /*fault=*/false);
  HookState hook_state;

  iree_status_t status =
      IssueDispatch(&sim, image, &events,
                    /*custom_state=*/nullptr,
                    /*binding_writeable=*/nullptr, &hook_state);
  const iree_status_code_t code = iree_status_code(status);
  const std::string text = FormatStatus(status);
  iree_status_ignore(status);

  if (code != IREE_STATUS_INTERNAL || hook_state.captured_halted ||
      hook_state.captured_has_request || sim.mailbox_read_calls != 0) {
    std::fprintf(stderr,
                 "FAIL TestTimeoutAnnotatesCoreStateAfterRunHook: code=%d "
                 "halted=%d has_request=%d mailbox_reads=%d\n",
                 static_cast<int>(code), hook_state.captured_halted,
                 hook_state.captured_has_request, sim.mailbox_read_calls);
    return false;
  }
  return ExpectCoreStateAnnotated("TestTimeoutAnnotatesCoreStateAfterRunHook",
                                  events, text, sim.core_state);
}

// Checks corrupt request magic and version annotations and hook ordering.
bool TestCorruptRequestAnnotatesCoreState(const std::vector<uint8_t>& image) {
  for (bool corrupt_magic : {true, false}) {
    std::vector<std::string> events;
    FakeSimulator sim;
    sim.events = &events;
    sim.core_state = SampleCoreState(/*halted=*/true, /*fault=*/true);
    sim.on_run = [corrupt_magic](FakeSimulator& s) {
      auto req = s.ReadRequest();
      if (corrupt_magic) {
        req.magic ^= 0xFFu;
      } else {
        req.version += 1u;
      }
      s.WriteRequest(req);
    };

    iree_status_t status = IssueDispatch(&sim, image, &events);
    const iree_status_code_t code = iree_status_code(status);
    const std::string text = FormatStatus(status);
    iree_status_ignore(status);

    const char* name = corrupt_magic ? "TestCorruptRequest[magic]"
                                     : "TestCorruptRequest[version]";
    if (code != IREE_STATUS_DATA_LOSS) {
      std::fprintf(stderr, "FAIL %s: expected DATA_LOSS, got %d\n", name,
                   static_cast<int>(code));
      return false;
    }
    if (!ExpectCoreStateAnnotated(name, events, text, sim.core_state)) {
      return false;
    }
  }
  return true;
}

// Checks unexpected RUNNING status (e.g., hardware fault trap) annotation.
bool TestRunningStatusAnnotatesCoreState(const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.core_state = SampleCoreState(/*halted=*/true, /*fault=*/true);
  sim.on_run = [](FakeSimulator& s) {
    auto req = s.ReadRequest();
    req.status = COREINTNPU_DISPATCH_STATUS_RUNNING;
    s.WriteRequest(req);
  };

  iree_status_t status = IssueDispatch(&sim, image, &events);
  const iree_status_code_t code = iree_status_code(status);
  const std::string text = FormatStatus(status);
  iree_status_ignore(status);

  if (code != IREE_STATUS_INTERNAL) {
    std::fprintf(stderr, "FAIL TestRunningStatusAnnotatesCoreState: code=%d\n",
                 static_cast<int>(code));
    return false;
  }
  return ExpectCoreStateAnnotated("TestRunningStatusAnnotatesCoreState", events,
                                  text, sim.core_state);
}

// Checks that backends without ReadCoreState keep the base error message.
bool TestUnsupportedReadCoreStateKeepsBaseText(
    const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.wait_result = false;
  sim.supports_read_core_state = false;

  iree_status_t status = IssueDispatch(&sim, image, &events);
  const iree_status_code_t code = iree_status_code(status);
  const std::string text = FormatStatus(status);
  iree_status_ignore(status);

#if (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) != 0
  constexpr int kExpectedCalls = 1;
#else
  constexpr int kExpectedCalls = 0;
#endif  // IREE_STATUS_FEATURE_ANNOTATIONS
  if (code != IREE_STATUS_INTERNAL ||
      sim.read_core_state_calls != kExpectedCalls) {
    std::fprintf(stderr,
                 "FAIL TestUnsupportedReadCoreStateKeepsBaseText: code=%d "
                 "calls=%d\n",
                 static_cast<int>(code), sim.read_core_state_calls);
    return false;
  }
#if (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) != 0
  if (text.find("CoreIntNPU core did not halt") == std::string::npos ||
      text.find("core state:") != std::string::npos) {
    std::fprintf(stderr,
                 "FAIL TestUnsupportedReadCoreStateKeepsBaseText: unexpected "
                 "text:\n%s\n",
                 text.c_str());
    return false;
  }
#else
  (void)text;
#endif  // IREE_STATUS_FEATURE_ANNOTATIONS
  return true;
}

// Checks coalesced 16-byte beat-aligned .heap metadata writes, exact
// heap_cursor preservation, unpadded fallbacks when aligned_end > heap_end or
// metadata_addr is unaligned, and 16-byte DMA-trace zeroing.
bool TestCoalescedHeapMetadataAndDmaTraceZero(
    const std::vector<uint8_t>& image) {
  const uint32_t orig_heap_start = FindElfSymbol(image, "__heap_start");
  const uint32_t orig_heap_end = FindElfSymbol(image, "__heap_end");
  if (orig_heap_start == 0 || orig_heap_end <= orig_heap_start ||
      (orig_heap_start & 15u) != 0) {
    std::fprintf(stderr,
                 "FAIL TestCoalescedHeapMetadataAndDmaTraceZero: unexpected "
                 "heap symbols start=0x%" PRIx32 " end=0x%" PRIx32 "\n",
                 orig_heap_start, orig_heap_end);
    return false;
  }

  auto run_case =
      [&](const char* case_name, const std::vector<uint8_t>& elf_image,
          uint32_t expected_start, uint32_t heap_end,
          size_t expected_write_size, bool check_dma_trace) -> bool {
    const uint32_t constants[1] = {0x12345678u};
    uint32_t binding_buf[2] = {0xAABBCCDDu, 0x11223344u};
    void* binding_ptrs[1] = {binding_buf};
    size_t binding_lengths[1] = {sizeof(binding_buf)};
    const bool binding_writeable[1] = {false};

    iree_hal_executable_dispatch_state_v0_t state =
        coreintnpu::runtime_test::MakeSingleWorkgroupDispatchState(
            /*binding_count=*/1, binding_ptrs, binding_lengths);
    state.constant_count = 1;
    state.constants = constants;

    FakeSimulator sim;
    sim.on_run = [](FakeSimulator& s) {
      auto req = s.ReadRequest();
      req.status = COREINTNPU_DISPATCH_STATUS_COMPLETE;
      s.WriteRequest(req);
    };
    HookState hook_state;

    iree_status_t status =
        IssueDispatch(&sim, elf_image, /*events=*/nullptr, &state,
                      binding_writeable, &hook_state);
    const bool is_ok = iree_status_is_ok(status);
    iree_status_ignore(status);
    if (!is_ok) {
      std::fprintf(stderr, "FAIL %s: dispatch failed\n", case_name);
      return false;
    }

    // 1 constant (4 B) + 1 binding ptr (4 B) + 1 binding length (4 B) = 12 B.
    const uint32_t expected_cursor = expected_start + 12u;
    if (hook_state.captured_heap_cursor != expected_cursor) {
      std::fprintf(stderr,
                   "FAIL %s: heap_cursor=0x%" PRIx32 ", expected 0x%" PRIx32
                   "\n",
                   case_name, hook_state.captured_heap_cursor, expected_cursor);
      return false;
    }

    // Collect writes targeting [expected_start, heap_end).
    std::vector<const MemTransfer*> heap_writes;
    for (const auto& w : sim.writes) {
      if (w.addr >= expected_start && w.addr < heap_end) {
        heap_writes.push_back(&w);
      }
    }
    if (heap_writes.size() != 1 || heap_writes[0]->addr != expected_start ||
        heap_writes[0]->bytes.size() != expected_write_size) {
      std::fprintf(stderr,
                   "FAIL %s: heap writes=%zu addr=0x%" PRIx32
                   " size=%zu (expected 1 write at 0x%" PRIx32 " size=%zu)\n",
                   case_name, heap_writes.size(),
                   heap_writes.empty() ? 0u : heap_writes[0]->addr,
                   heap_writes.empty() ? 0u : heap_writes[0]->bytes.size(),
                   expected_start, expected_write_size);
      return false;
    }

    // Verify request metadata addresses and packed words: constant, non-zero
    // DDR binding addr, length, and zero padding bytes when padded.
    if (!hook_state.captured_has_request ||
        hook_state.captured_request.push_constants_addr != expected_start ||
        hook_state.captured_request.binding_ptrs_addr != expected_start + 4u ||
        hook_state.captured_request.binding_lengths_addr !=
            expected_start + 8u) {
      std::fprintf(stderr,
                   "FAIL %s: request metadata addrs=[0x%" PRIx32 ", 0x%" PRIx32
                   ", 0x%" PRIx32 "]\n",
                   case_name, hook_state.captured_request.push_constants_addr,
                   hook_state.captured_request.binding_ptrs_addr,
                   hook_state.captured_request.binding_lengths_addr);
      return false;
    }
    uint32_t packed[4] = {0, 0, 0, 0xFFFFFFFFu};
    std::memcpy(packed, heap_writes[0]->bytes.data(), expected_write_size);
    if (packed[0] != constants[0] || packed[1] == 0 ||
        packed[2] != sizeof(binding_buf)) {
      std::fprintf(stderr,
                   "FAIL %s: packed=[0x%" PRIx32 ", 0x%" PRIx32 ", 0x%" PRIx32
                   "]\n",
                   case_name, packed[0], packed[1], packed[2]);
      return false;
    }
    if (expected_write_size == 16 && packed[3] != 0) {
      std::fprintf(stderr, "FAIL %s: pad word=0x%" PRIx32 ", expected 0\n",
                   case_name, packed[3]);
      return false;
    }

#if COREINTNPU_DMA_TRACE_CAPACITY > 0
    if (check_dma_trace) {
      int dma_writes = 0;
      for (const auto& w : sim.writes) {
        if (w.addr != COREINTNPU_DMA_TRACE_ADDR) continue;
        ++dma_writes;
        if (w.bytes.size() != 16) {
          std::fprintf(stderr,
                       "FAIL %s: DMA trace zero size=%zu, expected 16\n",
                       case_name, w.bytes.size());
          return false;
        }
        for (uint8_t b : w.bytes) {
          if (b != 0) {
            std::fprintf(stderr, "FAIL %s: non-zero byte in DMA trace zero\n",
                         case_name);
            return false;
          }
        }
      }
      if (dma_writes != 1) {
        std::fprintf(stderr, "FAIL %s: DMA trace writes=%d, expected 1\n",
                     case_name, dma_writes);
        return false;
      }
    }
#else
    (void)check_dma_trace;
#endif  // COREINTNPU_DMA_TRACE_CAPACITY > 0
    return true;
  };

  // Positive: aligned heap_start with room pads wire length 12 B -> 16 B while
  // keeping heap_cursor at +12 B, and zeroes 16 B for DMA trace.
  if (!run_case("TestCoalescedHeap[padded]", image, orig_heap_start,
                orig_heap_end, /*expected_write_size=*/16,
                /*check_dma_trace=*/true)) {
    return false;
  }

  // Fallback 1: aligned_end (start + 16) > heap_end (start + 12) writes exact
  // 12 B without overflowing heap_end.
  std::vector<uint8_t> tight_heap = image;
  if (!PatchElfSymbol(&tight_heap, "__heap_end", orig_heap_start + 12u)) {
    std::fprintf(stderr,
                 "FAIL TestCoalescedHeap: failed to patch __heap_end\n");
    return false;
  }
  if (!run_case("TestCoalescedHeap[tight_heap_end]", tight_heap,
                orig_heap_start, orig_heap_start + 12u,
                /*expected_write_size=*/12, /*check_dma_trace=*/false)) {
    return false;
  }

  // Fallback 2: non-16-byte-aligned metadata_addr (start + 4) stays unpadded.
  std::vector<uint8_t> unaligned_heap = image;
  if (!PatchElfSymbol(&unaligned_heap, "__heap_start", orig_heap_start + 4u)) {
    std::fprintf(stderr,
                 "FAIL TestCoalescedHeap: failed to patch __heap_start\n");
    return false;
  }
  if (!run_case("TestCoalescedHeap[unaligned_start]", unaligned_heap,
                orig_heap_start + 4u, orig_heap_end, /*expected_write_size=*/12,
                /*check_dma_trace=*/false)) {
    return false;
  }
  return true;
}

// Checks backend-enforced cycle sampling order (strictly after before_run and
// strictly before any post-run read_mem/after_run) and single mailbox read.
bool TestCycleSamplingOrderAndSingleMailboxRead(
    const std::vector<uint8_t>& image) {
  std::vector<std::string> events;
  FakeSimulator sim;
  sim.events = &events;
  sim.log_detail_events = true;
  sim.cycles = 100;
  // Model Verilator: memory writes/reads advance the core cycle counter.
  sim.cycles_per_mem = 10;
  sim.cycles_per_run = 500;
  sim.on_run = [](FakeSimulator& s) {
    auto req = s.ReadRequest();
    req.status = COREINTNPU_DISPATCH_STATUS_COMPLETE;
    req.valid_mask = COREINTNPU_DISPATCH_VALID_KERNEL_CYCLES;
    req.kernel_cycles_lo = 420;
    s.WriteRequest(req);
  };

  HookState hook_state;
  hook_state.log_before_run = true;
  // Simulate stack paint in before_run and stack scan in after_run.
  hook_state.extra_before_run = [](const iree_hal_coreintnpu_run_t* run) {
    const uint32_t paint = 0xDEADBEEFu;
    run->core.write_mem(run->core.self, 0x00017FFCu, &paint, sizeof(paint));
  };
  hook_state.extra_after_run = [](const iree_hal_coreintnpu_run_t* run) {
    uint32_t word = 0;
    run->core.read_mem(run->core.self, 0x00017FFCu, &word, sizeof(word));
  };

  iree_status_t status =
      IssueDispatch(&sim, image, &events,
                    /*custom_state=*/nullptr,
                    /*binding_writeable=*/nullptr, &hook_state);
  const bool is_ok = iree_status_is_ok(status);
  iree_status_ignore(status);

  const std::vector<std::string> expected_events = {
      "before_run",      "get_cycle_count", "run",
      "get_cycle_count", "read_mailbox",    "after_run",
  };
  if (!is_ok || sim.mailbox_read_calls != 1 || events != expected_events ||
      hook_state.captured_cycles != 500 || !hook_state.captured_has_request ||
      hook_state.captured_request.kernel_cycles_lo != 420) {
    std::fprintf(stderr,
                 "FAIL TestCycleSamplingOrderAndSingleMailboxRead: ok=%d "
                 "mailbox_reads=%d cycles=%" PRIu64 " has_req=%d events=%zu\n",
                 is_ok, sim.mailbox_read_calls, hook_state.captured_cycles,
                 hook_state.captured_has_request, events.size());
    return false;
  }

  // Non-monotonic cycle counter (cycle_end < cycle_start) must clamp
  // run.cycles to 0 instead of underflowing.
  FakeSimulator regressing_sim;
  regressing_sim.cycles = 500;
  regressing_sim.on_run = [](FakeSimulator& s) {
    s.cycles = 100;
    auto req = s.ReadRequest();
    req.status = COREINTNPU_DISPATCH_STATUS_COMPLETE;
    s.WriteRequest(req);
  };
  HookState regressing_hook;
  iree_status_t regressing_status =
      IssueDispatch(&regressing_sim, image, /*events=*/nullptr,
                    /*custom_state=*/nullptr,
                    /*binding_writeable=*/nullptr, &regressing_hook);
  const bool regressing_ok = iree_status_is_ok(regressing_status);
  iree_status_ignore(regressing_status);
  if (!regressing_ok || regressing_hook.captured_cycles != 0) {
    std::fprintf(
        stderr,
        "FAIL TestCycleSamplingOrderAndSingleMailboxRead[underflow]: ok=%d "
        "cycles=%" PRIu64 "\n",
        regressing_ok, regressing_hook.captured_cycles);
    return false;
  }
  return true;
}

// Checks runtime INVALID_ARGUMENT rejection of out-of-range constant_count and
// binding_count before staging any memory.
bool TestRejectsOutOfRangeConstantAndBindingCounts(
    const std::vector<uint8_t>& image) {
  {
    FakeSimulator sim;
    iree_hal_executable_dispatch_state_v0_t state =
        coreintnpu::runtime_test::MakeSingleWorkgroupDispatchState();
    state.constant_count = IREE_HAL_EXECUTABLE_MAX_CONSTANT_COUNT + 1;
    iree_status_t status =
        IssueDispatch(&sim, image, /*events=*/nullptr, &state);
    const iree_status_code_t code = iree_status_code(status);
    iree_status_ignore(status);
    if (code != IREE_STATUS_INVALID_ARGUMENT || !sim.writes.empty()) {
      std::fprintf(
          stderr, "FAIL TestRejectsOutOfRange[constants]: code=%d writes=%zu\n",
          static_cast<int>(code), sim.writes.size());
      return false;
    }
  }
  {
    FakeSimulator sim;
    iree_hal_executable_dispatch_state_v0_t state =
        coreintnpu::runtime_test::MakeSingleWorkgroupDispatchState();
    state.binding_count = IREE_HAL_EXECUTABLE_MAX_BINDING_COUNT + 1;
    iree_status_t status =
        IssueDispatch(&sim, image, /*events=*/nullptr, &state);
    const iree_status_code_t code = iree_status_code(status);
    iree_status_ignore(status);
    if (code != IREE_STATUS_INVALID_ARGUMENT || !sim.writes.empty()) {
      std::fprintf(stderr,
                   "FAIL TestRejectsOutOfRange[bindings]: code=%d writes=%zu\n",
                   static_cast<int>(code), sim.writes.size());
      return false;
    }
  }
  return true;
}

// RAII guard dropping simulator_inline caches for |sim| on scope exit.
struct ScopedForget {
  coreintnpu_simulator_t* sim = nullptr;
  ~ScopedForget() { iree_hal_simulator_inline_forget(sim); }
};

// Issues a 1-workgroup dispatch of |image| on |sim| in |staging_region|
// without clearing caches (caller owns ScopedForget).
iree_status_t IssueDispatchInRegion(
    FakeSimulator* sim, const std::vector<uint8_t>& image,
    iree_hal_coreintnpu_staging_region_t staging_region,
    const iree_hal_executable_dispatch_state_v0_t* custom_state = nullptr,
    const bool* binding_writeable = nullptr,
    HookState* out_hook_state = nullptr) {
  if (sim->dispatch_request_addr == 0) {
    sim->dispatch_request_addr =
        FindElfSymbol(image, "coreintnpu_dispatch_request");
  }
  HookState local_hook_state;
  HookState* hook_state = out_hook_state ? out_hook_state : &local_hook_state;
  const iree_hal_coreintnpu_run_hooks_t hooks = {
      /*self=*/hook_state,
      /*before_run=*/OnBeforeRun,
      /*after_run=*/OnAfterRun,
  };
  const iree_hal_executable_dispatch_state_v0_t default_state =
      coreintnpu::runtime_test::MakeSingleWorkgroupDispatchState();
  const iree_hal_executable_dispatch_state_v0_t* state =
      custom_state ? custom_state : &default_state;
  return iree_hal_simulator_issue_dispatch_inline_in_region(
      sim, iree_make_const_byte_span(image.data(), image.size()), state,
      binding_writeable, /*ordinal=*/0, /*local_memory_size=*/0, staging_region,
      &hooks);
}

// Counts recorded WriteMem transfers whose start address falls in [lo, hi).
size_t CountWritesInRange(const FakeSimulator& sim, uint32_t lo, uint32_t hi) {
  size_t count = 0;
  for (const auto& w : sim.writes) {
    if (w.addr >= lo && w.addr < hi) ++count;
  }
  return count;
}

// Scripts |sim| to mark the dispatch request COMPLETE on Run.
void SetCompleteOnRun(FakeSimulator* sim) {
  sim->on_run = [](FakeSimulator& s) {
    auto req = s.ReadRequest();
    req.status = COREINTNPU_DISPATCH_STATUS_COMPLETE;
    s.WriteRequest(req);
  };
}

// Checks SRAM placement in [0x20000000, 0x20400000), 64-byte alignment,
// skipped DDR DMA-trace zeroing, active-window run.ddr_{start,size}, covering
// pointer dedup, readback, and exact 4 MiB boundary fit.
bool TestSramPlacementExactFitAndSkippedDmaTrace(
    const std::vector<uint8_t>& image) {
  FakeSimulator sim;
  ScopedForget forget{&sim};
  uint32_t captured_addrs[4] = {0};
  bool staged_bytes_ok = false;
  sim.on_run = [&](FakeSimulator& s) {
    auto req = s.ReadRequest();
    s.ReadBacking(req.binding_ptrs_addr, sizeof(captured_addrs),
                  reinterpret_cast<uint8_t*>(captured_addrs));
    uint8_t staged_rw[20] = {0};
    uint8_t staged_ro[128] = {0};
    s.ReadBacking(captured_addrs[0], sizeof(staged_rw), staged_rw);
    s.ReadBacking(captured_addrs[1], sizeof(staged_ro), staged_ro);
    staged_bytes_ok = std::all_of(staged_rw, staged_rw + sizeof(staged_rw),
                                  [](uint8_t b) { return b == 0x11; }) &&
                      std::all_of(staged_ro, staged_ro + sizeof(staged_ro),
                                  [](uint8_t b) { return b == 0x22; });
    // Mutate the writeable binding in SRAM to verify readback.
    uint8_t reply[20];
    std::memset(reply, 0x5A, sizeof(reply));
    s.WriteBacking(captured_addrs[0], sizeof(reply), reply);
    req.status = COREINTNPU_DISPATCH_STATUS_COMPLETE;
    s.WriteRequest(req);
  };

  // Non-64-byte-aligned first binding verifies 64-byte SRAM alignment rounding;
  // binding 2 aliases binding 1 with a shorter length; binding 3 has length 0
  // and must not emit an SRAM write.
  std::vector<uint8_t> rw(20, 0x11);
  std::vector<uint8_t> ro(128, 0x22);
  uint8_t empty_buf = 0;
  void* ptrs[4] = {rw.data(), ro.data(), ro.data(), &empty_buf};
  size_t lens[4] = {rw.size(), ro.size(), 64, 0};
  const bool wr[4] = {true, false, false, false};
  auto state = coreintnpu::runtime_test::MakeSingleWorkgroupDispatchState(
      /*binding_count=*/4, ptrs, lens);
  HookState hook;
  iree_status_t status = IssueDispatchInRegion(
      &sim, image, IREE_HAL_COREINTNPU_STAGING_REGION_SRAM, &state, wr, &hook);
  const bool ok = iree_status_is_ok(status);
  iree_status_ignore(status);

  const bool addrs_valid =
      captured_addrs[0] >= kSramStart && captured_addrs[0] + 20 <= kSramEnd &&
      (captured_addrs[0] & 63u) == 0 &&
      captured_addrs[1] >= captured_addrs[0] + 64 &&
      captured_addrs[1] + 128 <= kSramEnd && (captured_addrs[1] & 63u) == 0 &&
      captured_addrs[2] == captured_addrs[1] &&
      captured_addrs[3] >= captured_addrs[1] + 128 &&
      captured_addrs[3] <= kSramEnd && (captured_addrs[3] & 63u) == 0;
  const bool readback_ok =
      std::all_of(rw.begin(), rw.end(), [](uint8_t b) { return b == 0x5A; });
  if (!ok || !addrs_valid || !staged_bytes_ok || !readback_ok ||
      hook.captured_ddr_start != kSramStart ||
      hook.captured_ddr_size != kSramSize ||
      CountWritesInRange(sim, kSramStart, kSramEnd) != 2 ||
      CountWritesInRange(sim, kDdrBase, kDdrEnd) != 0) {
    std::fprintf(stderr,
                 "FAIL TestSramPlacement: ok=%d addrs=%d staged=%d rb=%d "
                 "win=[0x%x,+0x%x] "
                 "sram_w=%zu ddr_w=%zu\n",
                 ok, addrs_valid, staged_bytes_ok, readback_ok,
                 hook.captured_ddr_start, hook.captured_ddr_size,
                 CountWritesInRange(sim, kSramStart, kSramEnd),
                 CountWritesInRange(sim, kDdrBase, kDdrEnd));
    return false;
  }

  // Exact 4 MiB boundary (2 MiB RW + 2 MiB RO) must succeed.
  FakeSimulator exact_sim;
  ScopedForget exact_forget{&exact_sim};
  SetCompleteOnRun(&exact_sim);
  std::vector<uint8_t> half_a(2 * kMiB, 0x33);
  std::vector<uint8_t> half_b(2 * kMiB, 0x44);
  void* exact_ptrs[2] = {half_a.data(), half_b.data()};
  size_t exact_lens[2] = {half_a.size(), half_b.size()};
  const bool exact_wr[2] = {true, false};
  auto exact_state = coreintnpu::runtime_test::MakeSingleWorkgroupDispatchState(
      /*binding_count=*/2, exact_ptrs, exact_lens);
  status = IssueDispatchInRegion(&exact_sim, image,
                                 IREE_HAL_COREINTNPU_STAGING_REGION_SRAM,
                                 &exact_state, exact_wr);
  const bool exact_ok = iree_status_is_ok(status);
  iree_status_ignore(status);
  if (!exact_ok || CountWritesInRange(exact_sim, kSramStart, kSramEnd) != 2 ||
      CountWritesInRange(exact_sim, kDdrBase, kDdrEnd) != 0) {
    std::fprintf(stderr, "FAIL TestSramPlacement[exact_4MiB]: ok=%d\n",
                 exact_ok);
    return false;
  }
  return true;
}

// Checks > 4 MiB SRAM exhaustion fails closed with zero device writes and hint,
// invalid region enum returns INVALID_ARGUMENT, and stateless SRAM leaves DDR's
// RO cache intact on a reused simulator.
bool TestSramExhaustionInvalidRegionAndDdrCacheIsolation(
    const std::vector<uint8_t>& image) {
  {
    FakeSimulator sim;
    ScopedForget forget{&sim};
    std::vector<uint8_t> a(2 * kMiB, 0x11);
    std::vector<uint8_t> b(2 * kMiB, 0x22);
    std::vector<uint8_t> c(64, 0x33);
    void* ptrs[3] = {a.data(), b.data(), c.data()};
    size_t lens[3] = {a.size(), b.size(), c.size()};
    const bool wr[3] = {true, false, false};
    auto state = coreintnpu::runtime_test::MakeSingleWorkgroupDispatchState(
        /*binding_count=*/3, ptrs, lens);
    iree_status_t status = IssueDispatchInRegion(
        &sim, image, IREE_HAL_COREINTNPU_STAGING_REGION_SRAM, &state, wr);
    const iree_status_code_t code = iree_status_code(status);
    const std::string text = FormatStatus(status);
    iree_status_ignore(status);
    bool msg_ok = true;
#if (IREE_STATUS_FEATURES & IREE_STATUS_FEATURE_ANNOTATIONS) != 0
    msg_ok = text.find("SRAM region") != std::string::npos &&
             text.find("--iree-scheduling-optimize-bindings=false") !=
                 std::string::npos;
#else
    (void)text;
#endif
    if (code != IREE_STATUS_RESOURCE_EXHAUSTED || !sim.writes.empty() ||
        !msg_ok) {
      std::fprintf(stderr,
                   "FAIL TestSramExhaustion: code=%d writes=%zu text=%s\n",
                   static_cast<int>(code), sim.writes.size(), text.c_str());
      return false;
    }
  }

  {
    FakeSimulator sim;
    ScopedForget forget{&sim};
    iree_status_t status = IssueDispatchInRegion(
        &sim, image, static_cast<iree_hal_coreintnpu_staging_region_t>(42));
    const iree_status_code_t code = iree_status_code(status);
    iree_status_ignore(status);
    if (code != IREE_STATUS_INVALID_ARGUMENT || !sim.writes.empty()) {
      std::fprintf(stderr, "FAIL TestInvalidRegion: code=%d writes=%zu\n",
                   static_cast<int>(code), sim.writes.size());
      return false;
    }
  }

  // Warm DDR RO cache, run an intervening SRAM dispatch on the same |sim|, and
  // confirm the DDR RO entry still hits with zero DDR uploads.
  {
    FakeSimulator sim;
    ScopedForget forget{&sim};
    SetCompleteOnRun(&sim);
    std::vector<uint8_t> weights(256, 0x77);
    void* ptrs[1] = {weights.data()};
    size_t lens[1] = {weights.size()};
    const bool wr[1] = {false};
    auto state = coreintnpu::runtime_test::MakeSingleWorkgroupDispatchState(
        /*binding_count=*/1, ptrs, lens);

    auto count_binding_writes = [&](uint32_t start, uint32_t end) {
      size_t count = 0;
      for (const auto& w : sim.writes) {
        if (w.addr >= start && w.addr < end && w.bytes.size() == 256) ++count;
      }
      return count;
    };

    iree_status_t status = IssueDispatchInRegion(
        &sim, image, IREE_HAL_COREINTNPU_STAGING_REGION_DDR, &state, wr);
    const bool d1_ok = iree_status_is_ok(status);
    iree_status_ignore(status);
    const size_t d1_ddr_writes = count_binding_writes(kDdrBase, kDdrEnd);

    sim.writes.clear();
    status = IssueDispatchInRegion(
        &sim, image, IREE_HAL_COREINTNPU_STAGING_REGION_SRAM, &state, wr);
    const bool d2_ok = iree_status_is_ok(status);
    iree_status_ignore(status);
    const size_t d2_sram_writes = count_binding_writes(kSramStart, kSramEnd);
    const size_t d2_ddr_writes = count_binding_writes(kDdrBase, kDdrEnd);

    sim.writes.clear();
    status = IssueDispatchInRegion(
        &sim, image, IREE_HAL_COREINTNPU_STAGING_REGION_DDR, &state, wr);
    const bool d3_ok = iree_status_is_ok(status);
    iree_status_ignore(status);
    // Only the 16-byte DMA trace reset (when enabled) may write to DDR.
    const size_t d3_ddr_writes = count_binding_writes(kDdrBase, kDdrEnd);
    if (!d1_ok || !d2_ok || !d3_ok || d1_ddr_writes != 1 ||
        d2_sram_writes != 1 || d2_ddr_writes != 0 || d3_ddr_writes != 0) {
      std::fprintf(stderr,
                   "FAIL TestDdrCacheIsolation: ok=%d/%d/%d d1_ddr=%zu "
                   "d2_sram=%zu d2_ddr=%zu d3_ddr=%zu\n",
                   d1_ok, d2_ok, d3_ok, d1_ddr_writes, d2_sram_writes,
                   d2_ddr_writes, d3_ddr_writes);
      return false;
    }
  }
  return true;
}

// Checks high-memory 8/32 KiB ELF symbol layout and ITCM/DTCM overflow guards.
bool TestHighmem8k32kElfLoadingAndBounds(
    const std::vector<uint8_t>& highmem_8k_32k_image) {
  const uint32_t itcm_start =
      FindElfSymbol(highmem_8k_32k_image, "__itcm_start");
  const uint32_t itcm_size = FindElfSymbol(highmem_8k_32k_image, "__itcm_size");
  const uint32_t dtcm_start =
      FindElfSymbol(highmem_8k_32k_image, "__dtcm_start");
  const uint32_t dtcm_size = FindElfSymbol(highmem_8k_32k_image, "__dtcm_size");
  const uint32_t dma_base = FindElfSymbol(highmem_8k_32k_image, "__dma_base");
  if (itcm_start != 0u || itcm_size != 8192u || dtcm_start != 0x00100000u ||
      dtcm_size != 32768u || dma_base != 0x00202000u) {
    std::fprintf(stderr,
                 "FAIL TestHighmem8k32k[syms]: itcm=[0x%x,+%u] "
                 "dtcm=[0x%x,+%u] dma=0x%x\n",
                 itcm_start, itcm_size, dtcm_start, dtcm_size, dma_base);
    return false;
  }

  FakeSimulator sim;
  ScopedForget forget{&sim};
  SetCompleteOnRun(&sim);
  iree_status_t status = IssueDispatchInRegion(
      &sim, highmem_8k_32k_image, IREE_HAL_COREINTNPU_STAGING_REGION_SRAM);
  const bool load_ok = iree_status_is_ok(status);
  iree_status_ignore(status);
  if (!load_ok) {
    std::fprintf(stderr, "FAIL TestHighmem8k32k[load]\n");
    return false;
  }

  // Patched ITCM (> 8 KiB) and DTCM (> 32 KiB) PT_LOAD segments must fail.
  for (const auto& [paddr, over_size, label] :
       std::array<std::tuple<uint32_t, uint32_t, const char*>, 2>{
           {{0x0u, 8192u + 64u, "itcm"},
            {0x00100000u, 32768u + 64u, "dtcm"}}}) {
    std::vector<uint8_t> patched = highmem_8k_32k_image;
    if (!PatchPtLoadMemsz(&patched, paddr, over_size)) {
      std::fprintf(stderr, "FAIL TestHighmem8k32k[%s]: patch failed\n", label);
      return false;
    }
    FakeSimulator bad_sim;
    ScopedForget bad_forget{&bad_sim};
    status = IssueDispatchInRegion(&bad_sim, patched,
                                   IREE_HAL_COREINTNPU_STAGING_REGION_SRAM);
    const iree_status_code_t code = iree_status_code(status);
    iree_status_ignore(status);
    if (code != IREE_STATUS_OUT_OF_RANGE) {
      std::fprintf(stderr, "FAIL TestHighmem8k32k[%s]: code=%d\n", label,
                   static_cast<int>(code));
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <default_elf> <highmem_8k_32k_elf>\n",
                 argv[0]);
    return 2;
  }
  const std::vector<uint8_t> image = coreintnpu::runtime_test::ReadFile(argv[1]);
  const std::vector<uint8_t> highmem_8k_32k_image =
      coreintnpu::runtime_test::ReadFile(argv[2]);

  bool ok = true;
  ok &= TestNullCoreStateBridge();
  ok &= TestCompleteSkipsReadCoreState(image);
  ok &= TestCleanErrorSkipsReadCoreState(image);
  ok &= TestTimeoutAnnotatesCoreStateAfterRunHook(image);
  ok &= TestCorruptRequestAnnotatesCoreState(image);
  ok &= TestRunningStatusAnnotatesCoreState(image);
  ok &= TestUnsupportedReadCoreStateKeepsBaseText(image);
  ok &= TestCoalescedHeapMetadataAndDmaTraceZero(image);
  ok &= TestCycleSamplingOrderAndSingleMailboxRead(image);
  ok &= TestRejectsOutOfRangeConstantAndBindingCounts(image);
  ok &= TestSramPlacementExactFitAndSkippedDmaTrace(image);
  ok &= TestSramExhaustionInvalidRegionAndDdrCacheIsolation(image);
  ok &= TestHighmem8k32kElfLoadingAndBounds(highmem_8k_32k_image);

  if (!ok) {
    std::fprintf(stderr, "simulator_inline_test FAILED\n");
    return 1;
  }
  std::printf("All simulator_inline_test cases passed\n");
  return 0;
}
