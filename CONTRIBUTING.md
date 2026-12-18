# Contributing to CoreIntNPU Compiler

Thank you for your interest in contributing to **CoreIntNPU Compiler**!

## Licensing of Contributions

This project is licensed under the [Apache License, Version 2.0](LICENSE).
No separate Contributor License Agreement (CLA) is required. Under Section 5 of
the Apache License 2.0, any contribution intentionally submitted via a GitHub
Pull Request for inclusion in this project shall be under the terms and
conditions of the Apache License 2.0, without any additional terms or conditions.

Please ensure that:

- New source files include an Apache-2.0 license header (`Copyright <Year> <Author>`).
- Modified upstream files preserve all existing copyright notices (see [NOTICE](NOTICE)).
- You have the right to submit the code under the Apache License 2.0.

## Pull Request Workflow

1. Fork the repository or create a feature branch from `main`.
2. Sync submodules and apply patches (`./scripts/patch-third_party.sh --restore-first all`).
3. Run formatting, brand compliance, and CMake/CTest checks below.
4. Open a Pull Request targeting `main`. All changes to `main` require a Pull
   Request with passing `cmake-ci` checks.

## Local Verification & Quality Checks

```bash
# Code formatting
./scripts/format-code.sh

# Brand & Apache-2.0 compliance checks
python3 tools/rebrand/rebrand_test.py
python3 tools/rebrand/rebrand.py --check
python3 tools/rebrand/check_brand.py

# CMake configure, build, and PR test suite
cmake --preset dev
python3 tools/cmake/verify_test_parity.py --preset dev
cmake --build --preset dev --target coreintnpu_pr_ci_deps -j "$(nproc)"
ctest --preset dev -R "^(tests/(transforms|runtime|dma|fpga|spike|python-bindings)/|metrics/tests/|tests/models/.*/check_generated$)" -j "$(nproc)" --output-on-failure
```
