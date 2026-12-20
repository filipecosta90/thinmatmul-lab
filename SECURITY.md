# Security

This is experimental numerical research. Use a fresh checkout, a trusted
compiler and Python installation, and an unprivileged account. The portable
tests need no API keys, package installation or network access.

The optional GPU installer downloads hash-locked wheels from PyPI into
dedicated local environments. Review both requirement files and the installer
before running it. Use only a trusted checkout with trusted environment
directories. Package hashes establish artifact identity. They do not audit
dependencies or detect modifications to an existing installation.

## Reporting a vulnerability

Use GitHub’s private vulnerability reporting option under Security if available.
Otherwise request a private contact channel from the maintainer without
disclosing the vulnerability publicly. Include a minimal synthetic input,
affected revision, build flags, platform and expected behavior. Remove
credentials, paths, machine identifiers and private data from diagnostics.
Revoke exposed credentials through their provider before sharing evidence.

## Trust boundaries

- Treat Make variables, CC, PATH, Python packages, native libraries and the
  checkout as executable inputs. Rebuild with `make -B all test` after flag
  changes. Never run a downloaded result bundle or an inherited build directory.
- Use new private directories under trusted, stable parents. Avoid writable
  shared directories, symlinked paths and concurrent modification. Some failed
  runs leave partial files. Use the finished manifest and check exit codes.
  Analyze only locally produced evidence. The parsers have limits but do not
  authenticate results or isolate hostile data.
- Keep raw logs, manifests, binaries and command output private. They can
  contain local paths and machine details. Review the staged tree and history
  before publishing. Ignore rules have no effect on existing commits.
- Supply live, correctly sized, disjoint, aligned C buffers and valid plans.
  Dimension checks cannot determine the actual size or lifetime of an array.
  See [the header](include/thinmatmul.h). Bound the workload and available
  memory independently. MLX admission estimates do not cap process RSS.
- The FP32 paper kernels can lose entire components even on identity inputs.
  [Numerical failures](results/public/README.md) are tracked separately from
  memory and structural failures. Do not rely on these kernels for production
  inference or safety-critical calculations.
- Run the optional GPU checks only in a trusted, locally managed environment.
  The experimental kernel compiles Metal source at runtime. Keep process
  captures private. They can include device metadata, paths and library data.
