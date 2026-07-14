# Security policy

## Supported versions

SARmulator is pre-alpha. Security fixes are made on the latest `main` branch;
older snapshots are not currently supported.

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Use GitHub's private
vulnerability reporting for this repository when available, or contact the
repository owner privately through GitHub.

Include the affected version or commit, reproduction steps, expected impact,
and any suggested mitigation. Please allow reasonable time for investigation
before public disclosure.

SARmulator performs numerical computation and parses OBJ geometry. It is not a
sandbox: callers should not process untrusted files in a privileged environment.
