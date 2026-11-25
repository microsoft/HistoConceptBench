# Contributing to HistoConceptBench

This project welcomes contributions and suggestions. All contributions are subject to
[Microsoft's Contributor License Agreement (CLA)](https://cla.opensource.microsoft.com/).
The CLA declares that you have the right to, and actually do, grant us the rights to use
your contribution.

When you submit a pull request, a CLA bot will determine whether you need to sign the CLA
and decorate the PR appropriately. Follow the bot's instructions. You generally only need
to do this once across repositories using Microsoft's CLA.

## Reporting issues

For bugs and feature requests, open a GitHub issue. For bugs, include the steps to reproduce,
expected and actual behavior, your environment, and relevant error messages. Remove credentials
and sensitive data from reports and logs.

Do not report security vulnerabilities in public issues or pull requests. Follow
[SECURITY.md](SECURITY.md) to report them privately to the Microsoft Security Response Center.

## Submitting changes

1. Discuss substantial changes in an issue before starting work.
2. Follow the [development setup in the README](README.md#development).
3. Make a small, focused change using the existing style. Add or update tests for behavior
   changes and update directly related documentation.
4. Run `just format`, `just lint`, and `just check` before submitting your pull request.
   The last command checks formatting, lint, and types.
5. Open a pull request against `main` with a summary, the validation performed, and links to
   relevant issues. Do not include datasets, model weights, pre-built binaries, or secrets.

Keep the following header at the top of Python source files, using Python comment syntax:

```python
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
```

Preserve third-party copyright and license notices. If your change incorporates third-party
code, document its origin and license in [NOTICE](NOTICE) and obtain the necessary permissions.

## Code of conduct

Please follow the project's [Code of Conduct](CODE_OF_CONDUCT.md), which includes
links to the Microsoft Open Source Code of Conduct, FAQ, and contact information.
