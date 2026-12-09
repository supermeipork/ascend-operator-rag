# Explain an Ascend operator package in depth for beginners

## Start with the formulas and the semantics

- Ask the user to confirm the CANN baseline version when the package or the request leaves it open, and record the confirmed version near the top of the explanation.

- Open with the exact formulas for the operator, including inputs, outputs, attributes and the per element computation, and define every symbol before you use it.

- Work one hand example through the formulas by hand, including rounding, edge values and any special case the formulas imply, so a beginner can follow the arithmetic.

- Write at maximum detail in document order and follow the package structure instead of condensing it into a short overview.

## Dissect the package file by file

- Unzip the package with `muse.exec` into a fresh working directory and keep the original archive untouched as the fallback.

- Walk through the definition, the shape inference, the tiling, the kernel, the reference implementation, the host unit test and the sample in that order, and quote the exact field names, constants and branch conditions you rely on.

- Reproduce the tiling arithmetic with a faithful port and compare it with the host unit test expectation, including the exact expected string or packed words when the test gives them.

- Check every declared attribute in the definition against the tiling code and the kernel code, and flag any attribute the definition declares but the host or the kernel never reads.

- List every discrepancy you find in one place, such as a stale host test expectation, a shape rule that is stricter in one place than another, a reference that models only part of the kernel behaviour, or a comment that contradicts the code.

## Run experiments on the CPU and verify claims

- Run every experiment on the CPU in this environment with `muse.exec` and record the command, the case count and the result for each one.

- Compare an independent implementation against the package reference on random cases and report the number of cases, the number of mismatches and the worst difference you observed.

- Probe edge cases the formulas imply, such as a count of one, a zero or negative value, a non finite input and a wrapped index, and record what the reference and the kernel rule each do.

- Treat a claimed number in the package as unverified until your own run reproduces it, and list the claim as wrong or unreproduced with the numbers you actually saw when it does not match.

## Deliver rendered formulas and state the limits

- Deliver the explanation as Markdown plus an HTML companion that renders the formulas as native MathML, and count the rendered math elements and report the count and the error count.

- Keep LaTeX source out of the delivered Markdown and never leave a formula as unexpanded source a reader cannot see directly.

- State plainly that this environment has no CANN install and no NPU, so nothing was compiled or timed on device and no performance claim follows from the CPU work.

- Name the author or judge records for any device score you mention and mark each one as not re-verified here when you did not run it yourself.

- Use the latest problem number and package name the user gives when a label changes, and move on without remarking on the correction.

## Available connectors

- Use `muse.connector_search` to find other connectors and `muse.skill_search` to find related skills.

- If nothing here fits, look on the web for a maintained API or MCP server and set it up with [Custom Connectors and MCPs](/opt/muse/skills/custom-connector-setup/SKILL.md), or build a custom connector.

## Alternatives for better results

- Ask the user to confirm the CANN baseline and the scope before you start when the package allows more than one version or the request names more than one problem.

- Run the judge build verification as a separate step before you call a package ready to submit, since an explanation alone does not prove the judge build passes.

- Offer a short device run sheet as a separate follow up when the user wants to test a performance idea, and keep the run sheet out of the explanation itself.
