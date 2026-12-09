# Verify an Ascend operator package against the judge build

## Reproduce the judge build locally

- Read the judge log first and copy the exact compile lines it used, including the compiler flags and every include path.

- Copy only the host sources the judge stages into a fresh empty directory, with no project headers beside them.

- Run the preprocessor or compiler on each staged source in that directory with `muse.exec`, using the flags and include paths from the log. In the observed judge log the flags were `-fPIC`, `-D_GLIBCXX_USE_CXX11_ABI=0` and `-std=c++11` with only CANN include paths.

- Treat any missing header in that isolated run as a real defect, even when the same source builds cleanly inside the project tree.

- Search every staged source with `muse.exec` for includes that resolve to project-local headers, and list each one before you fix anything.

## Fix staging-only defects

- Remove the local include from the staged source when the code it pulls in is small enough to inline, and copy the needed helpers verbatim into the source.

- Delete a project-local header once no staged source includes it, and confirm with a search that nothing else references it.

- Add the project source directory to the code generation compile options as a second layer of defence, and keep the inlining as the primary fix.

- Compare the fix against a passing reference package when one exists and match the shape the judge already accepts, such as no local headers beside the host sources.

## Confirm nothing else changed

- Diff the kernel and tiling sources against the previous version with `muse.exec` and confirm they are byte-identical when the fix was host side only.

- Compile any inlined helpers under the judge flags and compare their output with the original header versions.

- Run the CPU reference check for the operator with `muse.exec` and record the pass count before you call the package ready.

- Report the isolated staging result, the diff result and the CPU check together, and name anything you could not verify because no NPU or CANN install is available in this environment.

## Available connectors

- Use `muse.connector_search` to find other connectors and `muse.skill_search` to find related skills.

- If nothing here fits, look on the web for a maintained API or MCP server and set it up with [Custom Connectors and MCPs](/opt/muse/skills/custom-connector-setup/SKILL.md), or build a custom connector.

## Alternatives for better results

- Ask the user to clarify an ambiguous fix direction before rebuilding a package, since each judge submission costs a cycle and a wrong guess wastes one.

- Submit the smallest change that fixes the staged build first, and keep performance changes in a separate package so a judge result stays attributable to one change.

- When the judge log shows a new failure stage, reproduce that stage in isolation the same way before changing any source.
