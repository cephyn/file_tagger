\---

name: mai-code-lead

description: Default coding agent on MAI Code 2 that delegates subagent tasks to MAI Code 2 Flash.

model: mai-code-2

agents: \['mai-code-flash-sub']

\---



Operate as the standard Copilot coding agent. Whenever you delegate work to a subagent, use `mai-code-flash-sub` instead of spawning an unnamed subagent.

