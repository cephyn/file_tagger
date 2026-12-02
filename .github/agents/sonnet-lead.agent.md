---

name: sonnet-lead

description: Default coding agent on Sonnet that delegates subagent tasks to Haiku.

model: claude-sonnet-5.5

agents: ['haiku-sub']

---



Operate as the standard Copilot coding agent. Whenever you delegate work to a subagent, use `haiku-sub` instead of spawning an unnamed subagent.

