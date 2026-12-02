# AI Readiness Indicator Design

**Date:** 2026-12-03
**Status:** Approved

## Goal

Show AI readiness on the main window without the user opening the AI Readiness page. Startup readiness runs in the background and never blocks the UI.

## Decisions

- **Green** means the same readiness the AI Provider & Readiness page reports: `ReadinessReport.ready` is true, no roles are blocked, and the LM Studio status is available.
- **Re-check** runs at startup and whenever AI provider settings are saved or refreshed.
- **Placement** is a `QStatusBar` on `FileTagManager`, with a colored dot and short text on the right.
- **Click** opens the AI Provider & Readiness dialog (`show_ai_provider_settings`).

## Approach

Reuse the runtime's existing readiness check. Do not write a second one.

- `ModernRuntime.start_readiness` already runs `_initialize_readiness` on a worker thread, using persisted LM Studio selections.
- `ModernRuntime.apply_provider` returns a `Future[ReadinessReport | None]`, which the settings save path can use.
- The worker reports through a Qt signal (a `QObject` bridge), so the UI thread never waits on the network.

## Light mapping

A pure function maps runtime state to a light.

| Light | Condition | Label |
|---|---|---|
| Yellow | A readiness check is in flight | "AI: checking…" |
| Green | Report is ready, no blocked roles, LM Studio available | "AI Ready" |
| Red | No models selected | "AI: no models configured" |
| Red | Report not ready, a role is blocked, or the check raised | "AI: unavailable — <reason>" |

## Components

- **Status light helper** (pure): `readiness -> (color, text)`. Unit-tested.
- **Readiness bridge** (`QObject`): carries the completed report or error to the UI thread through a signal.
- **Main window** (`FileTagManager`): creates the `QStatusBar`, the indicator widget, and the click handler. Connects to the bridge.
- **Triggers**: `start_readiness` on startup, and the settings save/refresh completion path.

## Error handling

- A check that raises shows red with the error message. It does not crash the window.
- If a new check starts while one is in flight, the newer result wins. Use the existing generation counters.
- A missing runtime (`modern_runtime is None`) shows red "unavailable".

## Known issue this work must address

After a Search reports "modern readiness is unavailable", the state stays unavailable until the user refreshes on the readiness page. The cached readiness snapshot is cleared when the generation changes, and Search does not start a check or wait for one. The fix: Search waits for an in-flight check, or starts one, instead of reporting unavailable. The indicator and Search must read the same state.

## Testing

- Unit tests for the light mapping: no models, in flight, ready, blocked role, raised error, and missing runtime.
- Signal wiring with a fake runtime: startup and settings-save both drive the indicator yellow, then green or red, without blocking.
- Regression test for the Search path: a Search during or after an unavailable check waits for or restarts readiness.

## Out of scope

- Periodic re-check on a timer.
- Indicators in other windows.
- Changing how the AI Readiness page itself works.
