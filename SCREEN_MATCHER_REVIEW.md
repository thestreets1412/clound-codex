# Screen Matcher code review

Scope: Windows tray launcher and opt-in A → B monitoring, as of commit `5375373`. This is a historical review of that revision. The current implementation monitors across frames and has an updated regression suite; see [README.md](README.md).

## Findings

1. **High once monitoring is enabled: Exit can wait indefinitely for a custom hook.** [The tray callback](https://github.com/thestreets1412/clound-codex/blob/5375373df10bfb27da219f3f713cdcaed0702289/screen_matcher.pyw#L10-L14) calls `monitor.stop()` before closing the icon. [The stop implementation](https://github.com/thestreets1412/clound-codex/blob/5375373df10bfb27da219f3f713cdcaed0702289/screen_matcher.py#L112-L117) joins the worker with no timeout, and [the hook](https://github.com/thestreets1412/clound-codex/blob/5375373df10bfb27da219f3f713cdcaed0702289/screen_matcher.py#L129-L132) runs on that worker. The stop event interrupts the worker's inter-frame wait, but it cannot interrupt a blocking custom hook. Keep the hook bounded and cancellation-aware; if adding asynchronous shutdown, keep the icon responsive while waiting and do not assume a Python thread can be killed. This does not affect the default idle tray.
2. **Medium once monitoring is enabled: worker errors are not visible in the tray.** [The worker records errors](https://github.com/thestreets1412/clound-codex/blob/5375373df10bfb27da219f3f713cdcaed0702289/screen_matcher.py#L135-L137) in `last_error` and logs them; the launcher does not present that state or configure a log file. A missing template can therefore stop monitoring while the icon still appears normal. Consider showing a stopped/error status or configuring explicit logging before enabling the monitor.
3. **Low: cleanup after a thread-start failure can also fail.** [The worker reference is assigned before `Thread.start()`](https://github.com/thestreets1412/clound-codex/blob/5375373df10bfb27da219f3f713cdcaed0702289/screen_matcher.py#L99-L110); if the OS refuses to start that thread, a later `stop()` can try to join a thread that never started. This is a code-inspection finding, not a resource-exhaustion test.
4. **Integration note: detections are per frame, not one-shot.** [Each qualifying frame calls the hook](https://github.com/thestreets1412/clound-codex/blob/5375373df10bfb27da219f3f713cdcaed0702289/screen_matcher.py#L129-L134). Before connecting an action that should happen only once, add a state transition or cooldown appropriate to that action.

## Run the automated tests

Seven tests passed on Debian GNU/Linux 13, Python 3.12.14. They cover idle startup, A/B gating and coordinates, equality at the threshold, wake-on-stop and duplicate start handling, Exit waiting for a running hook, error cleanup and restart, and invalid ROI/missing templates.

From the repository directory after installing the app dependencies:

```powershell
py -3.13 -m unittest discover -v
```

## Manual Windows smoke test

- Start `screen_matcher.pyw`; verify an icon appears (including under hidden icons) with no console or preview, even without template files.
- Right-click → **Exit**; verify the icon and Python process close.
- Only in a local integration test, explicitly enable the worker and supply the two templates. Check A-only, B-only, and A+B. Check desktop coordinates on a secondary display with a nonzero ROI offset.
- Try Exit while a short, bounded hook is running. Confirm the icon closes after the hook returns. Do not enable indefinite I/O in the hook; that is the documented limitation above.

Automated tests use mock tray/capture or synthetic images and do not replace the Windows smoke test.
