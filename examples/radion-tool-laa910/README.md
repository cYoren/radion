# Example third-party tool: `example.laa910-emphysema`

A complete radion tool that lives **outside** the core repository. Install it and
the platform discovers it through the `radion.tools` entry point:

```bash
pip install -e examples/radion-tool-laa910
radion tools | grep laa910
```

Nothing in `src/radion` changes. The tool gets routing, provenance, grading,
reporting, SEG/SR export hooks and the contract test for free.

## Why this example disagrees with the built-in tool

It grades emphysema on **LAA-910** (more sensitive to mild disease) while the
built-in density tool uses **LAA-950** (more specific). On a severe case both say
"severe"; on a borderline case they can legitimately differ, and the platform
records a `severity` conflict rather than picking a winner.

That is the point of the example: a plugin that can only agree would not exercise
the reconciliation machinery.
